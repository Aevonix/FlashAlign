# SPDX-FileCopyrightText: 2026 Aevonix Inc and the respective contributors
# SPDX-License-Identifier: AGPL-3.0-only
"""Run the pinned native-profile engine in an owned Docker container."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import secrets
import signal
import socket
import stat
import subprocess
import sys
import time

from engine_config import DEFAULT_ARGUMENTS, DEFAULT_SPECULATION, ENVIRONMENT, IMAGE, MODEL_ID, MODEL_MOUNT
from prepare import docker_image
from supervisor import (available_memory, docker_daemon_identity, healthy, native_coverage, owned_container,
                        private_directory, process_identity, resources, run, save, stop_owned)
from flashalign_native.delta_profile import read_manifest
from flashalign_native.native_profile import NativeProfile
from flashalign_native.protocol import load_key
from flashalign_native.verify_checkpoint import verify

ROOT = Path(__file__).resolve().parent
STOP = False
GIB = 1024**3


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ('model', 'profile', 'key-file', 'replay-file', 'state-dir', 'model-receipt'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--host', choices=('127.0.0.1', 'localhost', '0.0.0.0'), default='127.0.0.1')
    p.add_argument('--port', type=int, default=8041)
    p.add_argument('--devices', default='0,1,2,3')
    p.add_argument('--served-model-name', default=MODEL_ID)
    p.add_argument('--speculative-config')
    p.add_argument('--arguments-json', default='[]')
    p.add_argument('--startup-timeout', type=int, default=3600)
    p.add_argument('--allow-untested-memory', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--profile-admin-socket', type=Path)
    p.add_argument('--low-rank-profile', type=Path, action='append', default=[],
                   help='A low-rank profile to load beside --profile; repeat for up to seven')
    return p


def speculation(value, model, container_model=MODEL_MOUNT):
    config = dict(DEFAULT_SPECULATION) if value is None else json.loads(value)
    if not isinstance(config, dict) or set(config) - {'model'} != set(DEFAULT_SPECULATION):
        raise ValueError('This backend requires the supported adaptive DSpark7 configuration')
    for name, expected in DEFAULT_SPECULATION.items():
        actual = config[name]
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError('Existing speculative settings are incompatible and will not be changed or disabled')
    if 'model' in config:
        if not isinstance(config['model'], str) or Path(config['model']).expanduser().resolve() != model:
            raise ValueError('Native DSpark must use the same pinned stock model')
        config['model'] = container_model
    return config


def native_arguments(value):
    supplied = json.loads(value)
    if not isinstance(supplied, list) or any(not isinstance(x, str) for x in supplied):
        raise ValueError('Native arguments must be a string array')
    limits = {'--max-model-len': (1, 1048576, int), '--max-num-seqs': (1, 8, int),
              '--max-num-batched-tokens': (1, 4096, int),
              '--max-cudagraph-capture-size': (1, 128, int),
              '--gpu-memory-utilization': (0.01, 0.93, float)}
    overrides = {}
    index = 0
    while index < len(supplied):
        option = supplied[index]
        if '=' in option:
            option, value = option.split('=', 1)
            index += 1
        else:
            if index + 1 >= len(supplied):
                raise ValueError('Missing native argument value')
            value = supplied[index + 1]
            index += 2
        if option not in limits or option in overrides:
            raise ValueError('Unsupported or duplicate native argument')
        lower, upper, convert = limits[option]
        try:
            number = convert(value)
        except ValueError as error:
            raise ValueError('Invalid native argument value') from error
        if not lower <= number <= upper:
            raise ValueError('Native argument exceeds the supported resource range')
        overrides[option] = value
    result = []
    index = 0
    while index < len(DEFAULT_ARGUMENTS):
        option = DEFAULT_ARGUMENTS[index]
        result.append(option)
        if option in limits:
            result.append(overrides.get(option, DEFAULT_ARGUMENTS[index + 1]))
            index += 2
        else:
            index += 1
    return result


def mount(source, target, readonly=False):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator='')
    fields = ['type=bind', 'src=' + str(source), 'dst=' + target]
    if readonly:
        fields.append('readonly')
    writer.writerow(fields)
    return ['--mount', stream.getvalue()]


def model_mount_plan(model):
    """Retain standard HF snapshot/blob links without mounting the whole cache."""
    model = Path(model).resolve(strict=True)
    if not model.is_dir():
        raise ValueError('Model path must be a directory')
    repository = model.parent.parent
    expected_repository = 'models--' + MODEL_ID.replace('/', '--')
    snapshot = (model.parent.name == 'snapshots'
                and repository.name == expected_repository
                and re.fullmatch(r'[0-9a-f]{40}', model.name) is not None)
    if snapshot:
        if model.parent.is_symlink() or (repository / 'blobs').is_symlink():
            raise ValueError('Hugging Face snapshot directories must not be symlinks')
        allowed = {'blobs', 'snapshots', 'refs', 'trees', '.no_exist'}
        if any(path.name not in allowed or not path.is_dir() or path.is_symlink()
               for path in repository.iterdir()):
            raise ValueError('Unexpected Hugging Face repository layout; use a materialized model directory')
    for directory, directories, filenames in os.walk(model, followlinks=False):
        for name in directories:
            if (Path(directory) / name).is_symlink():
                raise ValueError('Model directory symlinks are unsupported; use a materialized model directory')
        for name in filenames:
            entry = Path(directory) / name
            info = entry.lstat()
            if stat.S_ISLNK(info.st_mode):
                target_text = os.readlink(entry)
                if Path(target_text).is_absolute():
                    raise ValueError('Absolute model symlinks are unsupported; use a materialized model directory')
                try:
                    target = entry.resolve(strict=True)
                except (OSError, RuntimeError) as error:
                    raise ValueError('Model symlink target is missing or invalid') from error
                if not target.is_file():
                    raise ValueError('Model symlink must reference a regular file')
                if target.is_relative_to(model):
                    # Forbid chains through a different symlink or directory:
                    # the original relative name must identify the same file.
                    lexical = Path(os.path.abspath(entry.parent / target_text))
                    if lexical != target:
                        raise ValueError('Chained model symlinks are unsupported')
                    continue
                if (not snapshot or target_text != os.path.relpath(target, entry.parent)
                        or target.parent != repository / 'blobs'
                        or re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})', target.name) is None
                        or (repository / 'blobs' / target.name).is_symlink()):
                    raise ValueError('Model symlink escapes its supported snapshot; use a materialized model directory')
            elif not stat.S_ISREG(info.st_mode):
                raise ValueError('Model directory contains a non-regular file')
    if snapshot:
        return {'source': repository, 'target': '/hf-model',
                'model': '/hf-model/snapshots/' + model.name}
    return {'source': model, 'target': MODEL_MOUNT, 'model': MODEL_MOUNT}


def low_rank_profiles(paths, primary_name):
    """(name, digest, directory) of each low-rank profile, in the order given: the engine's application order."""
    result = []
    for path in paths:
        directory = path.expanduser().resolve(strict=True)
        name, digest, _, _ = read_manifest(directory)
        result.append((name, digest, directory))
    names = [primary_name, *(name for name, _, _ in result)]
    if len(result) > 7 or len(set(names)) != len(names):
        raise ValueError('Up to seven low-rank profiles with distinct names are supported')
    return result


def container_command(args, run_dir, *, name, labels, model, key, replay, profile, devices, model_layout=None,
                      low_rank=()):
    import owner_mode
    owner_package = Path(next(iter(owner_mode.__path__))).resolve(strict=True)
    lifecycle_state = run_dir.parent.parent / 'profiles'
    profile_socket = getattr(args, 'profile_admin_socket', None) or lifecycle_state/'admin.sock'
    model_layout = model_layout or {'source': model, 'target': MODEL_MOUNT, 'model': MODEL_MOUNT}
    command = ['docker', 'create', '--pull=never', '--init', '--restart=no', '--log-driver=none', '--name', name,
               '--user', str(os.getuid()) + ':' + str(os.getgid()),
               '--gpus', json.dumps('device=' + ','.join(devices)),
               '--ipc=private', '--shm-size=32g', '--memory=224g', '--memory-swap=224g',
               '--cap-add=IPC_LOCK', '--ulimit=memlock=-1:-1', '--security-opt=no-new-privileges',
               '--publish', ('127.0.0.1' if args.host == 'localhost' else args.host) + ':' + str(args.port) + ':8000']
    for field, value in sorted(labels.items()):
        command += ['--label', field + '=' + value]
    for source, target, readonly in ((model_layout['source'], model_layout['target'], True),
            (ROOT, '/fa-package', True), (profile, '/fa-profile', True),
            (owner_package, '/fa-python/owner_mode', True),
            (lifecycle_state, str(lifecycle_state), False),
            (key, '/fa-private/key', True), (replay.parent, '/fa-replay', False),
            (run_dir.parent.parent / 'cache', '/cache', False),
            (run_dir / 'receipts', '/fa-native-receipts', False),
            (run_dir / 'diagnostics', '/fa-diagnostics', False)):
        command += mount(source, target, readonly)
    for index, (_, _, directory) in enumerate(low_rank):
        command += mount(directory, '/fa-low-rank/' + str(index), True)
    if profile_socket.parent != lifecycle_state:
        command += mount(profile_socket.parent, str(profile_socket.parent), False)
    environment = {**ENVIRONMENT, 'PYTHONPATH':'/fa-package:/fa-python',
                   'FLASHALIGN_NATIVE_DIAGNOSTICS': '/fa-diagnostics'}
    # Only explicit engine tuning variables cross the container boundary. Do
    # not copy arbitrary host environment, credentials or provider tokens.
    for field in ('OMP_NUM_THREADS', 'B12X_COMPILE_WORKERS', 'CUDA_DEVICE_MAX_CONNECTIONS',
                  'NCCL_IB_DISABLE', 'NCCL_P2P_LEVEL', 'NCCL_MIN_NCHANNELS', 'NCCL_MAX_NCHANNELS'):
        if field in os.environ:
            environment[field] = os.environ[field]
    for field, value in sorted(environment.items()):
        command += ['--env', field + '=' + value]
    return command + [IMAGE, '/opt/venv/bin/python', '-m', 'flashalign_native',
        '--profile', '/fa-profile',
        *(item for index in range(len(low_rank)) for item in ('--low-rank-profile', '/fa-low-rank/' + str(index))),
        '--key-file', '/fa-private/key',
        '--replay-file', '/fa-replay/' + replay.name, '--canonical-model', MODEL_ID,
        '--native-receipts', '/fa-native-receipts',
        '--profile-state-dir', str(lifecycle_state),
        '--profile-admin-socket', str(profile_socket), '--',
        'serve', model_layout['model'], '--host', '0.0.0.0', '--port', '8000',
        '--served-model-name', args.served_model_name,
        '--speculative-config', json.dumps(speculation(args.speculative_config, model, model_layout['model']), separators=(',', ':')),
        *native_arguments(args.arguments_json)]


def check_live_worker_pids(record, coverage):
    pids = [row['pid'] for row in coverage['workers']]
    code = '''import json,os,sys
from pathlib import Path
b=int(next(x.split()[1] for x in Path('/proc/stat').read_text().splitlines() if x.startswith('btime ')))
h=os.sysconf('SC_CLK_TCK');out={}
for p in json.loads(sys.argv[1]):
 f=Path('/proc/'+str(p)+'/stat').read_text().rsplit(')',1)[1].split()
 out[str(p)]={'state':f[0],'started':b+int(f[19])/h}
print(json.dumps(out))
'''
    values = json.loads(run(['docker', 'exec', record['container_id'], '/opt/venv/bin/python',
                             '-c', code, json.dumps(pids)], timeout=20))
    if set(values) != {str(pid) for pid in pids} or any(
            row.get('state') == 'Z' or row.get('started', 0) < record['started_unix'] - 2
            for row in values.values()):
        raise ValueError('Native receipts do not identify the current workers')


def main(argv=None):
    global STOP
    STOP = False
    args = parser().parse_args(argv)
    if platform.system() != 'Linux' or platform.machine() not in ('x86_64', 'AMD64'):
        raise ValueError('This native backend supports Linux x86_64 only')
    if not 1 <= args.port <= 65535 or not 60 <= args.startup_timeout <= 7200:
        raise ValueError('Invalid port or startup deadline')
    if re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._/-]{0,199}', args.served_model_name) is None:
        raise ValueError('Invalid served model name')
    state = private_directory(args.state_dir)
    private_directory(state / 'cache')
    private_directory(state / 'profiles')
    private_directory(state / 'profiles' / 'incoming')
    if args.profile_admin_socket is not None:
        args.profile_admin_socket = args.profile_admin_socket.expanduser().absolute()
        private_directory(args.profile_admin_socket.parent)
    profile = NativeProfile(args.profile)
    profile.validate_payload()
    low_rank = low_rank_profiles(args.low_rank_profile, profile.name)
    model = args.model.expanduser().resolve(strict=True)
    model_layout = model_mount_plan(model)
    pins = json.loads((ROOT / 'flashalign_native/model-pins.json').read_text())
    verify(model, args.model_receipt, pins)
    load_key(args.key_file)
    key = args.key_file.expanduser().resolve(strict=True)
    replay = args.replay_file.expanduser().absolute()
    private_directory(replay.parent)
    if replay.is_symlink():
        raise ValueError('Replay database must not be a symlink')
    image = docker_image()
    if image is None:
        raise ValueError('Prepare the pinned native Docker image before activation')
    devices = args.devices.split(',')
    if any(not re.fullmatch(r'[A-Za-z0-9-]+', value) for value in devices):
        raise ValueError('Invalid GPU selector')
    resource = resources(devices, allow_untested_memory=args.allow_untested_memory)
    with socket.socket() as test:
        test.bind(('127.0.0.1' if args.host == 'localhost' else args.host, args.port))
    run_dir = state / 'runs' / secrets.token_hex(12)
    labels = {'io.aevonix.flashalign.deployment': hashlib.sha256(str(state).encode()).hexdigest(),
              'io.aevonix.flashalign.run': run_dir.name}
    name = 'flashalign-native-' + run_dir.name
    command = container_command(args, run_dir, name=name, labels=labels, model=model,
        key=key, replay=replay, profile=profile.directory, devices=devices, model_layout=model_layout,
        low_rank=low_rank)
    if args.dry_run:
        print(json.dumps({'image': IMAGE, 'profile': profile.name, 'digest': profile.digest,
                          'low_rank_profiles': [{'name': name, 'digest': digest} for name, digest, _ in low_rank],
                          'devices': devices, 'resources': resource, 'starts_engine': False}))
        return 0
    private_directory(state / 'runs')
    private_directory(run_dir)
    private_directory(run_dir / 'receipts'); private_directory(run_dir / 'diagnostics')
    record = None; guard = None
    def stop(*_):
        global STOP
        STOP = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    try:
        intent = {'schema': 'flashalign.container-intent.v1', 'container_name': name,
                  'image_id': image['id'], 'labels': labels,
                  'daemon_id': docker_daemon_identity(),
                  'parent_pid': os.getpid(), 'parent_start': process_identity(os.getpid()),
                  'started_unix': time.time(), 'profile_digest': profile.digest}
        save(run_dir / 'container-intent.json', intent)
        container_id = run(command, timeout=90)
        record = {'container_id': container_id, 'image_id': image['id'], 'labels': labels,
                  'daemon_id': intent['daemon_id'], 'parent_pid': intent['parent_pid'],
                  'parent_start': intent['parent_start'],
                  'started_unix': intent['started_unix'], 'profile_digest': profile.digest}
        save(run_dir / 'container.json', record)
        record_sha = hashlib.sha256((run_dir / 'container.json').read_bytes()).hexdigest()
        guard_log = os.open(run_dir / 'guard.log', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            guard = subprocess.Popen([sys.executable, str(ROOT / 'guard.py'), '--record',
                str(run_dir / 'container.json'), '--sha256', record_sha],
                stdout=guard_log, stderr=subprocess.STDOUT, start_new_session=True)
        finally:
            os.close(guard_log)
        deadline = time.monotonic() + 10
        while not (run_dir / 'guard-ready.json').is_file():
            if guard.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError('Container cleanup guard did not start')
            time.sleep(0.1)
        if json.loads((run_dir / 'guard-ready.json').read_text()).get('record_sha256') != record_sha:
            raise RuntimeError('Container cleanup guard identity differs')
        run(['docker', 'start', container_id], timeout=60)
        ready = False; failures = 0; started = time.monotonic()
        last_readiness_error = None
        control = {'admin_socket': str(args.profile_admin_socket or state / 'profiles' / 'admin.sock'),
                   'admin_staging_directory': str(state / 'profiles' / 'incoming')}
        save(state / 'current.json', {'run': str(run_dir), **record, **control})
        while not STOP:
            if guard.poll() is not None:
                raise RuntimeError('Container cleanup guard exited')
            current = owned_container(record)
            if current is None or not current['running']:
                raise RuntimeError('Native engine container exited' + (
                    '; last readiness failure: ' + last_readiness_error if last_readiness_error else ''))
            if available_memory() < 24 * GIB:
                raise RuntimeError('Host/cgroup memory fell below the runtime floor')
            try:
                step = 'engine health and profile discovery'
                context = healthy(args.host, args.port, args.served_model_name, profile, require_profile=not ready,
                                  low_rank=[name for name, _, _ in low_rank])
                step = 'native worker coverage'
                coverage = native_coverage(run_dir / 'receipts', profile,
                                           started_unix=record['started_unix'])
                step = 'native worker liveness'
                check_live_worker_pids(record, coverage)
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                last_readiness_error = f'{step}: {type(error).__name__}: {error}'
                failures += 1
                if ready and failures >= 3:
                    raise RuntimeError('Native engine repeatedly failed readiness; ' + last_readiness_error) from error
            else:
                failures = 0
                last_readiness_error = None
                if not ready:
                    data = {'ready': True, 'container_id': container_id, 'profile': profile.name,
                            'profile_digest': profile.digest, 'context_window': context,
                            'low_rank_profiles': [{'name': name, 'digest': digest} for name, digest, _ in low_rank],
                            'native_coverage': coverage, **control}
                    save(run_dir / 'ready.json', data)
                    print(json.dumps(data), flush=True)
                    ready = True
            if not ready and time.monotonic() - started > args.startup_timeout:
                raise TimeoutError('Native engine startup deadline exceeded; last readiness failure: '
                                   + (last_readiness_error or 'no readiness result'))
            time.sleep(5)
    finally:
        try:
            if record is not None:
                stop_owned(record)
        finally:
            if guard is not None:
                guard.terminate()
                try:
                    guard.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    raise RuntimeError('Container cleanup guard did not finish')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
