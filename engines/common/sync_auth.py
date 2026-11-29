# SPDX-FileCopyrightText: 2026 Aevonix Inc and the respective contributors
# SPDX-License-Identifier: AGPL-3.0-only
"""Generate engine copies of the shared authentication wire contract."""
import argparse
from pathlib import Path


def targets(root, module_name='auth_contract', target_filename='auth_contract.py'):
    for source in sorted((root / 'engines').rglob('*.py')):
        if (source.name == target_filename or 'tests' in source.parts
                or source.parent.name == 'common' or '__pycache__' in source.parts
                or source.name.startswith('test_')):
            continue
        lines = source.read_text().splitlines()
        if any(line.startswith((f'from .{module_name} import ', f'from {module_name} import ')) for line in lines):
            yield source.parent / target_filename


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    synced = [
        (root / 'hermes-owner-mode/auth_contract.py', 'auth_contract', 'auth_contract.py'),
        (root / 'engines/common/flashalign_replay.py', 'flashalign_replay', 'flashalign_replay.py'),
    ]
    for source_path, module_name, filename in synced:
        data = source_path.read_bytes()
        for target in set(targets(root, module_name, filename)):
            if args.check:
                if not target.is_file() or target.read_bytes() != data:
                    raise SystemExit('Run python engines/common/sync_auth.py')
            else:
                target.write_bytes(data)


if __name__ == '__main__':
    main()
