# SPDX-FileCopyrightText: 2026 Aevonix Inc and the respective contributors
# SPDX-License-Identifier: AGPL-3.0-only
# Commercial licensing: see COMMERCIAL.md in the FlashAlign repository.
"""ASGI boundary for exact-body authentication and vLLM request metadata."""
import asyncio
import hashlib
import json
import os
from pathlib import Path

from .core import FieldError, Selection, load_key, load_profiles
from .authentication import PersistentGate
from .delta_profile import load_delta_profiles
from .profile_sets import Applied, authorize_set, set_cache_key
from .flashalign_replay import deployment_replay_store
from .compatibility import normalize_chat_request


class OwnerMiddleware:
    low_rank = {}

    def __init__(self, app):
        from .plugin import REGISTERED
        if not REGISTERED:
            raise RuntimeError('FlashAlign worker plugin must be enabled before the API starts')
        self.app = app
        self.paths = json.loads(os.environ['FLASHALIGN_DEEPSEEK_PROFILES'])
        self.profiles = load_profiles(self.paths)
        self.lifecycle = None
        self._initializing = asyncio.Lock()
        key_path=Path(os.environ['FLASHALIGN_DEEPSEEK_KEY_FILE'])
        key=load_key(key_path)
        # Low-rank profiles are static: they load once and are not part of the profile lifecycle.
        self.low_rank = load_delta_profiles(json.loads(os.environ.get('FLASHALIGN_DEEPSEEK_LOW_RANK_PROFILES', '[]')))
        if set(self.low_rank) & set(self.profiles):
            raise ValueError('Duplicate profile name')
        self.gate = PersistentGate(self.profiles,key,deployment_replay_store(key))
        self.model = os.environ['FLASHALIGN_DEEPSEEK_MODEL_ID']
        self.served_models = json.loads(os.environ['FLASHALIGN_NATIVE_SERVED_MODELS'])
        if not isinstance(self.served_models, list) or not self.served_models or not all(
                isinstance(name, str) and name for name in self.served_models):
            raise ValueError('Explicit served model aliases are required')

    async def initialize(self, scope):
        if self.lifecycle is None and os.environ.get('FLASHALIGN_PROFILE_STATE'):
            async with self._initializing:
                if self.lifecycle is None:
                    from .lifecycle_service import initialize
                    self.lifecycle = await initialize(scope, self.paths)
                    self.profiles = self.lifecycle.aliases
                    self.gate.profiles = self.profiles

    async def reply(self, send, status, body, effective='off'):
        encoded = json.dumps(body,separators=(',',':')).encode()
        await send({'type':'http.response.start','status':status,'headers':[
            (b'content-type',b'application/json'),(b'content-length',str(len(encoded)).encode()),
            (b'x-owner-mode-effective',effective.encode())]})
        await send({'type':'http.response.body','body':encoded})

    async def __call__(self, scope, receive, send):
        if scope['type'] == 'lifespan':
            async def lifecycle_send(message):
                if message['type'] == 'lifespan.startup.complete':
                    try:
                        await self.initialize(scope)
                    except Exception:
                        await send({'type': 'lifespan.startup.failed',
                                    'message': 'FlashAlign profile lifecycle startup failed'})
                        return
                if message['type'] == 'lifespan.shutdown.complete' and self.lifecycle is not None:
                    await self.lifecycle.close()
                await send(message)
            return await self.app(scope, receive, lifecycle_send)
        if scope['type']=='websocket':
            await send({'type':'websocket.close','code':1008})
            return
        if scope['type'] != 'http':
            return await self.app(scope,receive,send)
        await self.initialize(scope)
        path = scope.get('path','')
        if scope.get('method') == 'GET' and path in ('/flashalign/status','/v1/flashalign/status',
                                                     '/flashalign/capabilities','/v1/flashalign/capabilities'):
            if self.lifecycle is None:
                return await self.reply(send,503,{'error':{'message':'Profile lifecycle is not initialized'}})
            value = (await asyncio.to_thread(self.lifecycle.public_status) if path.endswith('/status')
                     else self.lifecycle.capabilities())
            return await self.reply(send,200,value)
        if scope.get('method') == 'GET' and path == '/v1/owner-mode/profiles':
            return await self.reply(send,200,{'data':[{'name':p.name,'model':p.meta['model'],'loaded':True}
                                                       for p in (*self.profiles.values(),*self.low_rank.values())]})
        if scope.get('method') != 'POST':
            return await self.app(scope,receive,send)
        routes=('/v1/chat/completions','/v1/completions')
        if path not in routes:
            return await self.reply(send,400,{'error':{'code':'invalid_owner_mode',
                'message':'This FlashAlign server exposes Chat Completions and Completions only'}})
        chunks=[];size=0
        while True:
            message=await receive()
            if message['type']=='http.disconnect':return
            block=message.get('body',b'');chunks.append(block);size+=len(block)
            if size>96*1024*1024:
                return await self.reply(send,413,{'error':{'message':'Request body exceeds limit'}})
            if not message.get('more_body'):break
        raw=b''.join(chunks)
        try:body=json.loads(raw)
        except (UnicodeError,ValueError):
            return await self.reply(send,400,{'error':{'message':'Invalid JSON request'}})
        if not isinstance(body,dict):
            return await self.reply(send,400,{'error':{'message':'Request must be an object'}})
        messages=body.get('messages',[])
        if not isinstance(messages,list):
            return await self.reply(send,400,{'error':{'code':'invalid_request_error',
                'type':'invalid_request_error','param':'messages','message':'messages must be an array'}})
        headers=[v.decode('ascii','replace') for k,v in scope.get('headers',[]) if k.lower()==b'x-owner-mode-auth']
        lease = None
        try:
            applied=await asyncio.to_thread(authorize_set,self.gate,self.low_rank,raw,body,headers)
            selection=applied.primary
            if selection is not None and getattr(self.profiles[selection.name], 'is_native_wo', False):
                from .native_profile import validate_native_selection
                try:
                    validate_native_selection(self.profiles[selection.name], selection.scale)
                except ValueError as error:
                    raise FieldError(str(error)) from error
            if selection is not None and self.lifecycle is not None:
                lease = self.lifecycle.pin(selection.name)
                generation = lease.generation
                selection = Selection(selection.name, generation.artifact.digest, selection.scale, generation.id)
                applied = Applied(selection, applied.low_rank, applied.names)
            if path == '/v1/chat/completions':
                normalize_chat_request(body)
            if applied.names and ('prompt_embeds' in body or 'prompt_embeddings' in body):
                raise FieldError('Owner mode does not accept precomputed input embeddings')
            for message in messages:
                content=message.get('content') if isinstance(message,dict) else None
                if not isinstance(content,list):continue
                for part in content:
                    if not isinstance(part,dict):continue
                    kind=part.get('type')
                    if kind in ('image_embeds','video_embeds','audio_embeds','prompt_embeds'):
                        raise FieldError('Precomputed media embeddings are not supported by this engine')
                    if kind in ('image_url','input_image') or 'image_url' in part:
                        # Processor and GPU encoder caches inherit an authenticated
                        # model/profile/strength namespace; callers cannot forge it.
                        source=part.get('image_url',part.get('input_image'))
                        if isinstance(source,str):
                            image_identity=hashlib.sha256(source.encode()).hexdigest()
                        elif isinstance(source,dict) and isinstance(source.get('url'),str):
                            image_identity={**source,'url':hashlib.sha256(source['url'].encode()).hexdigest()}
                        else:
                            image_identity=source
                        part['uuid']=set_cache_key(applied,self.profiles,self.model,['image',part.get('uuid'),image_identity])
        except FieldError as error:
            if lease is not None: lease.close()
            return await self.reply(send,400,{'error':{'code':'invalid_owner_mode','type':'invalid_request_error',
                                                     'param':'owner_mode','message':str(error)}})
        except Exception as error:
            if lease is not None: lease.close()
            from owner_mode.profile_lifecycle import LifecycleError
            if not isinstance(error, LifecycleError): raise
            return await self.reply(send,503,{'error':{'code':'profile_update_pending',
                'message':'Profile admission is temporarily unavailable'}})
        # Authentication above binds the caller's original model spelling.
        # The canonical checkpoint identity is explicitly mapped to a native
        # served alias only after that check; no name is inferred from a path.
        requested_model = body.get('model')
        if requested_model == self.model:
            body['model'] = self.served_models[0]
        elif requested_model not in self.served_models:
            if lease is not None: lease.close()
            return await self.reply(send,404,{'error':{'code':'model_not_found',
                'message':'Model is outside the configured FlashAlign mapping'}})
        extra=body.get('vllm_xargs') or {}
        if not isinstance(extra,dict):
            if lease is not None: lease.close()
            return await self.reply(send,400,{'error':{'message':'vllm_xargs must be an object'}})
        # Clients cannot forge worker metadata through any public endpoint.
        extra={k:v for k,v in extra.items() if not k.startswith('_flashalign_')}
        body.pop('owner_mode',None);body.pop('owner_mode_scale',None)
        # Even caller-supplied salts are wrapped in the effective namespace.
        body['cache_salt']=set_cache_key(applied,self.profiles,self.model,body.get('cache_salt'))
        if path in routes:
            if selection is not None:
                extra.update(_flashalign_profile=selection.name,_flashalign_digest=selection.digest,
                             _flashalign_scale=selection.scale)
                if selection.generation is not None:
                    extra['_flashalign_generation'] = selection.generation
            if applied.low_rank:
                extra['_flashalign_low_rank'] = json.dumps(
                    [[row.name, row.digest, row.scale] for row in applied.low_rank], separators=(',',':'))
        if extra:body['vllm_xargs']=extra
        else:body.pop('vllm_xargs',None)
        data=json.dumps(body,separators=(',',':')).encode()
        consumed=False
        async def updated_receive():
            nonlocal consumed
            if not consumed:
                consumed=True;return {'type':'http.request','body':data,'more_body':False}
            return await receive()
        effective=','.join(applied.names) or 'off'
        digests={row.name:row.digest for row in applied.low_rank}
        if selection is not None:
            digests[selection.name]=selection.digest
        async def updated_send(message):
            if message['type']=='http.response.start':
                message=dict(message)
                message['headers']=[(k,v) for k,v in message.get('headers',[]) if k.lower() not in (b'x-owner-mode-effective',b'x-flashalign-generation',b'x-flashalign-profile-digest',b'x-flashalign-model-digest')]
                message['headers'].append((b'x-owner-mode-effective',effective.encode()))
                if applied.low_rank:
                    # One value per applied profile, in request order. A static profile has no generation.
                    message['headers'].append((b'x-flashalign-profile-digest',
                                               ','.join(digests[name] for name in applied.names).encode()))
                    if selection is not None and selection.generation is not None:
                        message['headers'].append((b'x-flashalign-generation', ','.join(
                            selection.generation if name == selection.name else '' for name in applied.names).encode()))
                elif selection is not None and selection.generation is not None:
                    message['headers'].extend([(b'x-flashalign-profile-digest', selection.digest.encode()),
                                               (b'x-flashalign-generation', selection.generation.encode())])
            await send(message)
        scope=dict(scope)
        scope['headers']=[(k,v) for k,v in scope.get('headers',[]) if k.lower() not in (b'content-length',b'x-owner-mode-auth')]
        scope['headers'].append((b'content-length',str(len(data)).encode()))
        try:
            await self.app(scope,updated_receive,updated_send)
        finally:
            if lease is not None: lease.close()
