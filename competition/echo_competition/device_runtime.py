"""Own one loopback llama.cpp process using a separately installed, pinned local model."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
import http.client
import json
import logging
import os
from pathlib import Path
import secrets
import socket
import threading
import time

from .device_reader import HostModelBusy, METERED_READER, READER
from . import passage_encoder


ASSET_LOCK = Path(__file__).resolve().parents[2]/'model_service/reader-assets.json'


def location():
    if not ASSET_LOCK.is_file():
        from .bundled_reader import location as bundled_location
        return bundled_location()
    legacy=Path(os.environ.get('ECHO_READER_HOME') or Path.home()/'.cache/echo-memory/qwen3-4b-2507-q4km').expanduser()
    info=json.loads(ASSET_LOCK.read_bytes())['weights']
    if (ASSET_LOCK.parent/'bundled').is_dir() or info.get('parts'):
        from .bundled_reader import location as bundled_location
        current=bundled_location()
        if (current/info['filename']).is_file() or not (legacy/info['filename']).is_file():
            return current
    return legacy


class DeviceRuntime:
    def __init__(self,home=None,slots=1,*,passage=False):
        self.home=Path(home or location()).resolve()
        self.model=passage_encoder.MODEL if passage else READER
        asset=ASSET_LOCK.with_name('passage-assets.json') if passage else ASSET_LOCK
        info=json.loads(asset.read_text('utf8'))
        if info['model']!=self.model:
            raise ValueError('local model identity differs from the asset lock')
        self.weight=self.home/info['weights']['filename']
        self.expected_sha=info['weights']['sha256']
        self.exe=self.home/'backend'/('llama-server.exe' if os.name=='nt' else 'llama-server')
        if not self.weight.is_file() or not self.exe.is_file():
            raise FileNotFoundError('install the locked offline reader assets first')
        if slots not in (1,2,3,4):
            raise ValueError('invalid number of local processing slots')
        self.slots=slots
        self.lock=threading.RLock()
        self.child=None
        self.port=0
        self.secret=secrets.token_hex(24)
        self.checked=False
        self.closed=False

    def _http(self,method,route,body=None,timeout=110):
        conn=http.client.HTTPConnection('127.0.0.1',self.port,timeout=timeout)
        try:
            payload=json.dumps(body,ensure_ascii=False).encode('utf8') if body is not None else None
            conn.request(method,route,payload,{'Content-Type':'application/json','Authorization':'Bearer '+self.secret})
            response=conn.getresponse()
            raw=response.read()
            if response.status!=200:
                raise RuntimeError('local reader returned HTTP '+str(response.status))
            return json.loads(raw)
        finally:
            conn.close()

    def ready(self):
        with self.lock:
            if self.closed:
                raise RuntimeError('local reader closed')
            if self.child and self.child.poll() is None:
                return
            if not self.checked:
                with self.weight.open('rb') as f:
                    if hashlib.file_digest(f,'sha256').hexdigest()!=self.expected_sha:
                        raise ValueError('local reader weight checksum mismatch')
                self.checked=True
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',0))
                self.port=sock.getsockname()[1]
            env=dict(os.environ)
            if os.name!='nt':
                env['LD_LIBRARY_PATH']=str(self.exe.parent)+os.pathsep+env.get('LD_LIBRARY_PATH','')
            argv=[str(self.exe),'-m',str(self.weight),'--alias',self.model,'--host','127.0.0.1','--port',str(self.port),
                  '--api-key',self.secret,'--no-webui','--parallel',str(self.slots),'-c',str(6144*self.slots),
                  '--cache-ram','512','-ngl','99','--threads','4']
            if self.model==passage_encoder.MODEL:
                argv.extend(['--embedding','--pooling','last','-b','4096','-ub','4096'])
            from .owned_backend import start_backend
            self.child=start_backend(argv,cwd=self.exe.parent,env=env)
            deadline=time.monotonic()+100
            try:
                while time.monotonic()<deadline and self.child.poll() is None:
                    try:
                        if any(m.get('id')==self.model for m in self._http('GET','/v1/models',timeout=2)['data']):
                            if self._http('GET','/health',timeout=2).get('status')=='ok':
                                return
                    except (OSError,ValueError,KeyError,RuntimeError):
                        pass
                    time.sleep(.20)
                raise RuntimeError('local llama.cpp server failed to become ready')
            except BaseException:
                self._stop()
                raise

    def complete(self,body):
        if (body.get('model')!=READER or body.get('temperature',0)!=0 or body.get('stream')
                or type(body.get('max_tokens')) is not int or not 1<=body['max_tokens']<=470
                or not isinstance(body.get('messages'),list) or len(body['messages'])!=2):
            raise ValueError('unexpected local reader operation')
        self.ready()
        request={k:body[k] for k in ('model','messages','max_tokens','temperature') if k in body}
        result=self._http('POST','/v1/chat/completions',request)
        usage=result.get('usage') or {}
        if not all(type(usage.get(k)) is int and usage[k]>=0 for k in ('prompt_tokens','completion_tokens')):
            raise RuntimeError('missing local model token usage')
        return result

    def embed_passages(self,body):
        if body.get('model')!=passage_encoder.MODEL:
            raise ValueError('unexpected local passage model')
        texts=passage_encoder.inputs(body)
        self.ready()
        result=self._http('POST','/v1/embeddings',{'model':passage_encoder.MODEL,'input':texts})
        return passage_encoder.reduce_output(result,len(texts))

    def _stop(self):
        from .owned_backend import stop_backend
        stop_backend(self.child)
        self.child=None

    def close(self):
        with self.lock:
            self.closed=True
            self._stop()


class HostTransport:
    def __init__(self,encoder,device,budget_seconds=2.8):
        self.encoder=encoder
        self.device=device
        self.budget_seconds=budget_seconds
        self.deadline=ContextVar('echo_host_reader_deadline',default=None)
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='echo-local-reader')
        self.lock=threading.Lock()
        self.inflight=None
        self.retry_after=0.

    def _complete(self,body):
        try:
            return self.device.complete(body)
        except (OSError,RuntimeError,ValueError,KeyError) as exc:
            with self.lock:
                self.retry_after=time.monotonic()+45
            logging.getLogger(__name__).warning('Local reader unavailable (%s), using local vector evidence.',type(exc).__name__)
            raise HostModelBusy('local reader temporarily unavailable') from exc

    @contextmanager
    def request_scope(self):
        token=self.deadline.set(time.monotonic()+self.budget_seconds)
        try: yield
        finally: self.deadline.reset(token)

    def post(self,route,body,phase,tag=''):
        if route=='/embeddings':
            return self.encoder.post(route,body,phase,tag)
        if route!='/chat/completions' or body.get('model')!=METERED_READER:
            raise ValueError('unrecognized local memory route')
        deadline=self.deadline.get()
        remaining=self.budget_seconds if deadline is None else deadline-time.monotonic()
        if remaining<=0:
            raise HostModelBusy('interactive memory deadline')
        with self.lock:
            if time.monotonic()<self.retry_after:
                raise HostModelBusy('local reader cooling down after a device error')
            if self.inflight and not self.inflight.done():
                raise HostModelBusy('local reader is processing another operation')
            self.inflight=future=self.executor.submit(self._complete,dict(body,model=READER))
        try:
            return future.result(timeout=remaining)
        except TimeoutError as exc:
            raise HostModelBusy('using local vector fallback for this turn') from exc

    def close(self):
        self.executor.shutdown(wait=False,cancel_futures=True)
        self.device.close()
