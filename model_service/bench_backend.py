"""Trusted operator-side backends for the organizer's local-model gateway."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path

from echo_competition.device_reader import READER, METERED_READER
from echo_competition.device_runtime import DeviceRuntime
from echo_competition.local_bge import DIMENSIONS, Encoder, MODEL
from echo_competition import bundled_reader
from echo_competition import passage_encoder


def declared_models():
    manifest = json.loads((Path(__file__).resolve().parents[1]/'MODEL-MANIFEST.json').read_bytes())
    return {model['gateway_model'] for model in manifest['default_system_calls']}


def prepare():
    from .prepare_assets import provision, platform_key
    if declared_models()!={passage_encoder.METERED_MODEL}:
        raise ValueError('model manifest does not declare the single local embedding profile')
    return provision(Path(__file__).resolve().parent, None, bundled_reader.location(), platform_key())


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, payload):
        data = json.dumps(payload, ensure_ascii=False).encode('utf8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == '/health':
            self.reply(200, {'ready': True, 'embedding': MODEL if self.server.encoder else None,
                             'dimensions': DIMENSIONS if self.server.encoder else None, 'reader': READER if self.server.reader else None,
                             'passage_embedding': passage_encoder.MODEL if self.server.passage else None})
        else:
            self.reply(404, {'error': 'unknown route'})

    def do_POST(self):
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 8 * 1024 * 1024:
                self.reply(413, {'error': 'invalid body length'})
                return
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError('expected a JSON object')
            if self.path == '/v1/embeddings':
                if self.server.encoder and body.get('model')==MODEL:
                    result=self.server.encoder.embed(body)
                elif self.server.passage and body.get('model')==passage_encoder.MODEL:
                    result=self.server.passage.embed_passages(body)
                else:
                    raise ValueError('unknown embedding model')
            elif self.path == '/v1/chat/completions' and self.server.reader:
                result = self.server.reader.complete(body)
            else:
                self.reply(404, {'error': 'unknown route'})
                return
            self.reply(200, result)
        except (ValueError, TypeError, UnicodeError):
            self.reply(400, {'error': 'invalid local model request'})
        except (OSError, RuntimeError):
            self.reply(502, {'error': 'local inference failed'})


def serve_models(cache, port):
    models=declared_models()
    encoder = Encoder(threads=2) if 'local:'+MODEL in models else None
    reader = DeviceRuntime(home=cache, slots=3) if METERED_READER in models else None
    passage=DeviceRuntime(home=cache,passage=True) if passage_encoder.METERED_MODEL in models else None
    try:
        if reader:
            reader.ready()
        if passage:
            passage.ready()
        with ThreadingHTTPServer(('127.0.0.1', port), Handler) as server:
            server.encoder, server.reader = encoder, reader
            server.passage=passage
            print(f'Declared local models ready on http://127.0.0.1:{server.server_port}/v1', flush=True)
            server.serve_forever()
    finally:
        if passage:
            passage.close()
        if reader:
            reader.close()
