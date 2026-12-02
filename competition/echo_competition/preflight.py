"""Verify each declared model phase with the official client and the evaluation run ID."""
import math
import secrets
from .device_reader import READER
from .local_bge import DIMENSIONS, MODEL
from . import passage_encoder
from .device_reader import PassageEmbeddingGateway


def verify_models(gateway, *, passage=False, catalogue=False, reader=True, landmarks=True):
    # A new synthetic memo also checks the live backend when the gateway has a warm response cache.
    memo = '设备自检便笺 ' + secrets.token_hex(12)
    models=[(MODEL,'/embeddings',('ingest','retrieve'),DIMENSIONS)] if landmarks else []
    if passage:
        models.append((passage_encoder.MODEL,'/embeddings',('ingest','retrieve'),passage_encoder.DIMENSIONS))
        passage_gateway = PassageEmbeddingGateway(gateway, passage=True, landmarks=False)
    if reader:
        models.append((READER,'/chat/completions',('ingest','retrieve') if catalogue else ('retrieve',),None))
    for name,route,phases,width in models:
        for phase in phases:
            text = memo + ' ' + phase
            body = {'model': 'local:' + name}
            if route == '/embeddings':
                body.update(input=[text], dimensions=width,
                            text_type='document' if phase == 'ingest' else 'query')
            else:
                body.update(messages=[{'role': 'system', 'content': '阅读设备自检。请仅回复数字 1。'},
                                      {'role': 'user', 'content': text}],
                            max_tokens=12, temperature=0, stream=False)
            try:
                client = passage_gateway if name == passage_encoder.MODEL else gateway
                result = client.post(route, body, phase, 'model-preflight')
                usage = result['usage']
                if result['model'] != name or not _positive(usage['prompt_tokens']):
                    raise ValueError('incorrect model identity or missing input token usage')
                if route == '/embeddings':
                    vector = result['data'][0]['embedding']
                    expected = passage_gateway.passage_width if name == passage_encoder.MODEL else width
                    if (len(vector) != expected or not all(type(v) in (int, float) and math.isfinite(v) for v in vector)
                            or not any(vector)):
                        raise ValueError(f'expected a finite, nonzero {expected}-dimensional vector')
                elif not (result['choices'][0]['message']['content'].strip() and _positive(usage['completion_tokens'])):
                    raise ValueError('missing generated text or output token usage')
            except (KeyError, IndexError, AttributeError, TypeError, ValueError, RuntimeError, OSError) as exc:
                raise RuntimeError(f'{name} ({phase}) failed before evaluation. Run prepare and serve on the '
                                   f'model host and check BENCH22_LOCAL_URL on the gateway. {exc}') from exc
        print(f'{name}: {", ".join(phases)} verified through the metering gateway', flush=True)


def _positive(value):
    return type(value) is int and value > 0
