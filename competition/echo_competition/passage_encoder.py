"""Qwen input formatting and projection of the dimensions actually served."""
from math import isfinite, hypot

MODEL = 'Qwen3-Embedding-4B-Q4_K_M'
METERED_MODEL = 'local:' + MODEL
DIMENSIONS = 1024
QUERY_PREFIX = ('Instruct: Retrieve original Chinese conversation passages that provide the directly relevant '
                'past event, personal fact or constraint for the current message.\nQuery: ')


def inputs(body):
    texts = body.get('input')
    kind = body.get('text_type', 'document')
    # An operator running the bundled service can also receive prepared standard
    # OpenAI inputs. Their query instruction is already part of the model input.
    limit = 4096 if 'dimensions' in body or 'text_type' in body else 4096 + len(QUERY_PREFIX)
    if (body.get('dimensions', DIMENSIONS) != DIMENSIONS or kind not in ('document', 'query')
            or not isinstance(texts, list) or not 1 <= len(texts) <= 32
            or any(not isinstance(t, str) or not t.strip() or len(t) > limit for t in texts)):
        raise ValueError('invalid local passage embedding request')
    return [QUERY_PREFIX + text for text in texts] if kind == 'query' else texts


def reduce_output(result, count):
    if not isinstance(result, dict) or type(count) is not int or count < 1:
        raise RuntimeError('invalid local passage inference response')
    rows = result.get('data')
    usage = result.get('usage') or {}
    if (result.get('model') != MODEL or not isinstance(usage, dict) or type(usage.get('prompt_tokens')) is not int
            or usage['prompt_tokens'] <= 0 or not isinstance(rows, list) or len(rows) != count):
        raise RuntimeError('incomplete local passage inference')
    output = []
    seen = set()
    native_width = None
    for row in rows:
        if not isinstance(row, dict):
            raise RuntimeError('invalid local passage vector record')
        index, values = row.get('index'), row.get('embedding')
        if (type(index) is not int or index not in range(count) or index in seen
                or not isinstance(values, list) or not values
                or (native_width is not None and len(values) != native_width)
                or any(type(v) not in (int, float) or not isfinite(v) for v in values)):
            raise RuntimeError('incomplete local passage vector')
        native_width = len(values)
        seen.add(index)
        head = values[:DIMENSIONS]
        length = hypot(*head)
        if not length or not isfinite(length):
            raise RuntimeError('invalid local passage embedding direction')
        output.append(dict(object='embedding', index=index, embedding=[v/length for v in head]))
    return dict(object='list', model=MODEL, data=output, usage=usage)
