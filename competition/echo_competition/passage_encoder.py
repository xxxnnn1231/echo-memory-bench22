"""Fixed identity, input format and Matryoshka output for the local passage encoder."""
from math import isfinite, hypot

MODEL = 'Qwen3-Embedding-4B-Q4_K_M'
METERED_MODEL = 'local:' + MODEL
DIMENSIONS = 1024
FULL_WIDTH = 2560
QUERY_PREFIX = ('Instruct: Retrieve original Chinese conversation passages that provide the directly relevant '
                'past event, personal fact or constraint for the current message.\nQuery: ')


def inputs(body):
    texts = body.get('input')
    kind = body.get('text_type', 'document')
    if (body.get('dimensions', DIMENSIONS) != DIMENSIONS or kind not in ('document', 'query')
            or not isinstance(texts, list) or not 1 <= len(texts) <= 32
            or any(not isinstance(t, str) or not t.strip() or len(t) > 4096 for t in texts)):
        raise ValueError('invalid local passage embedding request')
    return [QUERY_PREFIX + text for text in texts] if kind == 'query' else texts


def reduce_output(result, count):
    rows = result.get('data')
    usage = result.get('usage') or {}
    if (result.get('model') != MODEL or type(usage.get('prompt_tokens')) is not int
            or usage['prompt_tokens'] <= 0 or not isinstance(rows, list) or len(rows) != count):
        raise RuntimeError('incomplete local passage inference')
    output = []
    seen = set()
    for row in rows:
        index, values = row.get('index'), row.get('embedding')
        if (type(index) is not int or index not in range(count) or index in seen
                or not isinstance(values, list) or len(values) != FULL_WIDTH):
            raise RuntimeError('incomplete local passage vector')
        seen.add(index)
        head = values[:DIMENSIONS]
        length = hypot(*head)
        if not length or not isfinite(length):
            raise RuntimeError('invalid local passage embedding direction')
        output.append(dict(object='embedding', index=index, embedding=[v/length for v in head]))
    return dict(object='list', model=MODEL, data=output, usage=usage)
