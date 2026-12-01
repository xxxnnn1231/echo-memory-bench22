"""One embedding model, shared by the AstrBot process and the operator's CPU service."""
from pathlib import Path
from threading import Lock


MODEL = 'BAAI/bge-small-zh-v1.5'
METERED_MODEL = 'local:' + MODEL
REVISION = '7999e1d3359715c523056ef9478215996d62a620'
DIMENSIONS = 512
QUERY_PREFIX = '为这个句子生成表示以用于检索相关文章：'
WEIGHTS = Path(__file__).resolve().parents[2] / 'model_service' / 'weights'


class Encoder:
    def __init__(self, threads=2):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        ort.disable_telemetry_events()
        self.tokenizer = Tokenizer.from_file(str(WEIGHTS / 'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=0, pad_token='[PAD]')
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(WEIGHTS / 'model.onnx'), sess_options=options,
                                            providers=['CPUExecutionProvider'])
        self.lock = Lock()

    def embed(self, body):
        import numpy as np

        texts = body.get('input')
        kind = body.get('text_type', 'document')
        if (not isinstance(texts, list) or not 1 <= len(texts) <= 32 or
                any(not isinstance(t, str) or len(t) > 16000 for t in texts) or
                body.get('dimensions', DIMENSIONS) != DIMENSIONS or kind not in ('query', 'document')):
            raise ValueError('invalid local BGE embedding request')
        prefix = QUERY_PREFIX if kind == 'query' else ''
        with self.lock:
            encoded = self.tokenizer.encode_batch([prefix + text for text in texts])
            arrays = {'input_ids': np.asarray([e.ids for e in encoded], dtype=np.int64),
                      'attention_mask': np.asarray([e.attention_mask for e in encoded], dtype=np.int64),
                      'token_type_ids': np.asarray([e.type_ids for e in encoded], dtype=np.int64)}
            vectors = self.session.run(['embedding'], arrays)[0]
        tokens = int(arrays['attention_mask'].sum())
        return {'object': 'list', 'model': MODEL,
                'data': [{'object': 'embedding', 'index': i, 'embedding': v.tolist()}
                         for i, v in enumerate(vectors)],
                'usage': {'prompt_tokens': tokens, 'total_tokens': tokens}}

    def post(self, route, body, phase, tag=''):
        check_request(route, body, phase)
        return self.embed(body)


def check_request(route, body, phase):
    if (route != '/embeddings' or not isinstance(body, dict) or body.get('model') != METERED_MODEL
            or phase not in ('ingest', 'retrieve')):
        raise ValueError('only local BGE embeddings are supported')


class EvaluatorEmbeddings:
    """The evaluator owns transport and metering. Never substitute local inference here."""
    def __init__(self, gateway):
        if not callable(getattr(gateway, 'post', None)):
            raise ValueError('the benchmark operator must supply a metered embedding gateway')
        self.gateway = gateway

    def post(self, route, body, phase, tag=''):
        check_request(route, body, phase)
        return self.gateway.post(route, body, phase, tag)
