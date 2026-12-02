"""Raw-source dense retrieval with a filtered exact search and bounded gateway IO.

The optional disk cache contains only document representations, never queries or
retrieval results. A cache row cannot nominate a source: only the active admitted
raw index can. Bench runs send model requests to the supplied accounting gateway.
"""
from __future__ import annotations

from array import array
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3

from . import passage_encoder


def _ceiling(error):
    return any(cls.__name__ == 'CeilingExceeded' for cls in type(error).__mro__)


def _error_kind(error):
    # The evaluator's client wraps HTTP status and provider body in RuntimeError.
    # Keep only the numeric status in diagnostics, never arbitrary remote text.
    if isinstance(error, RuntimeError):
        status = re.match(r'(?:gateway failed: )?HTTP ([1-5][0-9]{2}):', str(error))
        if status:
            return 'http_' + status[1]
    return type(error).__name__


def normalized(values, dimensions):
    if (not isinstance(values, list) or len(values) != dimensions or
            any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
        raise ValueError('invalid embedding values or dimensions')
    norm = math.hypot(*values)
    if norm == 0 or not math.isfinite(norm):
        raise ValueError('empty embedding direction')
    return array('f', (v / norm for v in values))


class DenseMemory:
    """Derived, branch-local index. Missing coverage falls back to lexical recall."""
    representation = 'role-raw/v1'

    def __init__(self, gateway, cfg, cache_path=None):
        if not callable(getattr(gateway, 'post', None)):
            raise ValueError('hybrid profile requires metered gateway.post capability')
        self.gw, self.cfg = gateway, cfg
        self.vectors = {}
        self.last_ingest_error = ''
        self.cache = None
        self.identity = json.dumps([cfg.embedding_model, cfg.embedding_dimensions,
                                    cfg.embedding_revision, self.representation])
        if cache_path is not None:
            path = Path(cache_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                self.cache = sqlite3.connect(path, timeout=2, check_same_thread=False)
                self.cache.execute('PRAGMA journal_mode=WAL')
                self.cache.execute('''CREATE TABLE IF NOT EXISTS raw_vectors (
                    model TEXT NOT NULL, source_sha TEXT NOT NULL, vector TEXT NOT NULL,
                    PRIMARY KEY(model, source_sha))''')
                self.cache.commit()
            except sqlite3.Error:
                if self.cache:
                    self.cache.close()
                self.cache = None
                self.last_ingest_error = 'cache_unavailable'

    def _embed(self, texts, phase):
        return self.embed_model(texts, phase, self.cfg.embedding_model, self.cfg.embedding_dimensions)

    def embed_model(self, texts, phase, model, dimensions, *, document=False):
        body = {'model': model, 'input': texts, 'dimensions': dimensions}
        if phase == 'retrieve' and not document:
            body['text_type'] = 'query'
        tag='echo.pending-document.v1' if document and phase=='retrieve' else 'echo.raw-vector.v1'
        result = self.gw.post('/embeddings', body, phase, tag)
        rows = result.get('data') if isinstance(result, dict) else None
        if not isinstance(rows, list) or len(rows) != len(texts):
            raise ValueError('invalid embedding envelope')
        if model == passage_encoder.METERED_MODEL and rows:
            first = rows[0].get('embedding') if isinstance(rows[0], dict) else None
            if not isinstance(first, list) or not 0 < len(first) <= dimensions:
                raise ValueError('invalid projected passage width')
            dimensions = len(first)
        ordered = {}
        for row in rows:
            if (not isinstance(row, dict) or type(row.get('index')) is not int or
                    not 0 <= row['index'] < len(texts) or row['index'] in ordered):
                raise ValueError('invalid embedding source index')
            ordered[row['index']] = normalized(row.get('embedding'), dimensions)
        return [ordered[i] for i in range(len(texts))]

    def document_inputs(self, docs, ids):
        for i in ids:
            doc = docs[i]
            yield i, doc['role'] + ': ' + doc['text']

    def ingest(self, docs, ids):
        if not self.cfg.embedding_enabled:
            return
        self._store_inputs(self.vectors, self.document_inputs(docs, ids))

    def _store_inputs(self, target, inputs):
        pending = []
        for i, text in inputs:
            key = hashlib.sha256(text.encode('utf-8')).hexdigest()
            if self.cache is not None:
                try:
                    hit = self.cache.execute('SELECT vector FROM raw_vectors WHERE model=? AND source_sha=?',
                                             (self.identity, key)).fetchone()
                    if hit:
                        target[i] = normalized(json.loads(hit[0]), self.cfg.embedding_dimensions)
                        continue
                except (sqlite3.Error, ValueError, TypeError):
                    self.last_ingest_error = 'invalid_cache_entry'
            pending.append((i, text, key))
        # A long message has a fixed per-ingest work ceiling. Remaining chunks
        # are immediately available through the lexical route, not lazy writes.
        for start in range(0, min(len(pending), 32), 8):
            batch = pending[start:start + 8]
            try:
                vectors = self._embed([r[1] for r in batch], 'ingest')
                for row, vector in zip(batch, vectors):
                    target[row[0]] = vector
                if self.cache is not None:
                    try:
                        with self.cache:
                            self.cache.executemany('INSERT OR REPLACE INTO raw_vectors VALUES (?,?,?)',
                                [(self.identity, row[2], json.dumps(list(vector)))
                                 for row, vector in zip(batch, vectors)])
                    except sqlite3.Error:
                        self.last_ingest_error = 'cache_write_failed'
            except Exception as exc:
                if _ceiling(exc):
                    raise
                self.last_ingest_error = _error_kind(exc)
                break  # no retries; one failed batch cannot fan out into more calls

    def search(self, question, docs, allowed, cutoff, limit):
        visible = [i for i in self.vectors if i < len(docs) and
                   docs[i]['turn'] in allowed and docs[i]['turn'] <= cutoff]
        meta = {'enabled': self.cfg.embedding_enabled,
                'covered_documents': len(visible), 'dense_candidates': 0,
                'ingest_error': self.last_ingest_error, 'query_status': 'no_coverage',
                'rerank_status': 'not_applied'}
        if not visible or not question.strip():
            return [], meta
        try:
            query = self._embed([question[:3000]], 'retrieve')[0]
            # Optional acceleration, identical filtered matrix and ordering.
            # No ANN search over future/foreign sources occurs in either path.
            try:
                import numpy as np
            except ImportError:
                similarity = [sum(a * b for a, b in zip(query, self.vectors[i])) for i in visible]
            else:
                matrix = np.asarray([self.vectors[i] for i in visible], dtype=np.float32)
                similarity = (matrix @ np.asarray(query, dtype=np.float32)).tolist()
            ranked = sorted(((float(score), i) for i, score in zip(visible, similarity)
                             if score >= self.cfg.dense_min_similarity), key=lambda p: (-p[0], p[1]))
            ids = [i for _, i in ranked[:limit]]
            meta.update(dense_candidates=len(ids), query_status='ok')
            return ids, meta
        except Exception as exc:
            if _ceiling(exc):
                raise
            meta['query_status'] = 'fallback:' + _error_kind(exc)
            return [], meta


    def truncate(self, size):
        self.vectors = {i: v for i, v in self.vectors.items() if i < size}

    def digest(self):
        digest = hashlib.sha256(self.identity.encode('utf-8'))
        for i, vector in sorted(self.vectors.items()):
            digest.update(str(i).encode('ascii') + b':' + vector.tobytes())
        return digest.hexdigest()

    def close(self):
        if self.cache is not None:
            self.cache.close()
            self.cache = None
