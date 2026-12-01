"""Batch source representations while keeping the most recent visible passages searchable."""
from array import array
from bisect import bisect_left
import hashlib

from .raw_funnel import RawArchive


class BufferedRawArchive(RawArchive):
    def __init__(self, query_encoder, document_encoder, *, dense_key=None, batch_size=16):
        super().__init__(query_encoder, dense_key=dense_key)
        if not 2<=batch_size<=24:
            raise ValueError('invalid document batch size')
        self.document_encoder=document_encoder
        self.batch_size=batch_size
        self.positions=array('I')
        self.keys=[]

    def _committed(self, count):
        return 0 if count==0 else 1+((count-1)//self.batch_size)*self.batch_size

    def _write_vectors(self, start, size, positions, keys):
        existing=len(self.keys)
        first=self._committed(existing)
        flush=self._committed(existing+len(keys))-first
        if flush:
            texts=self.keys[first:]+keys
            indices=list(self.positions[first:])+positions
            offset=0
            while offset<flush:
                count=1 if not first and not offset else self.batch_size
                batch=texts[offset:offset+count]
                vectors=self.document_encoder(batch,'ingest')
                if len(vectors)!=len(batch):
                    raise ValueError('incomplete original-passage batch')
                self._store(start,size,indices[offset:offset+count],vectors)
                offset+=count
        self.positions.extend(positions)
        self.keys.extend(keys)

    def _similarities(self,dense_ids,end,query):
        import numpy as np
        first=self._committed(len(self.keys))
        if first==len(self.keys) or dense_ids[-1]<self.positions[first]:
            return super()._similarities(dense_ids,end,query)
        split=int(np.searchsorted(dense_ids,self.positions[first]))
        scores=np.empty(len(dense_ids),dtype=np.float32)
        if split:
            scores[:split]=super()._similarities(dense_ids[:split],end,query)
        pending={self.positions[i]:self.keys[i] for i in range(first,len(self.keys))}
        texts=[pending[int(index)] for index in dense_ids[split:]]
        vectors=np.asarray(self.document_encoder(texts,'retrieve'),dtype=np.float32)
        norms=np.linalg.norm(vectors,axis=1,keepdims=True)
        if vectors.shape!=(len(texts),len(query)) or not np.all(np.isfinite(norms)) or np.any(norms==0):
            raise ValueError('invalid transient original-passage vectors')
        scores[split:]=np.einsum('ij,j->i',vectors/norms,query,optimize=False)
        return scores

    def rewind(self,cutoff):
        super().rewind(cutoff)
        keep=bisect_left(self.positions,len(self.spans))
        del self.positions[keep:]
        del self.keys[keep:]
        if self.vectors is not None:
            for index in self.positions[self._committed(keep):]:
                if index<len(self.vectors):
                    self.vectors[index]=0.

    def digest(self):
        order=hashlib.sha256(str(self.spans).encode())
        order.update(self.has_vector)
        first=self._committed(len(self.keys))
        if first:
            order.update(self.vectors[list(self.positions[:first])].tobytes())
        for key in self.keys[first:]:
            order.update(hashlib.sha256(key.encode('utf8')).digest())
        return order.hexdigest()
