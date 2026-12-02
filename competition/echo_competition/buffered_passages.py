"""Batch source representations while keeping the most recent visible passages searchable."""
from array import array
from bisect import bisect_left, bisect_right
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
        self.batch_ends=array('I')

    def _committed(self, count):
        end=bisect_right(self.batch_ends,count)
        return self.batch_ends[end-1] if end else 0

    def _write_vectors(self, start, size, positions, keys):
        if positions:
            first=self.batch_ends[-1] if self.batch_ends else 0
            texts=self.keys[first:]+keys
            indices=list(self.positions[first:])+positions
            offset=chars=0
            boundaries=[]
            for stop,text in enumerate(texts,1):
                chars+=len(text)
                # Keep immediate reads of a recent letter small. Tiny chat messages
                # still share a normal batch. A completed batch depends on its own prefix only.
                if first+stop!=1 and stop-offset<self.batch_size and chars<640:
                    continue
                batch=texts[offset:stop]
                try:
                    vectors=self.document_encoder(batch,'ingest')
                    if len(vectors)!=len(batch):
                        raise ValueError('incomplete original-passage batch')
                    self._store(start,size,indices[offset:stop],vectors)
                except Exception:
                    self._trim_vectors(first)
                    raise
                boundaries.append(first+stop)
                offset,chars=stop,0
            self.batch_ends.extend(boundaries)
        self.positions.extend(positions)
        self.keys.extend(keys)

    def _similarities(self,dense_ids,end,query):
        import numpy as np
        # Recreate the batch state at the requested prefix, even if a later
        # write has since filled the batch. The current-head case stays O(1).
        visible=len(self.keys) if end==len(self.spans) else bisect_left(self.positions,end)
        first=self._committed(visible)
        if first==visible or dense_ids[-1]<self.positions[first]:
            return super()._similarities(dense_ids,end,query)
        split=int(np.searchsorted(dense_ids,self.positions[first]))
        scores=np.empty(len(dense_ids),dtype=np.float32)
        if split:
            scores[:split]=super()._similarities(dense_ids[:split],end,query)
        texts=[self.keys[bisect_left(self.positions,int(index),first,visible)]
               for index in dense_ids[split:]]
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
        del self.batch_ends[bisect_right(self.batch_ends,keep):]
        self._trim_vectors(self._committed(keep))

    def digest(self):
        order=hashlib.sha256(str(self.spans).encode())
        order.update(self.has_vector)
        first=self._committed(len(self.keys))
        if first:
            order.update(self.vectors[:first].tobytes())
        for key in self.keys[first:]:
            order.update(hashlib.sha256(key.encode('utf8')).digest())
        return order.hexdigest()
