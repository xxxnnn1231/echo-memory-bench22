"""Store SQLite checkpoints as shared, compressed blocks in an engine-private directory."""
from collections import Counter
from contextlib import closing, contextmanager
import hashlib
import os
from pathlib import Path
import sqlite3
import tempfile
import zlib


class CheckpointPages:
    chunk_size=16384

    def __init__(self,root):
        self.root=Path(root)
        self.path=self.root/'checkpoints.blocks'
        self.offsets={}
        self.refs=Counter()

    @contextmanager
    def _chunks(self,db):
        length=db.execute('PRAGMA page_count').fetchone()[0]*db.execute('PRAGMA page_size').fetchone()[0]
        if callable(getattr(db,'serialize',None)) and length<=32*1024*1024:
            data=memoryview(db.serialize())
            yield (data[i:i+self.chunk_size] for i in range(0,len(data),self.chunk_size))
        else:
            with tempfile.TemporaryDirectory(dir=self.root) as work:
                image=Path(work)/'state.sqlite'
                with closing(sqlite3.connect(image)) as target:
                    db.backup(target)
                with image.open('rb') as stream:
                    yield iter(lambda:stream.read(self.chunk_size),b'')

    def save(self,db):
        snapshot=[]
        added={}
        with self.path.open('ab') as writer:
            start=writer.tell()
            try:
                with self._chunks(db) as chunks:
                    for block in chunks:
                        digest=hashlib.sha256(block).digest()
                        snapshot.append(digest)
                        if digest not in self.offsets and digest not in added:
                            encoded=zlib.compress(block,1)
                            added[digest]=(writer.tell(),len(encoded))
                            writer.write(encoded)
                writer.flush()
            except BaseException:
                writer.truncate(start)
                raise
        self.offsets.update(added)
        self.refs.update(snapshot)
        return tuple(snapshot)

    @contextmanager
    def open_database(self,snapshot):
        with tempfile.TemporaryDirectory(dir=self.root) as work:
            image=Path(work)/'state.sqlite'
            with self.path.open('rb') as reader,image.open('wb') as target:
                for key in snapshot:
                    position,size=self.offsets[key]
                    reader.seek(position)
                    block=zlib.decompress(reader.read(size))
                    if hashlib.sha256(block).digest()!=key:
                        raise ValueError('invalid SQLite checkpoint block')
                    target.write(block)
            with closing(sqlite3.connect(image)) as source:
                yield source

    def discard(self,snapshot):
        for key in snapshot:
            self.refs[key]-=1
            if not self.refs[key]:
                del self.refs[key]
        dead=sum(length for key,(_,length) in self.offsets.items() if key not in self.refs)
        if dead<8*1024*1024 or dead*2<self.path.stat().st_size:
            return
        temporary=self.path.with_suffix('.compacting')
        kept={}
        try:
            with self.path.open('rb') as reader,temporary.open('wb') as writer:
                for key,(position,length) in self.offsets.items():
                    if key in self.refs:
                        reader.seek(position)
                        kept[key]=(writer.tell(),length)
                        writer.write(reader.read(length))
            os.replace(temporary,self.path)
            self.offsets=kept
        except OSError:
            # The active file still contains every live checkpoint if compaction failed.
            pass
        finally:
            temporary.unlink(missing_ok=True)
