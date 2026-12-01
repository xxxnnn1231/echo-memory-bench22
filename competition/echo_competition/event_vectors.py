"""Dense lookup over attributable passages, including separate topics in letters."""
from __future__ import annotations

import heapq
import hashlib
import math
import re
from contextlib import contextmanager
from contextvars import ContextVar

from .episodes import _passages, _FACT

from .selective_memory import SelectiveMemory


_IMPORTANT = re.compile(r'答应|约好|说好|欠|取消|确定|改成|改到|更正|收到了|买到了|放在|交过|不吃|不能吃|不碰|生日|名字|帮我记|你记|不要提|别提|千万别|过敏|记错|转账|是我.{0,6}(?:亲戚|同事|朋友)|小名|外号|习惯|只.{0,4}(?:吃|喝)')
_DETAIL = re.compile(r'\d|[一二两三四五六七八九十]+(?:元|块|斤|岁|号|张|条|次|楼|公斤|份|页)|下周|月底|下个月|农历|阳历|后天|周末')
_ACTION = re.compile(r'改|交|取|借|归|还|欠|准备|去看|搬|约|到期|计划|申请|工资|价格|报名|订|预|纪念|看完|读完|寄|喜欢|习惯|拿|送')
_DISTINCT=re.compile(r'《[^》]{2,30}》|从那以后|从此|我发现|第一次|每当|只要.{1,18}就|不再|原来是|才知道|我是说|最后决定|总算|终于')


def _search_key(part):
    if len(part)<=68:
        return part
    clauses=list(re.finditer(r'[^。！？；\n]+[。！？；]?',part))
    if not clauses:
        return part[:68]
    def priority(clause):
        body=clause[0]
        return (4*bool(_IMPORTANT.search(body))+3*bool(_DETAIL.search(body))
                +2*bool(_ACTION.search(body))+bool(_FACT.search(body)))
    chosen=max(clauses,key=priority)
    signal=(_IMPORTANT.search(chosen[0]) or _DETAIL.search(chosen[0]) or _ACTION.search(chosen[0]))
    start=max(chosen.start(),chosen.start()+(signal.start() if signal else 0)-30)
    if chosen.end()-start<38:
        start=max(0,chosen.end()-60)
    return part[start:start+68]


def landmark(user,assistant):
    if len(user.strip())<7:
        return None
    best=None
    for a,b in _passages(user):
        part=user[a:b].strip()
        specific=bool(_FACT.search(part))
        strong=bool(_IMPORTANT.search(part))
        if len(part)<7 or len(part)<17 and not (specific or strong):
            continue
        detail=bool(_DETAIL.search(part))
        action=bool(_ACTION.search(part))
        if not (strong or specific or action and detail or _DISTINCT.search(part)):
            continue
        score=3*strong+2*detail+action+specific+min(len(part),105)/180
        if best is None or score>best[0]:
            # The reply disambiguates the search key of a short user message.
            # Attribution and the published text always come from the original speaker.
            representation=_search_key(part)
            if len(part)<32 and not (specific or strong or detail) and assistant.strip():
                representation+='。'+assistant.strip()[:40]
            best=(score,a,b,representation)
    return best


class EventVectors(SelectiveMemory):
    representation='conversation-passages/v4'

    def __init__(self,gateway,cfg,cache_path=None):
        super().__init__(gateway,cfg,cache_path)
        self._request=ContextVar('echo_landmark_query',default=None)
        self.sections = {}

    @contextmanager
    def request_scope(self):
        token=self._request.set({})
        try:
            yield
        finally:
            self._request.reset(token)

    def embed_model(self,texts,phase,model,dimensions,*,document=False):
        cache=self._request.get()
        if cache is None:
            return super().embed_model(texts,phase,model,dimensions,document=document)
        identity=(model,dimensions,phase,'document' if document or phase=='ingest' else 'query')
        missing=list(dict.fromkeys(text for text in texts if (identity,text) not in cache))
        if missing:
            vectors=super().embed_model(missing,phase,model,dimensions,document=document)
            cache.update(((identity,text),vector) for text,vector in zip(missing,vectors,strict=True))
        return [cache[identity,text] for text in texts]

    def document_inputs(self,docs,ids):
        members=list(ids)
        # A short explicit constraint already forms a complete, attributable search key.
        certain=list(super().document_inputs(docs,members))
        if certain:
            yield from certain
            return
        reply=next((docs[i]['text'] for i in members if docs[i]['role']=='assistant'),'')
        top=None
        for i in members:
            doc=docs[i]
            if doc['role']!='user':
                continue
            hit=landmark(doc['text'],reply)
            if hit and self.cfg.qwen_passages and not self.cfg.device_reader:
                # The passage index already represents every user original. An additional
                # event key is useful for a stable fact or explicit change, not scenery.
                _,a,b,_=hit
                part=doc['text'][a:b]
                if not _IMPORTANT.search(part) and not (_DETAIL.search(part) and _ACTION.search(part)):
                    continue
            if hit and (top is None or hit[0]>top[0]):
                score,a,b,key=hit
                top=score,i,a+doc['start'],b+doc['start'],key
        if top is not None:
            _,i,a,b,key=top
            self.spans[i]=(a,b)
            yield i,key

    def ingest(self, docs, ids):
        members = tuple(ids)
        super().ingest(docs, members)
        if not self.cfg.embedding_enabled:
            return
        primary = [self.spans[i] for i in members if i in self.spans]
        candidates = []
        total = 0
        for i in members:
            doc = docs[i]
            text = doc['text']
            if doc['role'] != 'user' or len(text) < 155:
                continue
            total = max(total, doc['start'] + len(text))
            # Respect real paragraph boundaries even in a short multi-topic letter.
            for para in re.finditer(r'[^\n]+', text):
                for a, b in _passages(para[0]):
                    left = doc['start'] + para.start() + a
                    right = doc['start'] + para.start() + b
                    line = para[0][a:b]
                    if len(line.strip()) < 18 or any(min(right,y) > max(left,x) for x,y in primary):
                        continue
                    new_subject = line.lstrip().startswith(('另外','对了','还有件事','顺便','说到','说起','至于'))
                    strength = (3 * new_subject + 3 * bool(_IMPORTANT.search(line)) + 2 * bool(_FACT.search(line))
                                + bool(_ACTION.search(line)) + bool(_DETAIL.search(line)))
                    if strength>=3 or _DISTINCT.search(line):
                        candidates.append((strength, i, left, right, _search_key(line)))
        extra = []
        occupied = []
        seen = set()
        for _, i, a, b, key in sorted(candidates, key=lambda v:(-v[0], v[2])):
            if key in seen or any(min(b,y) > max(a,x) for x,y in occupied):
                continue
            extra.append(((i, a, b), key))
            occupied.append((a,b))
            seen.add(key)
            if len(extra) >= (2 if total >= 650 else 1):
                break
        if extra:
            self._store_inputs(self.sections, extra)

    def lookup(self,question,docs,allowed,cutoff,limit=12):
        permitted=[i for i in self.vectors if i in self.spans and docs[i]['turn'] in allowed
                   and docs[i]['available_at']<=cutoff]
        more=[(key,vector) for key,vector in self.sections.items() if docs[key[0]]['turn'] in allowed
              and docs[key[0]]['available_at']<=cutoff]
        if not permitted and not more:
            return []
        query=self._embed([question[:330]],'retrieve')[0]
        dot=getattr(math,'sumprod',lambda a,b:sum(x*y for x,y in zip(a,b)))
        scores=[(dot(query,self.vectors[i]), i, *self.spans[i]) for i in permitted]
        scores.extend((dot(query,vector),*key) for key,vector in more)
        return [(docs[i]['turn'],'user',a,b) for score,i,a,b in
                heapq.nlargest(limit,scores,key=lambda row:(row[0],-row[1],-row[2])) if score>.33]

    def truncate(self, size):
        super().truncate(size)
        self.sections = {key:v for key,v in self.sections.items() if key[0] < size}

    def digest(self):
        digest = hashlib.sha256(super().digest().encode('ascii'))
        for key, vector in sorted(self.sections.items()):
            digest.update(str(key).encode('ascii') + b':' + vector.tobytes())
        return digest.hexdigest()
