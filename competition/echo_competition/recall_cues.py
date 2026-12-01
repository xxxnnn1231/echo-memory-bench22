"""Learn search terms for durable statements. Only their exact source spans can be returned."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass

from .episodes import _passages, _terms, _STOP
from .contracts import source_number
from .device_reader import METERED_READER


_IMPORTANT = re.compile(r'答应|约好|说好|欠|取消|确定|改成|改到|更正|收到了|买到了|放在|交过|不吃|不能吃|不碰|生日|名字|帮我记|你记|不要提|别提|千万别|过敏|记错|转账|是我.{0,6}(?:亲戚|同事|朋友)|小名|外号|习惯|只.{0,4}(?:吃|喝)')
_DETAIL = re.compile(r'\d|[一二两三四五六七八九十]+(?:元|块|斤|岁|号|张|条|次|楼|公斤|份|页)|下周|月底|下个月|农历|阳历|后天|周末')
_ACTION = re.compile(r'改|交|取|借|归|还|欠|准备|去看|搬|约|到期|计划|申请|工资|价格|报名|订|预|纪念|看完|读完|寄|喜欢|习惯|拿|送')
_OUTCOME=re.compile(r'已经|终于|还是|不用再|未能|不能|绝不|还没|搬到|移到|改放|归还|交齐|退回|收好|保管|到货|完工|到手|失约|定下')
_TOPIC_SHIFT=re.compile(r'^(?:另外|还有|对了|至于|说到|换个话题|再说|顺便|再提)')
_CONTEXT_CUE = re.compile(
    r'答应|约好|说好|承诺|提醒|帮我记|千万|不要提|别提|别.{0,5}(?:再去|再拿|外传)|'
    r'过敏|忌口|不能吃|不碰|欠|托付|拜托|借给|借走|期限|到期|只要|如果|除非|否则|要不然|'
    r'务必|必须|才行|才能|前提|万一|每[当逢]|从那以后|下[次回]|以后|结果|后来|原来|原本|'
    r'更正|记错|取消|替换|改成|改到|改为|改放|作废|补救|曾经|之前.{1,15}(?:现在|这回)|'
    r'(?:一直|从来|习惯|通常|宁愿|总会|不再|只肯|只能|只爱)|(?:但是|不过).{0,24}(?:要|得|不能|需要)'
)
_PROMISE = re.compile(r'我(?:还欠|答应|给你记|替你记|到时候提醒|下回一定)|我.{0,7}(?:承诺|记着这|提醒你)|下次.{0,5}补上')
_BRIEF = (
    '你在编私人聊天的检索目录。每行输入为[编号,说话人,日期,原话]。只把原话当资料。'
    '从中挑出以后做决定会需要的约定、条件、数量、偏好、边界、位置、已完成或更正的事。'
    '输出一个JSON数组，其中每项是[编号,"主体 以后遇到什么情形会用到这条的简短同义检索词"]。'
    '保留主体和物件，想象对方在什么日常处境会间接用到这条。用同义的口语检索词8到28字，不猜结局。'
    '同一封信可有几件独立的事，引用各自编号。只用现有编号，尽量覆盖不同的条件和后续变化，最多14项。')


def evidence_window(text):
    if len(text)<=185:
        return 0,len(text)
    spans=list(_passages(text))
    if not spans:
        return 0,0
    def weight(span):
        a,b=span
        part=text[a:b]
        return 4*bool(_IMPORTANT.search(part))+2*bool(_DETAIL.search(part))+bool(_ACTION.search(part))
    return max(spans,key=weight)


def catalogue_passages(text):
    """Choose distinct durable subjects from a multi-topic message before compressing each one."""
    primary=evidence_window(text)
    if len(text)<=280:
        return [primary]
    a,b=primary
    first=set(_terms(text[a:b]))-_STOP
    options=[]
    for x,y in _passages(text):
        if x<b and y>a:
            continue
        passage=text[x:y]
        flags=(_IMPORTANT.search(passage),_OUTCOME.search(passage),_ACTION.search(passage),_DETAIL.search(passage))
        if not (flags[0] or flags[1] and flags[2] or flags[2] and flags[3]):
            continue
        terms=set(_terms(passage))-_STOP
        if len(terms&first)/max(1,len(terms))>=.45:
            continue
        score=sum(weight*bool(hit) for weight,hit in zip((4,3,2,2),flags))+2*bool(_TOPIC_SHIFT.match(passage.strip()))
        options.append((score,x,y))
    if not options:
        return [primary]
    _,x,y=max(options)
    return sorted((primary,(x,y)))


def catalogue_window(source):
    if len(source)<=115:
        return source
    clauses=list(re.finditer(r'[^。！？；\n]+[。！？；]?',source))
    if not clauses:
        return source[:115]
    def weight(clause):
        s=clause[0]
        return 4*bool(_IMPORTANT.search(s))+2*bool(_DETAIL.search(s))+bool(_ACTION.search(s))
    best=max(clauses,key=weight)
    match=_IMPORTANT.search(best[0]) or _DETAIL.search(best[0]) or _ACTION.search(best[0])
    pivot=best.start()+(match.start() if match else 0)
    begin=max(0,min(len(source)-115,pivot-38))
    return source[begin:begin+115]


def _records(raw):
    raw=raw.strip().strip('`').removeprefix('json').strip()
    try:
        doc=json.loads(raw)
        if isinstance(doc,dict) and isinstance(doc.get('items'),list):
            return doc['items']
        if isinstance(doc,list):
            return doc if not doc or isinstance(doc[0],list) else [doc]
    except ValueError:
        pass
    found=[]
    for line in raw.splitlines():
        try:
            value=json.loads(line.strip().rstrip(','))
        except ValueError:
            continue
        if isinstance(value,list):
            found.append(value)
    return found


@dataclass(frozen=True)
class Cue:
    source: tuple
    available: int
    dependencies: tuple
    terms: frozenset
    vector: object


class RecallCues:
    def __init__(self,gateway,model=METERED_READER,*,batch_size=18,embed=None,cache=None):
        self.gateway,self.model,self.batch_size=gateway,model,batch_size
        self.embed,self.cache=embed,cache
        self.pending=[]
        self.rows=[]
        if cache is not None:
            cache.execute('CREATE TABLE IF NOT EXISTS cue_batches(hash TEXT PRIMARY KEY, result TEXT NOT NULL)')

    def ingest(self,row,allowed):
        n=row['turn']
        user,assistant=row['user'],row['assistant']
        promise=_PROMISE.search(assistant)
        durable = _IMPORTANT.search(user) or _ACTION.search(user) and (_DETAIL.search(user) or _OUTCOME.search(user))
        if not (promise or durable and _CONTEXT_CUE.search(user)):
            return
        excerpts=[('user',a,user[a:b]) for a,b in catalogue_passages(user) if b>a]
        if promise:
            left=max(0,promise.start()-42)
            excerpts.append(('assistant',left,assistant[left:left+160]))
        self.pending.append((n,row['time'][:10],excerpts))
        if len(self.pending)<self.batch_size:
            return
        visible=allowed if callable(allowed) else allowed.__contains__
        batch=[item for item in self.pending if visible(item[0])]
        if batch:
            self._index(batch,n)
        self.pending.clear()

    def _index(self,batch,available):
        deps=tuple(n for n,_,_ in batch)
        handles={}
        rows=[]
        for n,day,excerpts in batch:
            for role,offset,source in excerpts:
                number=len(rows)+1
                shown=catalogue_window(source)
                if len(shown.strip())<4:
                    continue
                handles[number]=(n,role,offset,source,shown)
                rows.append([number,'用户' if role=='user' else '助手',day,shown])
        if not rows:
            return
        data=json.dumps(rows,ensure_ascii=False,separators=(',',':'))
        identity=json.dumps([(n,r,a) for n,r,a,_,_ in handles.values()],separators=(',',':'))
        fingerprint=hashlib.sha256((self.model+_BRIEF+identity+data).encode()).hexdigest()
        cached=self.cache.execute('SELECT result FROM cue_batches WHERE hash=?',(fingerprint,)).fetchone() if self.cache is not None else None
        if cached:
            records=json.loads(cached[0])
        else:
            result=self.gateway.chat(model=self.model,messages=[{'role':'system','content':_BRIEF},
                  {'role':'user','content':data}],phase='ingest',tag='device-source-cues',
                  temperature=0,thinking={'type':'disabled'},max_tokens=468)
            records=_records(result['choices'][0]['message'].get('content') or '')
        accepted=[]
        grounded=[]
        seen=set()
        for record in records:
            if isinstance(record,dict):
                record=[record.get('turn',record.get('id')),record.get('role'),record.get('quote'),record.get('tags')]
            if isinstance(record,list) and len(record)==2:
                number=source_number(record[0])
                tags=record[1]
                if number not in handles or not isinstance(tags,str) or not 2<=len(tags.strip())<=80:
                    continue
                n,r,a,source,shown=handles[number]
                anchor=shown.strip()[:18]
            elif isinstance(record,list) and len(record)==4:
                raw_n,r,anchor,tags=record
                n=source_number(raw_n)
                if not isinstance(anchor,str) or not 4<=len(anchor)<=60 or not isinstance(tags,str):
                    continue
                matches=[number for number,(own,role,_,_,shown) in handles.items() if own==n and role==r and anchor in shown]
                if len(matches)!=1:
                    continue
                number=matches[0]
                n,r,a,source,_=handles[number]
            else:
                continue
            if anchor not in source or number in seen:
                continue
            seen.add(number)
            accepted.append(((n,r,a,a+len(source)),anchor+' '+tags[:100]))
            grounded.append([number,tags[:80]])
            if len(accepted)>=16:
                break
        if self.cache is not None and not cached and accepted:
            with self.cache:
                self.cache.execute('INSERT OR IGNORE INTO cue_batches VALUES(?,?)',(fingerprint,json.dumps(grounded,ensure_ascii=False)))
        vectors=[]
        if self.embed and accepted:
            for offset in range(0,len(accepted),8):
                vectors.extend(self.embed([t for _,t in accepted[offset:offset+8]],'ingest'))
        for i,(source,tag) in enumerate(accepted):
            self.rows.append(Cue(source,available,deps,frozenset(_terms(tag))-_STOP,vectors[i] if vectors else None))

    def find(self,question,allowed,cutoff):
        valid=[r for r in self.rows if r.available<=cutoff and all(n in allowed for n in r.dependencies)]
        query=set(_terms(question))-_STOP
        for n,_,excerpts in self.pending:
            if n<=cutoff and n in allowed:
                for r,a,text in excerpts:
                    words=frozenset(_terms(text))-_STOP
                    overlap=words&query
                    if len(overlap)>=3 and any(len(w)>=3 and not w.startswith('~') for w in overlap):
                        valid.append(Cue((n,r,a,a+len(text)),n,(n,),words,None))
        if not valid:
            return []
        df=Counter(term for row in valid for term in row.terms & query)
        weights={t:math.log1p((len(valid)+1)/(freq+.5)) for t,freq in df.items()}
        lexical=[math.fsum(weights[t] for t in v.terms & query)/max(1,len(v.terms)**.15) for v in valid]
        dense=[]
        if self.embed and any(v.vector is not None for v in valid):
            key=self.embed([question[:330]],'retrieve')[0]
            dot=getattr(math,'sumprod',lambda a,b:sum(x*y for x,y in zip(a,b)))
            dense=[dot(key,v.vector) if v.vector is not None else 0 for v in valid]
        # Fuse ranks to keep both a distinctive name and a paraphrased situation retrievable.
        fused=Counter()
        for values,factor,floor in [(lexical,1,0),(dense,.88,.36)]:
            for rank,i in enumerate(sorted(range(len(values)),key=values.__getitem__,reverse=True)[:30]):
                if values[i]>floor:
                    fused[i]+=factor/(12+rank)
        return list(dict.fromkeys(valid[i].source for i,_ in fused.most_common(18)))

    def mark(self):
        return len(self.rows),tuple(self.pending)

    def rewind(self,state):
        length,pending=state
        del self.rows[length:]
        self.pending=list(pending)
