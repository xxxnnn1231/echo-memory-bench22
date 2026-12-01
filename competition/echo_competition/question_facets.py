"""Nominate original witnesses for distinct details requested in the same message."""
import re

from .lexical_index import foreign_clause_span
from .word_search import terms


_SLOTS = {
    'amount': (r'多少(?:元|钱|斤|克|份|张|次)?|多少钱|几[份张次个斤本块元]',r'[\d零一二两三四五六七八九十百千万]+(?:块|元|角|斤|克|份|张|次|个|本|页|公里|米|件)'),
    'person': (r'谁|哪一?位',r'交给|托给|递给|送给|由.{1,8}(?:负责|处理)|(?:师傅|老师|先生|女士|小姐|同事)|[他她]叫'),
    'place': (r'在哪[里儿个]|哪[里儿家层处]|什么地方|什么位置',r'放在|搁在|收到|藏在|搬到|地点|位置|楼|层|门口|柜|抽屉|站|馆'),
    'time': (r'几点|几时|几号|哪天|何时|什么时候|多久|多少天',r'[\d一二三四五六七八九十]+(?:点|时|分|号|日|月|年|周|天)|周[一二三四五六日天]|星期|早上|中午|下午|傍晚|晚上'),
    'reason': (r'为什么|为啥|什么原因|怎么回事',r'因为|由于|为了|所以|才发现|是怕|缘故|原因|担心|免得'),
    'change': (r'后来怎么|最后怎么|改成什么|改到哪|有什么变化|现在怎么样',r'后来|最终|最后|改(?:成|为|到)|取消|办成|换成|已经|目前'),
}
_ASK = {k:re.compile(q) for k,(q,_) in _SLOTS.items()}
_VALUE = {k:re.compile(v) for k,(_,v) in _SLOTS.items()}
_SPLIT = re.compile(r'[，,。！？?；;\n]+|(?:以及|还有|顺便问|另外问|另外一个是)|(?=又是(?:谁|哪|什么))')
_NO_TOPIC = set('东西 情况 原因 时间 地方 位置 价格 日期 名字 后来 最后 现在 最初 保管 经手 负责 押金 数量 费用'.split())


def _anchors(clause):
    before=clause.split('的',1)[0] if '的' in clause else clause
    if '的' in clause:
        phrase=re.sub(r'^(?:(?:请问|我想问|想问|对了|说起)|[这那][一]?[批份只盒套台座家本张次种面盘])','',before)
        if (2<=len(phrase)<=10 and not re.search(r'我|你|说|之前|以前|记得|那|这',phrase)
                and any(w>=1.05 for w in terms(phrase).values())):
            return (phrase,)
    return tuple(word for word,value in terms(before).items() if len(word)>=2 and value>=1.05 and word not in _NO_TOPIC)


def facets(question):
    if not _SPLIT.search(question):
        return []
    found=[]
    subject=()
    kinds=set()
    for clause in _SPLIT.split(question):
        clause=clause.strip()
        if not clause:
            continue
        names=_anchors(clause)
        hits=[(m.start(),key) for key,pattern in _ASK.items() if (m:=pattern.search(clause))]
        if not hits:
            if names:
                subject=names
            continue
        # Prefer a specific span such as "多少天" over a generic "多少".
        kind=min(hits,key=lambda hit:(hit[0],hit[1]=='amount'))[1]
        if kind in kinds:
            continue
        effective=names or subject
        if not effective:
            continue
        subject=effective
        kinds.add(kind)
        found.append((kind,' '.join(effective)+' '+clause,effective))
    return found[:4] if len(found)>1 else []


def facet_sources(question,history,index,allowed,cutoff,permits):
    result=[]
    for kind,query,names in facets(question):
        views=(index.ranked_words(query,allowed,cutoff),index.ranked(query,allowed,cutoff))
        scores={}
        for view in views:
            for pos,(span,_) in enumerate(view[:18]):
                n,role,a,b=span
                if role!='user' or n not in allowed or n>cutoff or not permits(*span):
                    continue
                body=history[n-1][role]
                bounds=foreign_clause_span(body,question)
                if bounds and not bounds[0]<=a<b<=bounds[1]:
                    continue
                text=body[a:b]
                if not _VALUE[kind].search(text) or not any(name in text for name in names):
                    continue
                scores[span]=scores.get(span,0)+1/(6+pos)
        if scores:
            best=max(scores,key=scores.get)
            if best not in result:
                result.append(best)
    return result
