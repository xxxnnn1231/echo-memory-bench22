"""Rank visible original passages by independent retrieval, temporal and lexical signals."""
from collections import defaultdict
from datetime import datetime, timezone
from math import log1p
import re

from .word_search import terms


_MEASURE=re.compile(r'\d|[一二两三四五六七八九十百千]{1,8}(?:次|份|人|元|块|斤|米|张|点|号|年|月|周|天|页|楼|层|个|岁)')
_STATE=re.compile(r'我(?:把|跟|借|答应|发现|后来|不再|从来|以前|确定)|约好|说好|决定|原来|因为|取消|原本|不能|一直|最后|改[到成为]|归还|买[了过]|去了|已经|叫做|名字|结果|才知道|其实|喜欢|讨厌')
_UPDATE=re.compile(r'改[为成到]|不再|后来|原来|最后|取消|替换|还清|已经|决定|确认|结果')
_HISTORY=re.compile(r'最初|起初|最早|原先|第一[次个]|第一次|原本|当初|以前|小时候|刚开始')
_RECENT=re.compile(r'这次|最近|现在|如今|今天|近来|这阵|又|刚刚|刚才')
_AMOUNT=re.compile(r'多少|几个|几次|多重|几斤|多大|多长|总共|一共|几号|哪天')

# Coefficients of an item-independent linear ranker. No query, identity, or
# passage text is stored by calibration. The second index may be absent.
_WEIGHTS=(2.591318,0.0,0.190517,0.524651,0.044417,0.093829,1.118947,0.0,
          0.279999,0.108093,1.389835,0.045459,0.653462,-0.712540,-0.379264,
          -0.382465,-0.785511,0.446184,0.193117,-0.263711,0.106508,0.175148,
          -0.007664,0.107690,0.0,-0.078212,0.044366,0.056528)


def _seconds(value):
    try:
        moment=datetime.fromisoformat(str(value))
        if moment.tzinfo is None:
            moment=moment.replace(tzinfo=timezone.utc)
        return moment.timestamp()
    except (ValueError,TypeError,OverflowError):
        return None


def evidence_windows(history, now, cutoff, allowed):
    end=_seconds(now)
    windows=(set(),set(),set())
    if end is None:
        return windows
    for n in allowed:
        if not 1<=n<=cutoff:
            continue
        value=_seconds(history[n-1]['time'])
        if value is None or value>end:
            continue
        age=(end-value)/86400
        for days,subset in zip((1.5,8,35),windows):
            if age<=days:
                subset.add(n)
    return windows


def order_originals(question, now, history, views, allowed, cutoff, permits, *, weights=_WEIGHTS):
    """Views contain the two semantic ranks, a lexical rank and three time windows."""
    if len(views)!=6 or len(weights)!=28:
        raise ValueError('invalid passage rank configuration')
    places={}
    for j,spans in enumerate(views):
        for k,span in enumerate(spans[:70 if j<3 else 14]):
            n,role,a,b=span
            if (not 1<=n<=cutoff or n not in allowed or role not in ('user','assistant') or
                    not permits(n,role,a,b) or not 0<=a<b<=len(history[n-1][role])):
                continue
            rank=places.setdefault(span,[0.]*6)
            rank[j]=max(rank[j],10/(10+k))
    by_turn=defaultdict(float)
    for span,ranks in places.items():
        n=span[0]
        by_turn[n]=max(by_turn[n],sum(ranks[:3])/3)
    ask={w for w in terms(question) if len(w)>1}
    mass=max(3,sum(min(4,len(w)) for w in ask))
    historic=bool(_HISTORY.search(question))
    recent=bool(_RECENT.search(question))
    quantity=bool(_AMOUNT.search(question))
    end=_seconds(now)
    scores={}
    for span,rank in places.items():
        n,role,a,b=span
        row=history[n-1]
        text=row[role][a:b]
        at=_seconds(row['time'])
        days=max(0.,(end-at)/86400) if at is not None and end is not None else 35.
        age=min(log1p(days)/5,1.3)
        fresh=1/(1+days/7)
        overlap=sum(min(4,len(w)) for w in ask.intersection(terms(text)))/mass
        neighbours=max(by_turn.get(n+j,0)/(1+.23*(abs(j)-1)) for j in (-3,-2,-1,1,2,3))
        strong=max(rank[:3])
        measured=bool(_MEASURE.search(text))
        state=bool(_STATE.search(text))
        user=role=='user'
        signals=(*rank,strong,min(rank[:3]),max(rank[3:]),sum(v>0 for v in rank[:3])/3,
                 neighbours,overlap,fresh,age,user,min(len(text),240)/240,len(text)<9,measured,
                 state,bool(_UPDATE.search(text)),historic*age,recent*fresh,quantity*measured,
                 fresh*rank[0],fresh*rank[1],state*strong,neighbours*strong,user*state)
        scores[span]=sum(v*w for v,w in zip(signals,weights))
    return sorted(scores,key=scores.get,reverse=True)
