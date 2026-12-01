"""Use a conversation's nearby exchanges to find evidence spread across several turns."""
from bisect import bisect_left, bisect_right
from functools import lru_cache
from math import log1p

from .source_order import _MEASURE, _STATE, _UPDATE, _seconds


_WEIGHTS=(1.765756,1.349306,.852861,1.644487,.764988,.537438,1.603184,.073406,
          -.062368,-.162933,.102380,.279373,.745335,.782450,-.019653,.037115,
          .309519,.013163,.272974,-.182641,-.295704,.371133,-.073069,.489414,
          1.025665,-.084406,.257510,.318351,-.578962,.249201,.008928)


def rank_exchanges(archive,question_terms,now,history,valid,dense_ids,similarities,ranking,limit):
    import numpy as np

    end=len(valid)
    ids=np.flatnonzero(valid)
    if not len(ids):
        return []
    turns=np.asarray(archive.turns[:end],dtype=np.intp)
    visible=np.unique(turns[ids])
    size=int(visible[-1])+1
    present=np.zeros(size,dtype=bool)
    present[visible]=True
    times=np.full(size,np.nan)
    for n in visible:
        stamp=_seconds(history[n-1]['time'])
        if stamp is not None:
            times[n]=stamp
    semantic=np.zeros(size,dtype=np.float32)
    if dense_ids is not None:
        np.maximum.at(semantic,turns[dense_ids],similarities)
    lexical=np.zeros(size,dtype=np.float32)
    weights={}
    matches={}
    for term,frequency in question_terms.items():
        postings=archive.postings.get(term)
        if term[0]=='u' or not postings:
            continue
        span_ids=np.frombuffer(postings,dtype=np.uint32,count=bisect_left(postings,end))
        hits=np.unique(turns[span_ids[valid[span_ids]]])
        if not len(hits):
            continue
        weight=frequency*log1p((len(visible)+1-len(hits)+.5)/(len(hits)+.5))
        weights[term]=weight
        lexical[hits]+=weight
        for turn in hits:
            matches.setdefault(turn,set()).add(term)
    mass=max(1.,sum(weights.values()))
    lexical/=mass
    def coverage(keys):
        return sum(weights[t] for t in weights.keys()&keys)/mass

    channel=lexical+np.maximum(0.,semantic-.25)
    nearest=np.zeros(size,dtype=np.float32)
    for offset in range(1,min(4,size-1)):
        close=np.abs(times[1+offset:]-times[1:-offset])<=5400
        discount=1/(1+.15*offset)
        nearest[1+offset:]=np.maximum(nearest[1+offset:],channel[1:-offset]*close*discount)
        nearest[1:-offset]=np.maximum(nearest[1:-offset],channel[1+offset:]*close*discount)
    originals={s[0]:s for s,_ in ranking}
    prior={n:8/(8+i) for i,n in enumerate(originals)}

    @lru_cache(maxsize=None)
    def neighbors(n):
        return [m for m in range(max(1,n-5),min(size,n+6)) if n!=m and present[m]
                and abs(times[n]-times[m])<=10800]

    candidates=list(originals)
    for n in candidates[:16]:
        candidates.extend(m for m in neighbors(n) if abs(m-n)<=4)
    for values,depth in ((channel+.55*nearest,36),(semantic,18)):
        candidates.extend(visible[np.argsort(-values[visible],kind='stable')[:depth]])
    current=_seconds(now)
    scored=[]
    for n in dict.fromkeys(map(int,candidates)):
        lo=bisect_left(archive.turns,n,0,end)
        hi=bisect_right(archive.turns,n,lo,end)
        parts=[i for i in range(lo,hi) if valid[i]]
        adjacent=neighbors(n)
        tight=[m for m in adjacent if abs(n-m)<=2 and abs(times[n]-times[m])<=3600]
        own=matches.get(n,set())
        narrow=coverage(own.union(*(matches.get(m,()) for m in tight)))
        wide=coverage(own.union(*(matches.get(m,()) for m in adjacent)))
        nearby=sorted((channel[m]/(1+.17*abs(n-m)) for m in adjacent),reverse=True)
        anchors=sorted((prior.get(m,0.)/(1+.25*abs(n-m)) for m in adjacent),reverse=True)
        peak=nearby[0] if nearby else 0.
        parent=anchors[0] if anchors else 0.
        after=sum(prior.get(m,0.) for m in tight if m>n)/max(1,len(tight))
        before=sum(prior.get(m,0.) for m in tight if m<n)/max(1,len(tight))
        age=max(0.,(current-times[n])/86400) if current is not None and np.isfinite(times[n]) else 0.
        admitted=(archive.spans[i] for i in parts)
        user=' '.join(history[n-1]['user'][a:b] for _,role,a,b in admitted if role=='user')
        detail=bool(_MEASURE.search(user))
        state=bool(_STATE.search(user))
        rank=prior.get(n,0.)
        s=float(semantic[n])
        w=float(lexical[n])
        signals=(rank,rank**2,n in originals,s,w,s*w,s*s,w*w,peak,sum(nearby[1:3])/2,parent,
                 sum(anchors[:3])/3,narrow,wide,narrow-w,wide-narrow,s*parent,w*parent,detail*parent,
                 state*parent,rank*peak,rank*narrow,after,before,1/(1+age/7),bool(_UPDATE.search(user)),
                 detail,state,min(len(user),240)/240,peak*s,peak*w)
        span=originals.get(n)
        if span is None:
            best=max(parts,key=lambda i:coverage(set(archive.features[i]))+.025*(archive.spans[i][1]=='user'))
            span=archive.spans[best]
        scored.append((span,float(sum(value*weight for value,weight in zip(signals,_WEIGHTS)))))
    return sorted(scored,key=lambda item:-item[1])[:limit]
