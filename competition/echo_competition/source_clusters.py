"""Rank agreements between visible original utterances and the question's own words."""
from bisect import bisect_left, bisect_right
from functools import lru_cache
from math import log1p, sqrt
import re

from .source_order import _seconds


_CHANGE=re.compile(r'确认|以后|不再|更正|改[成为到]|其实|已经|后来|最后|原来|作废|取消|还清|履行|终于')
_UNSURE=re.compile(r'可能|听说|也许|据说|打算|没确定|还没|不清楚|猜测|好像')
# Numeric relevance calibration across held-out chat histories and fact families.
_WEIGHTS=(1.892901,1.547598,.562526,.563246,.783979,.317555,.422227,-.219474,-.119358,
          .012534,1.423174,.463279,.563491,.391904,.081066,.131638,.434439,.496635,-.010437)


def corroborate(archive,query_fields,history,valid,ranking,limit):
    """Use only eligible spans for term statistics, cross-speaker context, and nearby turns."""
    import numpy as np
    first={}
    for span,_ in ranking:
        first.setdefault(span[0],span)
    spans=list(first.values())[:72]
    if not spans:
        return []
    end=len(valid)
    total=int(np.count_nonzero(valid))
    all_visible = total == end

    @lru_cache(maxsize=None)
    def weight(term):
        hits=archive.postings.get(term,())
        df = bisect_left(hits, end)
        if df and not all_visible:
            positions = np.frombuffer(hits, dtype=np.uint32, count=df)
            df = int(np.count_nonzero(valid[positions]))
        return (.48 if term[0]=='b' else 1.)*max(.1,log1p((total-df+.5)/(df+.5)))

    @lru_cache(maxsize=None)
    def indices(turn):
        a=bisect_left(archive.turns,turn,0,end)
        b=bisect_right(archive.turns,turn,a,end)
        return tuple(i for i in range(a,b) if valid[i])

    @lru_cache(maxsize=None)
    def stamp(turn):
        return _seconds(history[turn-1]['time'])

    ask={k:weight(k)*v for k,v in query_fields.items() if k[0]!='u'}
    denominator=max(1.,sum(ask.values()))
    def coverage(tokens):
        return sum(ask[t] for t in ask.keys() & tokens)/denominator

    terms=[]
    metadata=[]
    for span in spans:
        n,role,a,b=span
        own_index=next(i for i in indices(n) if archive.spans[i]==span)
        own=set(archive.features[own_index])
        partner=set(t for i in indices(n) if archive.spans[i][1]!=role for t in archive.features[i])
        nearby=set()
        when=stamp(n)
        if when is not None:
            for m in (n-1,n+1):
                adjacent=indices(m)
                if adjacent and (other:=stamp(m)) is not None and abs(when-other)<=5400:
                    for idx in adjacent:
                        nearby.update(archive.features[idx])
        terms.append({k:weight(k) for k in own if k[0]!='u' and k not in ask and weight(k)>1.})
        literal=history[n-1][role][a:b]
        metadata.append((coverage(own),coverage(partner),coverage(nearby),role=='user',
                         min(250,len(literal))/250,bool(_CHANGE.search(literal)),bool(_UNSURE.search(literal))))

    reference=terms[:14]
    scores=[]
    for i,span in enumerate(spans):
        shared=[]
        for j,other in enumerate(reference):
            overlap=terms[i].keys() & other.keys() if i!=j else ()
            if not overlap:
                shared.append(0.)
                continue
            top=sorted((terms[i][k] for k in overlap),reverse=True)[:4]
            scale=10*sqrt(1+.014*min(len(other),len(terms[i])))
            shared.append((top[0]+.30*sum(top[1:]))/scale)
        agreement=max(shared[:4])
        average=sum(shared)/len(shared)
        joint=max(value*row[0] for value,row in zip(shared,metadata))
        x=metadata[i]
        prior=8/(8+i)
        features=(prior,prior*prior,1/(2+i),*x,agreement,average,joint,agreement*prior,
                  agreement*x[0],average*x[1],prior*x[0],prior*x[1],prior*x[2])
        scores.append((span,sum(a*b for a,b in zip(features,_WEIGHTS))))
    return sorted(scores,key=lambda pair:-pair[1])[:limit]
