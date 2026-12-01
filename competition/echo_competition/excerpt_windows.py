"""Shorten long source excerpts at sentence boundaries while retaining their literal coordinates."""
from collections import Counter
from math import log1p, sqrt
import re

from .local_episodes import _DETAIL
from .word_search import terms


_SENTENCES=re.compile(r'[^。！？!?\n；;]+[。！？!?；;]?')
_EVENT=re.compile(r'已经|后来|终于|取消|改[成为到]|归还|拿到了|送到了|办好了|没能|还没|决定|因为|原来|'
                  r'如果|除非|前提|要是|说好|答应|不要|不能|提醒|约定|确定')
_QUALIFIER=re.compile(r'\s*(?:但(?:是)?|不过|只是|前提是|除非|否则|唯独|只有|除了|条件是)')


def _words(text):
    return {word:strength for word,strength in terms(text).items() if len(word)>=2}


def focus_originals(question,history,spans):
    if not any(b-a>136 for _,_,a,b in spans):
        return spans
    texts=[history[n-1][r][a:b] for n,r,a,b in spans]
    bags=[_words(t) for t in texts]
    seen=Counter(word for bag in bags for word in bag)
    weights={word:v*log1p((len(spans)+.5)/(seen[word]+.5))*min(1.7,1+len(word)*.10)
             for word,v in _words(question).items()}

    def relevance(words):
        return sum(weights[word] for word in words.keys()&weights.keys())

    scores=[relevance(bag)+.6*(span[1]=='user')+.35*bool(_EVENT.search(text))
            for bag,span,text in zip(bags,spans,texts)]
    leaders=set(sorted(range(len(spans)),key=lambda i:-scores[i])[:3])
    result=[]
    for i,((n,r,a,b),text) in enumerate(zip(spans,texts)):
        target=178 if i in leaders else 118
        if len(text)<=target+18:
            result.append((n,r,a,b));continue
        clauses=list(_SENTENCES.finditer(text))
        if len(clauses)<2:
            result.append((n,r,a,b));continue
        values=[relevance(_words(s[0]))+.75*bool(_EVENT.search(s[0]))+.65*bool(_DETAIL.search(s[0]))
                for s in clauses]
        options=[]
        for first,left in enumerate(clauses):
            total=0.
            for last in range(first,len(clauses)):
                width=clauses[last].end()-left.start()
                if last>first and width>target:break
                total+=values[last]
                if width>=24:
                    options.append((total/sqrt(1.6+last-first)+.004*min(140,width),-first,last))
        if not options:
            result.append((n,r,a,b));continue
        _,negative,last=max(options)
        first=-negative
        if first and _QUALIFIER.match(clauses[first][0]):first-=1
        if last+1<len(clauses) and _QUALIFIER.match(clauses[last+1][0]):last+=1
        result.append((n,r,a+clauses[first].start(),a+clauses[last].end()))
    return result
