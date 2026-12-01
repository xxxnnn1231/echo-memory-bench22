"""Combine word, character and semantic rankings at the level of a conversation turn."""
import math
import re
from collections import defaultdict

from .lexical_index import foreign_clause_span
from .word_search import terms

_SENTENCE=re.compile(r'[^。！？!?\n；;]+[。！？!?；;]?')
_QUALIFIER=re.compile(r'但是|不过|除非|只有|其实|前提|改成|改到|后来|更正|记错|不是|还没|如果')
_MULTI=re.compile(r'分别|先后|一共|一起列|对比|整个|经过|从头|几次|各自|两[种个人件次]|一方面|时间线')
_HISTORICAL=re.compile(r'最早|最初|原本|当初|以前|原先|曾经')


def _excerpt(span,text,keywords):
    n,role,a,b=span
    if b-a<=205:
        return span
    parts=list(_SENTENCE.finditer(text,a,b))
    if len(parts)<2:
        return span
    def relevance(part):
        return sum(factor for word,factor in keywords.items() if word in part[0])
    peak=max(range(len(parts)),key=lambda i:relevance(parts[i]))
    if relevance(parts[peak])==0:
        return span
    left=right=peak
    # Keep a qualification or an antecedent alongside the observed detail.
    if peak and (parts[peak].end()-parts[peak-1].start()<=190 or _QUALIFIER.search(parts[peak][0])):
        left-=1
    if right+1<len(parts) and (parts[right+1].end()-parts[left].start()<=190
                              or _QUALIFIER.search(parts[right+1][0]) and parts[right+1].end()-parts[left].start()<=300):
        right+=1
    start,end=parts[left].start(),parts[right].end()
    for opening,closing in (('“','”'),('「','」'),('『','』')):
        before=text[a:start];chosen=text[start:end]
        if before.count(opening)!=before.count(closing) or chosen.count(opening)!=chosen.count(closing):
            return span
    return n,role,start,end


def select(engine,question,cutoff,allowed,permits,character,dense,focused,expanded,intent):
    word=[span for span,_ in engine.episodes.ranked_words(question,allowed,cutoff)]
    views=(word[:48],character[:48],dense[:55],focused[:16],expanded[:16])
    weights=(1.,.6,1.5,.8,.6)
    by_turn=defaultdict(float)
    by_span=defaultdict(float)
    support=defaultdict(int)
    boundaries={}
    for weight,view in zip(weights,views):
        turns=set()
        for i,span in enumerate(view):
            n,role,a,b=span
            if n not in allowed or not 1<=n<=cutoff or not permits(*span):
                continue
            if (n,role) not in boundaries:
                boundaries[n,role]=foreign_clause_span(engine.turns[n-1][role],question)
            bound=boundaries[n,role]
            if bound and not bound[0]<=a<b<=bound[1]:
                continue
            vote=weight/math.sqrt(1+i)
            by_span[span]+=vote
            if n not in turns:
                by_turn[n]+=vote
                support[n]+=i<12
                turns.add(n)
    if not by_span:
        return []
    keywords={w:f for w,f in terms(question).items() if f>=.75}
    named={w for w,f in keywords.items() if f>=1.6}
    now=engine.episodes.times.get(cutoff,0)
    historic=bool(_HISTORICAL.search(question))
    asking_reply=bool(re.search(r'你.{0,9}(?:说过|答应|承诺|说的|欠)|咱俩|我们约好',question))
    best={}
    for span,vote in by_span.items():
        n,role,a,b=span
        quote=engine.turns[n-1][role][a:b]
        overlap=min(1.,sum(w in quote for w in keywords)/4)
        entity=sum(w in quote for w in named)/max(1,len(named))
        age=max(0,now-engine.episodes.times.get(n,now))/86400
        score=by_turn[n]+.38*vote+.3*overlap+.3*entity
        if not historic:
            score+=.45/(1+age/10)
        if role=='user' or asking_reply:
            score+=.12
        if n not in best or score>best[n][0]:
            best[n]=(score,span)
    ranked=sorted(best.values(),key=lambda pair:(-pair[0],-pair[1][0]))
    if intent=='context' and support[ranked[0][1][0]]<2:
        return []
    maximum=8 if _MULTI.search(question) else 6 if intent in ('need','recall') else 4
    result=[]
    for score,span in ranked:
        if len(result)>=maximum or score<ranked[0][0]*.34:
            break
        n,role,_,_=span
        clipped=_excerpt(span,engine.turns[n-1][role],keywords)
        if permits(*clipped):
            result.append(clipped)
    return result
