"""Score literal witnesses together with their visible neighbours in the same conversation."""
from bisect import bisect_left, bisect_right
from math import log1p
import re

from .source_order import _MEASURE, _STATE, _UPDATE, _seconds
from .word_search import terms


# Numeric calibration of source relevance. Inputs are ranks, text properties and time,
# independent of the speaker's identity and the contents of any one conversation.
_WEIGHTS=(.212091,.448994,-.229497,.297735,.584507,4.137711,.657898,-.022566,
          1.571158,-1.444348,-.624526,-.263988,-.365888,.387283,.034545,-.181144,
          .025333,.058493,-.037561,-.108550,.517167,.363384,.386988,-.083688,
          .080884,-.268832,-.175430,.223692)
_PAST=re.compile(r'最初|起初|第一次|最早|以前|当时')
_QUANTITY=re.compile(r'多少|几[个次斤号点分]|一共|总共')
_DEPENDENT_REPLY=re.compile(r'^(?:嗯|对[的，。]|对$|是[的啊，。]|没错|就是|没问题|当然|好的|行[，。]|那[个件]|他[说是]|她[说是]|它[是叫])')
_DETAIL=re.compile(r'[0-9]|[零一二两三四五六七八九十百半]+(?:块|元|点|次|页|趟|号|月|天|周|分|个|斤|小时)|'
                   r'提醒|约好|确认|答应|要是|只有|除非|别再|不能|原定|改[到成为]|还没|不再|不清楚|没说|因为|后来|才知道')
_UNCONFIRMED_REPLY=re.compile(r'[？?]|建议你|要不要|不妨|我猜|猜测|我估计|没准|或许|也许|应该是|说不定|可能是')
_DETAIL_SLOTS=tuple((re.compile(ask),re.compile(witness)) for ask,witness in (
    (r'多少|几个|几回|几趟|多重|多远|多厚|差多|哪边大|加起来',r'[0-9零一二两三四五六七八九十百千万半]+'),
    (r'放哪|放在|搁哪|在哪|哪里|放到|保管',r'放[在进到]|搁|收在|柜|盒|交给|保管'),
    (r'后来|结果|办没|完成|还[清没]|进展|弄好|到底',r'已经|终于|还没|没有|未能|结果|取消|办[完妥]|还清|拿回|收到了|并没'),
    (r'何时|哪天|几号|几点|多久|哪一[天晚]|多长时间',r'月|号|日|点|周|星期|小时|分钟|昨[晚天]|明[早天]'),
    (r'为什么|怎么回事|怎么[说回]|原因|缘故',r'因为|是怕|才知道|后来|原来|所以|为了|担心|免得'),
    (r'答应|说好|约定|承诺|规矩|条件',r'约好|答应|说好|提醒|必须|只要|只有|除非|如果|才行|不能|记得'),
))


def source_packet(history,ranked,accepted,other,permits,*,max_turns,budget,max_blocks=None):
    """Keep separate sources of support, resolving short replies against a visible question."""
    from .raw_funnel import context_bounds
    priority=([*ranked[:2],*accepted[:2],*other[:1],*ranked[2:6],*accepted[2:],*other,*ranked[6:12]]
              if accepted or other else ranked)
    turns=set()
    chosen=[]
    remaining=budget
    for n,role,a,b in priority:
        if n in turns or not 1<=n<=len(history) or role not in ('user','assistant'):
            continue
        row=history[n-1]
        text=row[role]
        if not 0<=a<b<=len(text) or not permits(n,role,a,b):
            continue
        left,right=context_bounds(text,a,b,275)
        if right-left<=275 and permits(n,role,left,right):
            a,b=left,right
        group=[(n,role,a,b)]
        if role=='assistant' and b-a<=65 and _DEPENDENT_REPLY.search(text[a:b].strip()):
            question=row['user']
            if not question or len(question)>210 or not permits(n,'user',0,len(question)):
                continue
            group.insert(0,(n,'user',0,len(question)))
        size=sum(y-x+25 for _,_,x,y in group)
        if size>remaining or (max_blocks is not None and len(chosen)+len(group)>max_blocks):
            continue
        turns.add(n)
        chosen.extend(group)
        remaining-=size
        if len(turns)>=max_turns:break
    return sorted(chosen,key=lambda s:(s[0],s[1]!='user',s[2]))


def complete_exchanges(question,history,ranked,chosen,admit,*,budget,max_blocks):
    """Fill remaining space with a missing condition or answer from an already selected turn."""
    from .raw_funnel import raw_spans
    result=list(chosen)
    remaining=budget-sum(b-a+25 for _,_,a,b in result)
    if len(result)>=max_blocks or remaining<30:
        return result
    selected_turns={n for n,_,_,_ in result}
    wanted={word for word in terms(question) if len(word)>1}
    slots=[witness for ask,witness in _DETAIL_SLOTS if ask.search(question)]
    candidates={}
    for rank,span in enumerate(ranked[:7]):
        n,role,x,y=span
        if n not in selected_turns or admit(*span)!=span:
            continue
        source=history[n-1][role][x:y]
        near={word for word in terms(source) if len(word)>1}
        for other in ('user','assistant'):
            full=history[n-1][other]
            for start,end in raw_spans(full,110,180):
                item=admit(n,other,start,end)
                if item is None:
                    continue
                _,_,a,b=item
                if other==role and x<b and a<y or b-a<5 or b-a+25>remaining:
                    continue
                literal=full[a:b]
                if other=='assistant' and _UNCONFIRMED_REPLY.search(literal):
                    continue
                words={word for word in terms(literal) if len(word)>1}
                direct,shared=len(words&wanted),len(words&near)
                fills=sum(bool(pattern.search(literal)) for pattern in slots)
                from_user=role=='assistant' and other=='user'
                detail=bool(_DETAIL.search(literal))
                if not direct and not (shared>=2 and fills) and not (from_user and len(source)<25):
                    continue
                if fills or detail or from_user:
                    score=min(4,direct)+.65*min(4,shared)+1.8*fills+.75*(other=='user')+.55*detail-.32*rank
                    candidates[item]=max(score,candidates.get(item,float('-inf')))
    for item in sorted(candidates,key=candidates.get,reverse=True):
        n,role,a,b=item
        if b-a+25>remaining or any(n==m and role==r and x<b and a<y for m,r,x,y in result):
            continue
        result.append(item)
        remaining-=b-a+25
        if len(result)>=max_blocks or remaining<30:
            break
    return sorted(result,key=lambda s:(s[0],s[1]!='user',s[2]))


def order_spans(archive,question,now,history,valid,scores,sparse,dense_ids,similarities,dense,base,limit):
    import numpy as np
    end=len(valid)
    turns=np.asarray(archive.turns[:end],dtype=np.intp)
    def rank_signal(order):
        result=np.zeros(end,dtype=np.float32)
        if order is not None and len(order):
            result[order]=10/(10+np.arange(len(order)))
        return result
    combined=[i for i,_ in base.most_common(80)]
    direct=rank_signal(combined)
    lexical=rank_signal(sparse)
    semantic=rank_signal(dense)
    similarity=np.zeros(end,dtype=np.float32)
    if dense_ids is not None:
        similarity[dense_ids]=similarities
    peak=np.zeros(int(turns[-1])+1,dtype=np.float32)
    np.maximum.at(peak,turns,np.maximum(lexical,semantic))
    best=np.flatnonzero(peak>0)
    strongest=best[np.argsort(-peak[best],kind='stable')[:25]]
    candidates=set(combined)
    candidates.update(sparse[:80])
    if dense is not None:
        candidates.update(dense[:80])
    times={}
    def clock(turn):
        if turn not in times:
            times[turn]=_seconds(history[turn-1]['time'])
        return times[turn]
    # Unavailable turns supply neither a time signal nor a bridge to another passage.
    visible=set(turns[valid])
    def nearby(turn):
        at=clock(turn)
        if at is None:
            return
        for other in range(max(1,turn-3),min(len(peak),turn+4)):
            if other==turn or other not in visible:
                continue
            then=clock(other)
            if then is not None:
                yield other,abs(then-at)/3600
    for turn in strongest:
        for other,hours in nearby(int(turn)):
            if hours<=3:
                lo=bisect_left(archive.turns,other,0,end)
                hi=bisect_right(archive.turns,other,lo,end)
                candidates.update(i for i in range(lo,hi) if valid[i])
    asked={w for w in terms(question) if len(w)>1}
    ask_mass={'w'+w:min(4,len(w)) for w in asked}
    denominator=max(3,sum(ask_mass.values()))
    lexical_max=max(1.,float(scores.max()))
    past=bool(_PAST.search(question))
    numeric=bool(_QUANTITY.search(question))
    current=_seconds(now)
    result=[]
    for i in sorted(candidates):
        n,role,a,b=archive.spans[i]
        text=history[n-1][role][a:b]
        overlap=sum(ask_mass[k] for k in ask_mass.keys() & archive.source_word_features(i))/denominator
        before=max((peak[m]/((1+hours)*(.75+.25*abs(n-m))) for m,hours in nearby(n)),default=0.)
        stamp=clock(n)
        days=max(0.,(current-stamp)/86400) if current is not None and stamp is not None else 0.
        fresh=1/(1+days/7)
        age=min(1.3,log1p(days)/5)
        state=bool(_STATE.search(text))
        measure=bool(_MEASURE.search(text))
        sem=float(similarity[i])
        lex=float(scores[i])/lexical_max
        features=(direct[i],semantic[i],lexical[i],sem,lex,peak[n],before,overlap,
                  fresh,age,role=='user',min(len(text),240)/240,len(text)<9,measure,state,
                  bool(_UPDATE.search(text)),past*age,numeric*measure,before*max(sem,0.),
                  before*overlap,semantic[i]*lexical[i],state*sem,lex*sem,before*state,
                  peak[n]*overlap,fresh*semantic[i],fresh*lexical[i],numeric*lex)
        value=sum(float(x)*w for x,w in zip(features,_WEIGHTS))
        result.append((archive.spans[i],value))
    result.sort(key=lambda pair:-pair[1])
    return result[:limit]
