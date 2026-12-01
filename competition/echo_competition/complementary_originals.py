"""Fill spare context with previously unseen originals or the other side of an exchange."""
from datetime import datetime
from statistics import median

from .local_episodes import _DETAIL
from .raw_funnel import context_bounds,raw_spans
from .source_order import _seconds
from .word_search import terms


_COMMON=set('今天 那个 好像 我们 之前 现在 当时 说了 一个 有点 知道 怎么 你说 东西 最近 就是 这个 还是 后来 然后 但是 自己 这样 事情 突然'.split())


def _overlaps(span,others):
    n,r,a,b=span
    return any(n==m and r==s and x<b and a<y for m,s,x,y in others)


def _terms(text):
    return {word for word in terms(text) if len(word)>1 and word not in _COMMON}


def independent_turns(history,ranked,selected,admit,*,slots,capacity):
    """Cover more distinct exchanges once the closely related evidence is already present."""
    seen={n for n,_,_,_ in selected}
    result=[]
    for n,role,a,b in ranked:
        if len(result)>=slots or capacity<=30:break
        if n in seen or not admit(n,role,a,b):continue
        left,right=context_bounds(history[n-1][role],a,b,195)
        span=admit(n,role,left,right)
        if span is None:continue
        size=span[3]-span[2]+30
        if size>capacity:continue
        result.append(span);seen.add(n);capacity-=size
    return result


def compact_label(turn,role,stamp,previous):
    try:
        when=datetime.fromisoformat(stamp)
        current=when.date(),when.utcoffset()
        text=when.strftime('%H:%M' if current==previous else '%Y-%m-%d %H:%M%z')
    except (ValueError,TypeError):
        current,text=None,str(stamp)
    return f'[{turn}|{text}|{"用户" if role=="user" else "助手"}] ',current


def additions(question,history,ranked,selected,allowed,cutoff,admit,*,slots,capacity):
    if slots<=0 or capacity<50 or len(selected)<5:
        return []

    def original(n,r,a,b,width):
        if n not in allowed or not 1<=n<=cutoff or r not in ('user','assistant'):
            return None
        span=admit(n,r,a,b)
        if span is None:
            return None
        left,right=context_bounds(history[n-1][r],span[2],span[3],width)
        expanded=admit(n,r,left,right)
        return expanded if expanded and not _overlaps(expanded,selected) else None

    if median(b-a for _,_,a,b in selected)<90:
        seen={n for n,_,_,_ in selected}
        candidates=[]
        for n,r,a,b in ranked:
            if n not in seen and (item:=original(n,r,a,b,175)):
                candidates.append(item)
    else:
        slots=min(slots,5)
        order={}
        for rank,span in enumerate(ranked):
            order.setdefault(span[0],rank)
        asked=_terms(question)
        relevance={}
        seeds=sorted(selected,key=lambda span:order.get(span[0],len(ranked)))
        for priority,(n,r,a,b) in enumerate(seeds[:4]):
            seed=history[n-1]
            time=_seconds(seed['time'])
            if time is None:continue
            focus=_terms(seed[r][a:b])
            for m in range(max(1,n-1),min(n+1,cutoff)+1):
                if m not in allowed:continue
                row=history[m-1]
                other_time=_seconds(row['time'])
                if other_time is None or abs(time-other_time)>5400:continue
                for voice in ('user','assistant'):
                    raw=row[voice]
                    for start,end in raw_spans(raw,90,175):
                        part=original(m,voice,start,end,230)
                        if part is None:continue
                        clip=raw[part[2]:part[3]]
                        words=_terms(clip)
                        direct=len(asked&words);shared=len(focus&words)
                        if m!=n and not (direct or shared>=2):continue
                        if not (direct or shared or m==n and voice=='user'):continue
                        score=(1.7*(m==n)+min(4,direct)+.7*min(4,shared)+.9*(voice=='user')
                               +.7*bool(_DETAIL.search(clip))-.24*priority)
                        relevance[part]=max(score,relevance.get(part,-1e9))
        candidates=sorted(relevance,key=relevance.get,reverse=True)
        seen=None

    added=[]
    left=920
    for part in candidates:
        n,r,a,b=part
        if _overlaps(part,added) or seen is not None and n in seen:continue
        source='用户原话' if r=='user' else '助手原话（不等同用户事实）'
        rendered=b-a+len(f'\n\n[来源轮次 {n} | {history[n-1]["time"]} | {source}]\n')
        used=b-a+35
        if used>left or rendered>capacity:continue
        added.append(part)
        if seen is not None:seen.add(n)
        left-=used;capacity-=rendered
        if len(added)>=slots:break
    return sorted(added,key=lambda x:(x[0],x[1]!='user',x[2]))
