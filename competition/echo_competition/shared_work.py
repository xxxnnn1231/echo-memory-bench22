"""Restore a shared writing project from its named topic and attributable decisions."""
import math
import re
from bisect import bisect_right
from collections import Counter
from datetime import datetime

from .episodes import _passages, _terms, _STOP


_RESUME = re.compile(r'(?:接着|继续|往下|一起|接下去|上次|下回|起个头|来起头|续写|续一段|前面那段|'
                     r'(?:好久|好一阵|有阵子|挺久|很久).{0,5}没(?:写|编|续)|合写|合编)')
_WRITING = re.compile(r'故事|剧本|小说|设定|角色|主角|情节|编(?:吧|一段|下去|个)|续写')
_FILLER = re.compile(r'睡不着|上回|上次|回头|有点|刚刚|刚才|今晚|那个|这个|之前|前面|接着|继续|编个|往下|写吧|'
                     r'咱们|我们|咱俩|一起|故事|小说|角色|设定|剧本|情节|起个头|来起头|想起|觉得|合适|怎么|你说|'
                     r'还有|其实|反正|今天|现在|时候|我想|要不|到了|一下|后来|那段|一段|对了|那个|去写')
_DECISION = re.compile(r'改成|换成|改叫|改名|不算|就叫|名字|主角|设定|定下来|重新|每[次天晚]|照例|留下|挂在|藏在|戴着|负责|本来|后来决定')
_PROMISE = re.compile(r'(?:我|咱).{0,16}(?:还欠|答应|补写|来补|来写|轮到)|下[回次].{0,12}(?:写|补|描写)|欠.{0,10}段')
_END = re.compile(r'完结|不写了|换个(?:故事|话题)|换个新的|说点别的|先不(?:写|编|聊)|不想(?:写|编)|别(?:写|编|再提)|不要再(?:写|编|提)')
_REWRITE=re.compile(r'(?:这|那|上)(?:一)?(?:段|版|章|个设定).{0,6}(?:重来|重写|改写|作废|改成)|'
                    r'(?:原来|之前|旧版).{0,16}(?:翻篇|不算|不对|改成)|(?:设定|角色|名字).{0,8}(?:改成|不对|重来)|'
                    r'(?:不再|不是|删[去掉]|取消).{1,32}(?:改为|改成|而是|另设|换成)')
_TITLE=re.compile(r'《([^》\n]{1,50})》')
_HANDOFF=re.compile(r'(?:由你|你来|你先|轮到你|交给你|这次你).{0,8}(?:起.{0,2}头|写|开场|接|讲|编)|'
                    r'(?:起个头|来一段|写个开头|接一段|续一段|开个场)')
_KIND = re.compile(r'([\u3400-\u9fff]{2,24}?)(?:的)?(?:故事|小说|剧本|系列)')
_LEAD = re.compile(r'咱们那个|我们那个|以前那个|那个|这个|接着编|接着写|继续编|继续写|想把|来编个|编个|写个|来编|来写|咱俩|我们|咱们|我想(?:把)?')
_PLAIN_WORK = re.compile(r'(?:咱们|我们|咱)?那个([\u3400-\u9fff]{2,13}?)(?=好久|很久|了[。？，！,\n]|$)')
_NOT_A_WORK = frozenset('我俩 咱俩 我们 你来 一个 上回 上次 自己 继续 那段 一段 好看 有意思 从前 有趣 的事 角色 作品'.split())
_CHARACTER = re.compile(r'(?:主角(?:就|也)?(?:写|叫|是)|(?:名字|角色)(?:就)?叫|名叫|就叫|叫作|取名叫)'
                        r'[\s“「"]*([\u3400-\u9fffA-Za-z0-9·]{2,9}?)(?=[，,。！？；\s”」"、]|$)|'
                        r'(?:一只|一位|一个)叫([\u3400-\u9fffA-Za-z0-9·]{2,8}?)的')
_EDIT = re.compile(r'(?:这|那|上|前)(?:一)?(?:段|版|个设定).{0,8}(?:不算|改|重来|重写|作废)|'
                   r'改成|改为|改叫|换成|重新设定|设定.{0,6}(?:改|作废)|翻篇|不(?:再)?当.{1,12}(?:改|当)|'
                   r'不(?:是|再).{1,32}(?:而是|改[成为]|以后)|原来.{1,16}作废')
_CREATIVE = re.compile(r'主角|角色|设定|人物|这一段|那(?:一)?段|这一版|故事|剧本|情节|小说|编个|'
                       r'编的|(?:咱|我们).{0,6}(?:编|写)|补(?:描写|上)|重写|下回.{1,8}写')


def current_project(question,prior_users):
    if _END.search(question):
        return ''
    if _WRITING.search(question) and _RESUME.search(question):
        return question
    if len(question)>90 or not _HANDOFF.search(question) or not prior_users:
        return ''
    previous=prior_users[-1]
    if _END.search(previous) or not _WRITING.search(previous) or not (_RESUME.search(previous) or _TITLE.search(previous)):
        return ''
    return previous if not _names(question) else previous[-250:]+' '+question


def _names(text):
    titles=set(_TITLE.findall(text))
    if titles:
        return titles
    names=set()
    for hit in _KIND.finditer(text):
        subject=_LEAD.split(hit[1])[-1].strip('的')
        if 2<=len(subject)<=9 and subject not in _NOT_A_WORK:
            names.add(subject)
    if not names:
        names.update(hit[1] for hit in _PLAIN_WORK.finditer(text) if hit[1] not in _NOT_A_WORK)
    return names


def continuation_plan(history,spans):
    """Put the latest explicit edit and the promised passage within reach of the writer."""
    header='这是双方共同创作的作品。续写要接住已有的人物、细节和分工，本次新写的情节属于创作。'
    last_edit=None
    last_promise=None
    for span in sorted(spans,key=lambda s:(s[0],s[2])):
        n,role,a,b=span
        text=history[n-1][role][a:b]
        if role=='user' and (_EDIT.search(text) or _REWRITE.search(text)):
            last_edit=span
        if _PROMISE.search(text) or re.search(r'(?:你|我|下回|下次).{0,5}(?:补写|来补|补上)',text):
            last_promise=span
    if last_edit:
        header+=f'第{last_edit[0]}轮有用户明确更改的设定。续写沿用这次更改，即使眼前提到了旧情节。用户这次明确要再改时，以新要求为准。'
    if last_promise:
        header+=f'第{last_promise[0]}轮提到分工。若约好由你补写，请把约好的那一段直接写进这次开头。'
    leading=[s for s in (last_edit,last_promise) if s]
    return header,list(dict.fromkeys([*leading,*spans]))


def _bound_material(question,history,index,allowed,cutoff,permits):
    names=_names(question)
    if len(names)!=1:
        return []
    until=bisect_right(index.docs,cutoff,key=lambda d:d[0])
    def find(label):
        # Every occurrence of the complete name contains each of its indexed grams.
        keys=set(_terms(label))-_STOP
        keys={k for k in keys if not k.startswith('~')}
        if not keys:
            return set()
        posting=min((index.postings.get(k,()) for k in keys),key=lambda ids:bisect_right(ids,until-1))
        found=set()
        for idx in posting[:bisect_right(posting,until-1)]:
            n,role,a,b,*_=index.docs[idx]
            if n in allowed and permits(n,role,a,b) and label in history[n-1][role][a:b]:
                found.add(n)
        return found
    def voices(n):
        for idx in index.turn_docs.get(n,()):
            m,role,a,b,*_=index.docs[idx]
            if m<=cutoff and m in allowed and permits(m,role,a,b):
                yield (m,role,a,b),history[m-1][role][a:b]
    seeds=set().union(*(find(name) for name in names))
    labels=set()
    evidence={}
    def note(span,line,score):
        if len(line.strip())>=3:
            evidence[span]=max(evidence.get(span,0),score)
    for n in sorted(seeds):
        parts=list(voices(n))
        if not any(_CREATIVE.search(line) or _EDIT.search(line) and any(name in line for name in names)
                   for _,line in parts):
            continue
        for span,line in parts:
            exact=any(name in line for name in names)
            introduced={word for hit in _CHARACTER.finditer(line) for word in hit.groups() if word}
            if exact or introduced or _PROMISE.search(line) or _EDIT.search(line) or _DECISION.search(line):
                reliable=bool(_EDIT.search(line) or _PROMISE.search(line))
                note(span,line,4+2*exact+2*bool(introduced)+4*reliable)
                labels.update(w for w in introduced if w not in _NOT_A_WORK)
    if not evidence:
        return []
    for owner in sorted(labels):
        for n in sorted(find(owner)-seeds):
            parts=list(voices(n))
            other_names={name for _,line in parts for name in _names(line)}
            if other_names and names.isdisjoint(other_names):
                continue
            for span,line in parts:
                if owner in line and _CREATIVE.search(line) and (_PROMISE.search(line) or _EDIT.search(line)):
                    note(span,line,13)
                    for other,reply in parts:
                        if other[1]!=span[1] and owner in reply and (_PROMISE.search(reply) or _DECISION.search(reply)):
                            note(other,reply,9)
    selected=[];size=0;seen=set()
    for span in sorted(evidence,key=lambda s:(-evidence[s],-s[0],s[1]!='user',s[2])):
        n,r,a,b=span
        literal=history[n-1][r][a:b].strip()
        if literal in seen or size+len(literal)>1500:continue
        selected.append(span);size+=len(literal);seen.add(literal)
        if len(selected)==8:break
    return sorted(selected,key=lambda s:(s[0],s[1]!='user',s[2]))


def _same_conversation(first,second):
    try:
        return abs((datetime.fromisoformat(first)-datetime.fromisoformat(second)).total_seconds())<=2700
    except (ValueError,TypeError):
        return False


def _witnesses(ordered,history,allowed,cutoff,permitted,same_project):
    revisions=[]
    promises=[]
    examined=set()
    for rank,(seed,_,_,_) in enumerate(ordered[:30]):
        for n in (seed,seed+1,seed-1):
            if (n in examined or not 1<=n<=cutoff or n not in allowed
                    or n!=seed and not _same_conversation(history[n-1]['time'],history[seed-1]['time'])):
                continue
            examined.add(n)
            if not same_project(n):
                continue
            for role in ('user','assistant'):
                source=history[n-1][role]
                for a,b in _passages(source):
                    text=source[a:b]
                    revised=_REWRITE.search(text)
                    promise=_PROMISE.search(text) if role=='assistant' else None
                    if not (revised or promise):
                        continue
                    for hit,bucket in ((revised,revisions),(promise,promises)):
                        if hit is None:
                            continue
                        span=(n,role,a+max(0,hit.start()-90),a+min(len(text),hit.end()+135))
                        if permitted(*span):
                            bucket.append((rank,n,span))
    result=[]
    for group in (revisions,promises):
        if group:
            first_rank=min(x[0] for x in group)
            strongest=(x for x in group if x[0]<=first_rank+8)
            result.append(max(strongest,key=lambda x:(x[1],-x[0]))[2])
    return result


def gather(question, history, episodes, allowed, cutoff, permitted):
    if not (_RESUME.search(question) and _WRITING.search(question)) or _END.search(question):
        return []
    tied=_bound_material(question,history,episodes,allowed,cutoff,permitted)
    if tied:
        return tied
    topic = _FILLER.sub(' ', question)
    titles=set(_TITLE.findall(question))
    words = {s for s in _terms(topic) if len(s)>=2 and not s.startswith('~') and s not in _STOP}
    if not words:
        return []
    end = bisect_right(episodes.docs, cutoff, key=lambda doc:doc[0])
    def weight(term):
        postings=episodes.postings.get(term, ())
        count=sum(episodes.docs[i][0] in allowed for i in postings[:bisect_right(postings,end-1)])
        return math.log1p(end/(1+count)) if count else 0

    weights={s: weight(s) for s in words}
    ranked=episodes.ranked(topic,allowed,cutoff)
    source_titles={}
    def same_project(n):
        if not titles:
            return True
        if n not in source_titles:
            source_titles[n]={hit[1] for role in ('user','assistant') for hit in _TITLE.finditer(history[n-1][role])
                              if permitted(n,role,hit.start(),hit.end())}
        return not source_titles[n] or not titles.isdisjoint(source_titles[n])
    clean=[(span,score) for span,score in ranked if permitted(*span) and same_project(span[0])]
    if not clean:
        return []
    # Repeated distinctive details connect e.g. the first scene, a later
    # correction, and a promised passage even when each uses different words.
    mentions=Counter()
    seen_turns=set()
    for (n,role,a,b),score in clean[:14]:
        paragraph=history[n-1][role][a:b]
        if n in seen_turns or not (_DECISION.search(paragraph) or _WRITING.search(paragraph) or _PROMISE.search(paragraph)):
            continue
        seen_turns.add(n)
        mentions.update({s for s in _terms(_FILLER.sub(' ',paragraph)) if len(s)==3 and s not in words and not s.startswith('~')})
    expansion=sorted((s for s,count in mentions.items() if count>=2),key=lambda s:(-mentions[s]*weight(s),s))[:5]
    if expansion:
        extra=episodes.ranked(topic+' '+' '.join(expansion),allowed,cutoff)
        clean.extend((span,score*.7) for span,score in extra if permitted(*span) and same_project(span[0]))
    scored={}
    for (n,role,a,b),base_score in clean:
        if (n,role,a,b) in scored:
            continue
        paragraph=history[n-1][role][a:b]
        terms=_terms(paragraph)
        matched=sum(weights.get(k,0) for k in terms)
        linked=sum(k in terms for k in expansion)
        if not matched and not linked:
            continue
        creative=bool(_WRITING.search(paragraph) or _DECISION.search(paragraph) or _PROMISE.search(paragraph))
        if not creative and not linked and matched<4:
            continue
        value=(base_score+min(matched,24)+3*linked) * (1.45 if creative else .8)
        scored[n,role,a,b]=value
    if not scored:
        return []
    ordered=sorted(scored,key=lambda s:(-scored[s],-s[0],s[2]))
    selected=[]
    chars=0
    seen_text=set()
    def add(span):
        nonlocal chars
        n,r,a,b=span
        text=history[n-1][r][a:b]
        if (span in selected or text.strip() in seen_text or len(text.strip())<3
                or chars+len(text)>1500 or len(selected)>=8 or not permitted(*span)):
            return
        selected.append(span)
        seen_text.add(text.strip())
        chars+=len(text)
    for witness in _witnesses(ordered,history,allowed,cutoff,permitted,same_project):
        add(witness)
    for span in ordered[:5]:
        add(span)
        n,role,*_=span
        other='assistant' if role=='user' else 'user'
        for a,b in _passages(history[n-1][other]):
            line=history[n-1][other][a:b]
            if _PROMISE.search(line) or _DECISION.search(line):
                add((n,other,a,b))
    return sorted(selected,key=lambda s:(s[0],s[1]!='user',s[2]))
