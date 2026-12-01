"""Find conditions and commitments made by the other speaker of a retrieved exchange."""
from collections import Counter
import re

from .episodes import _passages, _terms, _STOP, _FACT
from .lexical_index import foreign_clause_span


_ASKS_REPLY = re.compile(
    r'你.{0,11}(?:答应|说的|说过|教过|应下|帮我写|帮我记|取的|起的|起个头|承诺|欠我)|'
    r'规矩|老规矩|说好了?|我们.{0,7}(?:约定|约好|编的|写的)|接着.{0,4}(?:编|写|讲|画|作曲)|'
    r'续写|照(?:上回|上次|之前).{0,5}(?:办|来|做)|当时.{0,6}(?:叮嘱|提醒)')
_COMMITMENT = re.compile(
    r'我(?:就|只|会|替你|帮你|答应你|保证|记下|记着|承诺|还欠|欠着)|'
    r'我.{0,5}(?:提醒你|不催你|不劝你|不提这)|以后你|咱(?:们)?(?:就|说好)|'
    r'说好了?|说定了|约好了?|按.{0,8}(?:规矩|约定)|除非|有个例外|只有.{1,20}才')
_BOUNDARY = re.compile(r'只有|除非|才(?:会|可|提|能)|例外|不(?:催|劝|替你|再提)|只(?:说|提|提醒)|如果|要是|每次')
_HYPOTHESIS = re.compile(r'我猜|我估计|也许|我怀疑|不妨试|看起来像')
_CREATE=re.compile(r'续写|来起头|接着.{0,6}(?:编|写|讲|画|作曲)|往下.{0,4}(?:编|写|讲|画)|一起.{0,5}(?:写|画|编)')
_UNFINISHED=re.compile(r'(?:段|章|页|画|曲|稿|词|描写).{0,15}(?:我还欠|我欠着|还没写|没画完)|(?:我还欠|欠你).{0,16}(?:段|章|页|画|曲|稿|歌词)|回头.{0,5}补上')


def reply_witnesses(question,seeds,history,allowed,cutoff):
    if not _ASKS_REPLY.search(question):
        return []
    query=set(_terms(question))-_STOP
    candidates={}
    for rank,(n,role,start,end) in enumerate(seeds[:8]):
        if role!='user' or n not in allowed or not 1<=n<=cutoff:
            continue
        user=history[n-1]['user'][start:end]
        terms=set(_terms(user))-_STOP
        reply=history[n-1]['assistant']
        for a,b in _passages(reply):
            part=reply[a:b]
            if not _COMMITMENT.search(part) or _HYPOTHESIS.search(part):
                continue
            common=(set(_terms(part))-_STOP) & (query|terms)
            concrete={word for word in common if not word.startswith('~')}
            shared_work=bool(_CREATE.search(question) and _UNFINISHED.search(part) and query & terms)
            if not concrete and not shared_work:
                continue
            value=2*bool(_BOUNDARY.search(part))+3*shared_work+min(7,len(concrete))-.24*rank
            span=(n,'assistant',a,b)
            candidates[span]=max(value,candidates.get(span,0))
    return sorted(candidates,key=lambda s:(-candidates[s],s[0],s[2]))[:2]


_REFERENCE=re.compile(r'那[本份件张次个家部卷项种条笔套只本位把]|那(?:家伙|东西|边)|当初|上(?:次|回)|后来|还记得|说过|借|想不起|来着|源头|哪(?:里|件|个)|原来|怎么(?:办|回|安排)|准备|接着|上面(?:那|的)')
_NAMED=re.compile(r'《([^》\n]{2,32})》|[“「]([^”」\n，。！？]{2,14})[”」]|(?:名叫|昵称是|全名(?:是|叫)|店名叫)([\u3400-\u9fffA-Za-z0-9]{2,8})(?=[，。；！？\s]|$)|\b([A-Za-z]{1,6}[-]?\d{2,6})\b')
_ATTRIBUTES=[
    (re.compile(q),re.compile(v)) for q,v in (
       ('几页|读到|读了多久|看了多久','页|章|读完|读了'),
       ('多少|几块|费用|钱|价格','[零两一二三四五六七八九十百千万0-9]+.{0,2}(?:元|块|万|千|费|折)|花了'),
       ('哪天|什么时|日期|多久|几号|截止|几点','周[一二三四五六日天]|[月号日年点]|之前|以后'),
       ('在哪|哪儿|放哪|搁哪|位置','放|搁|装|在|交给|寄存'),
       ('条件|规矩|怎么办|怎么回|要不要|合适|准备|得注意','如果|还要|只要|除非|千万|不碰|不能|爱吃|不爱|不喜欢|不行|说好|只能|记得|要带'),
    )]


def linked_sources(question,seeds,history,index,allowed,cutoff,permits=None):
    """Map a new passage to the visible exchange that identifies its named subject."""
    if not _REFERENCE.search(question):
        return {}
    query=set(_terms(question))-_STOP
    anchors={}
    occupied=set(seeds)
    def usable(span):
        n,role,a,b=span
        if n not in allowed or not 1<=n<=cutoff or permits and not permits(n,role,a,b):
            return False
        bound=foreign_clause_span(history[n-1][role],question)
        return not bound or bound[0]<=a and b<=bound[1]
    for rank,seed in enumerate(seeds[:12]):
        n,r,a,b=seed
        if r!='user' or not usable(seed):
            continue
        text=history[n-1][r][a:b]
        overlap=(set(_terms(text)) & query)-_STOP
        if not overlap:
            continue
        for hit in _NAMED.finditer(text):
            name=next(s for s in hit.groups() if s)
            if name in question:
                continue
            score=min(8,len(overlap))+.9*(hit[1] is not None)-rank*.21
            if name not in anchors or anchors[name][0]<score:
                anchors[name]=(score,seed)
    attrs=[p for q,p in _ATTRIBUTES if q.search(question)]
    links={}
    for name,(weight,seed) in sorted(anchors.items(),key=lambda i:-i[1][0])[:2]:
        for span,score in index.ranked(name+' '+question,allowed,cutoff):
            m,role,x,y=span
            if role!='user' or m==seed[0] or span in occupied or not usable(span):
                continue
            text=history[m-1][role][x:y]
            if name not in text or attrs and not any(p.search(text) for p in attrs):
                continue
            priority=score+weight+3*bool(_FACT.search(text))
            if span not in links or priority>links[span][0]:
                links[span]=(priority,seed)
    return {span:links[span][1] for span in sorted(links,key=lambda s:-links[s][0])[:4]}


_ALTERNATIVES=re.compile(r'(?:到底是|究竟是|选的是|用的是|原来是|是)([A-Za-z0-9\u3400-\u9fff]{2,11})[，、 ]*还是([A-Za-z0-9\u3400-\u9fff]{2,14})')
_FILLERS=re.compile(r'我(?:记得|记不清|想不起|有点|觉得)|当初|到底|当时|那一(?:次|个)|上次|那个|来着|你还|有点印象|之前|对了|关于|说起来')
_SOURCE_DOUBT=re.compile(r'要是|要不要|还是选|我猜|不确定|没决定|还在选|拿不准|还没挑|[？?]')
_ASK_OUTCOME=re.compile(r'不知道|拿不准|没把握|定没定|究竟|到底|是不是已经|应该.{0,8}了吧|'
                        r'([开搬还交办寄去停做收])(?:没|不)\1|后来.{0,9}(?:了没|没有|成了|怎样|怎么样)')
_TENTATIVE=re.compile(r'听说|好像|可能|估计|打算|考虑|没(?:有)?定|没准|没问|没细问|不确定|没发|'
                      r'随口|转述|提过|说.{0,6}(?:想|应该|要不要)|还想|看情况|没听(?:她|他)说')


def asks_unconfirmed_outcome(question,quotes):
    return bool(_ASK_OUTCOME.search(question) and any(_TENTATIVE.search(q) for q in quotes))

_DISPUTED=re.compile(r'(?:说法|版本|口径|说的|讲的|描述|讲法|记的|证词).{0,9}(?:不一[致样]|不相同|相反|相互矛盾|对不上|不吻合|冲突)|'
                     r'(?:各执一词|各说各的|相互矛盾|各有各的说法)')
_REPORTING=re.compile(r'说|讲|告诉我|提到|坚持|反驳|表示|称|解释')
_INQUIRE=re.compile(r'到底|究竟|是否|有没有|是不是真的|哪[种个一].{0,5}(?:准|真|对)|哪边.{0,5}可信')
_VAGUE=set('到底 究竟 是否 有没有 真的 当时 那天 那晚 时间 地方 事情 个人 说法 我们 他们 她们 记得 当天 现在 说是 昨晚 今天 昨天 之前 那次 那里'.split())
DISPUTE_GUIDE='先核对本人记下的不同说法，交代各是谁说的。这些转述不能代替亲眼见证；如有后来核实的原话，以核实结果为准。'

def dispute_focus(question,evidence):
    """Locate two reports on the *asked subject* which the original writer says disagree."""
    if not _INQUIRE.search(question):return None
    from .word_search import terms
    keys={w for w,v in terms(question).items() if v>=.8 and len(w)>=2 and w in question and w not in _VAGUE}
    if not keys:return None
    best=None
    for i,e in enumerate(evidence):
        text=e['text']
        if e['role']!='user' or not _DISPUTED.search(text):continue
        sentences=re.split(r'(?<=[。！？!?；;])|\n+',text)
        for j,sentence in enumerate(sentences):
            marker=_DISPUTED.search(sentence)
            if not marker:continue
            body='。'.join(sentences[max(0,j-3):j]+[sentence[:marker.start()]])
            clauses=[s for s in re.split(r'[。！？!?；;]|(?:而|但)是|另一[方人]则',body) if _REPORTING.search(s)]
            votes=Counter(w for line in clauses for w in keys if w in line)
            repeated=[w for w,count in votes.items() if count>=2]
            if not repeated:continue
            priority=(max(map(len,repeated)),len(repeated),-i)
            if best is None or priority>best[0]:best=(priority,i)
    return best[1] if best else None


def competing_accounts(question,history,index,allowed,cutoff,permits=None):
    match=_ALTERNATIVES.search(question)
    if not match:
        return []
    first=match[1]
    second=re.split(r'来着|才对|好呢|对吧|你记|我记|我想|以前|比较|好一点',match[2])[0].rstrip('的呀呢吗啊')
    if len(second)<2 or first==second or first in second or second in first:
        return []
    subject=_FILLERS.sub(' ',question[:match.start()]+' '+question[match.end():])
    subject_terms={t for t in _terms(subject) if t not in _STOP and not t.startswith('~')}
    if not subject_terms:
        return []
    hits=[[],[]]
    for span,score in index.ranked(subject+' '+first+' '+second,allowed,cutoff):
        n,role,a,b=span
        if role!='user' or n not in allowed or not 1<=n<=cutoff or permits and not permits(*span):
            continue
        body=history[n-1][role]
        bounds=foreign_clause_span(body,question)
        if bounds and not (bounds[0]<=a and b<=bounds[1]):
            continue
        quote=body[a:b]
        if _SOURCE_DOUBT.search(quote) or (first in quote)==(second in quote):
            continue
        content=subject_terms & set(_terms(quote))
        if len(content)<2 and not any(len(x)>=3 for x in content):
            continue
        hits[int(second in quote)].append((span,content,score))
    options=[]
    for left,terms1,s1 in hits[0][:7]:
        for right,terms2,s2 in hits[1][:7]:
            same=terms1 & terms2
            if left[0]!=right[0] and (len(same)>=2 or any(len(x)>=3 for x in same)):
                options.append((s1+s2+min(7,len(same)),left,right))
    if not options:
        return []
    _,left,right=max(options)
    return sorted([left,right])
