"""Ground a reply to a specific piece of correspondence in the sender's own item."""
from functools import lru_cache
import re

from .personal_constraints import _ALIAS, _FAMILY, family_mentions
from .word_search import terms


_REPLY=re.compile(r'(?:给|向)([\u3400-\u9fff]{1,6}?)(?:回|回复)(?:(?:一|个|封|条|那|这){0,3})(?:信|短信|消息|邮件)')
_INCOMING=re.compile(r'寄[来给的]|寄了|送来|发(?:来|给我|过来|来的)|写给我|寄给我的')
_COMPARE=re.compile(r'比较|对照|分别|两(?:封|张|条|个人)|几封|哪些人|转述|代.{0,4}回信')
_SENTENCE=re.compile(r'[^。！？!?；;\n]+[。！？!?；;]?')
_QUOTED=re.compile(r'“[^”]*(?:”|$)|「[^」]*(?:」|$)|『[^』]*(?:』|$)|"[^"]*(?:"|$)')
_GENERIC=set('收到 收到的 那个 以前 已经 那张 上次 来的 给我 最近 好几天 好些 今天 回来 那封 那条 过去 今晚 这次 然后 收到 信件 邮件 消息 这封 之前 昨天 现在 我想 终于'.split())
_UNCONFIRMED=re.compile(r'还没|并没|没(?:有)?$|有没有|是否|会不会|要不要|如果|假如|要是|万一|打算|准备|计划|答应|将要|下(?:个)?(?:月|周)|希望|或许|可能')
_NO_RECEIPT=re.compile(r'没(?:有)?(?:收|到)|没(?:有)?见到|还(?:不|没)(?:知道|清楚|确定)|不知道')
_INDIRECT=re.compile(r'听说|据说|听[^，。；]{1,9}说[，,:：]?\s*$|(?:催促|拜托|提醒|嘱咐|要求|请|让|催)\s*$')

def _incoming_detail(question):
    for hit in _INCOMING.finditer(question):
        if any(m.start()<=hit.start()<m.end() for m in _QUOTED.finditer(question)):
            continue
        before=re.split(r'[。！？!?；;，,：:\n]',question[:hit.start()])[-1]
        after=re.split(r'[。！？!?；;，,\n]',question[hit.end():],maxsplit=1)[0]
        if not _UNCONFIRMED.search(before) and not _NO_RECEIPT.search(after):
            return after
    return None


@lru_cache(maxsize=96)
def _sender(names):
    n='(?:'+'|'.join(re.escape(w) for w in names)+')'
    when=r'(?:那天|那次|刚刚|前两天|前些天|前段时间|上周|昨天|之前|最近|又|刚|还|也|特意|专门|亲自|曾经|曾|手写|给我)'
    return re.compile(n+r'(?:[，,]\s*[他她])?'+when+r'{0,5}(?:寄|写给我|发给我|发来|送来)')


def reply_target(question):
    if _COMPARE.search(question):return None
    match=_REPLY.search(question)
    if not match:return None
    detail=_incoming_detail(question)
    if not detail:return None
    target=match[1]
    family=_ALIAS.get(target)
    if family:
        if family_mentions(question)-{family}:return None
        names=tuple(_FAMILY[family])
    elif re.fullmatch(r'(?:老|小|阿)[\u3400-\u9fff]|[\u3400-\u9fff]{1,3}(?:老师|师傅)|房东|导师|邻居',target):
        names=(target,)
    else:
        return None
    # An incoming object, rather than the act of writing, supplies the topic.
    words={w for w,v in terms(detail).items() if v>=.8 and len(w)>=2 and w in detail and w not in _GENERIC}
    return (names, family, words) if words else None


def sources(target,history,spans):
    names,family,words=target
    author=_sender(names)
    found={}
    for n,r,a,b in spans:
        if r!='user':continue
        text=history[n-1][r]
        for m in _SENTENCE.finditer(text,a,b):
            line=m[0]
            sender=author.search(line)
            if not sender or family_mentions(line)-({family} if family else set()):continue
            start=m.start()+sender.start()
            if any(x.start()<=start<x.end() for x in _QUOTED.finditer(text)):continue
            prefix=text[max(0,start-10):start]
            if _INDIRECT.search(line[:sender.start()]):continue
            if prefix.endswith(('他','她','你')) or prefix.endswith('的') and not prefix.endswith('我的'):continue
            if re.search(r'假如|要是|要不要|会不会|[?？]|还没(?:有)?(?:收到|寄|发)|没有(?:给我)?(?:寄|发)',line):continue
            overlap={w for w in words if w in line}
            if not overlap:continue
            weight=sum(len(w) for w in overlap if not any(w!=v and w in v for v in overlap))
            # Only quote within the supplied, already permitted excerpt.
            span=n,r,m.start(),m.end()
            found[span]=weight
    ordered=sorted(found,key=lambda s:(-found[s],-s[0],-(s[3]-s[2]),s[2]))
    selected=[]
    for s in ordered:
        if not any(s[:2]==t[:2] and max(s[2],t[2])<min(s[3],t[3]) for t in selected):
            selected.append(s)
        if len(selected)==3:break
    return selected
