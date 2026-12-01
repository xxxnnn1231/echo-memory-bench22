"""Complete a status lookup with the other side of an identified event, when available."""
import re
from difflib import SequenceMatcher

from .episodes import _terms, _STOP
from .personal_constraints import family_mentions


_ASK_STATE=re.compile(r'后来|进展|到底|是否|还欠|还需要|已经|完成|办完|说好|答应|改期|当时.{0,8}现在|有没有.{0,8}(?:过|完|还|交|送|付|到)|([送交付还借办写寄买做看])没\1')
_OPEN=re.compile(r'答应|约好|说好|打算|还欠|得去|得给|还要|要给|准备|计划|定在|说要|还没有|还没')
_CLOSED=re.compile(r'签收|办妥|做完|交完|写完|发完|交齐|办完|用上了|收到了|拿到了|送到了|还清|结清|到账|取消|作废|改成|改到|延期|挪到|已经.{0,8}[了完好齐]|后来.{0,7}(?:寄|交|给|送)')
_FILL=re.compile(r'已经|答应|周末|今天|明天|昨天|这个|那个|那套|事情|说好了|打算|准备|后来|其实|那时候|之前')
_OCCASION=re.compile(r'生日|庆祝|婚礼|满月|过寿|接风|乔迁|送礼')
_PREPARATION=re.compile(r'礼物|贺礼|准备.{0,9}(?:送|带|了)|(?:买|寄|送|做|带|留).{0,4}(?:一[个盒套对瓶]|给)|给.{1,7}(?:备|准备|买|寄|带|送|做)')


def _people(text):
    names=set(family_mentions(text))
    names.update(re.findall(r'(?<![你我他她])([^\W\d_a-zA-Z你我他她大老小姐哥叔姨伯爷奶爸妈][姐哥叔姨伯总])',text))
    names.update(m[0] for m in re.finditer(r'([\u4e00-\u9fff])\1',text)
                 if m[1] not in '一二三大小次个人人天天看说问想慢常回点家爸妈妈奶爷哥弟姐姐妹叔舅')
    return names


def preparations(seed,history,index,allowed,cutoff):
    n,r,a,b=seed
    text=history[n-1][r][a:b]
    if not _OCCASION.search(text):
        return []
    names=_people(text)
    if not names:
        return []
    query=' '.join(sorted(names))+' 礼物 准备 要带 送给 '+text[:80]
    hits=[]
    for other,score in index.ranked(query,allowed,cutoff):
        m,role,x,y=other
        if m==n or role!='user':
            continue
        quote=history[m-1][role][x:y]
        if _PREPARATION.search(quote) and _people(quote) & names:
            hits.append((m,score,other))
    return [e[2] for e in sorted(hits,reverse=True)[:2]]


def follow_state(question,selected,history,index,allowed,cutoff,permits=None):
    if not _ASK_STATE.search(question):
        return []
    found=[]
    asked=set(_terms(_FILL.sub(' ',question)))-_STOP
    for n,r,a,b in selected[:3]:
        if not 1<=n<=cutoff or n not in allowed or permits and not permits(n,r,a,b):
            continue
        before=history[n-1][r][a:b]
        open_source,closed_source=bool(_OPEN.search(before)),bool(_CLOSED.search(before))
        if open_source==closed_source:
            continue
        name_terms=set(_terms(_FILL.sub(' ',before)))-_STOP
        matches=[]
        for (m,role,x,y),score in index.ranked(before[:235],allowed,cutoff):
            if role!='user' or n==m or open_source!=(m>n) or permits and not permits(m,role,x,y):
                continue
            after=history[m-1][role][x:y]
            if not (_CLOSED if open_source else _OPEN).search(after):
                continue
            shared=name_terms & (set(_terms(_FILL.sub(' ',after)))-_STOP)
            grounded={t for t in shared if len(t)>=2 and not t.startswith('~')}
            if len(grounded)<3 or not (grounded & asked):
                continue
            longest=SequenceMatcher(None,before,after,autojunk=False).find_longest_match()
            if longest.size<4 and len(grounded)<5:
                continue
            matches.append((m if open_source else -m,score,(m,role,x,y)))
        if matches:
            best=max(matches)[2]
            if best not in selected and best not in found:
                found.append(best)
    return found[:2]
