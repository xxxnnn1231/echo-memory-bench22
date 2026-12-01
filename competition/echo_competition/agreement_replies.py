"""Carry a user's next reply when it specifies a detail of the same commitment."""
from datetime import datetime
import re
from .word_search import terms

_PART=re.compile(r'[^。！？!?；;\n]+[。！？!?；;]?')
_ASK=re.compile(r'哪[里儿种款个位边天]|什么(?:颜色|规格|型号|时候|地点|尺寸|条件)|要[几多]|几[点份个本卷件]|多少|怎么(?:交|送|取|付|联系)|在哪里|要不要|是不是')
_BREAK=re.compile(r'另外|对了|换个话题|顺便说|再说件|说到别的|至于|先不说|说回来')
_UNKNOWN=re.compile(r'不清楚|不知道|没问过|没定|还没想好|不确定|可能|大概|也许|听说|好像|你觉得|你说呢|[?？]')
_PRIVATE=re.compile(r'密码|身份证|银行卡号|验证码|保密|不要提|别提|别告诉')
_GENERIC={'提醒','时间','地点','师傅','老师','今天','明天','下午','上午','晚上','颜色','时候','对方','东西','有人','记得','下次','记着'}
_SECOND=re.compile(r'^(?:在|从|到|先|再|要|不要|只要|别|记得|交给|给他|给她|等到|等他|等她|带上|拿到|放在|约在|定在|费用|金额|一共|总共)')


def reply_detail(seed,history,allowed,cutoff,permits):
    n,role,a,b=seed
    if role!='user' or n not in allowed or n+1 not in allowed or not 1<=n<n+1<=cutoff or not permits(*seed):return []
    row,following=history[n-1:n+1]
    try:gap=(datetime.fromisoformat(following['time'])-datetime.fromisoformat(row['time'])).total_seconds()
    except (TypeError,ValueError):return []
    if not 0<=gap<=1800:return []
    subject=row[role][a:b]; nouns={w for w,v in terms(subject).items() if len(w)>=2 and v>=1 and w not in _GENERIC}
    # A project or delivery item can be an unknown compound absent from the word dictionary.
    # Do not link two deliveries merely because they involve the same professional title.
    clean=re.sub(r'[\u3400-\u9fff](?:师傅|老师|经理|主任|先生|女士)|今天|明天|提醒|记得|约好|时间|地点',' ',subject)
    for piece in re.findall(r'[\u3400-\u9fff]{3,}',clean):
        nouns.update(piece[i:i+3] for i in range(len(piece)-2) if not set(piece[i:i+3])&set('我的他她它你在了是要给让去到个那这还着说有跟和吗'))
    if not nouns:return []
    bot=row['assistant'];parts=list(_PART.finditer(bot))
    if not parts:return []
    ask=parts[-1]
    if not _ASK.search(ask[0]) or _BREAK.search(ask[0]) or _PRIVATE.search(ask[0]) or not permits(n,'assistant',*ask.span()):return []
    if not any(w in ask[0] for w in nouns):return []
    answer=following['user'];parts=list(_PART.finditer(answer))
    if not parts:return []
    first=parts[0];literal=first[0].strip()
    if not 2<=len(literal)<=85 or _BREAK.search(literal) or _UNKNOWN.search(literal) or _PRIVATE.search(literal):return []
    if re.fullmatch(r'(?:好的?|嗯+|是的?|可以|行|对|没错|当然)[。！!呀啊啦\s]*',literal):return []
    end=first.end()
    if len(parts)>1 and _SECOND.search(parts[1][0].strip()) and not (_BREAK.search(parts[1][0]) or _UNKNOWN.search(parts[1][0]) or _PRIVATE.search(parts[1][0])) and parts[1].end()-first.start()<=150:
        end=parts[1].end()
    span=(n+1,'user',first.start(),end)
    return [span] if permits(*span) else []
