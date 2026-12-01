"""Find a prior explanation when someone returns to a specific subject in small talk."""
import re

from .lexical_index import foreign_clause_span
from .word_search import terms

_RETURN = re.compile(r'又|照旧|依然|依旧|老这样|还是那|仍然|再一次|再次|路过|碰到了|遇到了')
_SKIP = re.compile(r'别(?:翻|提|说|找)|先不(?:提|聊|谈)|就听我|只想|不想聊|不用回忆|不用提醒|别讲|大家.{0,5}(?:在看|都在)|转发|群里|公开')
_EXPLAINS = re.compile(r'是因为|因为|之所以|原来|其实|舍不得|一直|每次|以前|当初|特别喜欢|不喜欢|明确说|曾经|只有|只肯|才会|习惯|用来')
_PRIVATE = re.compile(r'保密|别告诉|不要告诉|不想让.{0,8}知道|验证码|密码|身份证|银行卡号|手机号|联系电话')
_PART = re.compile(r'[^。！？!?；;\n]+[。！？!?；;]?')
_NEXT = re.compile(r'^\s*(?:他|她|它|那是|这是|原因|原来|因为|其实|当初)')
_STOP = frozenset('东西 大家 今天 明天 当天 每天 早上 下午 晚上 上午 时间 时候 地方 事情 上次 下次 工作 刚才 现在 后来 朋友 同事 家里 手里 这里 这回 那回 正好'.split())


def prior_explanation(question,history,index,allowed,cutoff,permit):
    if not _RETURN.search(question) or _SKIP.search(question):return []
    anchors={w for w,v in terms(question).items() if len(w)>=2 and v>=1 and w not in _STOP}
    if len(anchors)<2:return []
    found=[]
    for (n,role,start,end),score in index.ranked_words(question,allowed,cutoff)[:24]:
        if role!='user' or n>cutoff or n not in allowed:continue
        text=history[n-1][role]; scope=foreign_clause_span(text,question)
        if scope:start,end=max(start,scope[0]),min(end,scope[1])
        if start>=end:continue
        clauses=list(_PART.finditer(text,start,end))
        for pos,m in enumerate(clauses):
            keys={w for w in anchors if w in m[0]}; a,b=m.span()
            if len(keys)<2 or _PRIVATE.search(m[0]):continue
            if not _EXPLAINS.search(m[0]):
                if pos+1>=len(clauses):continue
                other=clauses[pos+1]
                if not (_NEXT.search(other[0]) and _EXPLAINS.search(other[0])) or _PRIVATE.search(other[0]):continue
                b=other.end()
            if b-a<=230 and permit(n,role,a,b):found.append(((len(keys),score,n), (n,role,a,b)))
    return [max(found)[1]] if found else []
