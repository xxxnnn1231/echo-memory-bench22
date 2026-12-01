"""A blocked entry in a form is a request about that object, even without a question mark."""
from __future__ import annotations

from dataclasses import dataclass
from bisect import bisect_right
import re
from .lexical_index import foreign_clause_span
from .word_search import dictionary, terms

_N = r"(?:[零〇一二两三四五六七八九十百千万点]+|\d+(?:\.\d+)?)"
_FIELDS = {
    "age": (r"年龄|周岁", _N+r"\s*(?:周岁|岁|个月大)|(?:出生于?|生于|生日是?)\s*\d{4}\s*[年/-]"),
    "volume": (r"容量|容积", _N+r"\s*(?:毫升|公升|升|m[lL]|[lL])(?![a-zA-Z])"),
    "weight": (r"重量|净重|体重", _N+r"\s*(?:千克|公斤|克|斤|kg|g)(?![a-zA-Z])"),
    "length": (r"长度", r"(?:长度(?:是|为)?|长)\s*"+_N+r"\s*(?:毫米|厘米|公分|米|mm|cm)(?![a-zA-Z])"),
    "height": (r"高度|身高", r"(?:高度(?:是|为)?|身高(?:是|为)?|高)\s*"+_N+r"\s*(?:毫米|厘米|公分|米|mm|cm)(?![a-zA-Z])"),
    "width": (r"宽度", r"(?:宽度(?:是|为)?|宽)\s*"+_N+r"\s*(?:毫米|厘米|公分|米|mm|cm)(?![a-zA-Z])"),
    "model": (r"型号|规格型号", r"(?:型号|机型|款号)(?:是|为|叫|改为|改成|换成|[:：\s])*[A-Za-z0-9][A-Za-z0-9._/-]*"),
}
_LABEL = re.compile("|".join(f"(?P<{k}>{v[0]})" for k,v in _FIELDS.items()))
_VALUES = {k:re.compile(v[1], re.I) for k,v in _FIELDS.items()}
_CELL = re.compile(r"(?:[这那哪](?:一)?|一)(?:栏|格|列|项)|栏位|字段|填表|填单")
_BLOCK = re.compile(r"(?:空着|空白|还空|留空|卡在|卡住|填不(?:下去|上|出|了)|填不上|还差|缺着|没填|待填|待补|发愣|没印象|想不起|记不清|拿不准|不知该填|不确定)")
_CLOSED = re.compile(r"(?:已经|总算|终于|刚刚|刚才).{0,12}(?:填完|填好|补好|录好了)|不用(?:帮|管|填)|只想(?:说|聊|吐槽)|别翻|不想(?:填|查)|(?:例如|举例|假设|如果|要是).{0,12}(?:表|填|栏)")
_QUOTED = re.compile(r"“[^”]*”|「[^」]*」|『[^』]*』|\"[^\"\n]*\"")
_WORD = r"[A-Za-z0-9\u3400-\u9fff_-]"
_FORM = r"(?:登记|报名|申请|寄养|入库|设备|入园|入学|盘点|报修|检修|调查|托管|领养|入会|领用|信息|资料|库存|体检)"
_FORM_OWNER = re.compile(r"("+_WORD+r"{2,20})的(?:(?:"+_FORM+r"){1,3})(?:表|单|卡|册|资料|信息)")
_NICK = re.compile(r"([\u3400-\u9fff])\1")
_GENERIC = set("刚刚 常常 爸爸 妈妈 哥哥 姐姐 弟弟 妹妹 爷爷 奶奶 娃娃 宝宝 看看 想想 填填 帮帮 人人 天天 个个 这张表 那张表 这份表 孩子 大人 本人 对方 家人 我的 你的 他的 她的 资料 信息".split())
_SPLIT = re.compile(r"(?:卡在|卡住在|想不起|正在填|在填|填写|核对|录入|登记|补录|说到|至于|填上|的是|对着|帮我填|补填|帮忙填|还缺|刚把|把|给|替|问|为)")
_JOIN = re.compile(r"(?:[这那](?:一)?[组套只个支台份种头条把件]|的)")
_CLAUSE = re.compile(r"[^。！？!?；;，,\n]+")
_NONANSWER = re.compile(r"[？?]|可能是|也许是|猜是|如果|假如|举例|没说|搞不清|看不清|不确定|不记得|无从确认|听错|没弄清")
_QUALIFIED = re.compile(r"[？?“”「」『』\"]|如果|假如|若是|假设|举例|例子|比方|万一|除非|要是|不要外传|别外传|不能透露")
_SENTENCE = re.compile(r"[^。！？!?；;\n]+[。！？!?；;]?")
_SENSITIVE = re.compile(r"密码|证件号|身份证|手机号|详细住址|别外传|不能透露")


@dataclass(frozen=True)
class Field:
    kind: str
    owners: tuple[str,...]


def _owner(raw):
    raw = _SPLIT.split(raw)[-1].strip()
    raw = re.sub(r"^(?:今天|现在|我正|我在|那个|这个|这只|那只|这台|那台|这份|那份)+", "", raw)
    return raw if 2 <= len(raw) <= 15 and raw not in _GENERIC else ""


def _registrant(raw):
    name=_owner(raw)
    if not name or not re.search(r"(?:课程|活动|比赛|训练|班|课|社团)$",name):
        return name
    # The head of "person + activity 的报名表" names the registrant; the
    # activity is not part of their name. Decline an unsegmented compound.
    nick=_NICK.match(name)
    if nick and nick[0] not in _GENERIC:
        return nick[0]
    lex,_=dictionary()
    return next((w for w in terms(name) if name.startswith(w) and len(w)>=2
                 and lex.get(w,(0,""))[1].startswith("nr") and w not in _GENERIC),"")


def request(text):
    if not _CELL.search(text):
        return None
    text = _QUOTED.sub(" ", text)
    if not _CELL.search(text) or not _BLOCK.search(text) or _CLOSED.search(text):
        return None
    matches = list(_LABEL.finditer(text))
    if len({m.lastgroup for m in matches}) != 1:
        return None
    hit = matches[-1]
    left = text[:hit.start()]
    near = re.search(r"("+_WORD+r"{2,23})的\s*$", left)
    if near and (name:=_owner(near[1])):
        return Field(hit.lastgroup, (name,))
    names = tuple(dict.fromkeys(k for m in _FORM_OWNER.finditer(left) if (k:=_registrant(m[1]))))
    return Field(hit.lastgroup, names if len(names)==1 else ())


def witnesses(field, question, rows, index, allowed, cutoff, permits):
    if not field.owners:
        return ()
    probes = [w for w in field.owners if len(w)>=2]
    # Query only accepted postings, so a later mention cannot win a seat or
    # change the weights for an earlier prefix.
    candidates = set()
    end=bisect_right(index.docs,cutoff,key=lambda d:d[0])
    for term in probes:
        token=re.match(r"[A-Za-z0-9][A-Za-z0-9_-]*",term)
        key=token[0].casefold() if token else term[:2]
        posts=index.postings.get(key,())
        for i in posts[:bisect_right(posts,end-1)]:
            n,role,*_=index.docs[i]
            if role=="user" and n in allowed:
                candidates.add(n)
    choices = set()
    for n in sorted(candidates):
        role="user"
        body=rows[n-1][role]
        visibility=foreign_clause_span(body,question)
        quoted=[m.span() for m in _QUOTED.finditer(body)]
        safe_clauses = (c for sent in _SENTENCE.finditer(body) if not _QUALIFIED.search(sent[0])
                        for c in _CLAUSE.finditer(body,sent.start(),sent.end()))
        for c in safe_clauses:
            if visibility and not (visibility[0]<=c.start()<c.end()<=visibility[1]):
                continue
            if any(c.start()<b and a<c.end() for a,b in quoted):
                continue
            line=c[0]
            if _NONANSWER.search(line) or _SENSITIVE.search(line) or body[c.end():c.end()+1] in ("?","？"):
                continue
            for value in _VALUES[field.kind].finditer(line):
                head = _JOIN.sub("",line[max(0,value.start()-46):value.start()])
                for owner in probes:
                    owner_key = _JOIN.sub("",owner)
                    at = head.rfind(owner_key)
                    if at < 0:
                        continue
                    between=head[at+len(owner_key):]
                    if re.search(r"(?:[他她它]们?|而|但|另外|另一|相比|比|以及|还有|和|跟|与|弟弟|哥哥|姐姐|妹妹|同事|朋友|邻居|孩子|儿子|女儿)",between):
                        continue
                    if not permits(n,role,c.start(),c.end()):
                        continue
                    choices.add((n,role,c.start(),c.end()))
    # Show conflicting dated statements together rather than arbitrarily
    # choosing the last value or inventing the current one.
    return tuple(sorted(choices)) if 0<len(choices)<=6 else ()
