"""Find a named subject's reported value, keeping the speaker's original sentence."""
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
import re


_NUMBER = r'(?:\d+(?:[.．]\d+)?|[零〇一二两三四五六七八九十百千万半点]+)'
_LINK = r'[\s，,:：]{0,4}(?:大约|约|差不多|已经|一共|整整|是|为|有|到|了|第|才){0,4}\s*'
_FAMILIES = {
    'mass': (r'体重|有多重|按多重|多少(?:公[斤克]|千克|斤)|称出来多重',
             r'体重|净重|自重|称出来|称了称|(?<!承)(?<!载)(?<!限)(?<!负)重', r'(?:公斤|千克|毫克|磅|斤|克|kg\b|g\b)'),
    'price': (r'多少钱|多少[元块]|实付|买成多少|花了多少|买价|入手价',
              r'实付|入手价|买成|买价|成交价|到手价|花了|买的时候花了',
              r'(?:块钱|元(?!素|件|气)|块(?=$|[，,。；;！!\s]|左右|上下|整|一份|一盒))'),
    'page': (r'(?:读|看|翻)(?:到|完|到了).{0,4}(?:哪|几|多少)|(?:读书|阅读)进度',
             r'读到|看到|翻到|读完第', r'页'),
}
_QUERY = {k: re.compile(q) for k,(q,_,_) in _FAMILIES.items()}
_VALUE = {k: re.compile(f'(?:{prefix}){_LINK}{_NUMBER}{unit}', re.I)
          for k,(_,prefix,unit) in _FAMILIES.items()}
_UNITS = {k: re.compile(_NUMBER + unit, re.I) for k,(_,_,unit) in _FAMILIES.items()}
_MEASURED = {
    'mass': re.compile(r'称|过秤|上秤|地秤|体重|净重|自重'),
    'price': re.compile(r'买|花了|付了|实付|付款|收据|找零|入手|成交|到手价'),
    'page': re.compile(r'读到|看到|翻到|读完|停在|书签夹在'),
}
_NOT_VALUE = {
    'mass': re.compile(r'承重|限重|载重|负重上限|连同|加起来|每公斤|每斤|一斤多少钱'),
    'price': re.compile(r'开价|报价|估价|预算|标价|还价|打算花|有人出价'),
    'page': re.compile(r'总共|总页数|全书共|打算读|准备读'),
}
_SUBJECT_TYPE = {'mass': re.compile(r'体重|净重|自重'), 'price': re.compile(r'买价|入手价|实付|到手价'),
                 'page': re.compile(r'阅读进度|读到|看到|翻到')}
_SENTENCE = re.compile(r'[^。！？!?；;\n]+[。！？!?；;]?')
_HYPOTHETICAL = re.compile(r'如果|要是|假如|估计|我猜|好像|目标|预算|没称|还没量|听说|难道|[?？“”「」]')
_DISPUTE = re.compile(r'记错|看错|数错|称错|搞错|不准|作废|搞混|记混|没个准')
_QUALIFIES = re.compile(r'^(?:不对|不过|但|其实|更正|准确地说|刚才|上回称错|那是|只有|除非)')
_SKIP_QUERY = re.compile(r'一共多少页|总页数|能承受|额定承重|载重上限|多少预算|市价|建议售价|转卖|能卖多少|对比|分别')
_TITLE = re.compile(r'《[^《》\n]{1,36}》')
_SHOP_FOR = re.compile(r'(?:给|替|帮)([\w·-]{2,16}?)(?:挑|选|换|找|买|订|配|定做)')
_ASK_SUBJECT = re.compile(r'(?:^|[，,。！？!?/\s])(?:请问|我想问问)?([\w·-]{2,24}?)(?=现在|当时|之前|上回|上次|到底|有多重|多少钱|的(?:体重|重量|价格|价钱|阅读进度))')
_FOLLOWING_PROPERTY = re.compile(r'的(?:体重|重量|价格|价钱|阅读进度|实付|入手价|净重|自重|是多少)')
_AFTER_SUBJECT = re.compile(r'[\W_]|现在|当时|之前|上次|上回|到底|实际|体重|净重|自重|进度|实付|花了|有多|多少钱|上秤|上地秤|[给把在去到挑选买换配找抱拿带用才得刚要重称看读翻是又才返跟和]')
_CUT_SUBJECT = re.compile(r'[,，：:]|(?:今天|昨天|刚才|之前|上次|上回|前天|那天)?(?:我给|我把|我家那只|给我的|测了下|量了下)')
_TRAIL = re.compile(r'(?:上次|上回|之前|当时|目前|现在|刚才|昨天|今早|这次|上周|那次|我|的|实际|一共|一共花费|上秤|买的时候|买下来|买下它时)+$')
_LABEL = re.compile(r'[\w·-]{2,24}')
_VAGUE = frozenset(('这个','那个','东西','这次','那次','这本','那本','这只','那只','东西的','总共','一共','具体','大概','原价','价格','售价'))


def _label(before):
    before = _TRAIL.sub('', _CUT_SUBJECT.split(before)[-1].strip())
    title = _TITLE.fullmatch(before)
    if title:
        return before.casefold()
    if _LABEL.fullmatch(before) and before not in _VAGUE and not before.isdecimal():
        return before.casefold()
    return ''


@dataclass(frozen=True)
class Observation:
    turn: int
    start: int
    end: int
    disputed: bool
    label: str
    context: str


class QuantityFacts:
    def __init__(self):
        self.by_prefix = defaultdict(list)
        self.entries = []

    def add(self, turn, text):
        if not (re.search(r'[斤克磅页元块]|g\b', text, re.I) or _DISPUTE.search(text)):
            return
        sentences = list(_SENTENCE.finditer(text))
        for index, part in enumerate(sentences):
            sentence = part[0]
            if len(sentence) > 300 or _HYPOTHETICAL.search(sentence):
                continue
            next_part = sentences[index+1][0].lstrip() if index+1 < len(sentences) else ''
            for kind, pattern in _VALUE.items():
                match = pattern.search(sentence)
                disputed = bool(_DISPUTE.search(sentence) or _QUALIFIES.match(next_part))
                marker = match or (_SUBJECT_TYPE[kind].search(sentence) if disputed else None)
                unit = _UNITS[kind].search(sentence)
                if marker is None and (not unit or not _MEASURED[kind].search(sentence)):
                    continue
                if _NOT_VALUE[kind].search(sentence):
                    continue
                # Only preceding words can identify the subject of this value.
                # A second number in the same unit makes a loose match ambiguous.
                label = _label(sentence[:marker.start()]) if marker else ''
                stop = unit.start() if unit else marker.start()
                context = sentence[max(0,stop-90):stop].casefold()
                if unit and _UNITS[kind].search(sentence,unit.end()):
                    context = ''
                tokens = {(kind,context[i:i+2]) for i in range(len(context)-1)}
                if label:
                    tokens.add((kind,label[:2]))
                if tokens:
                    row = Observation(turn, part.start(), part.end(), disputed, label, context)
                    for token in tokens:
                        self.by_prefix[token].append(row)
                    self.entries.append((turn,tokens))

    def rewind(self, cutoff):
        while self.entries and self.entries[-1][0] > cutoff:
            _, tokens = self.entries.pop()
            for token in tokens:
                rows = self.by_prefix[token]
                rows.pop()
                if not rows:
                    del self.by_prefix[token]

    def find(self, question, allowed, cutoff):
        if len(question) > 600:
            return ()
        kinds = [kind for kind, pattern in _QUERY.items() if pattern.search(question)]
        if not kinds and '承重' in question and _SHOP_FOR.search(question):
            kinds = ['mass']
        if len(kinds) != 1 or _SKIP_QUERY.search(question):
            return ()
        q = question.casefold()
        subjects = set(_TITLE.findall(q) + _SHOP_FOR.findall(q) + _ASK_SUBJECT.findall(q)) - _VAGUE
        matches = defaultdict(set)
        for prefix in {q[i:i+2] for i in range(len(q)-1)}:
            rows = self.by_prefix.get((kinds[0],prefix), ())
            end = bisect_right(rows, cutoff, key=lambda row: row.turn)
            for i in range(end-1, -1, -1):
                row = rows[i]
                if row.turn not in allowed:
                    continue
                if row.label.startswith(prefix) and _owns_value(q,row.label):
                    matches[row.label].add(row)
                for subject in subjects:
                    if subject.startswith(prefix) and _owns_value(row.context,subject):
                        matches[subject].add(row)
        # Distinct subjects in the request need the ordinary multi-source route.
        labels = [s for s in matches if not any(s != other and s in other for other in matches)]
        if len(labels) != 1:
            return ()
        found = []
        for row in sorted(matches[labels[0]], key=lambda r:(r.turn,r.start), reverse=True):
            if row.disputed:
                break
            if not found or found[-1].turn != row.turn:
                found.append(row)
            if len(found) == 2:
                break
        return found


def _owns_value(text, label):
    """A label must be a subject here, not part of a longer name or a possessor."""
    for found in re.finditer(re.escape(label), text):
        if label.startswith('《'):
            return True
        if found.start():
            left = text[found.start()-1]
            if left.isalnum() and left not in '给替帮把带将买了回是问看说叫只个本台条件份张支把家':
                continue
        suffix = text[found.end():]
        if (not suffix or _AFTER_SUBJECT.match(suffix) or _FOLLOWING_PROPERTY.match(suffix)
                or re.match(r'(?:昨晚|今晚|上周|今早|昨天|前天|今天|那天|这次|刚刚)(?=在|到|去|称|量|付|买|看|读|上秤)',suffix)):
            return True
    return False
