"""Version individual source clauses when a user explicitly revises an identifiable fact."""
from collections import defaultdict
from dataclasses import dataclass
import re
from .lexical_index import words

_CLAUSE = re.compile(r'[^。！？!?；;，,\n]+[。！？!?；;，,]?')
_WORD = re.compile(r'[\w\u4e00-\u9fff]')
_EDGE = ' \t\r\n，,。；;！？!?'
_UNCERTAIN = re.compile(r'[？?“”「」]|吗|是不是|有没有|如果|假如|要是|可能|打算取消|准备取消|还没|没有|并没|不是|别人的|听说|他说|她说')
_HISTORY = re.compile(r'原来|原本|最初|当时|原先|曾经|之前|变更前|取消前|怎么变|先后|变化过程')
_AVOID = re.compile(r'^(?:我|请|以后|已经|再也|早就|别再)*?(?:别提|戒掉了?|戒了|不再(?:喝|吃|用))(?P<topic>[\w\-]{2,24}?)(?:了)?$')
_ACTION = re.compile(r'^(?:我|已经|刚刚|刚|今天|昨天|又|正式)*(?:取消了|还清了|归还了|交还了|办完了|完成了)(?P<topic>[\w\-]{2,28})$')
_SUBJECT = re.compile(r'^(?:我把|把)?(?P<topic>[\w\-]{2,28}?)(?:昨天|今天|已经|终于|刚刚|刚|都)*(?:取消了|作废了|归还了|还完了|还好了|还了|办完了|完成了)$')
_PLAN = re.compile(r'约|安排|打算|计划|报[了名]|准备|说好|借|待办|下[周月]|周[一二三四五六日天]|要[去做还办交]|还给|得去')
_SELF_PLAN = re.compile(r'^(?:说好|约好|答应|我(?:们)?(?:之前|原来|昨天|已经|刚刚|刚|还|也|决定|当时|本来|又|会)*(?:报|要|想|准备|打算|约|借|得|说好|答应|计划|订|预订|得去))')
_ATTR_CHANGE = re.compile(r'(?:那|这)(?:个)?颜色(?:不要了|不对|错了).{0,10}(?:改|换)(?:成|为)')
_COLOR_VALUE = re.compile(r'[\u4e00-\u9fff]{1,6}色')
_HAS_OWNER = re.compile(r'(?:他|她|他们|她们|老[\u4e00-\u9fff]|小[\u4e00-\u9fff]|邻居|同事|朋友|姐姐|妹妹|哥哥|弟弟)的')
_HABIT_DETAIL = re.compile(r'^(?:每天|每回|每次|平时|通常|一般都)')
_RETURN_TO = re.compile(r'(?:还给|归还给)([\w\-]{2,8})$')
_REACTION = re.compile(r'^(?:好(?:的|吧)?|收到|记下了|明白了?|是的|那就好|[^，,。；;]{0,6}(?:挺|很|蛮)(?:好|方便|亮|适合|漂亮))$')
_LOOKBACK = 6


@dataclass(frozen=True)
class Revision:
    turn: int
    role: str
    start: int
    end: int
    changed_at: int
    topic: str
    kind: str


class SourceRevisions:
    def __init__(self):
        self.links = []

    def _record(self, row, topic, kind, previous, prior):
        # An implicit attribute change refers only to a unique value in the
        # preceding utterance. Named changes require a complete literal topic.
        matches = []
        for older in previous:
            if older is None:
                continue
            clauses = list(_CLAUSE.finditer(older['user']))
            for at, clause in enumerate(clauses):
                text = clause[0].strip(_EDGE)
                if not text or _UNCERTAIN.search(clause[0]):
                    continue
                if kind == 'attribute':
                    relevant = bool(_COLOR_VALUE.search(text))
                else:
                    relevant = topic in text and (kind == 'habit' or (_SELF_PLAN.search(text) and _PLAN.search(text)))
                    if not relevant and kind == 'plan' and topic.endswith('子') and '还' in row['user']:
                        party = _RETURN_TO.search(text)
                        relevant = (_SELF_PLAN.search(text) and party and party[1] in row['user'] and
                                    re.search(re.escape(topic[:-1]) + r'还给', text))
                if relevant and not (_HAS_OWNER.search(text) and topic not in text.split('的', 1)[0] and '的' not in topic):
                    matches.append((older, clauses, at))
        if len(matches) != 1:
            return
        older, clauses, at = matches[0]
        start, end = clauses[at].span()
        if kind == 'habit' and at + 1 < len(clauses) and clauses[at][0].endswith(('，', ',')) and _HABIT_DETAIL.match(clauses[at + 1][0].strip()):
            end = clauses[at + 1].end()
        link = Revision(older['turn'], 'user', start, end, row['turn'], topic, kind)
        if link not in prior:
            prior.add(link)
            self.links.append(link)
        # An assistant may echo a user fact but cannot settle it independently.
        full_user = not (older['user'][:start] + older['user'][end:]).strip(_EDGE)
        for part in _CLAUSE.finditer(older['assistant']):
            reply = part[0].strip(_EDGE)
            repeated_value = kind == 'attribute' and any(
                older['user'][pos-1:pos+1] in reply for pos in range(start + 1, end)
                if older['user'][pos] == '色')
            if ((topic and topic in reply) or repeated_value or (full_user and _REACTION.fullmatch(reply))):
                echo = Revision(older['turn'], 'assistant', *part.span(), row['turn'], topic, kind)
                if echo not in prior:
                    prior.add(echo)
                    self.links.append(echo)

    def add(self, row, turns, raw):
        body = row['user']
        if not any(word in body for word in ('取消', '作废', '还', '办完', '完成', '别提', '戒', '不再', '颜色')):
            return
        n = row['turn']
        previous = turns[max(0, n - 1 - _LOOKBACK):n - 1]
        prior = set()
        if _ATTR_CHANGE.search(body) and not _UNCERTAIN.search(body):
            self._record(row, '', 'attribute', previous[-1:], prior)
        for part in _CLAUSE.finditer(body):
            text = part[0].strip(_EDGE)
            if _UNCERTAIN.search(part[0]):
                continue
            habit = _AVOID.fullmatch(text)
            match = habit or _ACTION.fullmatch(text) or _SUBJECT.fullmatch(text)
            if not match:
                continue
            topic = match['topic'].strip()
            if topic.startswith(('那', '这', '它', '他', '她')) or topic in ('事情', '东西', '安排', '活动', '时候'):
                continue
            candidates = previous
            if len(topic) >= 3:
                # A rare indexed token nominates older clauses. Recheck the whole
                # literal, speaker and action on the original, then require uniqueness.
                terms = {term for term in words(topic) if len(term) >= 2}
                if terms:
                    posting = min((raw.postings.get(t, {}) for t in terms), key=len)
                    if len(posting) > 48:
                        continue
                    numbers = {older['turn'] for older in previous if older}
                    numbers.update(raw.docs[i]['turn'] for i in posting if raw.docs[i]['role'] == 'user')
                    candidates = [turns[n-1] for n in sorted(numbers)]
            self._record(row, topic, 'habit' if habit else 'plan', candidates, prior)

    def rewind(self, cutoff):
        self.links = [link for link in self.links if link.changed_at <= cutoff]

    def view(self, question, cutoff, allowed):
        cuts = defaultdict(set)
        historical = _HISTORY.search(question)
        for link in self.links:
            if link.turn not in allowed or link.changed_at > cutoff:
                continue
            if link.kind != 'habit' and link.changed_at not in allowed:
                continue
            if historical or (link.kind == 'habit' and link.topic in question):
                continue
            cuts[link.turn, link.role].add((link.start, link.end))
        return RevisionView(cuts)


class RevisionView:
    def __init__(self, cuts):
        self.cuts = cuts

    def windows(self, turn, role, text, initial=None):
        cuts = self.cuts.get((turn, role))
        if not cuts:
            return initial
        if initial is None:
            windows = [(0, len(text))]
        elif len(initial) == 2 and isinstance(initial[0], int):
            windows = [initial]
        else:
            windows = list(initial)
        for left, right in sorted(cuts):
            kept = []
            for a, b in windows:
                if right <= a or b <= left:
                    kept.append((a, b))
                else:
                    if a < left:
                        kept.append((a, left))
                    if right < b:
                        kept.append((right, b))
            windows = kept
        return tuple((a, b) for a, b in windows if _WORD.search(text, a, b))

    def permits(self, turn, role, original, quote):
        if (turn, role) not in self.cuts:
            return True
        literal = quote.strip('…').strip()
        if not literal:
            return False
        start = original.find(literal)
        if start < 0:
            return False
        while start >= 0:
            if not self.permits_span(turn, role, start, start + len(literal)):
                return False
            start = original.find(literal, start + 1)
        return True

    def permits_span(self, turn, role, start, end):
        return all(end <= left or right <= start for left, right in self.cuts.get((turn, role), ()))

    def describe(self, turns):
        revised = sorted({turn for turn, _ in self.cuts})
        closed = [n for n in revised if all(not self.windows(n, role, turns[n-1][role], ((0, len(turns[n-1][role])),))
                  or not turns[n-1][role].strip() for role in ('user', 'assistant'))]
        return {'closed_turns': closed, 'revised_turns': revised, 'revised_span_count': sum(map(len, self.cuts.values()))}

