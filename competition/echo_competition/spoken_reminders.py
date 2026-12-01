"""Index direct reminders in committed assistant speech, independently of retrieval."""
from collections import defaultdict
from datetime import date
import re


_SENTENCE = re.compile(r'[^。！？!?；;\n]+[。！？!?；;]?')
_MARKER = re.compile(r'^\s*(?:提醒你(?:一下|一声)?|提醒一下|别忘了|记得)[，,:：]?\s*')
_INDIRECT = re.compile(r'''[“”「」『』"'‘’？?]|假如|如果|要是|假设|举例|例如|比如|示例|转述|可以这样|他说|她说|留言[：:]''')
_HEAD = re.compile(r'我们|咱们|我俩|咱俩|我|你|今天|明天|后天|答应了?|约好了?|说好了?')
_DAYS = {'今天': 0, '明天': 1, '后天': 2}
_OTHER_DATE = re.compile(r'今天|明天|后天|昨日|昨天|昨晚|下(?:周|月)|(?:周|星期|礼拜)[一二三四五六日天]|[0-9一二三四五六七八九十]+[月号日]')
_ACTION = re.compile('做|去|带|交|还|取|拿|送|寄|接|见|领|买|缴|办|核对|确认')
_DENIED_NOTICE = re.compile(r'(?:不必|不用|不想|不需要|并未|没有|忘了|忘记|别|不要)(?:再|去)?(?:提醒|转告)')


def _key(text, role, origin, day, *, spoken=False):
    text = text.strip().rstrip('。!！；;').strip()
    if not text or _INDIRECT.search(text) or re.search(r'[，,。；;：:\n]', text):
        return None
    subject = None
    dated = promised = False
    while match := _HEAD.match(text):
        value = match[0]
        text = text[match.end():]
        if value in _DAYS:
            if dated or (day-origin).days != _DAYS[value]:
                return None
            dated = True
        elif value.startswith(('答应', '说好', '约好')):
            promised = True
        else:
            if subject is not None:
                return None
            if value in ('我们', '咱们', '我俩', '咱俩'):
                subject = 'both'
            else:
                subject = role if value == '我' else ('user' if role == 'assistant' else 'assistant')
    if not spoken and not (dated and promised):
        return None
    if len(text)<4 or _OTHER_DATE.search(text) or not _ACTION.search(text):
        return None
    if re.search(r'不(?:用|要|去|必)|还没|也许|可能|会不会', text):
        return None
    if spoken and subject == 'assistant':
        return None
    # A reminder addresses the user. Keep all other roles, quantities, names,
    # time of day, conditions and verbs; do not match by topic similarity.
    actor = subject or ('user' if spoken else role)
    persons = str.maketrans('我你', '\x01\x02' if role == 'user' else '\x02\x01')
    return actor, text.translate(persons)


def action_key(text, role, stamp, day):
    try:
        origin = date.fromisoformat(stamp[:10])
    except ValueError:
        return None
    return _key(text,role,origin,day)


def direct_clauses(reply):
    if not _INDIRECT.search(reply) and not _DENIED_NOTICE.search(reply):
        yield from _SENTENCE.finditer(reply)


class SpokenReminders:
    def __init__(self):
        self.by_day = defaultdict(list)

    def add(self, row):
        reply = row['assistant']
        if not reply or not any(s in reply for s in ('提醒', '别忘了', '记得')):
            return
        try:
            day = date.fromisoformat(row['time'][:10])
        except ValueError:
            return
        for sentence in direct_clauses(reply):
            lead = _MARKER.match(sentence[0])
            if lead:
                key = _key(sentence[0][lead.end():], 'assistant', day, day, spoken=True)
                if key:
                    self.by_day[day].append((row['turn'], sentence.start(), sentence.end(), key))

    def covers(self, span, history, allowed, cutoff, day, permits):
        records = self.by_day.get(day)
        n, role, a, b = span
        if not records or records[0][0]>cutoff or not 1 <= n <= cutoff or n not in allowed or (permits and not permits(*span)):
            return False
        src = history[n-1]
        key = action_key(src[role][a:b],role,src['time'],day)
        for turn, start, end, said in reversed(records):
            if turn < n:
                break
            if turn > cutoff or turn not in allowed or (permits and not permits(turn,'assistant',start,end)):
                continue
            if key == said or (turn == n and role == 'assistant' and start <= a < b <= end):
                return True
        return False

    def has_prefix(self, day, cutoff):
        rows = self.by_day.get(day)
        return bool(rows and rows[0][0] <= cutoff)

    def rewind(self, cutoff):
        for day, rows in tuple(self.by_day.items()):
            while rows and rows[-1][0] > cutoff:
                rows.pop()
            if not rows:
                del self.by_day[day]
