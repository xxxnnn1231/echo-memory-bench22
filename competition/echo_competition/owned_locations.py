"""Look up an explicitly owned item when similar belongings have distinct locations."""
from collections import defaultdict
import re

_PART = re.compile(r'[^。！？!?；;，,\n]+[。！？!?；;，,]?')
_NOUN = r'[\w\-]{1,24}'
_LABEL = rf'(?P<owner>{_NOUN}?)(?:的|[那这][个只件台本支把张套])(?P<item>{_NOUN}?)'
_STORE = re.compile(rf'{_LABEL}(?:放在|收在|搁在|存放在|放进|摆在)(?P<place>.+)')
_ASK = re.compile(rf'(?:请问)?{_LABEL}(?:放|收|搁|存放|摆)?(?:在|到)?(?:哪里|哪儿|哪边|什么地方)(?:了|来着|呢|呀|啊)*[？?。！!]?')
_UNCERTAIN = re.compile(r'如果|也许|可能|好像|应该|建议|准备|打算|计划|没有|以前|原来|说是|不是|分别|对比|[？?“”「」]')
_CHANGE = re.compile(r'搬|挪|移动|改放|改在|移到|换到|换了|拿走|带走|取走|还给|丢了|不在|放错|记错|搞错|其实在|现在在|重新放|放在|放到|收进|收在|放回|送回|落在|装进|搁在|摆在|存放')


class OwnedLocations:
    def __init__(self):
        self.items = defaultdict(list)

    def add(self, row):
        for chunk in _PART.finditer(row['user']):
            body = chunk[0].strip().rstrip('，,。；;！!')
            fact = _STORE.fullmatch(body)
            if fact and not _UNCERTAIN.search(body) and not _UNCERTAIN.search(fact['owner']):
                self.items[fact['item']].append((row['turn'], fact['owner'], chunk.start(), chunk.end(), fact['place']))

    def find(self, question, rows, allowed, cutoff):
        ask = _ASK.fullmatch(question.strip())
        if not ask or _UNCERTAIN.search(ask['owner']) or _UNCERTAIN.search(ask['item']):
            return ()
        records = [r for r in self.items.get(ask['item'], ()) if r[0] <= cutoff and r[0] in allowed]
        own = [r for r in records if r[1] == ask['owner']]
        if not own or len({r[1] for r in records}) < 2 or len({r[4] for r in own}) != 1:
            return ()
        n, _, a, b, _ = own[-1]
        if cutoff - n > 64:
            return ()
        # A later ambiguous move can invalidate a placement even when the owner
        # is elided. Fall back to regular history so the reader sees both sources.
        known = {(r[0], r[2], r[3]) for r in records}
        for number in range(n, cutoff + 1):
            if number not in allowed:
                continue
            for chunk in _PART.finditer(rows[number - 1]['user']):
                if number == n and chunk.start() < b or (number, chunk.start(), chunk.end()) in known:
                    continue
                if _CHANGE.search(chunk[0]) and (ask['item'] in chunk[0] or re.search(r'它|那[个只件台本]|这[个只件台本]|挪|搬|移|其实|放错|记错', chunk[0])):
                    return ()
        return [(n, 'user', a, b)]

    def rewind(self, cutoff):
        for item in list(self.items):
            rows = [r for r in self.items[item] if r[0] <= cutoff]
            if rows:
                self.items[item] = rows
            else:
                del self.items[item]

