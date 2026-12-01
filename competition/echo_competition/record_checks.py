"""Link an explicitly disputed written record to a prior statement about the same item."""
from collections import defaultdict
from dataclasses import dataclass
import re

from .lexical_index import content_anchors

_SENTENCE = re.compile(r'[^。！？!?\n]+[。！？!?]?')
_DONE = re.compile(r'(?:已经|现已|早已|都已|确认已|确实已|已)(?:经)?(?:经手人)?(?:归还|退还|交回|交还|交齐|交清|付清|缴清|结清|签收|取回|审批通过|验收)')
_OPEN = re.compile(r'(?:未|没有|还没|尚未|待)(?:归还|退还|交回|交还|还清|还|缴清|交清|结清|结算|支付|缴费|签收|到件|验收|审批)')
_RECORD = re.compile(r'清册|清单|登记|台账|账单|单子|回执|记录|系统|收据|单据|明细|表格|交接表')
_DISPUTE = re.compile(r'对不上|不一致|不吻合|矛盾|不符|两种说法|说法不同')
_UNCERTAIN = re.compile(r'没底|不确定|对不上|对不对|不一致|到底|矛盾|没弄清|说不清|搞不清|不清楚|核对|有出入')
_ADMIN = re.compile(r'交接|手续|登记|交回|归还|交清|付清|结清|缴费|账单|审批|签收|验收|清单|系统|回执')
_SKIP = re.compile(r'[?？]|猜测|也许|如果|要是|可能已经|不确定是否|没说|从没说|没有说')
_SUFFIX = re.compile(r'钥匙|尾款|押金|租金|账款|账单|合同|申请|证件|证书|包裹|设备|票据|报告|材料|工单|[卡证费票款]')
_NO_KEY = re.compile(r'我|你|他|她|它|这个|那个|那把|这把|这张|那张|那笔|这笔|是否|记得|已经|显示|手里')
_GENERIC = {'当时','有点','什么','到底','我说','那边','回来','不确定','时候','后来','没事','处理','情况','弄清','这件','之前'}


def item_names(sentence, status):
    names = set()
    for suffix in _SUFFIX.finditer(sentence):
        if abs(suffix.end()-status.start()) > 25:
            continue
        for width in (3,4,5):
            start = suffix.end()-width
            if start < 0 or start >= suffix.start():
                continue
            name = sentence[start:suffix.end()]
            if re.fullmatch(r'[\u4e00-\u9fff]+', name) and not _NO_KEY.search(name):
                names.add(name)
    return frozenset(names)


@dataclass(frozen=True)
class Statement:
    turn: int
    start: int
    end: int
    text: str
    done: bool
    names: frozenset


class RecordChecks:
    def __init__(self):
        self.by_item = defaultdict(list)
        self.by_turn = defaultdict(list)
        self.history = []

    def add(self, turn, text):
        if not (_DONE.search(text) or _OPEN.search(text)):
            return
        for span in _SENTENCE.finditer(text):
            sentence = span[0]
            if len(sentence)>180 or _SKIP.search(sentence):
                continue
            done, pending = _DONE.search(sentence), _OPEN.search(sentence)
            if bool(done) == bool(pending):
                continue
            if pending and not (_RECORD.search(sentence) and _DISPUTE.search(sentence)):
                continue
            names = item_names(sentence, done or pending)
            if not names:
                continue
            row = Statement(turn, span.start(), span.end(), sentence, bool(done), names)
            self.history.append(row)
            self.by_turn[turn].append(row)
            for name in names:
                self.by_item[name].append(row)

    def rewind(self, cutoff):
        while self.history and self.history[-1].turn > cutoff:
            row = self.history.pop()
            self.by_turn[row.turn].pop()
            if not self.by_turn[row.turn]:
                del self.by_turn[row.turn]
            for name in row.names:
                self.by_item[name].pop()
                if not self.by_item[name]:
                    del self.by_item[name]

    def pair(self, question, blocks, allowed, cutoff):
        if not (_UNCERTAIN.search(question) and _ADMIN.search(question)):
            return ()
        terms = content_anchors(question)-_GENERIC
        pairs = set()
        for block in blocks:
            if block.role != 'user':
                continue
            for witness in self.by_turn.get(block.turn, ()):
                if witness.start >= block.end or witness.end <= block.start:
                    continue
                for name in witness.names:
                    visible = [r for r in self.by_item[name] if r.turn <= cutoff and r.turn in allowed]
                    if len(visible)<2 or visible[-1].done:
                        continue
                    report = visible[-1]
                    earlier = next((r for r in reversed(visible[:-1]) if r.done), None)
                    if not earlier or earlier.turn >= report.turn or witness not in (earlier,report):
                        continue
                    if name not in question and not terms.intersection(content_anchors(earlier.text)):
                        continue
                    pairs.add((earlier, report))
                    if len(pairs)>1:
                        return ()
        return next(iter(pairs), ())

