"""Small user-authored memory spans, with separate admission for writes and reads."""
from __future__ import annotations

from datetime import datetime
import math
import re

from .hybrid import DenseMemory, _ceiling, _error_kind
from .lexical_index import content_anchors
from .personal_constraints import family_mentions


_SENTENCE = re.compile(r'[^。！？!?；;\n]+[。！？!?；;]?')
_STRONG = re.compile(r'过敏|医嘱|禁忌|乳糖不耐|忌口|不能吃|不吃辣|生日(?:是|在)|出生(?:在|于)|'
                     r'记住|记一下|记下来|帮我记|提醒我|到时候提醒|别忘了提醒|说好|约定|答应|'
                     r'已经(?:改期|取消|办完|交齐)|更正一下|改成了|换成了|搬到了|'
                     r'最喜欢|最爱吃|特别喜欢|不喜欢吃|千万别|一直习惯|每(?:周|个月|星期).{1,12}(?:去|交|要|会)')
_STABLE = re.compile(r'(?:收|放|存|藏|寄存)(?:在|进|到).{1,18}(?:箱|架|柜|袋|室|层|格|盒|处)|'
                     r'(?:小名|外号|全名|昵称)(?:是|叫)|(?:喜欢|习惯|偏爱|爱吃|不碰|讨厌).{1,18}')
_HYPOTHESIS = re.compile(r'假如|假设|猜猜|听说也许|要是|会不会|是不是|[？?]')
_RECALL = re.compile(r'还记得|之前|上次|原来|以前|当时|曾经|记不清|想不起|后来|有没有说|说过|还是不是')
_VECTOR_QUERY = re.compile(r'挑|买点|买什么|选哪|选个|怎么选|适合|推荐|点什么|吃什么|要注意|注意什么|'
                           r'送什么|准备什么|带什么|有什么建议|喜欢|忌口|过敏|偏好|要避开|'
                           r'有没有印象|想不起|记不清|还记得|提过|说过|来着|之前.*(?:怎么|什么)|'
                           r'饭菜|菜谱|做点什么|研究.*菜|想给.{1,16}(?:做|买|挑|准备)')
_CAUTION = re.compile(r'什么时候|几号|哪天|提前|到期|截止|过期|取消|改期|改到|是否.*完成|做完|看完|'
                      r'付过|付没|交过|有没有还|已经还|如果|假设|要是说|是不是.*(?:记错|说错)|'
                      r'《[^》]{1,60}》|(?:放|藏|收)在哪|哪个柜|几次|多少次')
_CURRENT = re.compile(r'(?:刚刚|刚才|现在|已经|终于|今天|这次).{0,14}(?:办完|换好|交完|修好|送到|付清|办好|取消了|搬完|'
                      r'还清|交清|结束了|完成了|买到了|拿到了)|(?:换好|修好|缴清|付清|还清|处理完|办妥)了')
_QUESTION = re.compile(r'[？?]|还记得|提醒|明天|下次|是不是|不是|以为|好像|不确定|未必|有没有|怎么样|怎么|什么时候|何时|为什么|'
                       r'帮我|建议|之前|上次|原先|还没|还要|打算|如果|要是|假如|可能|听说|据说|希望|并没|没有|没能|没换|没修')
_ACK = re.compile(r'[\s，。！？!？?~～…、,.]*(?:(?:哈+|嗯+|哦+|谢谢(?:你)?|收到|好[的呀啊哒]?|知道啦|行啊|真有意思)'
                  r'[\s，。！？!？?~～…、,.]*)+')
_FOLLOW = re.compile(r'^(?:那(?:我|要|接|你|他|她|它)|然后呢|接着|继续|你起个头|帮我挑|我该怎么回|我想.{0,5}(?:露一手|试试)|'
                     r'我手头|现在手头|冰箱里|我先准备|具体呢|还有呢|他那边|她那边|它呢|顺着刚才)')
_SAME = re.compile(r'这(?:笔|件|项|份|张|次|个费用|个安排)|那(?:笔|件|项|份)|上述|届时|这事|金额|最晚|截止')
_MONEY = re.compile(r'(?:\d[\d,.，]*|[一二两三四五六七八九十百千万]+)\s*(?:元|块钱|块|万块)')
_ACTION = re.compile(r'费|租金|押金|账单|尾款|缴纳|续租|预约|取件|报名|提交')
_CLOSED = re.compile(r'取消|作废|不用|别再|改期|不交|已经|付了|上个月|上周|以前|上次')
_LIGHT = re.compile(r'(?:我)?(?:今天|这会儿|这才)?(?:刚(?:刚)?忙完(?:手上|手头|今天)?(?:的事|的活|工作)?|刚收工|刚下班|刚起床)[啦了呀啊]*'
                    r'(?:[，, ]*(?:终于|总算|现在)?(?:能|可以)?(?:歇|坐|休息|喘口气|放松)(?:一会儿?|一下|口气|会儿)?[啦了呀啊]*)?[。！!～~\s]*')
_FIRM = re.compile(r'(?:我得|我需要|我必须|我要|提醒我|记得|别忘了).{0,12}(?:缴|交|归还|取件|拿药|还书|提交|续租|还款)')

_ASK_STORAGE = re.compile(r'(?:存放|放|收|搁|存|摆)(?:到|在|进)?(?:哪|什么地方)')
_STORAGE = re.compile(r'放[在到进回]|收[在到进好]|搁[在到]|挪[到去]|移到|存放|寄存')
_ASK_DRINK = re.compile(r'饮品|饮料|哪种奶|喝哪[种个]|喝什么')
_DRINK = re.compile(r'喝|饮|奶|茶|咖啡|酒|果汁|汽水|豆浆|汤|水')


def entity_consistent(question, evidence):
    """Check explicit activity and object constraints before admitting a lone vector match."""
    if _ASK_DRINK.search(question) and not _DRINK.search(evidence):
        return not (_STORAGE.search(evidence) or re.search(r'爱吃|喜欢吃|维修|安装', evidence))
    ask = _ASK_STORAGE.search(question)
    if ask and _STORAGE.search(evidence):
        from .word_search import dictionary, terms
        subject = re.sub(r'(?:原先|之前|原来|现在|当时|后来|最后|刚才|以前|到底|是)+$', '', question[:ask.start()])
        lexicon, _ = dictionary()
        nouns = [word for word in terms(subject) if len(word) >= 2 and lexicon.get(word, (0, ''))[1].startswith('n')]
        if nouns:
            return max(nouns, key=subject.rfind) in evidence
    return True



def light_opening(question):
    return bool(_LIGHT.fullmatch(question.strip()))


def firm_action(quote):
    return bool(_FIRM.search(quote) and not _CLOSED.search(quote) and not _HYPOTHESIS.search(quote)
                and not re.search(r'如果|除非|可能|或许|也许|未必|说不准', quote))


def current_only(question):
    return bool(_CURRENT.search(question) and not _QUESTION.search(question))


def acknowledgement(question):
    return bool(_ACK.fullmatch(question.strip()))


def wants_supplement(question):
    return bool(_VECTOR_QUERY.search(question) and not _CAUTION.search(question))


def followup_context(question, now, turns, cutoff, allowed):
    if not _FOLLOW.search(question.strip()) or not cutoff or cutoff not in allowed:
        return ''
    row = turns[cutoff - 1]
    try:
        gap = (datetime.fromisoformat(str(now)) - datetime.fromisoformat(row['time'])).total_seconds()
    except (ValueError, TypeError):
        return ''
    previous = row['user'].strip()
    if not 0 <= gap <= 4 * 3600 or not 4 <= len(previous) <= 220 or previous == question:
        return ''
    return previous


def complete_plan_span(text, start, end):
    """Join a dated reference to its immediately adjacent, explicitly linked payment or task."""
    quote = text[start:end]
    before = list(_SENTENCE.finditer(text, max(0, start - 120), start))
    if before and _SAME.search(quote):
        prev = before[-1]
        if (prev.end() <= start and not text[prev.end():start].strip() and _ACTION.search(prev[0])
                and not _CLOSED.search(prev[0]) and not _HYPOTHESIS.search(prev[0])
                and not re.search(r'明[天早晚]|下周|昨天|另(?:外|一)|另一|但是', prev[0])
                and (prev.start() == 0 or text[prev.start()-1] in '。！？!?；;\n')):
            start = prev.start()
    after = _SENTENCE.search(text, end)
    if (after and (_ACTION.search(quote) or _SAME.search(quote)) and after.end()-end <= 112
            and not text[end:after.start()].strip()
            and re.match(r'\s*(?:金额|这笔(?:钱|款)|一共|总共|共计)', after[0])
            and not re.search(r'另(?:外|一)|上周|明[天早晚]|下周|但是', after[0])):
        if _MONEY.search(after[0]) and not _CLOSED.search(after[0]) and not _HYPOTHESIS.search(after[0]):
            end = after.end()
    return start, end


class SelectiveMemory(DenseMemory):
    """A source can nominate one short verbatim span. Dense matches never rerank lexical evidence."""
    representation = 'user-fact-span/v1'

    def __init__(self, gateway, cfg, cache_path=None):
        super().__init__(gateway, cfg, cache_path)
        self.spans = {}

    def document_inputs(self, docs, ids):
        best = None
        for i in ids:
            doc = docs[i]
            if doc['role'] != 'user':
                continue
            for part in _SENTENCE.finditer(doc['text']):
                text = part[0].strip()
                if not 5 <= len(text) <= 124 or _HYPOTHESIS.search(text):
                    continue
                strong = _STRONG.search(text)
                if not strong and not _STABLE.search(text):
                    continue
                if (part.start() == 0 and doc['start'] or
                        part.end() == len(doc['text']) and len(doc['text']) == self.cfg.chunk_chars
                        and part[0][-1] not in '。！？!?；;'):
                    continue
                # Prefer an explicit statement, then its earliest original occurrence.
                start = doc['start'] + part.start() + len(part[0]) - len(part[0].lstrip())
                key = (bool(strong), -start)
                if best is None or key > best[0]:
                    best = (key, i, start, text)
        if best:
            _, i, start, text = best
            self.spans[i] = (start, start + len(text))
            yield i, text

    def supplement(self, question, docs, allowed, cutoff):
        if not wants_supplement(question):
            return [], dict(enabled=True, dense_candidates=0, query_status='lexical_sufficient',
                            ingest_error=self.last_ingest_error, rerank_status='not_applied')
        visible = [i for i in self.vectors if i in self.spans and docs[i]['turn'] in allowed
                   and docs[i]['available_at'] <= cutoff]
        meta = dict(enabled=True, covered_documents=len(visible), dense_candidates=0, query_status='no_coverage',
                    ingest_error=self.last_ingest_error, rerank_status='not_applied')
        if not visible:
            return [], meta
        try:
            query = self._embed([question[:280]], 'retrieve')[0]
            dot = getattr(math, 'sumprod', None)
            if dot is None:  # Python 3.10 and 3.11 hosts.
                scores = [sum(x*y for x, y in zip(query, self.vectors[i])) for i in visible]
            else:
                scores = [dot(query, self.vectors[i]) for i in visible]
        except Exception as exc:
            if _ceiling(exc):
                raise
            meta['query_status'] = 'fallback:' + _error_kind(exc)
            return [], meta
        terms = content_anchors(question)
        family = family_mentions(question)
        ranked = sorted(zip(scores, visible), key=lambda t: (-t[0], t[1]))
        nominations = []
        for rank, (score, i) in enumerate(ranked[:3]):
            next_score = ranked[rank+1][0] if rank+1 < len(ranked) else 0
            separated = (rank == 0 and score >= .50 and score - next_score >= .045)
            if score < self.cfg.dense_min_similarity and not separated:
                break
            d = docs[i]
            a,b = self.spans[i]
            evidence = d['text'][a - d['start']:b - d['start']]
            if family and family_mentions(evidence) != family:
                continue
            if separated and not entity_consistent(question, evidence):
                continue
            overlap = terms.intersection(content_anchors(evidence))
            if overlap or separated:
                nominations.append((i,a,b))
        meta.update(query_status='ok', dense_candidates=len(nominations))
        return nominations, meta

    def truncate(self, size):
        super().truncate(size)
        self.spans = {i:v for i,v in self.spans.items() if i < size}

