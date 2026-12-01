"""Find independently attributable accounts of a changing personal habit or service."""
import re
from bisect import bisect_right
from collections import Counter, defaultdict

from .word_search import terms


_PRACTICE_QUESTION = re.compile(
    r'彻底.{0,14}[了吗没]|到底.{0,16}(?:戒|停|还用|还在|还喝|还吃|还做)|'
    r'(?:戒|停).{0,12}(?:没有|了没|了吗|没[戒停])|(?:还[用吃喝做]|还在).{0,14}吗')
_SERVICE_QUESTION = re.compile(r'开不开|开没开|关没关|营不营业|能不能进|(?:营业|开放|开门|闭馆|停业).{0,8}(?:吗|没有|来着|到底)')
_OWN_CHOICE = re.compile(r'我(?:自己)?(?:现在|眼下|这会儿)?(?:正在|正|在|还在|有点)?'
                         r'(?:犹豫|纠结|考虑)(?:着)?(?:要不要|该不该|还要不要|是否)')
_OTHER_BENEFICIARY = re.compile(r'(?:替|帮|给)(?:同事|邻居|朋友|家人|别人|对方|孩子|[他她爸妈爷奶])|送人')
_OBSERVED = re.compile(r'(?:看见|看到|听见|听说|听到|转述|据说)|[“「『"]')
_NO_LOOKBACK = re.compile(r'别(?:再)?(?:翻|提|聊|回顾)(?:以前|旧事|过去)|不用(?:再)?提以前')
_PROPOSAL = re.compile(r'如果|假如|也许|要是|可能|大概|说不定|打个比方|还没定|不确定|估计|猜|[？?]')
_THIRD_PARTY = re.compile(r'我(?:的)?(?:家人|同事|朋友|师[弟兄姐傅父]|[爸妈哥姐弟妹叔姨舅爷奶])|'
                         r'听.{0,10}说|(?:跟|和|对)我说|[他她]还|[他她]说')
_RULE = re.compile(r'不再|再也不|以后不|从此不|彻底停|彻底戒|已经戒|戒掉|戒了|停用|停掉|一[口次滴点份杯][也都]?不[碰吃喝买用]')
_PRACTICE = re.compile(r'仍(?:会|然|在)|照旧|依然|还(?:是会|是有|是要|会|在|是.{0,7}(?:一[次杯份块张]|用|吃|喝))|'
                       r'每(?:天|逢|次|周|晚|个工作日).{0,14}(?:用|吃|喝|做|去|带|留|买|泡)|'
                       r'(?:我(?:又|还是|照例)|今[早晚天]|昨天).{0,16}(?:泡|点|买|用|吃|喝|带|做|去)了')
_NEGATIVE_PRACTICE = re.compile(r'不(?:会|再|用|吃|喝|做|去)|没(?:再|有)|还没')
_PERSON = re.compile(r'([\u3400-\u9fff]{1,6}?)(?:跟我说|告诉我|提到|说|讲)')
_OPEN = re.compile(r'照常(?:开|营业|接待)|正常(?:开|营业|接待)|开着|仍在营业|开门(?:营业|迎客)|对外开放')
_CLOSED = re.compile(r'闭馆|停业|停诊|歇业|歇息|不(?:开门|开放|营业|接待)|休息|关门(?:了|停业)')
_WEEKDAY = re.compile(r'(?:星期|礼拜|周)([一二三四五六日天末])')
_SENTENCE = re.compile(r'[^。！？!?\n；;]+[。！？!?；;]?')
_INTRO = re.compile(r'说[起回到]|提[起到]|至于|关于|(?:那|这)(?:件)?事')
_ELLIPSIS = re.compile(r'(?:还是|照例|老样子|又|照旧).{0,14}(?:一[份杯次口滴盒包件圈]|[用吃喝买做]了)')
_NEW_TOPIC = re.compile(r'另外|说别的|说另一|换个话题|顺便说|还有一件')
_BOILER = re.compile(r'星期.|礼拜.|周[一二三四五六日天末]|所以|到底|彻底|以前|之前|现在|目前|还是|'
                     r'是不是|到底算|这算|有没有|没有|正常|一直|到底是|怎么|是否|真的|来着|记得|我想问|我记得|'
                     r'开不开|营不营业|营业|开放|开门|闭馆|停业|戒掉|停用|戒了|停了|还在|还用')


def _topic(text):
    cleaned = _BOILER.sub(' ', text)
    names = {word for word, weight in terms(cleaned).items() if len(word) >= 2 and weight >= 1.05}
    for hit in re.finditer(r'(?:我这|我那)(?:个|项|种)?([\u3400-\u9fff]{2,10})(?=\s|[，,。？！]|$)',cleaned):
        names.add(hit[1])
    for part in re.findall(r'[\u3400-\u9fffA-Za-z0-9]{3,}', cleaned):
        names.update(part[i:i+3] for i in range(len(part)-2))
    return names


def _personal(statement, *, self_named=False):
    if (not self_named and '我' not in statement) or _THIRD_PARTY.search(statement):
        return None
    reporter=_PERSON.search(statement)
    if reporter and not reporter[1].endswith('我'):
        return None
    if _RULE.search(statement):
        return 'rule'
    if _PRACTICE.search(statement) and not _NEGATIVE_PRACTICE.search(statement):
        return 'practice'
    return None


def _service(statement):
    speaker = _PERSON.search(statement)
    if not speaker:
        return None
    body = statement[speaker.end():]
    opened, closed = bool(_OPEN.search(body)), bool(_CLOSED.search(body))
    if opened == closed:
        return None
    days = frozenset('日' if d == '天' else d for d in _WEEKDAY.findall(body))
    return ('open' if opened else 'closed',speaker[1],days)


def paired_accounts(question, recent, history, index, allowed, cutoff, permits):
    """Only bind statements about an object which is actually present in both quotes."""
    personal = bool(_PRACTICE_QUESTION.search(question))
    choice = None
    if not personal and not (_OTHER_BENEFICIARY.search(question) or _NO_LOOKBACK.search(question) or _OBSERVED.search(question)):
        choice = next((m.group() for m in _SENTENCE.finditer(question) if _OWN_CHOICE.search(m.group())), None)
        personal = choice is not None
    if not personal and not _SERVICE_QUESTION.search(question):
        return None
    if personal and _THIRD_PARTY.search(question):
        return None
    topic = _topic(_OWN_CHOICE.sub(' ', choice) if choice else question)
    if not topic and recent:
        topic = _topic(recent)
    if not topic:
        return None
    visible_end = bisect_right(index.docs, cutoff, key=lambda doc: doc[0])
    matches = Counter()
    for word in topic:
        postings = index.postings.get(word, ())
        for doc in postings[:bisect_right(postings, visible_end-1)]:
            if index.docs[doc][0] in allowed:
                matches[doc] += 1
    entries = []
    for doc,score in matches.items():
        n,role,start,end = index.docs[doc][:4]
        if role != 'user':
            continue
        body = history[n-1][role]
        introduction=None
        for sentence in _SENTENCE.finditer(body, start, end):
            raw = sentence[0]
            shared = {word for word in topic if word in raw}
            prior=introduction
            introduction=None
            if _PROPOSAL.search(raw) or (choice and _OBSERVED.search(raw)):
                continue
            left=sentence.start()
            self_named=False
            if personal and shared and _INTRO.search(raw) and not _THIRD_PARTY.search(raw) and permits(n,role,*sentence.span()):
                introduction=(left,shared,'我' in raw)
            if not shared and personal and prior and _ELLIPSIS.search(raw) and not _NEW_TOPIC.search(raw):
                left,shared,self_named=prior
                if sentence.end()-left>275:
                    continue
            if not shared:
                continue
            value = _personal(raw,self_named=self_named) if personal else _service(raw)
            span = (n,role,left,sentence.end())
            if value and permits(*span):
                entries.append((span,value,shared,score))
    asked_days = {'日' if d == '天' else d for d in _WEEKDAY.findall(question)}
    latest = defaultdict(dict)
    for entry in sorted(entries, key=lambda value: value[0]):
        _, value, names, _ = entry
        for word in names:
            if personal:
                latest[word][value] = entry
            else:
                _, speaker, days = value
                if not asked_days or asked_days == days:
                    latest[word,days][speaker] = entry
    candidates = []
    for accounts in latest.values():
        if personal:
            if not {'rule','practice'} <= accounts.keys():
                continue
            left,right = accounts['rule'],accounts['practice']
            common = left[2] & right[2]
            if left[0][0] >= right[0][0] or any(latest[w]['rule'][0] > right[0] for w in common):
                continue
        else:
            # A new report from the same observer replaces their earlier position.
            statuses = {}
            for entry in accounts.values():
                status = entry[1][0]
                if status not in statuses or entry[0] > statuses[status][0]:
                    statuses[status] = entry
            if len(statuses) != 2:
                continue
            left,right = sorted(statuses.values(),key=lambda row:row[0])
            common = left[2] & right[2]
        candidates.append((max(map(len,common)),len(common),right[0],left[3]+right[3],left[0],right[0]))
    if not candidates:
        return None
    *_, first, second = max(candidates)
    return ('practice' if personal else 'reported'), [first, second]
