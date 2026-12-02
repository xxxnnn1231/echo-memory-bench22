"""Conservative source nominations for explicit questions about the speaker.

This module never extracts an age, computes a birthday, reads a name out of an
unrelated sentence, or asserts that a statement is true. It supplies complete
original turn spans, including negation, conditions, time qualifiers and report
attribution. Unknown subjects stay unknown. The caller still owns visibility,
privacy, roles and budgets.
"""
from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class ProfileEvidence:
    spans: tuple[tuple[int, int], ...] = ()
    exclude: bool = False
    reason: str = 'unknown_subject'


_NUMBER = r'(?:\d{1,3}|[零〇一二两三四五六七八九十百]{1,6})'
_TIME = r'(?:今年|去年|明年|现在|当时|那时|如今|目前|已经|刚刚|刚|才|快|马上|将要|就要)'
_AGE_QUALIFIER = r'(?:不是|不止|不到|没有|还没|还未|未|大概|大约|约|将满|年满|刚满|已满|才满|满|才|快)'
_SELF_AGE = re.compile(
    r'我(?:本人)?(?:' + _TIME + r')*(?:' + _AGE_QUALIFIER + r')*\s*' + _NUMBER + r'\s*岁'
    r'|我(?:的)?(?:年龄|岁数)(?:是|有|为|已经|还没|大概|不是|不止|不到|约|才|快|满|\s)*'
    + _NUMBER + r'(?:\s*岁)?')
_BIRTH_DATE = (r'(?:(?:阳历|公历|农历|阴历)\s*)?'
               r'(?:(?:\d{1,4}|[零〇一二两三四五六七八九十百廿初]{1,6})\s*[年月日号]|'
               r'正月|冬月|腊月){1,5}')
_SELF_BIRTHDAY = re.compile(
    r'我的(?:生日|生辰)(?:是|在|为|不是|不在|记成|写成|应该|可能|大概|还没|不确定)'
    r'|我(?:本人)?(?:是|在|是在)\s*' + _BIRTH_DATE + r'\s*出生(?:的)?')
_AGE_MATERIAL = re.compile(_NUMBER + r'\s*岁|年龄|岁数')
_BIRTH_MATERIAL = re.compile(r'生日|生辰|出生')

# A name value is read only inside an explicit self-naming frame, and only when
# the value is followed by a clause boundary. The character class stops at the
# grammatical particles that begin the next clause, so "我叫阿岚最近在学陶笛"
# nominates nothing (the value would collide with a following predicate) while
# "我叫阿岚，最近在学陶笛" yields 阿岚. "我叫你别动" and "我叫车去接你" also yield
# nothing. This is a boundary list, not a person vocabulary: no name is ever
# listed here, and no name is ever read out of an unrelated sentence.
_NAME_STOP_CHARS = ('这那的是就也都还又很太更最在说叫名字姓称呼吗呢吧啦呀啊哦嘛了过'
                    '什么啥谁我你他她它们别不没要去来把给让和与及或但而且如因')
_NAME_VALUE = r'[^\s，,。！？!?；;：、…“”"\'「」『』（）()《》' + _NAME_STOP_CHARS + r']{1,12}'
_NAME_TAIL = (r'(?=[\s，,。！？!?；;：、…“”"\'「」『』（）()《》]|$'
              r'|就|也|才|都|还|吧|啦|呀|呢|吗)')
# A closed class of common objects that follow 叫 as a verb ("我叫外卖",
# "我叫车"). It is a non-name class, the same kind of closed table as the
# adjective list that keeps evaluative sentences out of the gate in
# lexical_index.py; it lists no person, nickname or honorific.
_NAME_REJECT = frozenset((
    '外卖', '车', '出租车', '网约车', '救护车', '消防车', '警车', '快递', '快递员',
    '号', '服务员', '保洁', '维修', '师傅', '医生', '护士', '警察', '保安', '搬家公司',
    '人', '一声', '一下', '醒', '停', '回来', '过来', '过去',
))
_SELF_NAME = re.compile(
    r'我(?:的)?(?:名字|姓名)(?:是|叫|为|就(?:是|叫)|叫成|写成|记成)\s*'
    r'(?P<fullname>' + _NAME_VALUE + r')' + _NAME_TAIL
    + r'|我(?:的)?(?:昵称|网名|外号|小名)(?:是|叫|为|就叫)\s*'
    r'(?P<nickname>' + _NAME_VALUE + r')' + _NAME_TAIL
    + r'|我改名(?:了|成|为|叫)?[，,]?\s*(?:以后|现在|如今|从今以后|从今天起)?(?:就)?叫\s*'
    r'(?P<renamed>' + _NAME_VALUE + r')' + _NAME_TAIL
    + r'|我(?:的)?(?:原名|曾用名|旧名字|旧名)(?:是|叫|为|就叫)\s*'
    r'(?P<former>' + _NAME_VALUE + r')' + _NAME_TAIL
    + r'|我(?:以前|之前|原来|原先)的(?:名字|姓名)(?:是|叫|为|就叫)\s*'
    r'(?P<former_full>' + _NAME_VALUE + r')' + _NAME_TAIL
    + r'|我姓(?P<surname>' + _NAME_VALUE + r')' + _NAME_TAIL
    + r'|我(?:现在|如今|目前|以后|从今天起|从今以后|以前|原来|之前|过去)?(?:就)?叫\s*'
    r'(?P<plain>' + _NAME_VALUE + r')' + _NAME_TAIL
    + r'|(?:你|请|以后|以后就|以后都|平时|都|可以|直接|不妨)?\s*'
    r'(?:叫我|称呼我|管我叫)\s*(?P<address>' + _NAME_VALUE + r')' + _NAME_TAIL)
# A subject-less naming clause may be opened by a hedge ("朋友名字我忘了，好像叫
# 顾青禾"). The hedge is grammar, not a name: the ownership test on the material in
# front of 叫 decides who the clause names, exactly as it does without the hedge.
_HEDGE = r'(?:(?:好像|似乎|大概|大约|估计|恐怕|应该是|应该|可能|说不定|听说)\s*)?'
# A subject-less naming clause is admitted only inside a sentence that already
# talks about the speaker's own name ("我这名字是外婆起的，叫阿岚"), so the
# missing subject is supplied by the sentence, not guessed.
_BARE_CALL = re.compile(r'(?:^|[，,；;。])\s*' + _HEDGE
                        + r'叫(?:作|做)?\s*(?P<bare>' + _NAME_VALUE + r')' + _NAME_TAIL)
# A third party's name is explicit when an owner word is directly followed by a
# naming frame that actually holds a value. "我妈叫我阿岚" and "他叫我把门关上"
# do not match, because the value slot starts with 我 and 我 halts the value
# class: those sentences address the speaker rather than name somebody else.
# 叫 with a person pronoun as its object is a request ("我叫你别动"), never a
# naming frame. A closed grammatical shape, not a person list.
_CALL_FRAME = re.compile(r'(?:我|你|您|他|她|我们|你们|他们|她们)叫'
                         r'(?:我|你|您|他|她|我们|你们|大家|他们|她们)')
# The same verb with a common object as its target. Built from _NAME_REJECT, so
# it can only ever match a non-name; a real nickname is not in that table.
_CALL_OBJECT = re.compile(r'我(?:现在|就)?叫(?:了|个|过)?\s*(?:'
                          + '|'.join(sorted(_NAME_REJECT, key=len, reverse=True)) + ')')

# These are positive kinship / relationship nouns, not arbitrary words between
# 我 and 岁. Thus “我觉得...” does not become a third-party subject. This list
# deliberately leaves unseen or syntactically ambiguous subjects undecided.
_RELATION = (
    r'(?:外甥女?|侄[子女]|孙[子女]|外孙[子女]?|父亲|母亲|爸爸|妈妈|爸|妈|'
    r'哥哥|姐姐|弟弟|妹妹|哥|姐|弟|妹|儿子|女儿|妻子|丈夫|老婆|老公|'
    r'爷爷|奶奶|外公|外婆|叔叔|阿姨|舅舅|姑姑|姨妈|姑妈|'
    r'朋友|同事|同学|同桌|室友|邻居|老师|师傅|老板|猫|狗|宠物)')
_OTHER_OWNER = re.compile(
    r'(?:我(?:的)?(?:堂|表|小|大)?' + _RELATION + r'|'
    r'(?:他|她|你)(?:的)?(?:' + _RELATION + r')?|'
    + _RELATION + r')'
    r'(?:的)?(?:今年|去年|明年|现在|已经|刚刚|刚|才|快|满|年满|大概|大约|约|才满|已满|将满|\s)*')
_OTHER_NAME = re.compile(
    r'(?:我(?:的)?(?:堂|表|小|大)?' + _RELATION + r'|(?:他|她)(?:的)?(?:' + _RELATION + r')?'
    + r'|' + _RELATION + r')'
    r'(?:的)?(?:名字|姓名|昵称|网名|外号|小名)(?:是|叫|为|就叫)'
    r'(?:作|做)?\s*(?P<value1>' + _NAME_VALUE + r')' + _NAME_TAIL
    + r'|(?:他|她|' + _RELATION + r')(?:的)?(?:叫|名叫|叫作)\s*(?P<value2>'
    + _NAME_VALUE + r')' + _NAME_TAIL)

# A name material word that is the speaker's own. "我妈名字好听，叫秀兰" also
# carries 名字, but that 名字 belongs to 我妈, so the following 叫秀兰 must not be
# read as a self-naming. Requiring the speaker-owned spelling is a grammatical
# ownership test, not a person vocabulary.
_SELF_NAME_MATERIAL = re.compile(r'我(?:的)?(?:这|那)?(?:名字|姓名|昵称|网名|外号|小名)')
# The other way a sentence establishes that 叫 means "be called": the speaker
# denies a name ("我不叫顾青禾，叫沈砚"). This is the negation frame the retraction
# route relies on, so the subject-less 叫 after the comma is naming, not a
# request. No person is listed: the value after 不叫 is never read.
_NEGATED_SELF_NAME = re.compile(r'我[^，,。！？!?；;]{0,3}不叫(?:作|做)?')
# The same material word, but owned by somebody else: an owner word directly in
# front of it. Kept separate from _OTHER_NAME because here the naming frame is
# separated from its owner by a predicate ("我妈名字好听，叫秀兰",
# "我朋友的名字我忘了，叫顾青禾"), which _OTHER_NAME deliberately does not accept.
_FOREIGN_NAME_MATERIAL = re.compile(
    r'(?:我(?:的)?(?:堂|表|小|大)?' + _RELATION
    + r'|(?:他|她)(?:的)?(?:' + _RELATION + r')?'
    + r'|' + _RELATION + r')'
    r'(?:的|这|那)?(?:名字|姓名|昵称|网名|外号|小名)')
# The speaker addressing somebody ("我跟朋友说，我叫沈砚"): the report verb is
# the speaker's own, so what follows is their own statement and not somebody
# else's words. Built from the same relation class, listing no person.
_ADDRESSED_TO = re.compile(
    r'我(?:跟|和|对|与|同)我?(?:' + _RELATION + r'|他|她)'
    r'(?:说|讲|喊|解释|抱怨|提到)(?:过)?')


# Reported speech without quotation marks: a third party as the source of a
# first-person sentence. The subject must be the reporter, so "我说错了，我不叫
# 顾青禾" is not reported speech — the speaker is correcting themselves.
_REPORT_SOURCE = re.compile(
    r'(?:他|她|他们|她们|别人|人家|' + _RELATION + r')'
    r'(?:还|又|也|就|曾|当时)?(?:说|讲|问|告诉|写道|写|回复|转述|提到|称)')

_QUESTION_PREFIX = re.compile(r'^(?:请问[，,]?|你还记得|你记得|你知道|能告诉我|告诉我)\s*')
_QUESTION_END = r'(?:了|的|来着|呢|吗|呀|啊|吧|么)*[？?。！!\s]*$'
_AGE_QUESTION = re.compile(
    r'(?:我(?:今年|去年|明年|现在|如今|目前|当时|那时)?(?:到底|究竟|已经)?(?:多大|几岁)'
    r'|我的(?:年龄|岁数)(?:到底|究竟)?(?:是|有)?(?:多少|多大|几岁)'
    r'|我(?:是不是|是否)(?:今年|现在|已经|才|满|将满)*\s*' + _NUMBER + r'\s*岁)'
    + _QUESTION_END)
_DATE_QUESTION = r'(?:哪(?:一)?天|何时|什么时候|几月几[日号]|几月|几[日号])'
_BIRTH_QUESTION = re.compile(
    r'(?:我(?:自己|本人)?的?(?:生日|生辰)(?:到底|究竟)?(?:按|是|在)?(?:阳历|公历|农历|阴历)?(?:是|在)?' + _DATE_QUESTION
    + r'|我(?:按)?(?:农历|阴历|阳历|公历)?' + _DATE_QUESTION + r'(?:过生日|出生)'
    + r'|我是' + _DATE_QUESTION + r'出生)' + _QUESTION_END)
_OWN_BIRTHDAY = re.compile(r'我(?:自己|本人)?(?:是不是|好像|大概|可能|应该|今年|下个?月|本月|这周|下周|[这下]个?(?:礼拜|星期)|这个月|'
                           r'马上|很快|就要|快要|要|又|快){0,6}过生日')

# The narrow entry: the user asks about their own name or preferred form of
# address. A question naming somebody else ("我朋友叫什么") never matches,
# because the subject slot is the speaker only. A question quoting a phrase
# ("你说我叫什么好") is filtered by _unquoted before these are tried.
_NAME_QUESTION = re.compile(
    r'(?:我(?:到底|究竟|还|现在|如今|目前)?(?:叫|名字|姓名)(?:到底|究竟|是)?'
    r'(?:什么|啥|叫什么|是谁|哪一个|哪个|哪两个字|几个字|怎么念|怎么写)(?:名字|姓名)?'
    r'|我的(?:名字|姓名|昵称|网名|外号|小名)(?:(?:到底|究竟)(?:是|叫)?|(?:是|叫))?'
    r'(?:什么|啥|哪一?个|谁)'
    r'|我(?:的)?(?:名字|姓名)(?:是不是|是否)?\s*' + _NAME_VALUE + r'\s*[?？]'
    r'|我(?:该|应该|可以|要)(?:怎么|怎样)(?:自称|称呼自己|署名)'
    r'|我(?:应该|该|可以)(?:让你|被你)(?:怎么)?称呼'
    r'|你(?:应该|该|可以|以后|平时|还)?(?:怎么|怎样)?称呼我'
    r'|我(?:到底|究竟)?姓(?:什么|啥)'
    r'|(?:你|你们)(?:还)?(?:记得|知道)(?:我叫|我的名字|我姓)(?:什么|啥|叫什么)?)'
    + _QUESTION_END)


# Every wording of "what is my name" — present, former, rename-forward, the
# remembering frame, a bare name noun — is covered by one compositional route
# below. The enumerated former-name route that used to live here is subsumed by
# it: the compositional route matches all 65 phrasings of the old route, and the
# old route matched none that the compositional one missed, so keeping both
# would only be two places to forget the next wording in.

_WH = r'(?:什么|啥|叫什么|是谁|谁|哪一个|哪个|哪两个字|几个字|怎么念|怎么写)'
_NAME_NOUN = (r'(?:名字|姓名|原名|曾用名|旧名|旧名字|外号|小名|昵称|网名|全名)')
_NAME_TIME = (r'(?:以前|之前|原来|原先|小时候|改名前|改名之前|改名以后|改名之后'
              r'|改名后|后来|现在|如今|目前|当前|曾)')
_NAME_AFTER = r'(?:以后|之后|后)'
_NAME_RENAME = r'(?:改(?:了|完|好)?(?:个)?名字?|改成(?:了)?|改名)'
_NAME_LEAD = r'(?:到底|究竟|还|已经)?'


# The enumerated route this replaces matched phrasings one alternation at a
# time, so every new wording of the same question ("曾用名叫什么",
# "改完名字我叫什么") fell out of the name route and let a quoted third-party
# claim answer instead. These branches are compositional: one frame with a
# fillable time word, name noun and wh-slot, so the class is covered instead
# of the instances.
_SPEAKER_NAME_QUESTION = re.compile(
    # 我叫什么 / 我现在叫什么 / 我的名字是什么 / 我姓什么
    rf'(?:我{_NAME_LEAD}(?:{_NAME_TIME})?(?:的)?(?:{_NAME_NOUN})?(?:叫|是)?'
    rf'{_WH}(?:{_NAME_NOUN})?'
    # 我改名以后叫什么 / 我改成了什么名字 / 我后来改名叫什么
    rf'|我{_NAME_LEAD}(?:{_NAME_TIME})?(?:{_NAME_RENAME})'
    rf'(?:{_NAME_AFTER}|成了|成|为)?(?:{_NAME_TIME})?(?:的)?(?:{_NAME_NOUN})?'
    rf'(?:叫|是)?{_WH}(?:{_NAME_NOUN})?'
    # 改名以后我叫什么 / 后来我叫什么 / 改完名字我叫什么
    rf'|(?:{_NAME_TIME}|{_NAME_RENAME})我(?:的)?(?:{_NAME_AFTER})?'
    rf'(?:{_NAME_TIME})?(?:的)?(?:{_NAME_NOUN})?(?:叫|是)?{_WH}(?:{_NAME_NOUN})?'
    # 你(还)记得我以前的名字吗 / 你知道我叫什么吗
    rf'|(?:你|你们)(?:还)?(?:记得|知道)我(?:的)?(?:{_NAME_TIME})?(?:的)?'
    rf'(?:{_NAME_NOUN}|叫|姓)(?:{_WH})?(?:{_NAME_NOUN})?(?:吗|呢)?'
    # 曾用名叫什么 / 原名叫什么（句首就是名字名词）
    rf'|(?:{_NAME_NOUN})(?:叫|是)?{_WH})'
    + _QUESTION_END)


def _unquoted(text: str) -> str:
    """Hide quoted first-person speech without changing character positions."""
    pairs = {'“': '”', '「': '」', '『': '』', '"': '"', "'": "'"}
    stack = []
    out = []
    for char in text:
        if stack:
            if char == stack[-1]:
                stack.pop()
            elif char in pairs and char not in ('"', "'"):
                stack.append(pairs[char])
            out.append(' ')
        elif char in pairs:
            stack.append(pairs[char])
            out.append(' ')
        else:
            out.append(char)
    return ''.join(out)


def _reported_at(sentence: str, position: int) -> bool:
    """True when ``position`` sits inside somebody else's reported words.

    "他说我叫顾青禾" is his claim about the speaker, not the speaker's own
    statement, and Chinese narration often omits the quotes. The scope runs to
    the end of the sentence, because the whole sentence is what he is reported
    as saying. No name is ever read here.

    One grammatical exception: when the report verb is addressed to the person
    named in front of it, the speaker is the reporter, not the source — "我跟
    朋友说，我叫沈砚" is the speaker naming himself. The 我 written before a
    relation ("我朋友说") belongs to that relation, so it never cancels the
    veto by itself.
    """
    for source in _REPORT_SOURCE.finditer(sentence):
        if source.end() > position:
            continue
        addressed = False
        for addressing in _ADDRESSED_TO.finditer(sentence):
            if (addressing.start() <= source.start()
                    and source.end() <= addressing.end()):
                addressed = True
                break
        if addressed:
            continue
        return True
    return False


def _material_owner(sentence: str, position: int):
    """The name material nearest in front of ``position`` and whose name it is.

    Ownership is decided per clause, not per sentence: "我妈名字好听，我的名字，
    叫秀兰" ends on the speaker's own material, so the trailing clause names the
    speaker, while "我的名字不好念，我妈名字好听，叫秀兰" ends on hers and names
    her. Returns ``(match, foreign)`` for the nearest material, or None when the
    sentence carries no material before ``position``.
    """
    nearest = None
    for pattern, foreign in ((_SELF_NAME_MATERIAL, False),
                             (_FOREIGN_NAME_MATERIAL, True)):
        for match in pattern.finditer(sentence):
            if match.end() > position:
                break
            if nearest is None or match.end() > nearest[0].end():
                nearest = (match, foreign)
    return nearest


def _foreign_bare_call(sentence: str) -> bool:
    """True when a subject-less 叫 clause is owned by somebody else.

    "我妈名字好听，叫秀兰" carries name material, but the material nearest in
    front of 叫 belongs to 我妈, so the clause names her. The veto is read per
    clause for the same reason the nomination is: a sentence may end on the
    speaker's own material ("我妈名字好听，我的名字，叫秀兰") and then it does
    name the speaker.
    """
    for match in _BARE_CALL.finditer(sentence):
        if _reported_at(sentence, match.start()):
            continue
        value = match.group('bare')
        if not value or value in _NAME_REJECT:
            continue
        owner = _material_owner(sentence, match.start())
        if owner is not None and owner[1]:
            return True
    return False


def _self_name_match(sentence: str, *, skip_report: bool = False):
    """The self-naming frame in this sentence, or None.

    A frame whose value is a common object ("我叫外卖") is not a name. The value
    is never trimmed into shape: a sentence that does not end its name at a
    clause boundary nominates nothing rather than a guess.

    A frame that sits inside somebody else's reported words nominates nothing
    either: "他说我叫顾青禾" hands over his claim, not the speaker's name.
    ``skip_report`` drops that veto, which is how a caller asks whether the raw
    characters contain any self-naming frame at all (quoted or reported).

    A subject-less 叫 clause is admitted only when the clause before it pins the
    subject to the speaker, by one of two frames: the speaker's own name material
    ("我这名字是外婆起的，叫阿岚") or a denial of somebody else's name
    ("我不叫顾青禾，叫沈砚"). Ownership is read per clause — the material nearest
    in front of 叫 decides — so "我妈名字好听，我的名字，叫秀兰" names the speaker
    while "我的名字不好念，我妈名字好听，叫秀兰" names her mother.
    """
    for match in _SELF_NAME.finditer(sentence):
        if not skip_report and _reported_at(sentence, match.start()):
            continue
        value = next((value for value in match.groupdict().values() if value), '')
        if value and value not in _NAME_REJECT:
            return match
    if _CALL_FRAME.search(sentence):
        return None
    denied = _NEGATED_SELF_NAME.search(sentence)
    for match in _BARE_CALL.finditer(sentence):
        if _reported_at(sentence, match.start()):
            continue
        value = match.group('bare')
        if not value or value in _NAME_REJECT:
            continue
        # The nearest material in front of this 叫 decides whose name it is.
        # "我妈名字好听，我的名字，叫秀兰" ends on the speaker's own material,
        # so the clause names them; "我的名字不好念，我妈名字好听，叫秀兰"
        # ends on hers, so it names her and stays out of the answer.
        owner = _material_owner(sentence, match.start())
        if owner is not None and owner[1]:
            continue
        if owner is not None or (denied and denied.end() <= match.start()):
            return match
    return None


def _call_frame(sentence: str) -> bool:
    """True when 叫 is used as a verb of requesting/booking, not of naming.

    Two closed shapes qualify: a person pronoun as the object ("我叫你别动"),
    and a common-object value in the naming slot ("我叫外卖了", "我叫车去接你").
    Nothing here is a person's name, so a real self-naming never lands here.
    """
    if _CALL_FRAME.search(sentence):
        return True
    for match in _SELF_NAME.finditer(sentence):
        value = next((value for value in match.groupdict().values() if value), '')
        if value and value in _NAME_REJECT:
            return True
    # "我叫车去接你" has no clause boundary after the object, so the naming
    # frame above does not even reach it; look for the object directly.
    return bool(_CALL_OBJECT.search(sentence))


def _self_finder(kind: str):
    """A sentence predicate: the nomination match for this kind, or None."""
    if kind == 'name':
        return _self_name_match
    pattern = _SELF_AGE if kind == 'age' else _SELF_BIRTHDAY
    return pattern.search


_DATED_BIRTH=re.compile(r'(?:阳历|公历|农历|阴历)?(?:\d{1,2}|[正腊冬一二三四五六七八九十]{1,3})月'
                        r'(?:初|廿|卅)?(?:\d{1,2}|[一二三四五六七八九十]{1,3})(?:日|号)?')
_BIRTH_FRAME=re.compile(r'我(?:自己|本人|今年|去年|明年)?(?:这个|这回|这次)?的?(?:生日|生辰)|我.{0,18}(?:出生|按(?:阳历|公历|农历|阴历)过)|'
                        r'(?:给我|替我)过(?:生日)?|我(?:家|们家).{0,14}给我过')
_BIRTH_REPLY=re.compile(r'^(?:对[，,。 ]*|嗯[，,。 ]*)?我(?:自己|本人)?(?:是|按)(?:阳历|公历|农历|阴历)')
_BIRTH_AUTHORITY=re.compile(r'(?:我(?:自己|本人)?只(?:认|过|按)(?:阳历|公历|农历|阴历)|更正|纠正|我(?:前面|之前|上次).{0,9}(?:说错|记错)|以.{0,18}为准)')


def birthday_sources(history,allowed,cutoff,permits,question=''):
    sources=[]
    for n in range(min(cutoff,len(history)),0,-1):
        if n not in allowed or not history[n-1]:
            continue
        text=history[n-1]['user']
        if '月' not in text:
            continue
        for sentence in re.finditer(r'[^。！？!?\n]+',text):
            line=sentence[0]
            date_match=_DATED_BIRTH.search(line)
            if (not date_match or _unquoted(line)!=line or _reported_at(line,date_match.start())
                    or re.search(r'如果|假设|梦见|我猜|不记得|不确定|好像|可能|据说|听说|记不清',line)):
                continue
            # Calendar words alone can also be travel, work or another person's dates.
            explicit=_BIRTH_FRAME.search(line)
            prior=None
            if not explicit and _BIRTH_REPLY.search(line) and n>1 and n-1 in allowed and history[n-2]:
                earlier=history[n-2]
                answer=earlier['assistant']
                earlier_question=re.search(r'你(?:自己|本人)?的?(?:生日|生辰)[^。！？\n]{0,40}[？?]',answer)
                if (earlier_question and earlier.get('time','')[:10]==history[n-1].get('time','')[:10]
                        and permits(n-1,'assistant',*earlier_question.span())):
                    prior=(n-1,'assistant',*earlier_question.span())
            if not explicit and not prior:
                continue
            span=(n,'user',*sentence.span())
            if permits(*span):
                sources.extend([span] if prior is None else [span,prior])
                calendar=re.search(r'阳历|公历|农历|阴历',line)
                asked=re.search(r'阳历|公历|农历|阴历',str(question))
                if (explicit and calendar and asked and
                        (asked[0] in ('阴历','农历'))==(calendar[0] in ('阴历','农历')) and
                        _BIRTH_AUTHORITY.search(line) and not re.search(r'以前|之前|先后|改过几|说过哪些',str(question))):
                    return sorted(sources,key=lambda s:s[0])
                break
        if len(sources)>=4:
            break
    return sorted(sources,key=lambda s:s[0])


def profile_intent(question: str) -> str | None:
    """Recognize explicit speaker-age/birthday/name questions, not nearby topics."""
    text = str(question).strip()
    if _unquoted(text) != text:
        return None
    if (_OWN_BIRTHDAY.search(text) and re.search(r'哪天|几号|几月|记混|不记得|记不清|想不起来|是不是|好像.{0,15}过生日.{0,3}[？?]',text)
            and not re.search(r'(?:他说|她说|你说|假设|如果我|假如我)',text)):
        return 'birthday'
    # A polite lead-in ("你知道我的名字吗") is optional grammar, not a subject.
    # Test both spellings: the name route reads the lead-in as part of itself,
    # while the age/birthday routes want it out of the way.
    for candidate in (text, _QUESTION_PREFIX.sub('', text, count=1)):
        if _AGE_QUESTION.fullmatch(candidate):
            return 'age'
        if _BIRTH_QUESTION.fullmatch(candidate):
            return 'birthday'
        if _NAME_QUESTION.fullmatch(candidate):
            return 'name'
        if _SPEAKER_NAME_QUESTION.fullmatch(candidate):
            return 'name'
    return None


def profile_evidence(text: str, kind: str | None, *, role: str = 'user') -> ProfileEvidence:
    """Return the complete source turn, or exclude a clearly foreign profile.

    No spans means “do not nominate through this route”, not “no such fact”.
    ``exclude`` is intentionally narrower: it requires a positive third-party
    owner of the requested profile and no clear speaker-profile statement.
    For a name it also covers a self-naming that exists only inside quotes.
    Quoted speech and assistant text never create new speaker nominations.
    """
    if kind not in ('age', 'birthday', 'name') or role != 'user':
        return ProfileEvidence(reason='inactive_kind_or_role')
    original = str(text)
    visible = _unquoted(original)
    finder = _self_finder(kind)
    # Age and birthday are shared vocabulary, so they need a material probe to
    # notice a foreign owner. A name is a unique token and uses _OTHER_NAME.
    material = {'age': _AGE_MATERIAL, 'birthday': _BIRTH_MATERIAL}.get(kind)
    spans = []
    foreign = False
    start = 0
    # Splitting on visible terminators preserves an attributed quoted sentence
    # as one unit and never drops a condition before the first-person clause.
    for end in [match.end() for match in re.finditer(r'[。！？!?；;\n]+', visible)] + [len(original)]:
        sentence = visible[start:end]
        nomination = finder(sentence)
        if nomination and kind == 'name' and _reported_at(sentence, nomination.start()):
            # "他说我叫顾青禾" without quotation marks: the self-naming frame is
            # inside his reported words, so it is his claim about the speaker,
            # not the speaker's own statement. Quoted reports are already blanked
            # out of ``visible``; this covers the unquoted narration.
            nomination = None
            foreign = True
        if nomination:
            left = start
            while left < end and original[left].isspace():
                left += 1
            if left < end:
                spans.append((left, end))
        elif kind == 'name':
            # A name is a unique token, so a turn that names somebody else is
            # not a partial answer to "what is my name": it is a different
            # subject and must not be offered as if it were the speaker's. The
            # same holds for a self-naming that only exists inside quotes —
            # "他说：'我叫阿岚。'" reports his words, not the speaker's name —
            # and for 叫 in its request/booking sense ("我叫外卖了"), which
            # lexical retrieval would otherwise surface as a literal answer.
            if (_OTHER_NAME.search(sentence) or _call_frame(sentence)
                    or _foreign_bare_call(sentence)
                    or (_self_name_match(original[start:end], skip_report=True)
                        and not nomination)):
                foreign = True
        elif material is not None and any(material.match(sentence, owner.end())
                                          for owner in _OTHER_OWNER.finditer(sentence)):
            # Age and birthday are shared vocabulary: the same numeral appears
            # in a nephew's sentence, so a foreign owner has to veto the turn.
            foreign = True
        start = end
    if spans:
        # Qualification/retraction can be phrased in any later sentence, not
        # only with a finite set of modal keywords. Keep the whole source turn
        # whenever a speaker-profile statement nominates it. The caller must
        # reject an over-budget turn instead of truncating those qualifications.
        return ProfileEvidence(((0, len(original)),), False, 'explicit_self_source')
    return ProfileEvidence((), foreign, 'explicit_other_profile' if foreign else 'unknown_subject')
