"""Prefix-visible lexical retrieval with a conservative content-match tier.

Chinese single characters remain recall candidates. A matching Chinese bigram
or English content token ranks before a merely incidental character/function
word match; within either tier the existing BM25 calculation is unchanged.
This is lexical evidence, not a semantic relevance or truth classifier: shared
generic content words can still mislead, and synonyms may need other routes.
No source, role, repetition or negative/conditional wording is deduplicated.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache


# Question scaffolding can create a common phrase without identifying a memory.
# Excluding these from the stronger tier does not remove them from BM25/fallback.
_QUESTION_BIGRAMS = frozenset({
    '在哪', '哪里', '哪儿', '什么', '怎么', '如何', '多少', '几个', '是谁',
    '为啥', '为何', '是否', '能否', '哪天', '哪位', '哪个', '哪种', '哪次',
    '哪家', '哪条', '哪件', '哪一', '一下',
})
# A demonstrative plus a measure word ("那台""这本""那个") points at something
# rather than naming it, so it can never be a content anchor: "那台摆在我家书桌"
# must not be admitted as evidence for "那台借来的投影仪收在什么地方？".
_DEMONSTRATIVE_BIGRAMS = frozenset({
    '那台', '这台', '那本', '这本', '那个', '这个', '那件', '这件', '那些', '这些',
    '那次', '这次', '那边', '这边', '那里', '这里', '那样', '这样', '那份', '这份',
    '那条', '这条', '那张', '这张', '那只', '这只', '那批', '这批', '那位', '这位',
})
_ENGLISH_FUNCTION_WORDS = frozenset(
    'a an the is are am was were be been being do does did '
    'where what why who whom whose when which how '
    'i me my you your we our they their it its this that these those '
    'and or to of in on at for from with about please tell'.split()
)
# The object-pronoun branch is written once and reused by _OBJECT_CLAUSE: two
# copies of the same alternation drift apart the moment one of them is edited,
# and '它是去年买的' would then quietly stop being a continuation at all.
_OBJECT_BRANCH = r'^(?:我)?(?:把|将)?(?:它|这件|那件|这本|那本)'
# A first-person retraction denies the question's paraphrase and so shares no
# bigram with it; it is also the only form allowed to use the single-character
# fallback in status_clause_supported. '更正'/'补充' are the same speech act --
# the speaker correcting their own earlier answer -- so they belong to the same
# branch rather than to the fallback list alone.
_RETRACTION_BRANCH = r'^(?:我)?(?:从没|没说|没有说|并没|不是|并非)|^(?:更正|补充)'
_CONTINUATION = re.compile(
    _OBJECT_BRANCH + '|' + _RETRACTION_BRANCH)
# A neighbouring clause that carries a negation/modality/change-state marker is
# the clause that corrects or holds the status of an already anchored event
# ("没有批，还在排队", "矮架还没换"). These markers are exactly the categories the
# rendered header tells the answer model not to rewrite into settled facts, so
# admitting them cannot turn a guess or a condition into a stated outcome.
# Locative/predicate verbs (放在, 改到) are deliberately absent: a bare location
# sentence about an unrelated object must not ride the neighbour channel.
_STATE_MARKER = re.compile(
    r'还没|没有|并没|并未|不是|并非|从不|从未|不确定|不清楚|不知道|可能|也许|大概|'
    r'如果|要是|假如|万一|一旦|改成|换成|变成|取消|推迟|提前|延期|仍然|还是|照旧|不变|'
    r'已换|已改|已办|已批|办完|办好了')
# "没办成" is the same unfinished state as "还没办", written with a result
# complement instead of a bare negated predicate. Only the complement closes the
# clause -- it is a closed grammatical class (how the action ended), not a list of
# event words -- and only when nothing follows it, so "没去上班" (没去 + 上…班) is
# read as a plain negative, not as the state "没去上". The bare 未 is deliberately
# absent: 未来 is one word, and matching inside it would admit any sentence at all.
_NEGATED_RESULT = re.compile(
    r'(?:还没|没有|并没|没)[\u4e00-\u9fff]{0,3}'
    r'(?:成|完|好|到|上|着|住|掉|光|净|清楚|明白)(?![\u4e00-\u9fff])')


def negated_result_statement(body):
    """Is this unfinished state the speaker's own statement, not a question?

    '纱窗没装好？那是别人的事。' asks and then attributes the state to someone
    else; admitting it would file another person's unfinished state as this
    speaker's own outcome. The clause that carries the complement therefore has
    to close as a statement -- a question mark or a final 吗 in that clause
    disqualifies it. The condition is unchanged otherwise.
    """
    match = _NEGATED_RESULT.search(str(body))
    if not match:
        return False
    clause = _NEGATED_CLAUSE_END.split(str(body)[match.end():], maxsplit=1)[0]
    return not (_QUESTION_MARK.search(clause) or clause.endswith('吗'))
_NEGATED_CLAUSE_END = re.compile(r'[。！；\n]')
_QUESTION_MARK = re.compile(r'[？?]')
# The question names the assistant as the wanted source ("助手当时是怎么说的").
# Only then may the already anchored turn's assistant text enter as evidence.
_ASKS_ASSISTANT = re.compile(r'助手|机器人|你当时|你说的|你说过|你之前|怎么说的|怎么回答')
# A question that points at something by pronoun ("那个""它""前面说的") does not
# name the subject, so lexical overlap cannot decide its neighbourhood; the
# adjacent turns are the only possible source of the referent.
_ANAPHORIC = re.compile(r'它|他|她|那个|这个|那件|这件|那本|这本|那张|这张|那只|这只|'
                        r'那件事|这件事|那本书|这本书|上面|前面|刚才|指的是|指什么|指谁')
# One-character Chinese names are the whole subject of the question, so the
# entity test must accept any predicate the speaker used ("羿现在忙的是什么"),
# not a fixed verb list -- that list is what made the second question of the
# same family unreachable.
_SINGLE_ENTITY_QUESTION = re.compile(
    r'^(?:请问|那么|那)?([\u4e00-\u9fff])'
    r'(?:现在|如今|目前|当前|到底|究竟|最后|后来|还|又)?'
    r'(?:[\u4e00-\u9fff]{0,4}(?:的|了))?'
    r'(?:放|摆|挂|搁|收|存|留|藏|住|负责|管|忙|做|干|在|是)?'
    r'(?:在)?'
    r'(?:(?:什么|啥)(?:工作|活儿|活|事|的)?|叫什么|是谁|在哪里|在哪儿|在哪|住哪|'
    r'哪(?:一)?(?:块|部分|方面|种|些|位|件|门|个)?|哪里|哪儿|谁|怎么样|怎么了|呢)'
    r'(?:呢)?[？?]?$')
# A question about one named entity ("羿现在忙的是什么？") is answered by the turn
# that states something new about that same entity, even when the two share only
# the single-character name. The switch/topic-change marker keeps an unrelated
# neighbour out.
_ENTITY_CHANGE = re.compile(r'改|换|调|变成|现在|已经|又|新|月底|下周|明天|昨天|今天|后来')


def words(text):
    result = []
    for segment in re.findall(r'[\u4e00-\u9fff]+|[a-z0-9_]+', str(text).lower()):
        if '\u4e00' <= segment[0] <= '\u9fff':
            result.extend(segment)
            result.extend(segment[i:i + 2] for i in range(len(segment) - 1))
        else:
            result.append(segment)
    return result


def _content_anchor(term):
    if '\u4e00' <= term[0] <= '\u9fff':
        # A bigram made only of function characters ("来的", "的那", "在我") is
        # grammar, not a topic: it links any two sentences about anything.
        return (len(term) >= 2 and term not in _QUESTION_BIGRAMS
                and term not in _DEMONSTRATIVE_BIGRAMS
                and any(char not in _FUNCTION_CHARS for char in term))
    return term not in _ENGLISH_FUNCTION_WORDS


def _anchors(text):
    return frozenset(term for term in words(text) if _content_anchor(term))


_reader = ContextVar('echo_anchor_reader', default=_anchors)


@contextmanager
def request_terms():
    # Clause matching repeatedly asks for the same question and source paragraphs.
    # The bounded cache is owned by this read, including across concurrent sessions.
    read = lru_cache(maxsize=256)(_anchors)
    token = _reader.set(read)
    try:
        yield
    finally:
        _reader.reset(token)
        read.cache_clear()


def content_anchors(text):
    """Content-bearing terms only; an empty set means the text anchors nothing.

    Shared with the caller that decides whether an auxiliary route may promote a
    turn: a route name is not evidence, an overlapping content term is.
    """
    return _reader.get()(text)


def auxiliary_supported(turn, role, text, anchored, asks_assistant, query_text=''):
    """May an auxiliary route promote this exact source clause?

    ``anchored`` maps an anchored turn number to that turn's own text, so the
    status-clause test can require topical contact instead of mere adjacency:
    "有人提议坐船，但没有决定" also carries a state marker and also sits next to
    an anchored turn, yet it is about a different proposal.

    A route name ("context", "source_link") describes how the auxiliary engine
    walked, not whether the clause belongs to the question. Admission therefore
    needs one of three content-level facts, all of which are visible to the
    caller without any model call:

    * the turn already shares a content anchor with a query, or
    * the clause opens with a negation/modality/change-state marker, sits next
      to an anchored turn, and shares a content anchor with that neighbour (the
      clause that holds the anchored event's status), or
    * the question explicitly asks for the assistant and the clause is that
      assistant text of an anchored turn.
    """
    if turn in anchored:
        return True
    if asks_assistant and role == 'assistant' and turn in anchored:
        return True
    return status_clause_supported(turn, text, anchored, (), query_text)


# The predicate character right after a negator ("没有批""还没换") names the event
# the clause denies, which single-character Chinese often leaves without a bigram.
_NEGATED_HEAD = re.compile(r'(?:还没有|还没|没有|并没|没|未|不是|并非)([\u4e00-\u9fff])')
# Characters that carry no topic on their own; sharing one proves nothing.
_FUNCTION_CHARS = frozenset('我的了是在有和就都也还很没不这那你他她它人个上下多少什么吗呢啊吧了吧把被给对从到'


                           '与及而且但却才又再已经会能可要想说做去来到后前后里外中间时')


# One turn often states two facts about two different people ("羿负责料架房的
# 盘点，娄只管发货"). A question about one of them must not carry the other
# person's fact into the prompt, but the same turn also holds the wanted clause,
# so the block is clipped at the clause boundary instead of being dropped whole.
# Clipping needs a clause that does match the question: when no clause matches
# at all the turn was admitted by a status/adjacency route ("矮架还没换") and
# must be shown as written. Clauses that continue the previous statement
# ("不是何岸，是庄砚", "没有批，还在排队") are never clipped.
_CLAUSE_SPLIT = re.compile(r'[，,；;。]')
_CLAUSE_CONTINUATION = set('不光没未也别还就又已经先再一直平照每今昨明你我他她它们这那的是在')
# 「羿负责料架房的盘点，娄只管发货。」 a clause opening with a name is another
# participant's fact as soon as it shares nothing with the question.
_ASKS_PERSON = re.compile(r'谁|哪位|哪个人|什么人|归他|归她|是谁')
_CLAUSE_NAME = re.compile(
    r'^(?P<name>[\u4e00-\u9fff]{1,3})(?P<pred>只管|只负责|只做|负责|管|做|干|在|把)'
    # A repeated demonstrative ("这本放在我家书桌") also switches subject, and
    # it is exactly how a second object is introduced next to the first.
    r'|^(?:这|那)(?:本|个|件|只|把|台|张|部|双|套|瓶|箱|份|条)(?:放|摆|挂|搁|收|存|留|藏|在|是|要|只)')
# A clause opening with a placement predicate ("靠在储物间门后", "放在书房西窗")
# continues the subject it follows; it is not a second participant, so the
# name+predicate reading must not apply to it.
_LOCATIVE_OPENERS = set('靠放摆挂搁收存留藏停立贴蹲坐站躺塞堆')


def _other_participant(clause, literal):
    """Is this clause about a person the question never names?

    The role word alone is not contact: in "祝师傅负责烘干房的温控，邵师傅只管
    打包" the two clauses share 师傅, so anchor overlap alone would treat the
    second one as an answer to "祝师傅负责什么？". The name in front of the
    predicate is what decides, and it must appear in the question itself.
    """
    if not clause or clause[0] in _LOCATIVE_OPENERS or _TIME_LOCATION.match(clause):
        return False
    match = _CLAUSE_NAME.match(clause)
    if not match:
        return False
    name = match.groupdict().get('name')
    return bool(name) and name not in literal


_TIME_LOCATION = re.compile(r'^(?:(?:现在|目前|原先|以前|后来)(?:在|(?:收|藏|放|摆|存|留)在)'
                            r'|(?:只能|仅能|仅限|必须|只允许|仅允许)(?:在|由))')

_HANDOVER = re.compile(r'交给|交还|递给|寄给|寄出|送到|送回|送还|退回|取回|拿回|收好|装好')
_PACKED_IN = re.compile(r'(?:(?:封|夹|裹|包|装)|(?:改|转|另|重新)(?:放|收|存))(?:在|进)(?:了)?'
                        r'[\u3400-\u9fffA-Za-z0-9]{0,12}'
                        r'(?:袋|盒|箱|匣子?|夹层|信封|套|筒)(?:里(?:面)?|中|内)(?:了)?')
_OTHER_DETAIL = re.compile(r'密码|账号|验证码|门禁|身份证|取件码|收件码|电话|住址|另[一件]|帮他|给她')


def foreign_clause_span(text, question):
    """Which verbatim slice of this turn belongs to the question.

    ``None`` means "show the whole turn": either nothing here matches the
    question, or every clause does. Otherwise the returned span is the
    contiguous run of clauses from the first matching one to the last, so the
    excerpt stays an exact substring of what the user wrote.
    """
    text = str(text)
    literal = str(question)
    if _ASKS_PERSON.search(literal):
        # "现在归谁？之前是谁？" -- any named participant is a possible answer,
        # so no clause about a second person may be clipped away.
        return None
    cuts = [match.start() for match in _CLAUSE_SPLIT.finditer(text)] + [len(text)]
    bounds, start = [], 0
    for cut in cuts:
        if text[start:cut].strip():
            bounds.append((start, cut))
        start = min(len(text), cut + 1)
    if len(bounds) < 2:
        return None
    matched, keep = set(), []
    for index, (left, right) in enumerate(bounds):
        clause = text[left:right].strip()
        if _other_participant(clause, literal):
            continue
        if topic_overlap(clause, literal):
            matched.add(index)
    if not matched:
        return None
    for index, (left, right) in enumerate(bounds):
        if index in matched:
            keep.append((left, right))
            continue
        clause = text[left:right].strip()
        # A subjectless packaging verb can look like a Chinese surname followed by
        # “在”. Bind it only to the immediately matching handover in the same sentence.
        container = (index > 0 and index-1 in matched and _PACKED_IN.fullmatch(clause)
                     and text[bounds[index-1][1]:left].strip() in ('，',',')
                     and _HANDOVER.search(text[slice(*bounds[index-1])])
                     and not _OTHER_DETAIL.search(clause))
        continues = (clause[0] in _CLAUSE_CONTINUATION or clause[0] in _LOCATIVE_OPENERS
                     or _TIME_LOCATION.match(clause) or container
                     or not _CLAUSE_NAME.match(clause))
        if continues:
            keep.append((left, right))
    if len(keep) == len(bounds):
        return None
    return keep[0][0], keep[-1][1]


def _bare_content_chars(text):
    """Single characters that stand for a topic, not for a classifier.

    "那台" and "这个" classify rather than name: the measure word inside them
    carries no topic, so it must not be the one character that links "那台摆在
    我家书桌" to "那台借来的投影仪". A character counts only when at least one of
    its occurrences is not right after a demonstrative.
    """
    body = str(text)
    bare, measured = set(), set()
    for index, char in enumerate(body):
        if not '\u4e00' <= char <= '\u9fff' or char in _FUNCTION_CHARS:
            continue
        if index and body[index - 1] in '这那哪':
            measured.add(char)
        else:
            bare.add(char)
    return bare - measured


def topic_overlap(text, query):
    """Does this span say anything about the question, at any granularity?

    ``content_anchors`` deliberately ignores single Chinese characters, which is
    right for recall ranking but too strict for a span admitted through an
    auxiliary route: "盖章页找行政补" answers "谁去补？" through 补 alone. A single
    character therefore counts here unless it is grammatical filler, so the test
    is still content, not wording. A span that shares only "在""的""了" shares
    no topic.
    """
    if content_anchors(text) & content_anchors(query):
        return True
    literal = str(query)
    return any(char in literal for char in _bare_content_chars(text))


def status_clause_supported(turn, text, anchored_text, query_anchors, query_text=''):
    """Is this clause the status/correction of an anchored event, not a new topic?

    Two independent tests of "same event" must pass, because either one alone
    admits noise: the marker ("没有批""矮架还没换""有人提议坐船，但没有决定") says
    the clause carries a state rather than a plain fact, and the topic says it
    talks about what the anchored turn talks about. Topical contact is either a
    shared content anchor with the neighbour's own text, or a shared anchor with
    the query itself -- a question that repeats the subject of a clause which
    only the neighbour names ("南岸的行程没定" after "就去南岸看场地") is asking
    about that clause. A long turn only counts by its opening clause.
    """
    body = str(text).lstrip()
    if not (_CONTINUATION.search(body) or _STATE_MARKER.search(body[:24])
            or negated_result_statement(body)):
        return False
    if _OBJECT_CLAUSE.search(body):
        # '它是去年在旧货市场买的' names no topic of its own: the only thing that
        # fixes what '它' means is the turn that introduced the object. So the
        # neighbour is the sole source of the referent -- and only when that
        # neighbour names a single object, because '我把书架和书桌都搬到楼下了'
        # leaves two candidates and choosing one answers about the wrong object.
        # The question's own words are never evidence here (see _RETRACTION).
        return object_clause_supported(turn, body, anchored_text)
    own = content_anchors(body)
    if own & set(query_anchors):
        return True
    # A first-person retraction ("我从没说过我讨厌所有茶") answers "我是不是一直
    # 都不喜欢喝茶？" by denying the paraphrase, so bigram overlap can be empty
    # while the clause still names the topic (茶). Only the retraction form may
    # fall back to a single content character: a third-party state clause
    # ("有人提议坐船，但没有决定") shares 定 with "定了吗" and would ride in on it,
    # so that form still needs a shared topic with its neighbour.
    if _RETRACTION.search(body) and any(
            char in query_text for char in body
            if '\u4e00' <= char <= '\u9fff' and char not in _FUNCTION_CHARS):
        return True
    heads = {char for char in _NEGATED_HEAD.findall(body)
             if char not in _FUNCTION_CHARS}
    for neighbour in (turn - 1, turn + 1):
        text_near = anchored_text.get(neighbour)
        if not text_near:
            continue
        if own & content_anchors(text_near):
            return True
        # "没有批" shares no bigram with "调岗批下来了", yet the negated
        # predicate character is exactly the event word being denied. Bigram
        # overlap alone would reject the true correction and keep the rumour.
        if any(char in text_near for char in heads):
            return True
    return False


def asks_assistant(question):
    """Does the question name the assistant as the wanted source role?"""
    return bool(_ASKS_ASSISTANT.search(str(question)))


# A pronoun question ("他都管什么""那个每天在家的人答应管什么") asks about a
# referent the question itself never names, so the answer may sit one turn away
# from the lexical match. Admission needs the pivot that introduces the wanted
# referent ("算了还是让邻居帮忙"), or the repeated name of a referent already
# introduced by such a pivot. Mere overlap with the question's own match is not
# a reason: that turn is already covered, and repeating one of its words inside
# a different proposal ("小卖部老板说要收点钱") must stay out.
_PIVOT = re.compile(r'^(?:算了|还是|改主意|不麻烦|不托|另外|换成|改成|转而|最后|后来)')
_ACTOR = re.compile(r'(邻居|老板|师傅|门卫|同事|闺蜜|隔壁|小卖部|商店|驿站|传达室|朋友)')
# The turn that carries on the anchored object by pronoun ("我把它放在社区工具间
# 的第二层架子上了") is the same referent as the turn that named it, so for an
# anaphoric question adjacency plus a pronoun is admission in itself.
_OBJECT_PRONOUN = re.compile(r'把它|将它|放在|搁在|那本|这本|那件|这件')
# The narrower form: the object the question already named is carried on by an
# explicit pronoun plus a placement ("我把它收进车库的铁皮箱里了"). This one is
# safe for any question, because the pronoun has nothing to attach to except the
# anchored object itself.
_OBJECT_PLACEMENT = re.compile(r'(?:把|将)它(?:放|搁|收|存|摆|挂|藏|塞|留|挪|移|锁|装)')
# A clause carried on by the object pronoun ('它是去年买的''那本已经还了') names no
# topic of its own, so its referent has to come from the anchor turn.
_OBJECT_CLAUSE = re.compile(_OBJECT_BRANCH)
# The single-character fallback in status_clause_supported exists for one form:
# a first-person retraction that denies the question's paraphrase and so has no
# bigram to share. Widening it to every _CONTINUATION form let an object-pronoun
# clause ride the question's own words, which is not evidence of what '它' means.
_RETRACTION = re.compile(_RETRACTION_BRANCH)
# '我把书架和书桌都搬到楼下了' followed by '我把它收进车库了': that '它' has two
# possible referents and picking one answers about the wrong object. Coordination
# is structure, recognisable from the connectors, so no object vocabulary is
# needed. Only an anchor whose own text is available can be judged; a caller that
# offers turn numbers alone cannot prove ambiguity and keeps the old behaviour.
_COORDINATED_OBJECTS = re.compile(
    r'([\u4e00-\u9fff])(?:和|与|跟|以及|、)([\u4e00-\u9fff])')
# '与会' '参与' '与其' are single words that merely contain 与; the same for
# '与此同时'. They are not connectors, so they must not be read as coordination.
_FIXED_WITH_AND = re.compile(r'与会|与此同时|给与|参与|与其|与否')
# '我和邻居把旧书搬到楼下了' joins two people, not two objects: the object is
# still unique, so its pronoun is not ambiguous and must stay admissible.
# '这跟上次一样' puts the demonstrative in subject position with 跟 used as a
# preposition. A personal pronoun on either side, or a demonstrative on the left,
# is therefore never object coordination. The right-hand side is exempt from the
# demonstrative test only when what follows is a quantifier-opened noun phrase
# ('和那卷线材'); '和那件事有关' is the prepositional use and is caught below.
_PERSON_CHARS = frozenset('我你他她它您咱谁')
_DEMONSTRATIVE_CHARS = frozenset('这那')
# '我的书架和上次一样放在门边' names one object; '上次' is the benchmark the
# object is compared against, not a second referent. The same for '与去年相同',
# '跟照片上一样', '和说明书不符', '和预期差不多'.
#
# The predicate alone cannot settle it. 一样/相同/不同/一致/差得远 cut both ways:
# '书架和书桌一样高' compares two objects just as '我的书架和上次一样' compares one
# object against a benchmark, and the pair form usually carries no 都 at all
# ('书架和书桌一样高。' is a single clause). So the right-hand side must be a
# benchmark by itself; only then is the connector read as a modifier. Anything
# else keeps the ambiguity, which is the safe direction: a wrongly admitted
# pronoun answers about the other object.
#
# match(), not search(): in '书架和书桌标准不一样' the 标准 is the compared
# property, not the benchmark, so it may not count from the middle of the side.
_BENCHMARK = re.compile(
    r'^(?:这|那|此|他|她|它)'
    r'|上次|上回|从前|以前|原来|之前|去年|前年|往年|过去|当初'
    # B26: the same 'compared against a habit' sense, spelled with other words.
    r'|往常|平日|平时|照旧|原先|一向|历来|往昔|旧时|上个月'
    r'|照片|图|说明书|图纸|样品|清单|报价|合同|标准|规定|流程|规矩|要求'
    r'|预期|预计|计划|预算')
_COMMENSURATE = re.compile(
    r'一样|相同|不同|不符|有关|无关|没关系|差不多|有出入|出入|一致|相比|差得|差远了'
    r'|没关(?![门窗灯好严])')
# '我的书架和上次一样放在门边，都落灰了' is still one object: that 都 sits in the
# next clause and says nothing about how many objects the anchor names. The adverb
# only matters once the right-hand side already looks like a benchmark, and then a
# 都/也/一起 in the same clause means the benchmark word is really a second thing
# ('书桌和这个一样，都搬到楼下了'). Counting it in the tail clause instead would let a
# stray 都 flip every modifier back to coordination, which is the case this
# revision exists to stop. The clause is therefore the unit for both halves.
_CLAUSE_BREAK = re.compile(r'[，,。；;！!？?]')
# The demonstratives in _BENCHMARK are there because '他说的和这个方案不一样' uses
# '这个方案' as the benchmark. They are not there to bless every '这个': in
# '我的书架和这个书架一样高' the demonstrative names the second object -- another
# thing of the same kind as the left-hand side -- and admitting it answers about the
# other object. One regex cannot tell the two apart: '个' + '一样' stands alone,
# '个' + '方案' only modifies a benchmark, and '个' + '书架' is a second object again,
# so what follows the classifier is spelled out in
# _demonstrative_is_second_object instead of a single closed-set pattern.
# A benchmark is an attribute ('这个方案'), a place ('那里'), or a relevance target
# ('那件事有关', '那台机器没关'); anything else is a second object.
# 面/幅/堵/顶 are classifiers of flat things and walls ('一面图纸板', '一幅画', '一堵墙',
# '一顶帽子'). 面 is also one character of the place noun 上面/里面, which is why it used to
# be reachable only through _SPACE_NOUNS and never got peeled off in front of a noun.
_MEASURE_WORDS = frozenset('个台卷件种款把张条只套间辆瓶本副双支根块名节扇批份篇页组排'
                           '面幅堵顶')
_NUMERALS = frozenset('一二三四五六七八九十几两半')
# left of a connector is one character, so a classifier there may actually be the last
# character of a noun (笔记本 -> 本, 花瓶 -> 瓶, 手套 -> 套). It is a bare classifier only
# when what precedes it is a numeral, a demonstrative, or a determiner that carries no
# noun of its own ('这一台和那一台', '这件和那件', '哪台和那台', '每件和那件').
# 哪/每/各/某/该/此/另 are not demonstratives but they work the same way here: '哪台'
# leaves no noun behind for a right-hand attribute to belong to.
_DETERMINER_LEAD = frozenset('哪每各某该此另')
_BARE_CLASSIFIER_LEAD = _NUMERALS | _DEMONSTRATIVE_CHARS | _DETERMINER_LEAD
_ATTR_NOUNS = ('方案', '款式', '型号', '规格', '标准', '图纸', '说明书', '照片', '价格',
               '预算', '计划', '流程', '规矩', '要求', '预期', '预计', '清单', '报价',
               '合同', '样品', '设计', '样式', '尺寸', '重量', '颜色', '高度', '质量',
               '功能', '参数', '构造',
               # B25: tables that are read, not documents that are filed.
               '价目', '验收', '考勤', '值班')
# Places are benchmark material too ('和这里一样', '和照片上一样'). The single characters
# cover 这里/那里/这边; the compounds below are the same place relation spelled
# out with a common noun in front (门边, 桌边, 楼下), which the one-character entries cannot
# reach because the head starts at 门/桌/楼.
_SPACE_NOUNS = ('里', '边', '面', '处', '地方', '附近', '时候',
                '门边', '桌边', '窗边', '墙边', '床边', '门口', '门外',
                '地上', '桌上', '屋里', '家里', '楼下', '楼上')
# '这儿' / '那儿' put the place marker in second position, so they are checked as a
# two-character token before any peeling.
_DEMONSTRATIVE_PLACES = ('这儿', '那儿')
# The same place relation spelled with a noun in front: '这件和门边一样'. Used where the right-hand
# character is a plain noun, so the demonstrative route never runs.
_SPACE_BENCHMARK = re.compile('^(?:%s)' % '|'.join(
    n for n in _SPACE_NOUNS if len(n) > 1))
# A document quoted as the benchmark ('这台和那份契约一样') is neither an attribute of the
# thing nor a place. 契约 is the one document noun the attribute list leaves out, because the
# list is the card's closed set of attributes; keeping it here leaves that list at 34 words.
_DOC_NOUNS = ('契约',)
# A document is also the one kind of noun with its own classifiers: '一份方案', '一张图纸',
# '一本说明书'. Those classifiers are what make '这台和那份方案一样' a comparison
# against the document rather than against a second thing. '这件和那台方案相同' keeps 台,
# an object classifier, so the plan there is what the two objects have in common.
_DOCUMENT_NOUNS = ('方案', '报价', '契约', '图纸', '清单', '合同', '预算', '计划',
                   '说明书', '样品')
_DOCUMENT_CLASSIFIERS = frozenset('份张本页篇')
_DEMONSTRATIVE_PREDICATE = re.compile(
    r'^(?:一样|相同|不同|不符|不一样|不一致|差不多|有出入|差得|差远了|相比)')
_RELEVANCE_PREDICATE = re.compile(r'^(?:有关|无关|没关系|没关)')
_JOINT_ADVERB = re.compile(r'都|也|一起|全|均')
# How far past the right-hand side the benchmark may run.
_COMMENSURATE_REACH = 12


# A benchmark noun can also be the head of a compound *object* noun: '标准件',
# '样品箱', '图纸柜', '质量牌', '标准样'. There it names a thing, not a yardstick, and the
# turn still names two objects -- so the pronoun has no single antecedent. Only these
# characters count after the benchmark word, because each one turns the compound into
# hardware. 表/卡/册/书/单 are deliberately absent: '参数表', '流程卡', '说明书' are still
# documents, and there the benchmark reading has to stand. '标准一样' / '图纸上一样' are
# untouched -- nothing follows the word at all.
_COMPOUND_OBJECT_TAILS = frozenset('件箱柜架机袋盒桶盆罐筒框板座屏仪器牌样带')
# 有些基准词本身就是一件能数出来的东西：图纸 / 说明书 / 照片 / 清单 / 合同 / 样品。
# '我的书架和那个图纸一样长' 里的 那个图纸 是第二个物件，不是书架的属性 —— 属性是
# 颜色/规格/尺寸 这种抽象量，'这个颜色' 不会成为第二件东西。两类词混在 _ATTR_NOUNS 里，
# 所以「是不是基准」不能只问在不在表里，还要问这个词指不指一件东西。
# 只在物件量词后面这样读：'那份合同' 仍是文书基准（份 数文书，见 _DOCUMENT_CLASSIFIERS）。
_THING_NOUNS = frozenset(('图纸', '说明书', '照片', '清单', '合同', '样品'))
# Longest first, so '图纸板' is read as 图纸 + 板 rather than as the place 面/图 + 纸板.
# Ties are broken by the word itself: a plain key=len sort over a set is stable but the
# set's iteration order is not, so the table (and the file hash) would drift between runs.
_BENCHMARK_NOUNS = tuple(sorted(set(_ATTR_NOUNS) | set(_SPACE_NOUNS) | set(_DOC_NOUNS),
                                key=lambda n: (-len(n), n)))
# 里/边/面/处 are single characters that mean a place on their own ('和这里一样'), but the same
# character is also a classifier for a flat thing ('那面图纸板'). Which reading applies is
# decided by what follows, not by the character.
_SPACE_SINGLES = frozenset(n for n in _SPACE_NOUNS if len(n) == 1)
# 面/幅/堵/顶 count a surface, a sheet, a wall or a roof, so they are the classifiers that
# can sit in front of a benchmark *noun* rather than naming a kind ('那幅图纸', '那面图纸').
# Read where the classifier is peeled off, not in the bare-classifier test above: there the
# two readings point opposite ways.
_FLAT_CLASSIFIERS = frozenset('面幅堵顶')


def _benchmark_word(head):
    """The benchmark noun this head starts with, longest match first, or None."""
    for word in _BENCHMARK_NOUNS:
        if head.startswith(word):
            return word
    return None


def _is_predicate(text):
    """Is this the comparison predicate itself ('一样') rather than more noun?"""
    return bool(text) and bool(_COMMENSURATE.match(text) or _DEMONSTRATIVE_PREDICATE.match(text)
                              or _RELEVANCE_PREDICATE.match(text))


def _closes_with_object_tail(rest, classifier=''):
    """Does this tail end the compound *object* noun the benchmark word started?

    '件一样' / '箱一样' / '稿架一样' / '品箱一样' -- the benchmark word was only the front
    half of a thing's name, and the last character of that name is a hardware char followed
    by the comparison predicate. Two characters of slack covers the second layer of a
    compound ('设计稿架'); '表一样' / '上一样' stay benchmarks because 表 is not in the set
    and 上 is not followed by a predicate.

    件 is both: it closes hardware ('那个合同部件') and it closes a document ('那份合同附件').
    The character in front does not separate them -- 部 and 附 are both noun-initial -- but the
    classifier does, and the classifier is what this file trusts everywhere else: 份/张/本/页/篇
    count a filed document, 个/只/台/套 count a thing. So a 件 tail under a document classifier
    is skipped here and the benchmark reading stands.
    """
    document = classifier in _DOCUMENT_CLASSIFIERS
    for index in range(min(3, len(rest))):
        if rest[index] not in _COMPOUND_OBJECT_TAILS:
            continue
        if document and rest[index] == '件':
            # '份合同附件一样' / '本方案文件一样': a document, so the benchmark reading stands.
            # '那个合同部件一样' keeps 个, an object classifier, so the parts stay a second
            # object.
            continue
        if _is_predicate(rest[index + 1:]):
            return True
    return False


def _opens_with_benchmark_noun(head, classifier=''):
    """Is this the attribute/place/document part of a benchmark?

    '款式相同', '图纸上一样', '门边一样', '契约一样'. '标准件一样' / '标准样一样' are not:
    the benchmark word is only the first half of an object noun there. And '那面图纸板'
    is not the place 面 followed by 图纸板 either -- 面 is the classifier of the board.
    '那个图纸一样长' is not either: after an object classifier a word that names a thing
    names a second thing, and only a document classifier (份/张/本/页/篇) turns it back
    into the benchmark.
    """
    word = _benchmark_word(head)
    if word is None:
        return False
    rest = head[len(word):]
    if _closes_with_object_tail(rest, classifier):
        return False
    if word in _THING_NOUNS and classifier and classifier not in _DOCUMENT_CLASSIFIERS:
        # '那个图纸一样长' / '那台合同一样厚': an object classifier counts a thing, and the
        # word right after it names a thing, so the right-hand side is a second object.
        # Under a document classifier the same word is still the benchmark
        # ('那份图纸一样' = measured against the drawing, not a second sheet of it).
        return False
    if word in _SPACE_SINGLES:
        # 里/边/面/处 are one-character places ('和这里一样') *and* classifiers of flat things
        # ('那面图纸板', '那面画'). A place is followed by the comparison predicate itself;
        # a classifier is followed by the noun it measures. So the next character decides,
        # not the character before it.
        if not (_COMMENSURATE.match(rest) or _DEMONSTRATIVE_PREDICATE.match(rest)
                or _RELEVANCE_PREDICATE.match(rest) or not rest):
            return False
    return True


def _demonstrative_is_second_object(side, left, before):
    """The right-hand side opens with 这/那: a second object, or a benchmark?

    True means the demonstrative names another thing, so the anchor is ambiguous
    ('我的书架和这个书架一样高', '这一台和那一台一样高'). None means a benchmark, or
    not enough to say ('他说的和这个方案不一样', '我跟他说和那件事有关',
    '你问的和那没关系'); those keep the older route, which reads the demonstrative
    as a benchmark.
    """
    if side[:2] in _DEMONSTRATIVE_PLACES:
        # '这件和这儿一样' / '笔记本和这儿一样': 这儿 is 这里 spelled with 儿, so the
        # place marker sits second and no amount of peeling would reach it.
        return None
    if left in _MEASURE_WORDS and before in _BARE_CLASSIFIER_LEAD:
        # '这一台和那一台' / '这件和那件款式相同' / '哪台和那台型号相同': the left item is a
        # bare classifier, so there is no named thing whose own attribute could be the
        # benchmark, and the right-hand side is usually comparing two objects. Checked
        # before any peeling because '款式相同' would otherwise look like the left item's
        # attribute.
        #
        # Being a bare classifier does not by itself make the right side a second
        # object. It can still be a place ('这件和这里一样', '这件和门边一样') or a document
        # standing in for the benchmark ('这台和那份方案一样'), and neither one is a thing. What
        # separates the document from '这件和那件方案相同' -- same kind on both sides, the
        # plan merely their shared property -- is the classifier: a different classifier
        # means a different kind of thing, so the side names the benchmark itself.
        tail = side[1:]
        if _opens_with_benchmark_noun(tail, left):
            # '这件和这里一样' / '这件和门边一样': a place, not a second object.
            return None
        if tail[:1] in _NUMERALS:
            tail = tail[1:]
        if tail[:1] in _MEASURE_WORDS and tail[:1] != left:
            if (tail[:1] in _DOCUMENT_CLASSIFIERS
                    and _opens_with_benchmark_noun(tail[1:], tail[:1])):
                # '这台和那份方案一样' / '这台和那张照片一样': a different classifier means a
                # different kind, so the right-hand side names the kind itself and the noun on
                # it is whatever the benchmark is made of. The noun's own category is not the
                # question -- '张' says a photo is one sheet, not that a photo is a document.
                # What keeps '这件和那台方案相同' two objects is 台, an object classifier, so
                # the plan there is still the property the two objects share. Checked with the
                # same three lists as above: a narrowed word list would push the attributes
                # this file already recognises back out.
                return None
        return True
    head = side[1:]
    if _opens_with_benchmark_noun(head):
        # '这款式' / '这价格' / '这图纸上' / '那里': the noun is the benchmark itself.
        # Checked before the classifier is peeled, because 款/件/份/名/组... are both
        # classifiers and the first character of an attribute noun.
        return None
    if head[:1] in _NUMERALS:
        # '这一台和那一台一样高': the numeral sits before the classifier.
        head = head[1:]
    peeled = head[:1] if head[:1] in _MEASURE_WORDS else ''
    if peeled:
        head = head[1:]
    if _opens_with_benchmark_noun(head, peeled):
        # '这方案' / '个款式': whatever is left is still the benchmark noun.
        #
        # '那幅图纸一样长' is not. 幅 counts sheets and 面 counts surfaces, so what follows the
        # classifier is the thing the bookcase is measured against, not a measurement the
        # bookcase already has -- the same reading the bare-classifier branch applies above.
        # Kept to these four classifiers because 个/台/只 count a whole object and really do
        # leave the attribute behind: '这个颜色一样' / '这个规格不符'.
        if peeled in _FLAT_CLASSIFIERS:
            return True
        return None
    if _DEMONSTRATIVE_PREDICATE.match(head):
        # '书桌和这个一样，都搬到楼下了': bare classifier, the item itself.
        return True
    found = _COMMENSURATE.search(head)
    if not found:
        return None
    noun, tail = head[:found.start()], head[found.start():]
    if not noun:
        # '和那没关系': a proposition, not a thing.
        return None
    if _RELEVANCE_PREDICATE.match(tail):
        # '那件事有关' / '那台机器没关': relevance, not comparison.
        return None
    # '这个书架' / '那台投影仪' / '这本书': another thing of the same kind.
    return True


def coordinated_anchor_text(text):
    """Does this anchored turn name more than one object?

    Only the structural claims are used: a connector between two characters,
    minus the fixed words that merely contain one, minus a side that is a person,
    minus a clause where the connector introduces a benchmark rather than a
    second object.
    """
    body = _FIXED_WITH_AND.sub('\u3000', str(text).translate(_BARE_PUNCTUATION))
    for match in _COORDINATED_OBJECTS.finditer(body):
        left, right = match.group(1), match.group(2)
        if left in _PERSON_CHARS or left in _DEMONSTRATIVE_CHARS:
            continue
        if right in _PERSON_CHARS:
            continue
        side = right + body[match.end():match.end() + _COMMENSURATE_REACH]
        before = body[match.start(1) - 1] if match.start(1) else ''
        if right in _DEMONSTRATIVE_CHARS and _demonstrative_is_second_object(
                side, left, before):
            # '书桌和这个一样，都搬到楼下了': the demonstrative is the second object.
            return True
        if not _BENCHMARK.match(side) and not _SPACE_BENCHMARK.match(side):
            # '书架和书桌一样高': two objects, whatever the predicate says.
            # '这件和门边一样' is the exception that arrives here rather than through the
            # demonstrative route: the right-hand character is 门, not 这/那, so nothing looked at
            # the place before. 门边/桌上/楼下 are benchmark material the same way 这里 is.
            return True
        clause = _CLAUSE_BREAK.split(side, 1)[0]
        if _COMMENSURATE.search(clause) and not _JOINT_ADVERB.search(clause):
            # '我的书架和上次一样放在门边': one object, a benchmark.
            continue
        return True
    return False


def object_clause_supported(turn, body, anchored_text):
    """Does the neighbour that fixes this clause's 'it' name one object and the topic?

    Adjacency alone is not enough: an unrelated user turn next to the anchor
    ("琴弦断了。") would ride in on a pronoun the assistant wrote, so the clause
    must also reach its neighbour through a content character of its own. And the
    neighbour must name a single object -- after "我把书架和书桌都搬到楼下了"
    either one could be meant.
    """
    for neighbour in (turn - 1, turn + 1):
        text_near = anchored_text.get(neighbour)
        if not text_near or coordinated_anchor_text(text_near):
            continue
        if any(char in text_near for char in body
               if '\u4e00' <= char <= '\u9fff' and char not in _FUNCTION_CHARS):
            return True
    return False


def refers_by_pronoun(question):
    """Does the question point at its subject instead of naming it?"""
    text = str(question)
    return bool(_ANAPHORIC.search(text) or re.search(r'(?:都|还|又)(?:管|负责|要|做|干)', text))


# A person introduced by a description ("调琴员每天在馆里") is carried on by the
# very next user turn as a bare pronoun ("他只负责登记访客"), which repeats no
# name and so shares nothing with the question. The window below is the only
# thing that makes such a turn reachable, so it is kept to what the card allows:
# two *later* user turns at most, and only from a single unambiguous person.
_BARE_PERSON = re.compile(r'^(?:他|她|他们|她们)')
# The anchor describes exactly one person, so the continuation has to be about
# one person too. "他们只负责登记访客" switches to a group, and the anchor never
# said there was a group: the plural pronoun starts a different subject.
_BARE_PLURAL = re.compile(r'^(?:他们|她们)')
# Heard speech is not the referent's own continuation either. "他听说……" reports
# somebody else's words and would put an unattributed claim in the referent's
# mouth, which is the one thing this route must never do. Kept separate from
# _BARE_QUOTE because the marker sits before the speech verb ("听说"), not on it.
_BARE_HEARSAY = re.compile(
    r'^(?:他|她|他们|她们)(?:听说|听闻|听人|听别人|听同事|据说|据传|传?闻|听说)')
# The same opening words also introduce somebody else's speech or doubt. A quote
# is not the anchored person talking, and a negation or a hedge is not a fact, so
# neither may enter as if the referent had said it about himself.
_BARE_QUOTE = re.compile(
    r'^(?:他|她|他们|她们)(?:说|讲|问|回|答|告诉|觉得|认为|表示|抱怨|提醒|以为|怀疑|听|闻|转述)')
# Negation is looked for in a short window after the pronoun rather than behind a
# fixed list of adverbs: '他并且不负责' and '他并没负责' carry the same meaning as
# '他不负责', and enumerating 并/也/都/还/又/并且/而且 would keep missing the next
# combination. The window is the whole clause: a four-character cap let
# '他一直以来都不负责登记' through, because the negation sat one character past
# it. A clause boundary still ends the window, so '他们都负责，不必担心' is a
# plain statement, not a negation.
_BARE_NEGATION = re.compile(r'^(?:他|她|他们|她们)[^，。！？；]*?(?:不|没|未)')
# A condition is not a fact either. This is a closed class of grammatical
# connectives, not a vocabulary of the domain: 要是/如果/若/假如/倘若/万一/一旦
# introduce a hypothesis, and a trailing 的话 does the same job from behind. The
# documentation has promised this since the first revision while the code only
# ever checked negation; '他负责登记访客的话得先打招呼' was therefore read as a
# statement of fact.
_BARE_CONDITIONAL = re.compile(r'要是|如果|假如|倘若|万一|一旦|的话|若是|如若')
# Between the pronoun and the predicate only a closed class of sentence adverbs
# may sit. They say when or how often, never who, so the pronoun stays the
# subject. A noun here means somebody else took over the subject slot
# ('他老婆每天下午也在车间里' is about the wife), and a time noun means the turn
# is narration rather than an account of the referent ('他今天买了三斤苹果回家').
_BARE_MODIFIER = (
    '只', '就', '一直', '每天', '平时', '现在', '目前', '通常', '一般', '按时',
    '专门', '主要', '照常', '仍旧', '依然', '其实', '都', '也', '还', '又', '才',
    '从来', '向来', '总', '一向', '天天', '每天下午', '每天上午', '每天晚上',
    '天天晚上', '天天下午', '下午', '上午', '晚上', '白天',
    '早上', '夜里', '周末', '每个星期', '每周', '每月',
    '最近', '近来', '这几天', '这一阵子', '近两年',
    '一直在', '还在', '总共', '基本上',
)
# What the referent *does* — verb roots, deliberately not role nouns. '负责/管/
# 看/守/登记' describe the duty of any role at all, so the rule never needs a
# table of occupations or names; that is what lets
# 'test_rule_follows_wording_not_a_role_vocabulary' pass with an entirely
# different cast. Requiring one of these roots is what makes the gate a positive
# frame check instead of a growing blacklist: a turn that says nothing about what
# this person does ('他家的狗昨天咬人了') has no referent duty to carry.
# '了' marks a bounded accomplishment ('他买了两张票'), the same class a bounded
# time word already rejects; with the time word absent this particle is the only
# trace left. A duration complement makes it an arrangement again
# ('他看了三年大门'), so only a bare '了' counts. 语句末的 `了` is the change-of-
# state particle, not the perfective one: '他负责登记访客了' says he holds the
# duty now, and it is exactly the continuation this card exists to admit. Only a
# `了` followed by more clause -- never by a stop or the end -- is the bounded
# aspect. '过' is experiential and habitual on its own ('他教过小学'), so it is
# not a marker here.
_ACCOMPLISHED = re.compile(r'了(?![，。！？；\s]|$)')
# A degree *word* turns the clause into an evaluation of the act, not the act
# itself ('他做饭很好吃' says how good the cooking is). This used to be a single
# character class, which made it fire on any 好 or 别 anywhere in the clause and
# silently dropped the resultative complements that duty statements are made of
# ('他保管好钥匙' '他看好大门' '他做好值班记录'). The class is now word-level, and
# 别 only counts as part of 特别 -- '分别' '别处' '别的' are not adverbs.
_STATIVE = re.compile(r'很|太|挺|真|特别|非常|十分|格外|相当')
# `好` + 形容词性成分 是形容词本身（'好吃' 说的是饭菜），不是动补（'看好'）。
# 但同一个字面在不同位置是两回事：'他做饭好吃' 里它后面就是句末/停顿，是谓语
# （'他管好看门这件事' 里后面接宾语，'好' 又是动补 '管好'）。所以这条按位置判，
# 不按字面判：`好` 后面必须直接收在哪（可带 `了`/`的`），才算评价词。
# 这一小类是封闭的形容词表，不是职业/姓名表：它只用来把评价句留在闸外。
_STATIVE_COMPOUND = re.compile(
    r'好(?:吃|看|听|用|玩|闻|使|相处|说话)(?:了|的)?(?=[，。！？；\s]|$)'
)
# 职责短语 + 的 + 指示词/量词 是关系从句：'他看门的那家店关门了' 说的是店。
# 与 `_GENITIVE` 的紧邻检查互补——那里只查职责根的下一个字，这里放过动宾之间
# 隔一字的形态（'看门' 的 '门'），但不改 `_GENITIVE` 既有行为。
_RELATIVE = re.compile(r'的(?:那|这|哪)')
# 职责动词 + 的 + 名词：'的' 后面那个名词才是小句主语，指的是物
# （他负责的那台机器昨天坏了 / 他管着的那条狗很凶 / 他负责的区域很大）。
_GENITIVE = re.compile(r'的')
# 动词根 + 名词 + 那/这/同/当 + 年月日：名词化时间从句，说的是过去某个时点
# （他当厂长那年才三十）。
_NOMINAL_TIME = re.compile(r'(?:那|这|同|当)(?:年|月|日|天|阵子)')
_DURATION_AFTER = re.compile(r'了[^，。！？；]{0,3}(?:年|个月|月|天|晚|小时|分钟|辈子)')

_BARE_DUTY = (
    '负责', '管', '看', '守', '登记', '值', '做', '干', '当', '担任', '照看', '看管',
    '看守', '巡查', '打扫', '修理', '维护', '处理', '打理', '伺候', '照应', '记账',
    '算账', '收', '发', '送', '接', '开', '关', '锁', '烧', '缝', '修', '种', '喂',
    '牵', '赶', '带', '教', '读', '写', '画', '弹', '唱', '拉', '敲', '搬', '运',
    '扛', '盯', '查', '验', '称', '量', '记', '录', '抄', '核', '点', '清', '分',
    '排', '派', '调', '安排', '主持', '料理', '帮', '替', '照', '担', '主管',
    '兼', '代', '巡', '站', '坐', '跑', '卖', '买',
)


def _duty_after_pronoun(body):
    """The rest of the clause once the bare pronoun and its adverbs are stripped.

    Returns '' when a non-adverb sits between the pronoun and the predicate,
    which is the signal that the pronoun is a modifier or that somebody else is
    the subject.
    """
    rest = body[1:] if body[:1] in '他她' else body
    changed = True
    while changed and rest:
        changed = False
        for word in sorted(_BARE_MODIFIER, key=len, reverse=True):
            if rest.startswith(word):
                rest = rest[len(word):]
                changed = True
                break
    return rest


def _duty_head(rest):
    """The longest duty root this clause opens with, or False."""
    for root in sorted(_BARE_DUTY, key=len, reverse=True):
        if rest.startswith(root):
            return root
    return False


def _states_a_duty(rest):
    """Does this remainder open with what the person does?"""
    return bool(_duty_head(rest))
# "调琴员和保管员每天在馆里" names two people, so a later "他" could be either one
# and no automatic reading is safe. Detecting the pairing is structural, not a
# vocabulary of roles or names. Pronouns count as people here too: "他和她每天
# 在馆里" is the same two-person sentence written with pronouns instead of role
# words, so the left and right sides accept either a 2-6 character run or a
# single pronoun.
_PEOPLE_SIDE = r'(?:[\u4e00-\u9fff]{2,6}|他|她|他们|她们|我们|你们)'
_PAIRED_PEOPLE = re.compile(_PEOPLE_SIDE + r'(?:和|与|跟|以及|、)' + _PEOPLE_SIDE)
# The same pairing, but with a bare first person allowed on either side. "我和小
# 周的伞都修好了吗" is two owners only because of that 我, which the role/pronoun
# form above cannot express. This pattern is deliberately separate: widening
# _PAIRED_PEOPLE itself would also make every turn that says "我和…" a two-person
# turn for single_person_anchor, which is a different judgement.
_SELF_PAIRED_PEOPLE = re.compile(
    r'(?:[我咱俺]|' + _PEOPLE_SIDE + r')'
    r'(?:和|与|跟|以及)'
    r'(?:[我咱俺]|' + _PEOPLE_SIDE + r')'
    # The pairing only means "two owners" when the pair is then used as one
    # possessor ("我和小周的伞") or as a joint subject ("我和小周都…"). Without
    # that tail "我跟上次一样" is one owner measured against a benchmark, which
    # is a comparison, not a second person.
    r'(?:的|那|这|都|也|一起)')
# Coordination is not the only way to write two people. In "修锅炉的师傅每天下午
# 都在车间里，值班的电工也在车间里" the second person arrives as a whole clause
# of its own, so a conjunction-only test reads the turn as one person and lets a
# later "他" claim either. A second clause that opens with a name and then
# repeats the predicate (也/都/还/又/同样) has a subject of its own, and that
# subject is a second person. Time words are excluded because they modify the
# same subject rather than introducing one ("调琴员每天在馆里，晚上也守夜").
_TIME_WORDS = ('每天', '今天', '昨天', '明天', '后天', '前天', '上午', '下午',
               '晚上', '早上', '白天', '夜里', '平时', '现在', '目前', '周末',
               '今年', '去年', '明年', '中午', '凌晨', '傍晚')
_REPEAT_MARK = re.compile(r'^(?:也|都|还|又|同样|亦)')
# A second subject followed by a repeated predicate. Backtracking picks the
# shortest nominal run that the repeat mark can follow, so '值班的电工也在车间里'
# is read as 值班的电工 + 也 rather than letting a greedy run swallow the 也.
_SECOND_SUBJECT = re.compile(
    r'^[\u4e00-\u9fff]{2,6}(?:也|都|还|又|同样|亦)')
# This parser works with Chinese clause boundaries. Keyboard punctuation and
# line breaks express those same boundaries; normalize only an analysis copy,
# never the source text that is rendered or addressed by character offsets.
_BARE_PUNCTUATION = str.maketrans(',;.!?\r\n', '，；。！？。。')


def _clause_has_its_own_subject(clause):
    """Does this clause open with a name that then repeats the predicate?"""
    rest = clause.strip()
    for word in sorted(_TIME_WORDS, key=len, reverse=True):
        while rest.startswith(word):
            rest = rest[len(word):]
    if rest[:1] in '他她我你':          # a pronoun subject, not a second person
        return False
    return bool(_SECOND_SUBJECT.match(rest))


def single_person_anchor(text):
    """Does this turn attribute its description to exactly one person?"""
    body = str(text)
    if _PAIRED_PEOPLE.search(body):
        return False
    # The first clause introduces the person being described; any later clause
    # that brings its own subject is a second person sharing the predicate.
    clauses = re.split(r'[，,。；;！？!?\n]', body)
    return not any(_clause_has_its_own_subject(clause) for clause in clauses[1:])


# Two people can own the same kind of thing ("我那把伞" and "同事那把同款伞"), so a
# turn that merely shares the object word is not automatically the answer to a
# question about mine. Ownership is already readable from the voice the turn is
# written in, so it is decided by the same markers the rest of this module uses:
# the first person names the speaker, _ACTOR names a role, and a clause that opens
# with a bare 他/她 has a subject of its own. Nothing here invents a new
# vocabulary of names.
_FIRST_PERSON = re.compile(r'[我咱俺]')
# A person can also be named without a role word ("小周说他那把伞修好了"). The
# name itself is not enumerable, but the reporting frame is: a short nominal run
# in subject position followed by a speech verb. The frame alone is not enough
# ("说明书说这个要阴干" is about an object), so it only counts together with a
# third-person possessive naming the very object ("他那把"), which no object
# subject can produce. Both halves are closed vocabularies, no name list.
_REPORTED_OPENER = re.compile(r'^[\u4e00-\u9fff]{2,4}(?:说|讲|告诉|提到|表示|觉得|认为|问)')
_THIRD_PERSON_POSSESSIVE = re.compile(
    r'[他她]那(?:把|台|辆|本|件|只|张|部|双|套|瓶|箱|份|条|个|位|份儿)')


def third_party_only(text):
    """Is this whole turn about somebody other than the speaker?

    Only an explicit third-party subject makes a turn foreign: a role word that
    _ACTOR already recognises, a clause opening with a bare third-person
    pronoun, or a named subject reporting on a third-person possession. A turn
    that names the speaker anywhere keeps its place -- "同事把他那把伞放我这儿
    保管" is about my household, and a quote ("小周说我那把伞修好了") still
    speaks of me. A statement with no person at all ("两把伞都送去修理铺了")
    cannot be judged, so it is left alone rather than guessed at.
    """
    body = str(text)
    if _FIRST_PERSON.search(body):
        return False
    if _ACTOR.search(body):
        return True
    clauses = [clause.strip() for clause in re.split(r'[，,。；;！？!?\n]', body)
               if clause.strip()]
    if any(_BARE_PERSON.match(clause) for clause in clauses):
        return True
    return (bool(_THIRD_PERSON_POSSESSIVE.search(body))
            and any(_REPORTED_OPENER.match(clause) for clause in clauses))


# _PAIRED_PEOPLE needs two characters on each side, so it reads "我和小周的伞" as
# one person: 我 is a single character and only the plural pronouns are listed.
# The question form joins me with a named person, which is exactly the case that
# must not be read as "about me", so the speaker's own pronoun is accepted here.
# The right side stays a short nominal run or a pronoun, and a comparison
# benchmark ("我跟上次那把一样") is not thereby excluded -- it simply keeps the
# previous order, which is the conservative reading for a question that compares
# two things anyway.
_JOINT_OWNER = re.compile(
    r'[我咱俺](?:和|与|跟)(?:[\u4e00-\u9fff]{2,6}|他|她|他们|她们)'
    r'|(?:[\u4e00-\u9fff]{2,6}|他|她|他们|她们)(?:和|与|跟)[我咱俺]')


def _self_object_char(question):
    """The word a "my X" question is actually about.

    '我那把伞修好了吗' asks about 伞, not about 修: the repair verb appears in any
    sentence about anything getting fixed ("我今天把车修好了"). The object is the
    first content character after the possessive frame, which the frames here
    already put first -- 我/咱/俺, optional measure words, then the noun. Returns
    None when the question has no such character, so nothing is admitted.
    """
    body = re.sub(r'^[\u6211\u54b1\u4ffa]', '', str(question))
    for char in body:
        if '\u4e00' <= char <= '\u9fff' and char not in _FUNCTION_CHARS:
            return char
    return None


def asks_about_self(question):
    """Does the question ask about the speaker's own belongings, not another's?

    A question that asks who holds something ("我这儿放着谁的东西"), or that
    names two owners ("我和小周的伞"), has no single owner to prefer: every side
    is a possible answer, so the existing order stands.
    """
    literal = str(question)
    if not _FIRST_PERSON.search(literal):
        return False
    if _ASKS_PERSON.search(literal):
        return False
    if _PAIRED_PEOPLE.search(literal) or _JOINT_OWNER.search(literal):
        return False
    return True


def bare_pronoun_continuation(turn, text, anchors, texts):
    """Is this turn the referent's own continuation of a described person?

    Only one anchored turn may exist, it must describe a single person, and the
    continuation must be one of the two user turns *after* it — the card allows
    two later turns, not two either side, because a "他" spoken before the person
    was described cannot be that person. The turn has to open with a bare
    singular pronoun ("他只负责登记访客"), carry no quote of somebody else, no
    hearsay and no negation, and must not be a pivot that switches topic
    ("另外，他还是个厨子").
    """
    # Callers normally already have a request-local set. Copying and sorting
    # that entire set for every possible continuation is quadratic in a dense
    # history, even though any non-singleton must be rejected immediately.
    anchors = anchors if isinstance(anchors, (set, frozenset)) else set(anchors)
    if len(anchors) != 1:
        return False
    anchor = next(iter(anchors))
    if not 1 <= turn - anchor <= 2:
        return False
    anchor_text = str(texts.get(anchor, '')).strip()
    if not anchor_text or not single_person_anchor(anchor_text.translate(_BARE_PUNCTUATION)):
        return False
    body = str(text).lstrip().translate(_BARE_PUNCTUATION)
    if not _BARE_PERSON.match(body):
        return False
    # A plural pronoun is a different subject than the one person described.
    if _BARE_PLURAL.match(body):
        return False
    # "他听说……" is somebody else's claim, not the referent's own continuation.
    if _BARE_HEARSAY.match(body):
        return False
    if _BARE_QUOTE.match(body) or _BARE_NEGATION.match(body) or _PIVOT.search(body):
        return False
    # A hypothesis grants the referent nothing: '他要是负责登记访客就麻烦了' says
    # what would happen, not what he does, and '他负责登记访客的话得先打招呼'
    # marks the same thing from behind the clause.
    if _BARE_CONDITIONAL.search(body):
        return False
    # The positive frame: once the pronoun and its sentence adverbs are stripped,
    # the clause has to open with something the person *does*. Exclusions can only
    # ever name the impersonations already seen, so this is the check that keeps
    # the whole family out at once — a noun in the subject slot means somebody
    # else is the subject ('他老婆每天下午也在车间里'), and a one-off event is
    # narration rather than the standing arrangement the question asks about
    # ('他今天买了三斤苹果回家'). Neither needs a vocabulary of roles or names.
    if not _states_a_duty(_duty_after_pronoun(body)):
        return False
    _rest = _duty_after_pronoun(body)
    # Only the first clause decides: a later clause carries its own verb and its
    # own aspect (he kept two dogs, then gave them away is a standing period).
    for _stop in (chr(0xFF0C), chr(0x3002), chr(0xFF01), chr(0xFF1F), chr(0xFF1B)):
        if _stop in _rest:
            _rest = _rest.split(_stop)[0]
    if _ACCOMPLISHED.search(_rest) and not _DURATION_AFTER.search(_rest):
        return False
    _head = _duty_head(_rest)
    if _head is False:
        return False
    if _GENITIVE.search(_rest[len(_head):len(_head) + 1]):
        return False
    if _NOMINAL_TIME.search(_rest):
        return False
    if _STATIVE.search(_rest):
        return False
    # `好` 的两义按位置分：'他做饭好吃' 的 `好...吃` 收在句末，是谓语；'他管好看门
    # 这件事' 的 `好` 后面还接宾语，是动补 '管好'。同一条正则两处都管不到一起。
    if _STATIVE_COMPOUND.search(_rest):
        return False
    if _RELATIVE.search(_rest):
        return False
    return True


def chain_turns(candidates, anchored, anaphoric, limit=2, literal_anchors=None):
    """Turns reachable from an anchored one through a pronoun chain.

    ``candidates`` maps turn number to text for the turns the auxiliary engine
    offered. A pivot turn ("算了还是让邻居帮忙") is admitted only for an anaphoric
    question, and only when it sits next to an admitted turn or names an actor
    that an admitted turn already introduced. A turn repeating such a name is
    admitted too, but only forward: "邻居说……" after the pivot yes, the
    superseded "小卖部老板说要收点钱" before it no. That forward rule is what
    keeps a discarded proposal from riding along on a shared role word.

    ``literal_anchors`` is the subset that the question's own words actually
    reached, before ranked-but-unmatched neighbours were folded in. Only those
    can have introduced a described person: a turn the question never touched
    says nothing about who the question is asking about, so a bare pronoun next
    to it has nothing to attach to. When omitted, every anchor counts as
    literal, which keeps the older single-set callers working.

    ``candidates`` also supplies each anchored turn's own text, which is what
    decides whether an object-pronoun continuation has a single referent: an
    anchor that names two objects by coordination ('我把书架和书桌都搬到楼下
    了') leaves the following '我把它收进车库了' with no unique '它', and
    admitting it would answer a question about the desk with the shelf. A caller
    that offers no text for an anchor cannot prove ambiguity and keeps the old
    behaviour.
    """
    anchored = set(anchored)
    if not anchored or limit <= 0:
        return set()
    literal = anchored if literal_anchors is None else set(literal_anchors) & anchored
    texts = dict(candidates)
    ordered = sorted(texts.items())
    ambiguous = {n for n in anchored
                 if coordinated_anchor_text(texts.get(n, ''))}
    # Actors named by a *pivot* are the ones the speaker actually settled on, so
    # only those may introduce a repeat. Seeding this from the anchored turn
    # would let the superseded proposal back in through its own role word.
    pivoted = {}
    for n in anchored:
        body = str(texts.get(n, '')).lstrip()
        if _PIVOT.search(body):
            for actor in _ACTOR.findall(body):
                pivoted.setdefault(actor, n)
    chained = set()
    # Integer turn IDs need at most five membership probes for a radius of two.
    # Keep admissions live within each ordered scan: later candidates must see
    # a turn admitted earlier in that same pass, not only on the next pass.
    admitted = set(anchored)
    for _ in range(limit):
        grown = False
        for n, text in ordered:
            if n in admitted:
                continue
            if not any(n + offset in admitted for offset in (-2, -1, 1, 2)):
                continue
            body = str(text).lstrip()
            if (not ambiguous & {n + offset for offset in (-1, 0, 1)}
                    and any(n + offset in admitted for offset in (-1, 0, 1))
                    and _OBJECT_PLACEMENT.search(body)):
                # "我把它收进车库的铁皮箱里了" continues the object the question
                # already named, so it needs no pronoun in the question.
                chained.add(n)
                admitted.add(n)
                grown = True
                continue
            if not anaphoric:
                continue
            if bare_pronoun_continuation(n, body, literal, texts):
                # "他只负责登记访客" after "调琴员每天在馆里": the referent is the
                # described person, so this user turn carries that person's own
                # words forward without repeating a name. Only a turn the
                # question's own words reached may stand as that person: an
                # unrelated turn that merely ranked as a neighbour describes
                # nobody the question is about.
                chained.add(n)
                admitted.add(n)
                grown = True
                continue
            if (_OBJECT_PRONOUN.search(body) and body[0] in '我它这那'
                    and not ambiguous & {n + offset for offset in (-2, -1, 0, 1, 2)}):
                # Continuation of the anchored object itself.
                chained.add(n)
                admitted.add(n)
                grown = True
                continue
            if _PIVOT.search(body) and (actors := _ACTOR.findall(body)):
                chained.add(n)
                admitted.add(n)
                for actor in actors:
                    pivoted.setdefault(actor, n)
                grown = True
        for n, text in ordered if pivoted else ():
            if n in admitted or (n - 1 not in admitted and n + 1 not in admitted):
                continue
            actors = set(_ACTOR.findall(str(text))) & set(pivoted)
            if not actors:
                continue
            # Forward only: the settle-on turn must predate the description.
            if all(n > pivoted[actor] for actor in actors):
                chained.add(n)
                admitted.add(n)
                grown = True
        if not grown:
            break
    return chained


# How many times did something happen? "一共问了几次" is answered by the turn
# that numbers the occurrence ("第三次是亲自跑营业厅"), which shares no content
# term with the question at all.
_COUNT_QUESTION = re.compile(r'(?:几|多少)(?:次|遍|回|趟)|一共.*(?:次|遍|回|趟)')
_ORDINAL_OCCURRENCE = re.compile(r'第[一二三四五六七八九十\d]+(?:次|遍|回|趟)|又(?:问|跑|去|打)|再一次|头一\S')
# The turn that names what actually went wrong ("才发现是抄表周期错了") is the
# resolution of the event next to it, and it rarely repeats the question's own
# words.
_RESOLUTION = re.compile(r'才发现|原来|结果是|查出来|发现是|原因是|才知|才知道|才明白')


def adjacent_to_anchor(turn, anchored):
    """Is this turn the neighbour of an anchored one, or next to that neighbour?

    A pronoun question names its subject only indirectly, so the referent is
    stated in a turn that needs one more hop than the question's own lexical
    match ("他每天在家" states who the neighbour is, one turn before "只负责浇水"
    answers what he agreed to do). Anything further away is unrelated.
    """
    return any(turn + delta in anchored for delta in (-2, -1, 0, 1, 2))


class Index:
    """Incremental postings; each request scores only its visible prefix.

    search_many shares one visibility/statistics scan across query variants.
    by_turn only indexes raw source positions; it is never a visibility bypass.
    Callers must still apply the current permitted-turn/cutoff contract.
    """
    def __init__(self):
        self.docs = []
        self.postings = defaultdict(dict)
        self.by_turn = defaultdict(list)

    def add(self, turn, text, role, start=0, available_at=None, dependencies=()):
        terms = Counter(words(text))
        i = len(self.docs)
        self.docs.append({
            'turn': turn, 'text': text, 'role': role, 'start': start,
            'available_at': available_at or turn, 'length': sum(terms.values()),
            'dependencies': tuple(dependencies) or (turn,),
        })
        self.by_turn[turn].append(i)
        for term, tf in terms.items():
            self.postings[term][i] = tf

    def ids_for_turn(self, turn):
        """Snapshot of source IDs; querying an absent turn does not mutate state."""
        return tuple(self.by_turn.get(turn, ()))

    def truncate(self, n):
        # Document IDs form an append-only prefix, also inside each turn's list.
        for i in range(len(self.docs) - 1, n - 1, -1):
            doc = self.docs[i]
            for term in set(words(doc['text'])):
                self.postings[term].pop(i, None)
                if not self.postings[term]:
                    del self.postings[term]
            positions = self.by_turn[doc['turn']]
            positions.pop()
            if not positions:
                del self.by_turn[doc['turn']]
        del self.docs[n:]

    def _visible_view(self, allowed, cutoff):
        valid = {
            i for i, d in enumerate(self.docs)
            if d['turn'] in allowed and d['available_at'] <= cutoff
            and all(n in allowed for n in d['dependencies'])
        }
        average = (sum(self.docs[i]['length'] for i in valid) / len(valid) or 1) if valid else 1
        return valid, average

    def _search_visible(self, query, view, limit, *, evidence=False):
        valid, average = view
        if not valid:
            return []
        scores = defaultdict(float)
        content_hits = set()
        query_terms = set(words(query))
        for term in query_terms:
            postings = [(i, tf) for i, tf in self.postings.get(term, {}).items() if i in valid]
            idf = math.log(1 + (len(valid) - len(postings) + .5) / (len(postings) + .5))
            if _content_anchor(term):
                content_hits.update(i for i, _ in postings)
            for i, tf in postings:
                scores[i] += idf * tf * 2.5 / (
                    tf + 1.5 * (.25 + .75 * self.docs[i]['length'] / average))
        # Do not drop weak candidates: single-character names and paraphrases
        # sometimes have no stronger lexical match. No threshold means a tier
        # cannot itself be interpreted as a "do/don't mention" decision.
        ranked = sorted(scores, key=lambda i: (i not in content_hits, -scores[i], i))
        if evidence:
            # Recall remains permissive through search/search_many. Admission
            # needs a content anchor, except an explicit one-character ID.
            literal = str(query).strip()
            entity_question = _SINGLE_ENTITY_QUESTION.fullmatch(literal)
            entity = entity_question.group(1) if entity_question else literal
            single_id = bool(re.fullmatch(r'[\u4e00-\u9fff]', entity)) and entity not in '我你他她它的了是在吗呢啊'
            anchored_turns = {self.docs[i]['turn'] for i in content_hits}
            anchored_text = {}
            for i in content_hits:
                doc = self.docs[i]
                anchored_text.setdefault(doc['turn'], '')
                anchored_text[doc['turn']] += ' ' + doc['text']
            query_anchors = {term for term in query_terms if _content_anchor(term)}
            asks_assistant = bool(_ASKS_ASSISTANT.search(literal))
            @lru_cache(maxsize=None)
            def supported_neighbor(i):
                doc = self.docs[i]
                return status_clause_supported(doc['turn'], doc['text'],
                                               anchored_text, query_anchors, literal)
            def asked_role_of_anchored_turn(i):
                # "助手当时是怎么说的" makes the other side of an already
                # anchored turn the wanted source, not a new topic.
                doc = self.docs[i]
                return (asks_assistant and doc['role'] == 'assistant'
                        and doc['turn'] in anchored_turns)
            ranked = [i for i in ranked if i in content_hits or
                      (single_id and entity in self.postings and i in self.postings[entity]) or
                      supported_neighbor(i) or asked_role_of_anchored_turn(i)]
            # Keep rank order in the list, but membership is an independent
            # request-local set. Testing each visible document against an
            # ever-growing ranking list makes dense matches quadratic.
            ranked_ids = set(ranked)
            # A status clause ("矮架还没换") shares no anchor with the question, so
            # it never accumulated a score and would never be examined above.
            # Neighbours of an anchored turn are scanned directly, in prefix
            # order, and still need the same marker plus topic test.
            for i in sorted(valid):
                if i in ranked_ids:
                    continue
                doc = self.docs[i]
                if doc['role'] != 'user' or doc['start'] != 0:
                    continue
                if doc['turn'] in anchored_turns:
                    continue
                if supported_neighbor(i):
                    ranked.append(i)
                    ranked_ids.add(i)
            # A count question and a resolution sentence both name the answer
            # through the event's own numbering or outcome, so neither repeats
            # the question's words. Both are still admitted only next to an
            # already anchored turn of the same conversation.
            count_question = bool(_COUNT_QUESTION.search(literal))
            # Anchors are fixed for this query's visible prefix. Rescanning
            # their joined text for every neighbour makes dense histories
            # quadratic. Keep this request-local so future/other queries and
            # rewind branches cannot contribute topic characters.
            anchored_chars = _bare_content_chars(' '.join(anchored_text.values()))
            for i in sorted(valid):
                if i in ranked_ids:
                    continue
                doc = self.docs[i]
                if doc['role'] != 'user' or doc['start'] != 0:
                    continue
                # Turns are integer positions: radius two is five set lookups,
                # regardless of how many turns share the query's anchors.
                if not any(doc['turn'] + offset in anchored_turns for offset in (-2, -1, 0, 1, 2)):
                    continue
                shares_anchor_topic = bool(_bare_content_chars(doc['text'])
                                            & anchored_chars)
                if count_question and _ORDINAL_OCCURRENCE.search(doc['text']):
                    ranked.append(i)
                    ranked_ids.add(i)
                elif _RESOLUTION.search(doc['text']) and shares_anchor_topic:
                    # "才发现是抄表周期错了" resolves the event next to it, but
                    # only when it still talks about that event: an unrelated
                    # "才发现冰箱坏了" must not ride the same marker in.
                    ranked.append(i)
                    ranked_ids.add(i)
            # A speaker's own sentence about the questioned object can miss
            # every anchor while the colleague's sentence hits one: "我伞送去修
            # 理铺了" has no 把伞 bigram and "我那把同款伞" has 同款 in between,
            # so '我那把伞修好了吗' admits only the colleague and the ownership
            # ordering below has nothing to promote. Admit exactly that narrow
            # shape -- first person, then the question's object word within
            # twelve characters (so 我上个月买的那把伞 still counts) -- and only
            # as a neighbour of an already anchored turn (or when nothing is
            # anchored at all, so a two-turn history still answers). The object
            # word is the question's first content character, not any character
            # in it: 修 is shared by "我今天把车修好了" and would admit a car.
            # Nothing is rewritten and no other document is removed.
            self_object = _self_object_char(literal)
            if self_object and asks_about_self(literal):
                window = re.compile(r'[\u6211\u54b1\u4ffa][\u4e00-\u9fff]{0,12}'
                                    + re.escape(self_object))
                for i in sorted(valid):
                    if i in ranked_ids:
                        continue
                    doc = self.docs[i]
                    if doc['role'] != 'user' or doc['start'] != 0:
                        continue
                    if third_party_only(doc['text']):
                        continue
                    if not window.search(doc['text']):
                        continue
                    if anchored_turns and not any(
                            doc['turn'] + offset in anchored_turns
                            for offset in (-2, -1, 0, 1, 2)):
                        continue
                    ranked.append(i)
                    ranked_ids.add(i)
            # Diversify *before* the candidate cap. This is not fact merging:
            # exact repetitions still exist with their own role/turn/time, but
            # cannot consume the entire window before a distinct correction.
            unique, repeats, seen = [], [], set()
            for i in ranked:
                doc = self.docs[i]
                key = (doc['role'], doc['text'])
                (repeats if key in seen else unique).append(i)
                seen.add(key)
            ranked = unique + sorted(repeats, key=lambda i: (-self.docs[i]['turn'], i))
            # Ownership ordering, not filtering. Two people can own the same
            # kind of thing ("我那把伞" / "同事那把同款伞"), so lexical overlap
            # alone puts the colleague's sentence first and a question about my
            # umbrella is answered with theirs. When the question is about the
            # speaker's own thing, the speaker's own sentence comes first and a
            # whole-turn third-party sentence goes last, behind the assistant
            # blocks of the turns in between. Nothing is removed: every admitted
            # document keeps its original text, role and turn; only the order
            # inside this already admitted list changes. A question that names
            # the other person, both owners, or a holder ("我这儿放着谁的东西")
            # is not "about me" and keeps the previous order, and a turn that
            # names the speaker anywhere ("同事把他那把伞放我这儿保管", a quote
            # of me) is not third-party. The caller re-splices the head of this
            # list (ranked[:2] + recent), so an assistant block can still be
            # promoted above a demoted third-party line downstream; what this
            # ordering owns is that the speaker's own sentence leads.
            if asks_about_self(literal):
                def _voice_rank(i):
                    doc = self.docs[i]
                    if doc['role'] != 'user':
                        return 1
                    return 2 if third_party_only(doc['text']) else 0
                # sorted() is stable, so equal voices keep the ranked order and
                # the repeated-turn tail stays where diversification put it.
                ranked = sorted(ranked, key=_voice_rank)
        return ranked[:limit]

    def search(self, query, allowed, cutoff, limit):
        return self._search_visible(query, self._visible_view(allowed, cutoff), limit)

    def anchored_turns(self, queries, allowed, cutoff):
        """Turns sharing at least one content anchor with any query.

        This is the same anchor set admission uses, exposed so an auxiliary
        route cannot claim a turn the lexical index has no content overlap for.
        """
        view = self._visible_view(allowed, cutoff)
        valid, _ = view
        result = set()
        for query in queries or ():
            for term in set(words(query)):
                if not _content_anchor(term):
                    continue
                result.update(self.docs[i]['turn'] for i in self.postings.get(term, ())
                              if i in valid)
        return result

    def content_terms(self, queries, *, excluded=()):
        """Content anchors of the queries, minus terms excluded by the caller.

        The exclusion exists because identity words ("那个""指的是") are content
        anchors for lexical ranking yet name no subject; a turn that matches only
        those is not about the question.
        """
        skip = set(excluded)
        result = set()
        for query in queries or ():
            result |= {term for term in content_anchors(query) if term not in skip}
        return result

    def search_many(self, queries, allowed, cutoff, limit):
        queries = list(queries)
        if not queries:
            return []
        view = self._visible_view(allowed, cutoff)
        return [self._search_visible(query, view, limit) for query in queries]

    def search_evidence(self, queries, allowed, cutoff, limit):
        """Content-backed, repetition-diverse candidates, not a truth judgment.

        Visible statistics and grouping use only admitted prefix documents.
        Semantic query expansion and auxiliary event/date routes may separately
        supply paraphrases or context; they cannot bypass source permissions.
        """
        queries = list(queries)
        if not queries:
            return []
        view = self._visible_view(allowed, cutoff)
        return [self._search_visible(query, view, limit, evidence=True) for query in queries]
