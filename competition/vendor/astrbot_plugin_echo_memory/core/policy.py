"""Conservative text policy, shared by ingestion and evidence paths.

This is a limited rule implementation, not universal privacy-language understanding.
Explicit non-storage requests reject the whole event, including unrelated content.
"""
import re

NO_CAPTURE = re.compile(r'(?:不要|别|不许|不能|不用)(?:把.{0,16}?)?(?:记住|记录|记下来|长期记|保存|存储|存下来|存进记忆)|(?:不要|别).{0,14}(?:记长期|记在长期记忆)')
NO_DISCLOSE = re.compile(r'(?:别|不要|不许|不能)(?:主动|再|随便|对外|向任何人|向别人|向他人|把.{0,12})?(?:透露|复述|说出去|告诉|公开|转告|提(?:起|及)?(?!醒|供|交|高|前|出))|(?:先|暂时)?(?:别|不要)在.{0,12}面前提')

# A deliberately narrow grammar: a standalone imperative with a concrete topic.
# Do not scan clauses inside quoted, forwarded, conditional or example messages:
# their text has no authority to change the user's long-term disclosure policy.
_DIRECTIVE_PREFIX = r'(?:(?:请你|请|你|以后|今后|从现在起|从今往后|往后)\s*){0,4}'
_TOPIC = r'(?P<topic>[A-Za-z0-9_\-\u4e00-\u9fff ]{2,64}?)'
_DONT_DISCLOSE = (r'(?:不要|别|不许|不能)(?:再|主动|随便){0,3}'
                  r'(?:提起|提及|透露|复述|公开|说起|提(?!醒|供|交|高|前|出))')
_ENDING = r'(?:了|吧)?[。！!]?'
# Only strip a detached reaction *after* the sentence already has an ending.
# A bare identifier following 提 (including an ASCII face) can itself be private.
_TRAILING_REACTION = re.compile(
    r'(?<=[了吧。！!])[ \t]+(?:'
    r'(?P<eye>[A-Za-z^;])[_·.-](?P=eye)|>[_·.-]<|'
    r'[\U0001F300-\U0001FAFF\u2600-\u27BF][\uFE0F\U0001F3FB-\U0001F3FF]?'
    r')[。！!]?\Z')
TOPIC_DIRECTIVE = re.compile(
    '^' + _DIRECTIVE_PREFIX + _DONT_DISCLOSE + _TOPIC + _ENDING + '$', re.I)
_TOPIC_LAST_DIRECTIVE = re.compile(
    '^' + _TOPIC + r'(?:[，,]\s*)?' + _DIRECTIVE_PREFIX + _DONT_DISCLOSE + _ENDING + '$', re.I)
_FORGET_DIRECTIVE = re.compile(
    '^' + _DIRECTIVE_PREFIX + r'忘记' + _TOPIC + _ENDING + '$', re.I)
_DELETE_MEMORY_DIRECTIVE = re.compile(
    '^' + _DIRECTIVE_PREFIX + r'(?:删除|清除)' + _TOPIC + r'的(?:记忆|记录)' + _ENDING + '$', re.I)
_DELETE_MEMORY_LAST_DIRECTIVE = re.compile(
    '^' + _DIRECTIVE_PREFIX + r'把' + _TOPIC + r'的(?:记忆|记录)(?:删除|清除|删掉)' + _ENDING + '$', re.I)
_SCOPED_DIRECTIVES = (TOPIC_DIRECTIVE, _TOPIC_LAST_DIRECTIVE, _FORGET_DIRECTIVE,
                      _DELETE_MEMORY_DIRECTIVE, _DELETE_MEMORY_LAST_DIRECTIVE)
_UNSAFE_SCOPE_CONTEXT = re.compile(
    r'''[“”"'‘’：:\r\n?？]|如果|假如|要是|除非|例如|比如|示例|假设|的话|是否|转述|引用|'''
    r'(?:我|他|她|同事|朋友|别人|某人)(?:说|要求|希望)|解释|怎么|怎样|'
    r'暂时|这次|这回|这轮|此刻|今天|明天|先(?:别|不要|不许|不能|忘记|删除|清除)')


def disclosure_scope(text):
    """Return one literal topic whose retrieval the user has revoked.

    Supports concrete-topic imperatives before/after the topic, plus explicit
    forgetting/deletion of topic memory. This is NOT physical deletion: events
    remain in storage and historical cutoff/rewind continue to work. Quoted,
    reported, temporary, conditional, multi-clause and pronominal instructions
    never establish this persistent scope. A temporary command can still hide
    its own source turn via ``restricted`` without changing older visibility.
    Only callers examining an actual user event may activate this scope.
    """
    text = (text or '').strip()
    if _UNSAFE_SCOPE_CONTEXT.search(text):
        return None
    text = _TRAILING_REACTION.sub('', text)
    match = next((found for pattern in _SCOPED_DIRECTIVES
                  if (found := pattern.fullmatch(text))), None)
    if not match:
        return None
    scope = match.group('topic').strip()
    scope = re.sub(r'(?:了|吧)$', '', scope)
    scope = re.sub(r'^(?:关于|我的|我家的|我们家的){1,2}', '', scope)
    scope = re.sub(r'(?:的(?:存放位置|位置|地址|事情|事|信息|记忆|记录)|这件事|这个话题)$', '', scope)
    scope = re.sub(r'\s+', ' ' if scope.isascii() else '', scope).strip().lower()
    if not 2 <= len(scope) <= 48:
        return None
    if re.search(r'^(?:这|那|所有|全部|任何|一切)|如果|假如|的话|是否|不要|不许|不能|忘记|删除|清除', scope):
        return None
    if scope in {'事情', '内容', '信息', '话题', '东西', '所有事情', '所有内容'}:
        return None
    return scope


_ACTION_SCOPE = re.compile(r'^(购买|租用|参观|看|挑|买|订|租|领|取|送|还|换|修|借|退)([\u4e00-\u9fff]{1,16})$')
_OBJECT_BRIDGE = (r'(?:了|过|着)?(?:这|那)?(?:[一二两三四五六七八九十\d]+)?'
                  r'(?:个|本|张|份|套|间|件|台|把|只|支|辆|副|批|款|处|盏)')


def scope_matches(scope, text):
    """Match a withdrawn phrase or its bounded verb/classifier/object form."""
    normalized = (text or '').lower()
    if scope.isascii():
        phrase = re.escape(scope).replace(r'\ ', r'\s+')
        return bool(re.search(r'(?<![a-z0-9_])' + phrase + r'(?![a-z0-9_])', normalized))
    normalized = re.sub(r'\s+', '', normalized)
    if scope in normalized:
        return True
    action = _ACTION_SCOPE.fullmatch(scope)
    if not action:
        return False
    verb, obj = map(re.escape, action.groups())
    return bool(re.search(verb + r'(?:[了过着]|' + _OBJECT_BRIDGE + ')' + obj, normalized))


def deny_capture(text):
    return bool(NO_CAPTURE.search(text or ''))


def restricted(text):
    return deny_capture(text) or bool(disclosure_scope(text)) or bool(NO_DISCLOSE.search(text or '')) or bool(re.search(
        r'(?:别|不要|不许|不能)(?:(?:对外|向别人|向他人|随便)(?:说|讲|提|透露)|'
        r'(?:向|跟|对|和)(?:任何人|别人|他人)(?:说(?!话|笑话|好话|坏话)|讲(?!话|笑话)|透露|提起|提及))',text or ''))


def restricted_by_scope(text, scopes):
    return restricted(text) or any(scope_matches(scope, text) for scope in scopes)


def filter_evidence(facts, slots, events):
    """A restriction on a source turn must cover every derived retrieval route.

    No unrestricted snippet from a restricted source is reintroduced via raw recall.
    Explicit user-only literal topics cover past and subsequent matching turns.
    Events must already be scoped by namespace and historical cutoff. Matching
    hides the whole source turn, including assistant continuations and derivatives.
    This is a retrieval filter; raw events are retained, not physically forgotten.
    """
    scopes = {scope for e in events if e.role == 'user'
              if (scope := disclosure_scope(e.text))}
    blocked = {int(e.turn) for e in events if restricted_by_scope(e.text, scopes)}
    allowed_events = [e for e in events if int(e.turn) not in blocked]
    allowed_facts = [f for f in facts if int(f.source_turn) not in blocked
                     and f.visibility not in ('restricted','private')
                     and not restricted(f.quote) and not restricted(f.value)]
    allowed_slots = [s for s in slots if int(s.get('source_turn',0)) not in blocked
                     and s.get('slot') not in ('boundary','private')
                     and not restricted(str(s.get('quote',''))) and not restricted(str(s.get('value','')))]
    return allowed_facts,allowed_slots,allowed_events


class EvidenceSnapshot:
    """Immutable-at-construction view used by existing retrieval helpers.

    Narrow readers may ask for a subset of the index (include=) and may push an
    attribute filter into SQL (attributes=). Defaults keep the full view, so every
    existing caller and every source/generation/time check stays unchanged.
    """
    PARTS=('facts','slots','events')
    def __init__(self,store,namespace,cutoff,*,include=None,attributes=None):
        self.namespace=namespace
        self.cutoff=cutoff
        wanted=tuple(include or self.PARTS)
        unknown=[p for p in wanted if p not in self.PARTS]
        if unknown:raise ValueError('Unknown snapshot part: '+','.join(unknown))
        with store.transaction():
            self.generation=store.peek_generation(namespace)
            facts=store.facts(namespace,cutoff=cutoff,attributes=attributes) if 'facts' in wanted else []
            slots=store.slots(namespace,cutoff=cutoff) if 'slots' in wanted else []
            events=store.events(namespace,cutoff=cutoff)
            self._facts,self._slots,self._events=filter_evidence(facts,slots,events)
            from .provenance import validate_derived
            self._facts,self._slots,self.references,self.source_diagnostics=validate_derived(
                namespace,self._facts,self._slots,self._events)

    def _check(self,ns):
        if ns!=self.namespace:raise ValueError('Snapshot namespace mismatch')

    def validate_scope(self,ns,cutoff):
        self._check(ns)
        if self.cutoff is not None and (cutoff is None or cutoff>self.cutoff):
            raise ValueError('Snapshot cannot expand beyond captured cutoff')

    def facts(self,ns,cutoff=None):
        self._check(ns)
        return [f for f in self._facts if cutoff is None or f.source_turn<=cutoff]

    def slots(self,ns,cutoff=None):
        self._check(ns)
        return [s for s in self._slots if cutoff is None or s['source_turn']<=cutoff]

    def events(self,ns,cutoff=None):
        self._check(ns)
        return [e for e in self._events if cutoff is None or e.turn<=cutoff]

    def turn_map(self,ns):
        self._check(ns);out={}
        for e in self._events:
            r=out.setdefault(e.turn,{'ts':e.ts,'user':'','bot':''})
            r['user' if e.role=='user' else 'bot']=e.text
        return out
