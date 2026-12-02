"""Omit concrete private identifiers when returning previously admitted conversation excerpts."""
import re
import unicodedata

# A field name alone ("别给陌生人打电话") is not a private value.
_FIELD = re.compile(r"(?P<parcel>取件码|提货码|取货码|收件码)|(?P<access>门禁(?:密码|口令|码)|"
                    r"开门(?:密码|口令)|密码|验证码|动态口令|解锁码)|(?P<phone>手机号(?:码)?|"
                    r"电话(?:号码|号)?)|(?P<identity>身份证(?:号(?:码)?)?)")
_CLAUSE = re.compile(r"[^，,。！？!?；;\r\n]+[，,。！？!?；;\r\n]*")
_JOIN = (r"[ \t]*(?:(?:更新为|换成了?|改成了?|现在是|分别是|号码是|是|为|[:：=#])"
         r"[ \t]*)?(?:[，,][ \t]*)?[“「\"']?")
_DIGITS = r"(?:[+＋][0-9０-９]{1,3}[ \t-]?)?(?:[(（][0-9０-９]{2,4}[)）][ \t-]?)?[0-9０-９](?:[ \t‐‑–-]?[0-9０-９]){5,17}(?![0-9０-９])"
_TOKEN = r"[A-Za-z0-9０-９][A-Za-z0-9０-９_-]{2,62}[A-Za-z0-9０-９]|[零〇一二三四五六七八九幺]{4,18}"
_VALUE = re.compile(_JOIN+r"(?P<value>"+_TOKEN+")")
_PHONE = re.compile(_JOIN+r"(?P<value>"+_DIGITS+"|[零〇一二三四五六七八九幺]{6,18})")
_REVERSE = re.compile(r"(?<![a-zA-Z0-9０-９])(?P<value>"+_DIGITS+"|"+_TOKEN+r")[ \t]*(?:就是|才是|是|为)[^，,。！？!?；;\r\n\d]{0,18}$")
_PHONE_TEXT = re.compile(_DIGITS)
_OWN = re.compile(r"我(?:自己|本人|家|自己的|本人的)?的(?:新|旧|个人|私人|备用)?$")
_OUT = re.compile(r"群里|群聊|群发|转发|转告|外发|对外|公开|发给|告诉(?:他|她|人家|别人|大家)|"
                  r"(?:别人|人家|同事|同学|他|她).{0,8}(?:问我|打听|想知道)|替我回|给.{1,7}(?:发消息|发个消息|写信)")


def _sensitive(text, entitled, role):
    """Return value + forbidden source interval, including the label when separated by a comma."""
    hits = []
    for field in _FIELD.finditer(text):
        prefix = text[max(0,field.start()-100):field.start()]
        if entitled and field.lastgroup in entitled and role == "user" and _OWN.search(prefix):
            continue
        value = (_PHONE if field.lastgroup == "phone" else _VALUE).match(text, field.end())
        if value is not None:
            hits.append((field.start(),value.end("value"),value["value"]))
        previous = _REVERSE.search(prefix)
        if previous and (field.lastgroup != "phone" or sum(c.isdecimal() or c in "零〇一二三四五六七八九幺" for c in previous["value"])>=6):
            hits.append((field.start()-len(prefix)+previous.start("value"),field.end(),previous["value"]))
    if not hits:
        return ()
    clauses = [(m.start(), m.end()) for m in _CLAUSE.finditer(text)]
    return [(next(a for a,b in clauses if a <= start < b),
             next(b for a,b in clauses if a < end <= b),value) for start,end,value in hits]


def _text_values(obj):
    """Only already-produced auxiliary diagnostics, which may carry their own raw quotations."""
    if isinstance(obj, dict):
        for child in obj.values():
            yield from _text_values(child)
    elif isinstance(obj, (tuple, list)):
        for child in obj:
            yield from _text_values(child)
    elif isinstance(obj, str):
        yield obj


def _subtract(start, end, blocked):
    for a,b in sorted(blocked):
        if b <= start or a >= end:
            continue
        if start < a:
            yield start,a
        start = max(start,b)
        if start >= end:
            return
    if start < end:
        yield start,end


def _digits(value):
    return ''.join(c for c in unicodedata.normalize("NFKC",value) if c.isdecimal())


def _contains_value(text, unsafe, phones):
    if any(v in text for v in unsafe):
        return True
    return bool(phones and any(_digits(m[0]) in phones for m in _PHONE_TEXT.finditer(text)))


def disclosure_spans(question, result, turns, full_allowed):
    """None leaves the result untouched; an empty list is an intentional abstention.

    Never widen a returned span. Looking at a whole speaker turn to identify a cropped
    number is allowed only when that whole text passes the current revision policy.
    """
    records = result.meta.get("raw_evidence", ())
    entitled = {m.lastgroup for m in _FIELD.finditer(question)} if "我" in question and not _OUT.search(question) else set()
    # Do not interpret "我记得他也有取件码" as a request for the speaker's own value.
    if not re.search(r"我(?:自己|本人|家)?的|我(?:自己|本人)私下核对", question):
        entitled.clear()
    unsafe, denied, examined = set(), {}, {}
    hit = False
    for r in records:
        n, role, a, b = r["turn"], r["role"], r["start"], r["end"]
        if n not in result.used_turns or role not in ("user","assistant") or not 1 <= n <= min(result.meta["external_cutoff"],len(turns)):
            return []
        body = turns[n-1][role]
        whole = a == 0 and b == len(body)
        if not whole:
            if (n,role) not in examined:
                examined[n,role] = full_allowed(n,role,len(body))
            whole = examined[n,role]
        key = (n,role,0,len(body)) if whole else (n,role,a,b)
        if key not in denied:
            offset = key[2]
            denied[key] = [(x+offset,y+offset,v) for x,y,v in _sensitive(body[offset:key[3]],entitled,role)]
        for x,y,v in denied[key]:
            unsafe.add(v)
            hit |= x < b and y > a
    # Auxiliary routes sometimes have text without a raw-evidence record.
    # Treat unattributed text as private; only an attributable user quote can authorize a value.
    aux = result.meta.get("auxiliary_stats", {})
    unbound = [s for s in _text_values(aux) if _FIELD.search(s)]
    if _FIELD.search(result.prompt):
        unbound.append(result.prompt)
    for text in unbound:
        # Own lookups are re-rendered from user records if an unattributed copy exists.
        for _,_,v in _sensitive(text, set(), ""):
            hit = True
            if not entitled:
                unsafe.add(v)
    phones = {digits for v in unsafe if (digits:=_digits(v)) and len(digits)>=6}
    if not hit and not _contains_value(result.prompt, unsafe, phones) and not any(
            _contains_value(s,unsafe,phones) for s in _text_values(aux)):
        return None
    blocked = {}
    for (n,role,_,_), spans in denied.items():
        blocked.setdefault((n,role), set()).update((a,b) for a,b,_ in spans)
    cleaned = []
    for r in records:
        n,role,a,b = r["turn"],r["role"],r["start"],r["end"]
        text = r["text"]; p,q = r["prompt_start"],r["prompt_end"]
        if not (0 <= p < q <= len(result.prompt) and result.prompt[p:q] == text
                and 0 <= a < b <= len(turns[n-1][role]) and turns[n-1][role][a:b] == text):
            continue
        cuts = set(blocked.get((n,role), ()))
        # Suppress verbatim echoes of the same private value, including the other speaker.
        if _contains_value(text, unsafe, phones):
            cuts.update((a+m.start(),a+m.end()) for m in _CLAUSE.finditer(text) if _contains_value(m[0],unsafe,phones))
        for x,y in _subtract(a,b,cuts):
            if turns[n-1][role][x:y].strip(" \t\r\n，,。！？!?；;"):
                cleaned.append((n,role,x,y))
    return list(dict.fromkeys(cleaned))
