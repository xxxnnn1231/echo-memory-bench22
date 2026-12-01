"""规则抽取：把每条原话拆成原子事实与槽位。

为什么先用规则：抽取必须可审计、可离线、零成本；模型只做规则覆盖不到的
长句改写。所有 fact 都要求 quote 是原文连续子串，写入前后都能对得上。
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Iterable

from .dates import fmt, resolve_dates, parse_ts
from .text import normalize_slot


def _rel(text: str, ts: str) -> tuple[str, str]:
    """Complete, source-grounded date -> (ISO date, exact phrase).

    Use the same span-aware parser as the agenda. In particular, an explicit
    month cannot be replaced by an inner ``月3日`` match in the current month.
    """
    try:
        found = resolve_dates(text, parse_ts(ts))
    except Exception:
        return "", ""
    if not found:
        return "", ""
    _start, _end, phrase, target, _recurring = found[0]
    return target.isoformat(), phrase

MONTH_DAY = re.compile(r"(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]")

#: 普通的数量词不构成日期。
#: 只有「月/号/日/年」这种单位才可能是日期。
_ORDINAL_OK = re.compile(r"[月日号年]")

SENT_SPLIT = re.compile(r"[。！？!?；;\n]+")

# 模态：明确“只是计划/假设/转述”的句子不能当既成事实
MODAL_PATTERNS: list[tuple[str, str]] = [
    ("hypothetical", r"如果|假如|要是|万一|假设"),
    ("plan", r"打算|准备|计划|想|要|会|准备去|明天要|下周要"),
    ("dream", r"梦到|梦见|做梦"),
    ("rumor", r"听说|据说|说|讲|转述|他告诉|她告诉"),
    ("negated", r"不是|没有|没|并不|别|不要|不用"),
]
MODAL_RANK = {"statement": 5, "plan": 4, "commitment": 5, "rumor": 3,
              "hypothetical": 1, "dream": 1, "negated": 2}

NEGATION = re.compile(r"(不|没|别|无|未)(?![\u4e00-\u9fff]*过)")

# 关系/主体识别
THIRD_PARTY_CUES = re.compile(r"(他|她|他们|她们|朋友|同事|老公|老婆|妈|爸|儿子|女儿|表弟|表妹|哥|姐|弟|妹|邻居|老板|师傅|老师|同学)")


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT.split(text or "") if s.strip()]


def detect_modal(text: str) -> str:
    for name, pat in MODAL_PATTERNS:
        if re.search(pat, text):
            return name
    return "statement"


# ---------------- 纠错识别 ----------------
#: 纠错句的三种明确形态。只认这三种，宁可漏也不错：
#:   ①「…实际是 Y / 其实是 Y / 准确说是 Y」
#:   ②「不是 A，是 B / 不是 A，而是 B」
#:   ③「是 B，不是 A」
#: 一句更正可同时带日期。分别保存新说法和被否定的旧说法。
CORRECTION_CUE = re.compile(
    r"(?:更正|纠正|说错|记错|写错|搞错|改口|说反|(?:其实|实际|准确|正确)(?:上)?(?:是|应为|应该是|叫))"
)
CORRECTION_NEW = re.compile(r"(?:其实|实际|准确|正确)(?:上)?(?:是|应为|应该是|叫|叫做)\s*([^，。；、,.;\s]{1,30})")
CORRECTION_NOT_THEN = re.compile(r"不是\s*([^，。；、,.;\s]{1,20})\s*[，,、]\s*(?:而是|是)\s*([^，。；、,.;\s]{1,20})")
CORRECTION_THEN_NOT = re.compile(r"(?:是|应为|应该是|叫)\s*([^，。；、,.;\s]{1,20})\s*[，,、]\s*不是\s*([^，。；、,.;\s]{1,20})")

def extract_correction(sent: str) -> dict | None:
    """识别纠错句 -> {value, old, quote}；认不出返回 None。

    value 是纠正后的正确说法，old 是被否掉的旧说法（可能为空串）。
    """
    text = sent or ""
    # 「不是 A，是 B」「是 B，不是 A」本身就是纠错形态，不需要额外的提示词。
    m0 = CORRECTION_NOT_THEN.search(text)
    if m0 and m0.group(2).strip():
        return {"value": m0.group(2).strip(), "old": m0.group(1).strip(), "quote": text}
    m0 = CORRECTION_THEN_NOT.search(text)
    if m0 and m0.group(1).strip():
        return {"value": m0.group(1).strip(), "old": m0.group(2).strip(), "quote": text}
    if not CORRECTION_CUE.search(text):
        return None
    m = CORRECTION_NEW.search(text)
    if m:
        new = m.group(1).strip()
        if not new:
            return None
        old = ""
        neg = re.search(r"不是\s*([^，。；、,.;\s]{1,20})", text)
        if neg:
            old = neg.group(1).strip()
        if not old:
            # 旧值也可以跟在发言动词后面。
            said = re.search(r"(?:我说|我说的是|我叫|记成|写成|说的是)\s*([^，。；、,.;\s]{1,20})", text)
            if said:
                old = said.group(1).strip()
        return {"value": new, "old": old, "quote": text}
    m = CORRECTION_NOT_THEN.search(text)
    if m and m.group(2).strip():
        return {"value": m.group(2).strip(), "old": m.group(1).strip(), "quote": text}
    m = CORRECTION_THEN_NOT.search(text)
    if m and m.group(1).strip():
        return {"value": m.group(1).strip(), "old": m.group(2).strip(), "quote": text}
    return None

ORG_SUFFIX = re.compile(r"(馆|公司|店|厂|院|校|局|站|中心|超市|餐厅|医院|学校)$")
TIDY_NOISE = re.compile(r"^(?:在|去|到|我|是|做|干)+|(?:一家|一个|这个|那个|我们|他们|自己)")


def _tidy(value: str) -> str:
    """取槽位值时去掉主语、介词和量词前缀。"""
    out = TIDY_NOISE.sub("", (value or "").strip())
    return out.strip("的 ")[:12]


def _is_substring(quote: str, source: str) -> bool:
    q = re.sub(r"\s+", "", quote or "")
    s = re.sub(r"\s+", "", source or "")
    return bool(q) and q in s


# ---------------- 槽位规则 ----------------

# Formal self-identification only. Nicknames, questions and conditions stay in raw evidence.
NAME_PATTERNS = [
    re.compile(r"(?:^|[，,。；;！!\n]|更正[：:]?|其实|之前说错了[：:]?)\s*(?:我叫作|我叫|我名字叫|我的(?:名字|姓名)(?:是|叫|写作)|本人叫|我的全名是|我全名是)([\u4e00-\u9fff]{2,6})(?=$|[，,。；;！!\s])"),
]

def _formal_names(src: str) -> list[dict]:
    result = []
    for clause in re.split(r"[。；;！!\n]", src):
        # Refuse to promote interrogative, quoted, reported or hypothetical identity.
        if re.search(r"[？?]|什么|怎么|咋|是否|假如|如果|假设|梦|扮演|他说|她说|[‘’“”\"']", clause):
            continue
        for pattern in NAME_PATTERNS:
            for match in pattern.finditer(clause):
                name = match.group(1)
                if re.search(r"不是|别|不要|就行|就好|记得|起来|帮忙|过来|一声|一下|吧$|吗$", name):
                    continue
                result.append({"slot": "name", "value": name,
                               "quote": match.group(0).strip(), "confidence": 0.85})
    return result

AGE_PATTERN = re.compile(r"(?:我)?(\d{1,2})\s*岁|今年\s*(\d{1,2})|(\d{1,2})\s*了\s*$")
BIRTHDAY_PATTERN = re.compile(r"(?:生日|出生)(?:是|在)?\s*(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]")
JOB_PATTERN = re.compile(
    # 在机构后面直接陈述的职务优先。
    r"(?:在[^，。；,\n]{0,8})?(?:做|干|当)([^，。；,\n]{0,8}?(?:技师|工程师|护士|医生|老师|教师|员|师|匠|工))"
    r"|(?:我|本人)?(?:现在)?(?:在|是|干|做)([^，。；,\n]{0,12}?(?:工作|上班|店|公司|厂|医院|学校|图书馆|超市|餐厅))"
    r"|(?:我是|当)([^，。；,\n]{0,8}?(?:员|师|护士|司机|店员|老板|管理员|老师|医生))"
    # 职业活动也可以用动词加专业领域表达。
    r"|(?:在[\u4e00-\u9fff]{2,8})?(?:做|干)([\u4e00-\u9fff]{2,10}?(?:工程|设计|开发|运营|销售|会计|教师|建筑|研究|审计|策划|编程))"
)
PLACE_PATTERN = re.compile(
    r"(?:我)?(?:住在|家在|搬到|现在在|人在)([\u4e00-\u9fff]{2,10})(?:市|区|县|镇|小区|附近)?"
    # 从活动动词之前提取地名。
    r"|(?:在|去|到)([\u4e00-\u9fff]{2,8}?)(?:市|区|县)?(?:做|干|工作|上班|出差|生活|住)"
)
DEBT_PATTERN = re.compile(r"(?:欠|还[你他她]|答应|说好|约好|承诺|讲完|还差|剩下)")
PREFER_PATTERN = re.compile(r"(?:我)?(?:喜欢|爱吃|爱喝|讨厌|不喜欢|习惯|受不了|怕|最爱)([^，。；,\n]{1,24})")
BOUNDARY_PATTERN = re.compile(r"(?:别|不要|不用|不许|不能)(?:问|提|说|记|存|告诉|写|管)[^，。；,\n]{0,20}|(?:不想|不愿)(?:说|提|聊)[^，。；,\n]{0,20}")
REMIND_PATTERN = re.compile(r"(?:提醒我|记得|别忘|叫我)([^，。；,\n]{1,30})")


def _extract_slots_raw(text: str, ts: str, turn: int) -> list[dict]:
    """从一句原话里抽槽位。返回 [{slot, value, quote, confidence}]。"""
    found: list[dict] = []
    src = text or ""

    found.extend(_formal_names(src))

    for m in re.finditer(r"(?:我)?(\d{1,2})\s*岁", src):
        age = m.group(1)
        found.append({"slot": "age", "value": age, "quote": m.group(0), "confidence": 0.8})
    m = re.search(r"(\d{1,2})\s*$", src.strip())
    if m and ("我" in src and re.search(r"我叫[\u4e00-\u9fff]{2,4}", src)):
        found.append({"slot": "age", "value": m.group(1), "quote": m.group(0), "confidence": 0.6})

    for m in BIRTHDAY_PATTERN.finditer(src):
        month, day = int(m.group(1)), int(m.group(2))
        found.append({
            "slot": "birthday",
            "value": f"{month:02d}-{day:02d}",
            "quote": m.group(0),
            "confidence": 0.8,
        })

    # 同一句有多个匹配时，优先保留较长的职务描述。
    jobs = []
    for m in JOB_PATTERN.finditer(src):
        value = _tidy(next((g for g in m.groups() if g), ""))
        if value:
            jobs.append((value, m.group(0)))
    if jobs:
        value, quote = max(jobs, key=lambda kv: len(kv[0]))
        found.append({"slot": "job", "value": value, "quote": quote, "confidence": 0.7})

    for m in PLACE_PATTERN.finditer(src):
        value = _tidy(next((g for g in m.groups() if g), ""))
        # 带机构后缀的名称留在原话里。
        if len(value) >= 2 and not ORG_SUFFIX.search(value):
            found.append({"slot": "place", "value": value, "quote": m.group(0), "confidence": 0.65})

    for m in PREFER_PATTERN.finditer(src):
        value = m.group(0).strip()
        if len(value) >= 2:
            found.append({"slot": "prefer", "value": value, "quote": m.group(0), "confidence": 0.65})

    if BOUNDARY_PATTERN.search(src):
        found.append({"slot": "boundary", "value": src.strip()[:80], "quote": BOUNDARY_PATTERN.search(src).group(0), "confidence": 0.7})

    for m in REMIND_PATTERN.finditer(src):
        value = m.group(1).strip()
        if len(value) >= 2:
            found.append({"slot": "remind", "value": value, "quote": m.group(0), "confidence": 0.6})

    iso, phrase = _rel(src, ts)
    if DEBT_PATTERN.search(src):
        found.append({
            "slot": "debt",
            "value": src.strip()[:120],
            "quote": DEBT_PATTERN.search(src).group(0),
            "confidence": 0.6,
            "date_hint": iso,
        })

    # 日期一律单独成槽，方便时间题
    if iso:
        found.append({
            "slot": "date",
            "value": iso,
            "quote": phrase,
            "confidence": 0.55,
            "date_phrase": phrase,
        })
    return found


THIRD_PREFIX = re.compile(r"^(?:我(?:的)?(?:同事|朋友|姐姐|妹妹|哥哥|弟弟|妈妈|爸爸|父亲|母亲|妻子|丈夫)|他|她|他们|她们)")


def extract_slots(text: str, ts: str, turn: int) -> list[dict]:
    """Conservative user slots; third-party text remains available as sourced raw evidence.

    This does not resolve arbitrary coreference or mixed-subject clauses.
    """
    out = []
    for sent in sentences(text):
        if THIRD_PREFIX.match(sent):
            continue
        out.extend(_extract_slots_raw(sent, ts, turn))
    return out


# ---------------- 事实规则 ----------------

def _stamp(value: str, sent: str, iso: str) -> str:
    """根据本轮已经解析的日期为月日补全年份，保留原话。"""
    if not value or not iso:
        return value
    m = MONTH_DAY.search(value)
    if m and "年" not in value:
        return "%d年%s月%s日%s" % (iso[:4] and int(iso[:4]), m.group(1), m.group(2), value)
    return value


def extract_facts(text: str, ts: str, turn: int, speaker: str = "user") -> list[dict]:
    """一句原话 -> 多条原子事实。"""
    facts: list[dict] = []
    for sent in sentences(text):
        if not sent:
            continue
        modal = detect_modal(sent)
        iso, _p = _rel(sent, ts)
        # 主体归属：句子提到第三方且不是“我”作主语时，主体给第三方
        subject = "user"
        if speaker == "bot":
            subject = "assistant"
        else:
            m = THIRD_PARTY_CUES.search(sent)
            first_person = re.search(r"^我|^咱|^自己", sent.strip()) and not THIRD_PREFIX.match(sent.strip())
            if m and not first_person:
                subject = f"third:{m.group(1)}"

        # 纠错句优先：它讲的是「把某件事改过来」，不能当普通陈述吞掉。
        corr = extract_correction(sent) if speaker != "bot" else None
        if corr:
            facts.append({
                "source_turn": turn,
                "source_ts": ts,
                "subject": "user",
                "attribute": "utterance",
                # 更正的索引文本同时保留新值以及被撤回的值，引用仍来自原句。
                "value": (("纠正是%s，原来说的%s不对" % (corr["value"], corr["old"]))
                          if corr["old"] else ("纠正是%s" % corr["value"]))[:500],
                "modality": "statement",
                "condition": "",
                "valid_from": iso,
                "valid_until": "",
                "visibility": "normal",
                "quote": sent[:600],
                "confidence": 0.8,
                # 1 = 这条与旧说法冲突，写库时由 store 去作废旧值并补上下文
                "replaces": 1,
                "tags": ["correction"],
                "payload": {"correction": {"old": corr["old"], "new": corr["value"]},
                            "sentence": sent[:400]},
            })

        slots = extract_slots(sent, ts, turn)
        if slots:
            for s in slots:
                facts.append({
                    "source_turn": turn,
                    "source_ts": ts,
                    "subject": subject,
                    "attribute": s["slot"],
                    "value": _stamp(str(s["value"])[:500], sent, iso),
                    "modality": modal if modal != "statement" else "statement",
                    "condition": sent[:200] if modal == "hypothetical" else "",
                    "valid_from": s.get("date_hint") or iso,
                    "valid_until": "",
                    "visibility": "restricted" if s["slot"] == "boundary" else "normal",
                    "quote": s["quote"][:600],
                    "confidence": s["confidence"],
                    "tags": [s["slot"]],
                    "payload": {"date_phrase": s.get("date_phrase", ""), "sentence": sent[:400]},
                })
        else:
            # 没抽到槽位也留一条“原始命题”，保证检索有据可依
            facts.append({
                "source_turn": turn,
                "source_ts": ts,
                "subject": subject,
                "attribute": "utterance",
                "value": _stamp(sent[:400], sent, iso),
                "modality": modal,
                "condition": "",
                "valid_from": iso,
                "valid_until": "",
                "visibility": "normal",
                "quote": sent[:600],
                "confidence": 0.35,
                "tags": ["utterance"],
                "payload": {},
            })
    return facts


def clean_llm_facts(raw: Iterable[dict], source_text: str, ts: str, turn: int,
                    speaker: str = "user") -> list[dict]:
    """把模型返回的事实收敛成合法 fact：quote 必须在原文里。"""
    out: list[dict] = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        quote = str(item.get("quote", ""))[:600]
        if not _is_substring(quote, source_text):
            continue
        attribute = normalize_slot(str(item.get("attribute", "")) or "utterance")
        out.append({
            "source_turn": turn,
            "source_ts": ts,
            "subject": str(item.get("subject", "user"))[:60] or "user",
            "attribute": attribute,
            "value": str(item.get("value", ""))[:500],
            "modality": str(item.get("modality", "statement"))[:30],
            "condition": str(item.get("condition", ""))[:200],
            "valid_from": str(item.get("valid_from", ""))[:40],
            "valid_until": str(item.get("valid_until", ""))[:40],
            "visibility": str(item.get("visibility", "normal"))[:20],
            "quote": quote,
            "confidence": float(item.get("confidence", 0.7) or 0.7),
            "replaces": 0,
            "tags": [str(t)[:20] for t in (item.get("tags") or [])][:6],
            "payload": {"llm": True},
        })
    return out
