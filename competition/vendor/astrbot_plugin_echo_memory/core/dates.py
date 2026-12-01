"""Offline source-grounded date parsing; unresolved phrases remain unresolved.

Lunar conversions are explicitly bounded to lunar years 2024-2031. The inherited
table was checked against HKO public calendars; see docs/CALENDAR_SUPPORT.md.
"""
from __future__ import annotations

import re
from datetime import date, timedelta

WEEKDAY = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}
REL_DAY = {"大前天": -3, "前天": -2, "昨儿": -1, "昨天": -1, "今儿": 0, "今天": 0,
           "明儿": 1, "明天": 1, "后天": 2, "大后天": 3}
CN_NUM = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
          "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
TS_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")


def parse_ts(ts: str) -> date | None:
    m = TS_RE.match(ts or "")
    if not m:
        return None
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def fmt(d: date) -> str:
    return f"{d.month}月{d.day}日"


def fmt_full(d: date) -> str:
    return f"{d.year}年{d.month}月{d.day}日"


def cn_int(text: str) -> int | None:
    text = (text or "").strip()
    if text.isdigit():
        return int(text)
    if not text:
        return None
    if text == "十":
        return 10
    if "十" in text:
        left, _, right = text.partition("十")
        tens = CN_NUM.get(left, 1) if left else 1
        ones = CN_NUM.get(right, 0) if right else 0
        return tens * 10 + ones
    val = 0
    for ch in text:
        if ch not in CN_NUM:
            return None
        val = val * 10 + CN_NUM[ch]
    return val


def resolve_relative(text: str, base: date | None) -> list[date]:
    """Compatibility date list, preserving complete source spans and order.

    The agenda and fact extractor share resolve_dates so an invalid or explicit
    date cannot be reinterpreted as an inner relative-date substring.
    """
    return list(dict.fromkeys(row[3] for row in resolve_dates(text, base)))


def annotated(text: str, base: date | None) -> str:
    """给含相对日期的句子补上绝对日期括号，避免重复补。"""
    if base is None or "（即" in (text or ""):
        return text
    ds = resolve_relative(text, base)
    if not ds:
        return text
    tag = "、".join(fmt(d) for d in ds[:2])
    return f"{text}（即{tag}）"


def span(turns: list[tuple[int, str]]) -> str:
    ds = [(t, parse_ts(ts)) for t, ts in turns]
    ds = [(t, d) for t, d in ds if d]
    if not ds:
        return ""
    first, last = ds[0][1], ds[-1][1]
    return f"从{fmt_full(first)}到{fmt_full(last)}"

# ---------------------------------------------------------------- wide resolver
# 调度用宽口径日期解析（纯标准库）。上面的 resolve_relative 服务「作答时给相对日期
# 标绝对日期」，只认显式日词；agenda 需要更宽：月底、农历、节日±N、初N、这个月N号
# 这些说法在历史里极常见，认不出就等于「那天没有到期事项」。
# This gate must cover every supported grammar, including ISO and festival names.
_FAST = re.compile(r"\d|月|号|日|周|星期|礼拜|天|农历|初|廿|节|除夕|过年|大年|元旦|五一|端午|中秋|国庆|重阳|腊八|清明|中旬")

CN_DIGIT = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
            "六": 6, "七": 7, "八": 8, "九": 9}

_LUNAR_INFO = {2024: 0x04b60, 2025: 0x0a6e6, 2026: 0x0a4e0, 2027: 0x0d260,
               2028: 0x0ea65, 2029: 0x0d530, 2030: 0x05aa0, 2031: 0x076a3}
_LUNAR_NEW_YEAR = {2024: (2, 10), 2025: (1, 29), 2026: (2, 17), 2027: (2, 6),
                   2028: (1, 26), 2029: (2, 13), 2030: (2, 3), 2031: (1, 23)}
LUNAR_MONTH_NAME = {"正月": 1, "一月": 1, "二月": 2, "三月": 3, "四月": 4, "五月": 5,
                    "六月": 6, "七月": 7, "八月": 8, "九月": 9, "十月": 10, "冬月": 11,
                    "十一月": 11, "腊月": 12, "十二月": 12}
FESTIVAL_LUNAR = {"春节": (1, 1), "过年": (1, 1), "元宵": (1, 15), "端午": (5, 5),
                  "中秋": (8, 15), "重阳": (9, 9), "腊八": (12, 8)}
FESTIVAL_SOLAR = {"元旦": (1, 1), "国庆": (10, 1), "五一": (5, 1)}
# Verified HKO solar-term dates, not a fixed Gregorian festival or an extrapolation.
QINGMING = {2024: (4, 4), 2025: (4, 4), 2026: (4, 5), 2027: (4, 5),
            2028: (4, 4), 2029: (4, 4), 2030: (4, 5), 2031: (4, 5)}


def _lunar_days(year, month, leap=False):
    if leap:
        return 30 if (_LUNAR_INFO[year] & 0x10000) else 29
    return 30 if (_LUNAR_INFO[year] & (0x10000 >> month)) else 29


def lunar_to_solar(ly, lm, ld, leap=False):
    """农历 (年,月,日) -> 公历 date；表外年份或非法输入返回 None。"""
    if ly not in _LUNAR_NEW_YEAR or not 1 <= lm <= 12:
        return None
    leap_month = _LUNAR_INFO[ly] & 0xF
    if leap and leap_month != lm:
        return None
    if not 1 <= ld <= _lunar_days(ly, lm, leap):
        return None
    start = date(ly, *_LUNAR_NEW_YEAR[ly])
    off = 0
    for m in range(1, lm):
        off += _lunar_days(ly, m)
        if leap_month == m:
            off += _lunar_days(ly, m, True)
    if leap:
        off += _lunar_days(ly, lm)
    return start + timedelta(days=off + ld - 1)


def _next_lunar(md, after, leap=False):
    if after.year < min(_LUNAR_NEW_YEAR):
        return None
    for y in (after.year - 1, after.year, after.year + 1):
        got = lunar_to_solar(y, md[0], md[1], leap)
        if got and got >= after:
            return got
    return None


def _next_solar(md, after):
    for y in (after.year, after.year + 1):
        try:
            got = date(y, md[0], md[1])
        except ValueError:
            continue
        if got >= after:
            return got
    return None


def festival_date(name, after):
    """`name` 这个节日在 after 当天或之后的第一个公历日期。"""
    if name in ("除夕", "大年三十"):
        if after.year < min(_LUNAR_NEW_YEAR):
            return None
        for y in (after.year, after.year + 1):
            new_year = lunar_to_solar(y, 1, 1)
            got = new_year - timedelta(days=1) if new_year else None
            if got and got >= after:
                return got
        return None
    if name == '清明':
        if after.year not in QINGMING:
            return None
        for y in (after.year, after.year + 1):
            if y in QINGMING:
                got = date(y, *QINGMING[y])
                if got >= after:
                    return got
        return None
    if name in FESTIVAL_SOLAR:
        return _next_solar(FESTIVAL_SOLAR[name], after)
    if name in FESTIVAL_LUNAR:
        return _next_lunar(FESTIVAL_LUNAR[name], after)
    return None


def _festival_year(name, year):
    """An explicit year is authoritative; never silently use the next year."""
    if name in ('除夕', '大年三十'):
        new_year = lunar_to_solar(year, 1, 1)
        return new_year - timedelta(days=1) if new_year else None
    if name in FESTIVAL_LUNAR:
        return lunar_to_solar(year, *FESTIVAL_LUNAR[name])
    md = QINGMING.get(year) if name == '清明' else FESTIVAL_SOLAR.get(name)
    if md and 1 <= year <= 9999:
        return date(year, *md)
    return None


def _cn_day(token):
    """'初四'/'廿三'/'三十'/'十二'/'4'/'十' -> int | None"""
    t = (token or "").strip()
    if not t:
        return None
    if t.isdigit():
        return int(t)
    if t.startswith("初") and len(t) == 2:
        return 10 if t[1] == '十' else CN_DIGIT.get(t[1])
    if t.startswith("廿") and len(t) == 2:
        return 20 + (CN_DIGIT.get(t[1]) or 0) if t[1] in CN_DIGIT else None
    if t == "三十":
        return 30
    if t == "二十":
        return 20
    if t.startswith("十") and len(t) == 2 and t[1] in CN_DIGIT:
        return 10 + CN_DIGIT[t[1]]
    return cn_int(t)


_RX_ISO = re.compile(r"(?<!\d)(\d{4})[-年](\d{1,2})[-月](\d{1,2})(?!\d)[日号]?")
_RX_MONTH_DAY = re.compile(r"(?:(\d{4})年|(去年|前年|今年|明年|后年))?\s*"
                           r"(\d{1,2}|[一二三四五六七八九十]{1,3})\s*月\s*"
                           r"(\d{1,2}|[一二三四五六七八九十廿]{1,3})\s*[号日]")
_RX_PREFIX_DAY = re.compile(r"(上上个月|上个月|上月|下下个月|下个月|这个月|本月|下月|这月)\s*"
                            r"(\d{1,2}|[一二三四五六七八九十廿]{1,3})\s*[号日]")
_RX_BARE_DAY = re.compile(r"(?<![\d月])(\d{1,2}|[一二三四五六七八九十廿]{1,3})\s*[号日]")
_RX_REL_DAY = re.compile(r"(大后天|大前天|后天|前天|明儿|明天|明日|今儿|今天|今日|当天|当日|"
                         r"昨儿|昨天|昨日|今晚|明晚|今早|明早)")
_RX_DAYS_AFTER = re.compile(r"([0-9]{1,3}|[一二两三四五六七八九十]{1,3})\s*(天|日|周|个?星期|个?月)\s*(?:后|以后|之后)")
_RX_WEEKDAY = re.compile(r"(下下|上上|下|这|本|上)?\s*(?:周|星期|礼拜)\s*([一二三四五六日天])")
_RX_EDGE = re.compile(r"(?<![0-9一二三四五六七八九十正腊冬])"
                       r"(上上个月|上个月|上月|上上个|上个|上上|上|这个月|本月|下个月|下月|这月|下个|下|本|这)?\s*"
                       r"(月底|月末|月初|月中|中旬|年底|年末|年初)(?![0-9一二三四五六七八九十])")
_YEAR_PREFIX = r"(?:(\d{4})年|(去年|前年|今年|明年|后年))?\s*"
_YEAR_OFFSETS = {'前年': -2, '去年': -1, '今年': 0, '明年': 1, '后年': 2}
_MONTH_OFFSETS = {'上上个月': -2, '上上个': -2, '上上': -2,
                  '上个月': -1, '上月': -1, '上个': -1, '上': -1,
                  '下下个月': 2, '下个月': 1, '下月': 1, '下个': 1, '下': 1}
_RX_FEST = re.compile(_YEAR_PREFIX + r"(春节|过年|大年三十|除夕|元宵|端午|中秋|国庆|元旦|五一|清明|重阳|腊八)")
_RX_FEST_OFF = re.compile(_YEAR_PREFIX + r"(春节|过年|元宵|端午|中秋|国庆|元旦|五一|清明|重阳|腊八)\s*"
                          r"(前|后)\s*(?:第)?\s*([0-9]{1,3}|[一二两三四五六七八九十]{1,3})\s*[天日]")
_RX_LUNAR = re.compile(r"(?:(\d{4})年\s*)?(?:农历|阴历)\s*(?:(\d{4})年\s*)?(闰)?"
                       r"(腊月|正月|冬月|十一月|十二月|十月|九月|八月|七月|六月|"
                       r"五月|四月|三月|二月|一月)\s*"
                       r"(初[一二三四五六七八九十]|十[一二三四五六七八九]|二十|廿[一二三四五六七八九]|三十|[一二三四五六七八九十]{1,3})")
# 裸星期几后面紧跟这些词，说明是回述而不是未来的安排。
RETRO_SPEECH = re.compile(r"^\s*(?:说|问|聊|提|讲|跟|和|告诉|那次|当时|那天|已经|本来说)")
_RX_CNEWYEAR_DAY = re.compile(_YEAR_PREFIX + r"大年初([一二三四五六七八九十])(?![\d年级])")
REL_DAY_DELTA = {"大后天": 3, "后天": 2, "明天": 1, "明日": 1, "明儿": 1, "今天": 0, "今日": 0,
                 "今儿": 0, "当天": 0, "当日": 0, "今晚": 0, "今早": 0, "明晚": 1, "明早": 1,
                 "昨天": -1, "昨日": -1, "昨儿": -1, "前天": -2, "大前天": -3}


def _last_day(y, m):
    return date(y, 12, 31) if m == 12 else date(y, m + 1, 1) - timedelta(days=1)


def _add_months(base, count):
    year, month0 = divmod(base.year * 12 + base.month - 1 + count, 12)
    if not 1 <= year <= 9999:
        return None
    return date(year, month0 + 1, min(base.day, _last_day(year, month0 + 1).day))


def resolve_dates(text, base):
    """一段话里所有日期说法（宽口径，调度用）。

    返回 [(start, end, phrase, target_date, recurring)]，按出现位置排序、重叠取长。
    recurring=True 表示「无年份农历月日/节日」的历法形式，不承诺年度调度。
    裸初N、中旬、月中不能提供唯一日期，保留原文且不返回伪精确值。
    """
    if base is None or not text or not _FAST.search(text):
        return []
    spans = []

    def add(start, end, phrase, target, recurring=False):
        # An invalid complete date still occupies its span. Otherwise the inner
        # "十日" or "月初" could become a different, fabricated fallback date.
        spans.append((start, end, phrase, target, recurring))

    for m in _RX_ISO.finditer(text):
        try:
            add(m.start(), m.end(), m.group(0), date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
        except ValueError:
            add(m.start(), m.end(), m.group(0), None)

    for m in _RX_MONTH_DAY.finditer(text):
        mon, day = _cn_day(m.group(3)), _cn_day(m.group(4))
        if not mon or not day or not (1 <= mon <= 12 and 1 <= day <= 31):
            add(m.start(), m.end(), m.group(0), None)
            continue
        if m.group(1):
            y = int(m.group(1))
        elif m.group(2):
            y = base.year + {'前年': -2, '去年': -1, '今年': 0, '明年': 1, '后年': 2}[m.group(2)]
        else:
            y = base.year if (mon, day) >= (base.month, base.day) else base.year + 1
        try:
            add(m.start(), m.end(), m.group(0), date(y, mon, day))
        except ValueError:
            add(m.start(), m.end(), m.group(0), None)

    for m in _RX_PREFIX_DAY.finditer(text):
        day = _cn_day(m.group(2))
        if not day or not 1 <= day <= 31:
            continue
        pref = m.group(1)
        anchor = _add_months(base.replace(day=1), _MONTH_OFFSETS.get(pref, 0))
        if anchor is None:
            add(m.start(), m.end(), m.group(0), None)
            continue
        y, mo = anchor.year, anchor.month
        try:
            add(m.start(), m.end(), m.group(0), date(y, mo, day))
        except ValueError:
            add(m.start(), m.end(), m.group(0), None)

    for m in _RX_BARE_DAY.finditer(text):
        day = _cn_day(m.group(1))
        if not day or not 1 <= day <= 31:
            continue
        # 「三号窗口」「二号床」这类是编号不是日期
        if re.match(r"\s*(?:窗口|柜台|楼|室|房|床|桌|车厢|线|楼|号)", text[m.end():]):
            continue
        y, mo = base.year, base.month
        if day < base.day:
            mo, y = (mo % 12) + 1, y + (1 if mo == 12 else 0)
        try:
            add(m.start(), m.end(), m.group(0), date(y, mo, day))
        except ValueError:
            pass

    for m in _RX_REL_DAY.finditer(text):
        delta = REL_DAY_DELTA.get(m.group(1))
        if delta is not None:
            add(m.start(), m.end(), m.group(1), base + timedelta(days=delta))

    for m in _RX_DAYS_AFTER.finditer(text):
        n = cn_int(m.group(1))
        if not n:
            continue
        if m.group(2) in ('月', '个月'):
            target = _add_months(base, n)
        else:
            mult = {"天": 1, "日": 1, "周": 7, "星期": 7, "个星期": 7}.get(m.group(2), 1)
            try:
                target = base + timedelta(days=n * mult)
            except OverflowError:
                target = None
        add(m.start(), m.end(), m.group(0), target)

    for m in _RX_WEEKDAY.finditer(text):
        wd = WEEKDAY.get(m.group(2))
        if wd is None:
            continue
        pref = m.group(1) or ""
        monday = base - timedelta(days=base.weekday())
        if pref in ("这", "本"):
            target = monday + timedelta(days=wd)
        elif pref == "下":
            target = monday + timedelta(days=7 + wd)
        elif pref == "下下":
            target = monday + timedelta(days=14 + wd)
        elif pref == "上":
            target = monday - timedelta(days=7 - wd)
        elif pref == "上上":
            target = monday - timedelta(days=14 - wd)
        elif RETRO_SPEECH.match(text[m.end():m.end() + 8]):
            # 裸星期通常指下一次，回述过去的发言时按过去日期处理。
            continue
        else:
            target = base + timedelta(days=(wd - base.weekday()) % 7)
        add(m.start(), m.end(), m.group(0).strip(), target)

    for m in _RX_EDGE.finditer(text):
        edge, pref = m.group(2), m.group(1) or ""
        if pref.startswith('上') and edge in ('年底', '年末', '年初'):
            # Past-month recognition cannot interpret a year qualifier by
            # subtracting one month. Leave that unsupported phrase unresolved.
            add(m.start(), m.end(), m.group(0), None)
            continue
        anchor = _add_months(base.replace(day=1), _MONTH_OFFSETS.get(pref, 0))
        if anchor is None:
            add(m.start(), m.end(), m.group(0), None)
            continue
        y, mo = anchor.year, anchor.month
        if edge in ("月底", "月末"):
            add(m.start(), m.end(), m.group(0).strip(), _last_day(y, mo))
        elif edge == "月初":
            add(m.start(), m.end(), m.group(0).strip(), date(y, mo, 1))
        elif edge in ("月中", "中旬"):
            add(m.start(), m.end(), m.group(0).strip(), None)
        elif edge in ("年底", "年末"):
            add(m.start(), m.end(), m.group(0).strip(), date(y, 12, 31))
        elif edge == "年初":
            add(m.start(), m.end(), m.group(0).strip(), date(y, 1, 1))

    for m in _RX_FEST_OFF.finditer(text):
        n = cn_int(m.group(5))
        if not n:
            continue
        delta = timedelta(days=n if m.group(4) == '后' else -n)
        # Choose by the resulting day, not by the anchor: on Oct 2, "three days
        # after National Day" can still mean Oct 4 of this year.
        try:
            if m.group(1) or m.group(2):
                year = int(m.group(1)) if m.group(1) else base.year + _YEAR_OFFSETS[m.group(2)]
                anchor = _festival_year(m.group(3), year)
            else:
                anchor = festival_date(m.group(3), base - delta)
            target = anchor + delta if anchor else None
        except OverflowError:
            target = None
        add(m.start(), m.end(), m.group(0).strip(), target)

    for m in _RX_LUNAR.finditer(text):
        mon = LUNAR_MONTH_NAME.get(m.group(4))
        day = _cn_day(m.group(5))
        if not mon or not day:
            add(m.start(), m.end(), m.group(0), None)
            continue
        explicit_year = m.group(1) or m.group(2)
        leap = bool(m.group(3))
        target = (lunar_to_solar(int(explicit_year), mon, day, leap) if explicit_year
                  else _next_lunar((mon, day), base, leap))
        # Do not leap several years forward searching for the next leap month.
        if not explicit_year and leap and target and (target - base).days > 366:
            target = None
        add(m.start(), m.end(), m.group(0).replace(" ", ""), target, not bool(explicit_year))

    for m in _RX_FEST.finditer(text):
        explicit = bool(m.group(1) or m.group(2))
        if explicit:
            year = int(m.group(1)) if m.group(1) else base.year + _YEAR_OFFSETS[m.group(2)]
            target = _festival_year(m.group(3), year)
        else:
            target = festival_date(m.group(3), base)
        add(m.start(), m.end(), m.group(0).strip(), target, not explicit)

    for m in _RX_CNEWYEAR_DAY.finditer(text):
        day = _cn_day("初" + m.group(3))
        if not day:
            continue
        explicit = bool(m.group(1) or m.group(2))
        if explicit:
            year = int(m.group(1)) if m.group(1) else base.year + _YEAR_OFFSETS[m.group(2)]
            target = lunar_to_solar(year, 1, day)
        else:
            target = _next_lunar((1, day), base)
        add(m.start(), m.end(), m.group(0).strip(), target, not explicit)

    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    out, last = [], -1
    for span in spans:
        if span[0] >= last:
            if span[3] is not None:
                out.append(span)
            last = span[1]
    return out


def strip_dates(text, base=None):
    """去掉一句话里所有日期说法，留下去时间后的主题词。"""
    if base is None or not text:
        return text or ""
    spans = resolve_dates(text, base)
    if not spans:
        return text
    out, last = [], 0
    for start, end, _p, _t, _r in spans:
        out.append(text[last:start])
        last = end
    out.append(text[last:])
    return "".join(out)
