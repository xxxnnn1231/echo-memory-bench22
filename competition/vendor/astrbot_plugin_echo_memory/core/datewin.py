"""时间区间归一：把「上周/最近三天/这个月」这类说法收敛成一个半开区间。

为什么需要它：用户问「最近一周我问过什么」时，问句里没有具体日期，只有一段范围。
只靠单点日期换算答不了区间题，答案会把整段历史倒出来。参考包（向量记忆 v0.2）
core/time_intent.py 的做法值得照搬：统一成 [start, end) 的半开区间，同时给出
两个给人看的展示日期，避免边界日重复计入两天。

设计约束：
- 纯函数，不读配置、不查库、不发请求；只吃一个 now，便于测试。
- 时区固定按中国标准时间推算日界。
- 区间一律左闭右开；展示区间用「含头含尾」的日期（display_end = end - 1 天）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Optional


@dataclass(frozen=True)
class TimeWindow:
    """一段时间区间。active=False 表示问句里没提时间范围。"""

    active: bool = False
    label: str = ""
    start: Optional[date] = None
    end: Optional[date] = None
    source: str = ""

    def display(self) -> str:
        if not self.active or not self.start or not self.end:
            return ""
        last = self.end - timedelta(days=1)
        if last == self.start:
            return self.start.isoformat()
        return "%s 至 %s" % (self.start.isoformat(), last.isoformat())

    def contains(self, day: date) -> bool:
        if not self.active or not self.start or not self.end:
            return True
        return self.start <= day < self.end


def _today(now) -> date:
    """接受 datetime / date / None：本项目里日期既可能来自 parse_ts（返回 date），
    也可能来自调用方传的 datetime，两种都要能取到「今天」。"""
    cur = now or datetime.now()
    if isinstance(cur, datetime):
        if cur.tzinfo is not None:
            cur = cur.astimezone().replace(tzinfo=None)
        return cur.date()
    return cur


_CN_DIGIT = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
             "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def cn_days(token: str) -> int:
    """「三」「十五」「23」-> 整数。「十五」这类两位数按十位+个位算。"""
    t = (token or "").strip()
    if not t:
        return 0
    if t.isdigit():
        return int(t)
    if t == "十":
        return 10
    if "十" in t:
        head, _, tail = t.partition("十")
        tens = _CN_DIGIT.get(head, 1) if head else 1
        ones = _CN_DIGIT.get(tail, 0) if tail else 0
        return tens * 10 + ones
    return _CN_DIGIT.get(t, 0)


def _weekday_monday(day: date) -> date:
    return day - timedelta(days=day.weekday())


def parse_window(text: str, now: datetime | None = None) -> TimeWindow:
    """把一句话里的时间范围说法 -> TimeWindow。

    认得的说法（按优先级）：前天 / 昨天 / 今天 / 上个月 / 这个月 / 最近一个月 /
    上周 / 本周 / 最近一周 / 最近 N 天 / 这几天。都不认则返回 active=False。
    """
    t = re.sub(r"\s+", "", text or "")
    if not t:
        return TimeWindow()
    today = _today(now)

    if "前天" in t:
        return TimeWindow(True, "前天", today - timedelta(days=2), today - timedelta(days=1), "day_before_yesterday")
    if "昨天" in t or "昨日" in t:
        return TimeWindow(True, "昨天", today - timedelta(days=1), today, "yesterday")
    if "今天" in t or "今日" in t:
        return TimeWindow(True, "今天", today, today + timedelta(days=1), "today")
    if "上个月" in t or "上月" in t:
        first = today.replace(day=1)
        prev_last = first - timedelta(days=1)
        return TimeWindow(True, "上个月", prev_last.replace(day=1), first, "previous_month")
    if any(w in t for w in ("这个月", "本月", "这月")):
        return TimeWindow(True, "这个月", today.replace(day=1), today + timedelta(days=1), "current_month")
    if any(w in t for w in ("最近一个月", "近一个月", "过去一个月")):
        return TimeWindow(True, "最近一个月", today - timedelta(days=30), today + timedelta(days=1), "recent_month")
    if "上上周" in t or "上上星期" in t:
        monday = _weekday_monday(today)
        return TimeWindow(True, "上上周", monday - timedelta(days=14), monday - timedelta(days=7), "week_before_last")
    if "上周" in t or "上一周" in t:
        monday = _weekday_monday(today)
        return TimeWindow(True, "上周", monday - timedelta(days=7), monday, "previous_week")
    if any(w in t for w in ("本周", "这周", "这一周")):
        return TimeWindow(True, "本周", _weekday_monday(today), today + timedelta(days=1), "current_week")
    if any(w in t for w in ("最近一周", "近一周", "过去一周", "最近7天", "最近七天", "过去7天", "过去七天")):
        return TimeWindow(True, "最近一周", today - timedelta(days=7), today + timedelta(days=1), "recent_week")
    m = re.search(r"(?:最近|过去|近)(\d{1,2}|[一二两三四五六七八九十]{1,3})天", t)
    if m:
        # 中文数字也要认：「最近三天」「最近十五天」跟「最近3天」是一回事。
        n = max(1, min(60, cn_days(m.group(1)) or 1))
        return TimeWindow(True, "最近%d天" % n, today - timedelta(days=n), today + timedelta(days=1), "recent_days")
    if any(w in t for w in ("这几天", "最近几天", "近几天")):
        return TimeWindow(True, "这几天", today - timedelta(days=3), today + timedelta(days=1), "recent_few_days")
    return TimeWindow()
