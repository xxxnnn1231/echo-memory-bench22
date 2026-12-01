"""中文词法工具：二元字片切分、BM25 打分、槽位归一。

不依赖第三方库；对短查询（“全名”“多大”“哪两天”）用属性同义词扩展，
弥补字面重合度不足。
"""
from __future__ import annotations

import math
import re
from collections import Counter

CJK = re.compile(r"[\u4e00-\u9fff]")
WORD = re.compile(r"[A-Za-z0-9]+")

STOP = set("的了是我你他她它们在有和就都也还又这那吗呢吧啊呀哦嗯个不很太要会能得地着过把被给对从向与及而或但所以因为如果".split())


def bigrams(text: str) -> list[str]:
    """中文二元字片 + 英文数字词，去停用字。"""
    out: list[str] = []
    for chunk in WORD.findall(text):
        if len(chunk) >= 2:
            out.append(chunk.lower())
    chars = [c for c in CJK.findall(text)]
    for i in range(len(chars) - 1):
        pair = chars[i] + chars[i + 1]
        if chars[i] in STOP and chars[i + 1] in STOP:
            continue
        out.append(pair)
    if len(chars) <= 3:
        out.extend(chars)
    return out


def tokens(text: str) -> Counter:
    return Counter(bigrams(text or ""))


def bm25(query: str, docs: list[str], k1: float = 1.4, b: float = 0.72) -> list[float]:
    q = tokens(query)
    if not docs:
        return []
    doc_tokens = [tokens(d) for d in docs]
    avg = sum(sum(d.values()) for d in doc_tokens) / max(1, len(doc_tokens))
    n = len(docs)
    df: Counter = Counter()
    for d in doc_tokens:
        for term in set(d):
            df[term] += 1
    idf = {t: math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in df}
    scores: list[float] = []
    for d in doc_tokens:
        dl = sum(d.values()) or 1
        s = 0.0
        for term, qf in q.items():
            f = d.get(term, 0)
            if not f:
                continue
            s += idf.get(term, 0.0) * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / avg)) * (1 + 0.25 * (qf - 1))
        scores.append(s)
    return scores


SLOT_FAMILIES: dict[str, list[str]] = {
    "address": ["称呼", "叫我", "怎么叫", "昵称", "外号"],
    "name": ["姓名", "全名", "名字", "叫什么"],
    "age": ["多大", "年龄", "岁", "几岁", "出生"],
    "birthday": ["生日", "哪天生", "出生日期"],
    "job": ["工作", "职业", "上班", "干什么", "做啥", "公司", "店", "班"],
    "place": ["在哪", "地址", "住", "城市", "地方", "搬家", "家"],
    "schedule": ["排班", "班表", "几点", "接", "哪两天", "星期几", "周几", "时间"],
    "debt": ["欠", "还", "答应", "讲", "说好", "承诺", "约定"],
    "money": ["多少钱", "工资", "花了", "价格", "费用", "账"],
    "pet": ["猫", "狗", "宠物"],
    "family": ["妈", "爸", "老公", "老婆", "孩子", "儿子", "女儿"],
    "health": ["病", "药", "医院", "疼", "睡", "检查"],
    "prefer": ["喜欢", "爱吃", "讨厌", "习惯", "口味"],
    "boundary": ["别说", "不要", "不许", "别提", "别问", "隐私"],
    "event": ["发生", "后来", "结果", "怎么了", "为什么"],
}

SLOT_SYNONYMS: dict[str, str] = {
    "全名": "name", "姓名": "name", "名字": "name", "叫什么": "name", "称呼": "address",
    "多大": "age", "年龄": "age", "几岁": "age", "岁数": "age",
    "生日": "birthday", "出生": "birthday",
    "工作": "job", "职业": "job", "上班": "job", "干什么": "job", "做啥": "job",
    "住": "place", "在哪里": "place", "城市": "place", "地址": "place",
    "排班": "schedule", "班表": "schedule", "几点": "schedule", "接": "schedule",
    "欠": "debt", "答应": "debt", "约定": "debt", "承诺": "debt",
    "多少钱": "money", "工资": "money", "价格": "money",
    "喜欢": "prefer", "爱吃": "prefer", "讨厌": "prefer",
    "别说": "boundary", "不要提": "boundary", "隐私": "boundary",
}


def detect_families(question: str) -> list[str]:
    found: list[str] = []
    for key, family in SLOT_SYNONYMS.items():
        if key in question:
            found.append(family)
    for family, words in SLOT_FAMILIES.items():
        if family in found:
            continue
        if any(w in question for w in words):
            found.append(family)
    if re.search(r'叫什么|叫我|怎么叫|称呼|昵称|外号',question) and re.search(r'面前|私下|场合|工作时|上班时',question):
        if 'address' not in found:found.append('address')
        if not re.search(r'全名|姓名|名字',question):found=[f for f in found if f!='name']
    return found


def family_boost(text: str, families: list[str]) -> float:
    if not families:
        return 0.0
    boost = 0.0
    for family in families:
        words = SLOT_FAMILIES.get(family, [])
        hits = sum(1 for w in words if w and w in text)
        if hits:
            boost += 0.9 + 0.35 * min(hits, 3)
    return boost


def normalize_slot(attribute: str) -> str:
    a = (attribute or "").strip()
    for key, family in SLOT_SYNONYMS.items():
        if key in a:
            return family
    return a or "other"
