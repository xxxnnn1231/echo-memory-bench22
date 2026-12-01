"""Bring one supported exchange forward, without removing or rewriting an original."""
from collections import defaultdict
from datetime import datetime
from math import log1p
import re
import unicodedata

from .complementary_originals import compact_label
from .word_search import terms


_SENTENCE = re.compile(r"[^。！？；\r\n]+")
_CONT = re.compile(r"^\s*[“「『\"]?(?:不过|但是|除非|否则|前提是|只有|还有个条件|后来|不对|更正|补充一下|结果|最后|实际)")


def _fold(text):
    return unicodedata.normalize("NFKC", text).casefold()


def _near(a, b):
    try:
        gap = (datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds()
        return 0 <= gap <= 20 * 60
    except (TypeError, ValueError, OverflowError):
        return False


def _order(question, ev):
    groups = defaultdict(list)
    for i, r in enumerate(ev):
        groups[r["turn"]].append(i)
    if len(groups) < 4:
        return None
    query = {w: t for w, t in terms(_fold(question)).items() if len(w) >= 2}
    if not query:
        return None
    # Score matches within a sentence. Two words in unrelated paragraphs of a
    # long letter must not look like a precise match for one incident.
    fragments = defaultdict(list)
    centers = defaultdict(set)
    for n, indexes in groups.items():
        for i in indexes:
            for s in _SENTENCE.finditer(_fold(ev[i]["text"])):
                matches = tuple(k for k in query if k in s[0])
                if matches:
                    fragments[n].append(matches)
                    for k in matches:
                        centers[k].add(n)
    size = len(groups)
    weights = {k: query[k] * log1p((size - len(ns) + .5) / (len(ns) + .5))
               for k, ns in centers.items()}
    scores = {}
    for n, matches in fragments.items():
        unique = set(k for hit in matches for k in hit)
        if not (len(unique) >= 2 or any(len(k) >= 3 for k in unique)):
            continue
        if not any(len(centers[k]) * 2 <= size for k in unique):
            continue
        peak = max(sum(weights[k] for k in hit) for hit in matches)
        scores[n] = peak + .22 * sum(weights[k] for k in sorted(unique))
    if not scores:
        return None
    anchor = max(scores, key=lambda n: (scores[n], -groups[n][0]))
    if sum(len(r["text"]) for r in ev[:groups[anchor][0]]) < 600:
        return None
    chosen = {anchor}
    # Keep speakers in source order and attach an adjoining clarification.
    # Nearby turn numbers alone do not establish an exchange across dates.
    for left, right in ((anchor - 1, anchor), (anchor, anchor + 1)):
        if left not in groups or right not in groups:
            continue
        if (_near(ev[groups[left][0]]["time"], ev[groups[right][0]]["time"]) and
                any(_CONT.match(ev[i]["text"]) for i in groups[right])):
            chosen.update((left, right))
    front = sorted((i for n in chosen for i in groups[n]),
                   key=lambda i: (ev[i]["turn"], ev[i]["role"] != "user", ev[i]["start"]))
    order = front + [i for i, r in enumerate(ev) if r["turn"] not in chosen]
    return order if order != list(range(len(ev))) else None


def focus_packet(question, prompt, records, cap):
    """Only the known compact renderer can be permuted. Unknown layouts pass through."""
    if len(records) < 4 or len(prompt) > cap or sum(len(r["text"]) for r in records) < 1200:
        return prompt, records
    previous = None
    first = records[0]
    label, _ = compact_label(first["turn"], first["role"], first["time"], None)
    pos = first["prompt_start"] - len(label) - 1
    if pos < 0:
        return prompt, records
    head = prompt[:pos]
    for r in records:
        label, previous = compact_label(r["turn"], r["role"], r["time"], previous)
        start = pos + 1 + len(label)
        end = start + len(r["text"])
        if (start != r["prompt_start"] or end != r["prompt_end"] or
                r["end"] - r["start"] != len(r["text"]) or
                not prompt.startswith("\n" + label + r["text"], pos)):
            return prompt, records
        pos = end
    if pos != len(prompt):
        return prompt, records
    order = _order(question, records)
    if not order:
        return prompt, records
    parts = [head]
    previous = None
    pos = len(head)
    new_records = []
    for i in order:
        r = records[i]
        label, previous = compact_label(r["turn"], r["role"], r["time"], previous)
        start = pos + 1 + len(label)
        pos = start + len(r["text"])
        if pos > cap:
            return prompt, records
        parts.append(label + r["text"])
        new_records.append(dict(r, prompt_start=start, prompt_end=pos))
    return "\n".join(parts), new_records


_INLINE="行首是发言轮次、发言当地时间和说话人。相邻行同日时只写时刻。助手提出的建议以用户后续确认的进展为准。"
_PAGES="按发言当地日期分组；方括号内为轮次和时刻。助手的建议须由用户确认。"


def calendar_pages(prompt, records, cap):
    """Group exact originals by conversation day, preserving time zone and source coordinates."""
    unchanged=(prompt,records)
    if len(records)<10:
        return unchanged
    first=records[0]
    expected,_=compact_label(first["turn"], first["role"], first["time"], None)
    pos=first["prompt_start"]-len(expected)-1
    if pos<=0 or not prompt[:pos].endswith("\n"+_INLINE):
        return unchanged
    head=prompt[:pos-len(_INLINE)]+_PAGES
    prior=None
    dated=[]
    for k,r in enumerate(records):
        label,prior=compact_label(r["turn"],r["role"],r["time"],prior)
        start=pos+1+len(label);text=r["text"];pos_next=start+len(text)
        if (r["role"] not in ("user","assistant") or not text or r["prompt_start"]!=start or r["prompt_end"]!=pos_next
                or r["end"]-r["start"]!=len(text) or not prompt.startswith("\n"+label+text,pos)):
            return unchanged
        try:
            stamp=datetime.fromisoformat(r["time"]);offset=stamp.utcoffset()
        except (ValueError,TypeError,OverflowError):
            return unchanged
        if offset is None:
            return unchanged
        dated.append((stamp,r["turn"],r["role"]!="user",r["start"],k));pos=pos_next
    if pos!=len(prompt):
        return unchanged
    parts=[head];size=len(head);last_day=None;last_turn=None;result=[]
    # Stable UTC chronology matters when the clocks go backwards. Display each source's local day.
    for stamp,n,assistant,_,k in sorted(dated):
        row=records[k];zone=stamp.isoformat().split("T")[-1][len(stamp.replace(tzinfo=None).time().isoformat()):]
        day=(stamp.date(),zone);turn=(n,stamp)
        if last_day!=day:
            h="\n"+day[0].isoformat()+" "+zone
            parts.append(h);size+=len(h);last_day=day;last_turn=None
        if turn!=last_turn:
            h="\n["+str(n)+" "+stamp.replace(tzinfo=None).time().isoformat()+"] "
        else:
            h="\n"
        h+=("助手：" if assistant else "用户：")
        start=size+len(h);size=start+len(row["text"])
        if size>cap:
            return unchanged
        parts.extend((h,row["text"]));last_turn=turn
        result.append(dict(row,prompt_start=start,prompt_end=size))
    return ("".join(parts),result) if size<len(prompt) else unchanged
