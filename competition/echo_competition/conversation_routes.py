"""Local query routing and sparse passage nominations over the admitted transcript."""
from __future__ import annotations

import math
import re
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from itertools import islice

from .lexical_index import asks_assistant, content_anchors
from .letter_passages import focused_passage, scoped_paragraph

_OPENING = re.compile(r'(?:^|[，,。！!\s])(?:早(?:上好|安|啊|呀)?|午安|晚上好|下午好|你好|哈[喽啰]|嗨)(?=[啊呀，,。！!\s]|$)|'
                     r'(?:刚|才|总算)(?:下班|起床|到家|回来|坐下|吃过|到公司|到工位)|'
                     r'(?:上班|下班|起床|回家|到家|睡醒|忙完)[啦了咯]|(?:有点|好|真|太)(?:累|困|无聊)|随便聊聊|没什么事')
_ACTIVE = re.compile(r'[？?]|提醒|安排|计划|约定|还记得|之前|上次|那件|如果|要是|取消|改到|不去|完了|好了|完毕|搞定|已经|怎么|为什么|是不是|要不要|帮我|能不能|难受|生病|急事')
_COMMITMENT = re.compile(r'约好|约定|约了|约在|说好|讲好|说定|定好|敲定|答应|承诺|提醒我|提醒你|到时.{0,5}(?:提醒|问我)|别忘(?:了)?(?:叫|喊|问|提醒)|一起.{0,12}(?:见|去|到)')
_UNCERTAIN = re.compile(r'[“”「」『』"？?]|如果|要是|可能|也许|假如|万一|没(?:有)?(?:约|答应)|(?:还没|没能|并未|取消|不算数|别当真|并没)')
_QUERY_NOISE = re.compile(r'你还记得|还记不记得|记不清|想不起来|还记得|你觉得|你知道|我记得|说起来|说的是|对不对|是不是|有没有|的那个|我之前|在什么地方|在哪里|放在哪|什么时候|是什么|叫什么|什么颜色|是哪个|来着|那个|当时|之前|怎么样|怎么回事')
_RUN = re.compile(r'[\u4e00-\u9fff]+|[a-zA-Z][a-zA-Z0-9_-]{2,}')
_BOUNDARY = set('的了我你他她它那这吗呢吧呀啊是有把在还就和都很也又或能给被让着过到跟从去啥')
_FOCUS_LOOKUP = re.compile(r'在哪|哪里|哪儿|放哪|收哪|藏哪|什么颜色|编号|型号|叫什么|叫什么名字')
_RELATIONAL = re.compile(r'几次|多少次|最早|最后|第一次|哪些|分别|后来|变化|为什么|怎么会|如果|要是|之前.{0,7}现在|我说过吗|对不对|是不是|你记得吗|哪天|几号|几点|何时|什么时候|多久|多长时间')
_CONTINUES = re.compile(r'^\s*(?:不对|更正|补充|我说错|其实|改口|准确地说|我把它|它(?:现在|后来|在)|(?:还|并)没|已经(?:换|搬|移))')
_REFERENCE = re.compile(r'《([^《》\n]{2,40})》|(?<![A-Za-z0-9_-])([A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+)(?![A-Za-z0-9_-])')
_PLACE_ANSWER = re.compile(r'(?:收|放|藏|摆|搁|放置|寄存|保存|留|搬|移|挂)(?:进|在|到)|(?:原先|现在|目前|一直|位置是|位置在|位置)在?|在.{1,16}(?:里|旁|侧|内|上|架|柜|室|楼|箱|门|馆|处)')


def answers_lookup(question, text):
    if re.search(r'在哪|哪里|哪儿|放哪|收哪|藏哪', question):
        return bool(_PLACE_ANSWER.search(text))
    if '什么颜色' in question:
        return bool(re.search(r'色|黑|白|红|蓝|黄|青|绿|灰|紫|粉|棕|褐|橙', text))
    return bool(re.search(r'叫|名字|名为|型号|编号|代号|[A-Za-z]+[-\d]|[0-9]{2}', text))


class NamedReferences:
    """An explicit title or inventory ID ties source turns together without a learned model."""
    def __init__(self):
        self.by_name = defaultdict(list)
        self.by_turn = {}
        self.turns = []

    @staticmethod
    def names(text):
        return {('title', title) if title else ('code', code)
                for title, code in _REFERENCE.findall(text) if title or any(c.isdigit() for c in code)}

    def add(self, n, text):
        names = self.names(text)
        if names:
            self.turns.append(n)
            self.by_turn[n] = names
            for name in names:
                self.by_name[name].append(n)

    def rewind(self, cutoff):
        while self.turns and self.turns[-1] > cutoff:
            n = self.turns.pop()
            for name in self.by_turn.pop(n):
                self.by_name[name].pop()
                if not self.by_name[name]:
                    del self.by_name[name]

    def complete(self, spans, turns, allowed, cutoff, question, limit):
        names = set().union(*(self.names(turns[n-1][role][a:b]) for n,role,a,b in spans))
        if len(names) != 1:
            return ()
        name, = names
        sources = self.by_name.get(name, ())
        end = bisect_right(sources, cutoff)
        seeds = {n for n, *_ in spans}
        # A crowded title calls for ranking, not a cherry-picked update.
        related = [n for n in islice(sources, end) if n in allowed and n not in seeds]
        if not related or len(spans) + len(related) > limit:
            return ()
        witnesses = []
        for n in related:
            body = turns[n-1]['user']
            if (len(body) > 480 or self.names(body) != {name}
                    or (n+1 in allowed and n+1 not in seeds and n+1 not in related
                        and _CONTINUES.search(turns[n]['user']))):
                return ()
            window = scoped_paragraph(body, question, (0, len(body)))
            if not window or name not in self.names(body[slice(*window)]):
                return ()
            witnesses.append((n,'user',*window))
        if not any(answers_lookup(question, turns[n-1][role][a:b])
                   for n,role,a,b in witnesses if not re.search(r'[？?]',turns[n-1][role][a:b])):
            return ()
        return [*spans, *reversed(witnesses)]


def conversational_opening(question):
    return len(question) <= 120 and bool(_OPENING.search(question)) and not _ACTIVE.search(question)


def clear_agreement(text):
    return bool(_COMMITMENT.search(text)) and not _UNCERTAIN.search(text)


_REMINDER_REQUEST = re.compile(r'提醒我|(?:到时|记得|别忘了)[候要得了]*[叫喊问]我')
_REMINDER_QUALIFIER = re.compile(r'不(?:用|必|要|需要)|别(?:再)?提醒|无须|无需|如果|得等|除非|才能|才行|取消|改期|完成|已经|曾经|上次|叫我提醒|让我提醒|说[过了：:]|[“”「」？?]')


def preferred_reminder(plans, suppressed, turns, to_external):
    """An explicit request can outrank an incidental date on a casual opening."""
    named = set()
    witnesses = defaultdict(set)
    for turn, role, start, end, quote, key in plans:
        witnesses[key].add((turn, role, start, end))
        if role != 'user' or key in suppressed or not _REMINDER_REQUEST.search(quote):
            continue
        original = turns[to_external[turn] - 1]['user']
        if clear_agreement(quote) and not _REMINDER_QUALIFIER.search(original):
            named.add(key)
    if len(named) == 1:
        key, = named
        if len(witnesses[key]) == 1:
            return key
    return None


def foreground_today(mapping, blocks, retained_dates, allowed, cutoff):
    """Only point to date evidence already present in the actual output."""
    candidates = []
    for row in mapping:
        route = row.get('route')
        turn, role, quote = row.get('external_turn'), row.get('role'), row.get('text', '')
        if (route not in ('agenda', 'date_cue') or turn not in allowed or turn > cutoff
                or not quote or role not in ('user','assistant')):
            continue
        raw = any(b.turn == turn and b.role == role and quote in b.text for b in blocks)
        if not raw and (turn, role, quote) not in retained_dates:
            continue
        candidates.append((route != 'agenda', not clear_agreement(quote), turn, role, quote, raw))
    chosen = {}
    for cue, _, n, role, quote, raw in sorted(candidates, key=lambda v: (v[0],v[1])):
        if n in chosen:
            continue
        note = '日期线索' if cue else '当天安排'
        speaker = '用户' if role == 'user' else '助手'
        line = f'第{n}轮{speaker}原话（{note}）'
        if not raw and len(quote) <= 96:
            line += '“' + quote + '”'
        chosen[n] = line
        if len(chosen) == 2:
            break
    if not chosen:
        return '', blocks
    guidance = '\n今天涉及' + '、'.join(chosen.values()) + '。先接住这句话，合适时可顺口关心一件，完成情况依原话。'
    return guidance, sorted(blocks, key=lambda b: b.turn not in chosen)


@dataclass(frozen=True)
class TopicMatch:
    phrase: str
    documents: tuple[int, ...]


def _phrases(question):
    for run in _RUN.findall(_QUERY_NOISE.sub(' ', question.lower())[:256]):
        if run.isascii():
            if run in content_anchors(run):
                yield run, (run,)
            continue
        for size in range(3, min(9, len(run)) + 1):
            for start in range(len(run) - size + 1):
                phrase = run[start:start + size]
                if phrase[0] in _BOUNDARY or phrase[-1] in _BOUNDARY:
                    continue
                terms = tuple(phrase[i:i+2] for i in range(size-1))
                if len(set(terms)) >= 2:
                    yield phrase, terms


def find_topic(index, question, allowed, cutoff, candidate_limit):
    """A shared literal phrase must be selective in the visible conversation.

    Counts and upper bounds use visible postings only. Future arrivals and hidden
    topics cannot steal a candidate seat or alter the chosen phrase.
    """
    if len(allowed) <= candidate_limit:
        return None
    # A phrase occurring throughout the conversation is a poor lookup key.
    cap = min(candidate_limit, max(6, len(allowed) // 60))
    by_term = {}
    best = None
    best_key = ()
    for phrase, terms in dict(_phrases(question)).items():
        for term in terms:
            if term not in by_term:
                visible = (i for i in index.postings.get(term, ())
                           if index.docs[i]['turn'] in allowed
                           and index.docs[i]['available_at'] <= cutoff)
                by_term[term] = tuple(islice(visible, cap + 1))
        rare = min((by_term[t] for t in terms), key=len)
        if not rare or len(rare) > cap:
            continue
        ids = tuple(i for i in rare if phrase in index.docs[i]['text'].lower())
        if not ids or not any(index.docs[i]['role'] == 'user' for i in ids):
            continue
        # Favor specific phrases witnessed at independent turns. A one-off
        # conversational fragment should not displace a recurring object name.
        turns = len({index.docs[i]['turn'] for i in ids})
        key = (min(len(phrase), 8) + min(2, math.log2(turns)), len(phrase), -len(ids), phrase)
        if key > best_key:
            best_key, best = key, TopicMatch(phrase, ids)
    return best


def ranked_topic_docs(match, index, question):
    if not match:
        return ()
    anchors = content_anchors(question)
    return sorted(match.documents, key=lambda i: (
        index.docs[i]['role'] != ('assistant' if asks_assistant(question) else 'user'),
        -len(anchors & content_anchors(index.docs[i]['text'])), -index.docs[i]['turn'], i))


def focused_sources(match, index, turns, allowed, question, evidence_limit):
    """Only replace a general lookup when the full source family fits together."""
    if (not match or not _FOCUS_LOOKUP.search(question) or _RELATIONAL.search(question)
            or asks_assistant(question)):
        return ()
    user_turns = sorted({index.docs[i]['turn'] for i in match.documents if index.docs[i]['role'] == 'user'})
    if not user_turns or len(user_turns) > evidence_limit:
        return ()
    # Answers spread across a reply or pronoun-only update need the normal exchange path.
    # A question in a source turn is not a self-reported answer.
    for n in user_turns:
        row = turns[n-1]
        if re.search(r'[?？]|(?:放哪|在哪里|叫什么|什么颜色|哪儿)', row['user']):
            return ()
        if n+1 in allowed and n+1 not in user_turns and _CONTINUES.search(turns[n]['user']):
            return ()
    spans = []
    for n in reversed(user_turns):
        body = turns[n-1]['user']
        if len(body) <= 480:
            span = (0,len(body))
        else:
            span = focused_passage(body, content_anchors(question))
            if not span:
                return ()
        span = scoped_paragraph(body, question, span)
        if not span or match.phrase not in body[slice(*span)].lower():
            return ()
        spans.append((n,'user',*span))
    return spans

