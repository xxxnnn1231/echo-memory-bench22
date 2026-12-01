"""Find a complete, attributable paragraph in a multi-topic user letter."""
import re

from .lexical_index import content_anchors, foreign_clause_span


_PARAGRAPH = re.compile(r'[^\r\n]+')
_OVERVIEW = re.compile(r'分别|梳理|总结|概括|盘点|汇总|来龙去脉|哪些|经过|先后|过程|几次|多少次|前后|变化')
_HISTORY_OVERVIEW = re.compile(r'(?:发生|提到|提过|聊过|写过|讲过|说过)(?:了|的)?(?:哪[些几]|什么)|(?:那封信|那篇日记|那段留言).{0,12}(?:梳理|总结|概括)')
_QUALIFIER = re.compile(
    r'如果|要是|假如|除非|前提|例外|仅限|不过|但是|作废|更正|改口|收回|纠正|说错|记错|'
    r'^(?:\s|[“「（(])*(?:后来|之后|其实|准确地说|这事|那事|至于这|但|否则|只有|只是|它|并非|并没|还没|不对)')


def passage_terms(question):
    return set() if _OVERVIEW.search(question) else content_anchors(question)


def history_overview(question):
    return bool(_HISTORY_OVERVIEW.search(question))


def lexical_sibling(text, date_span, quotes, terms):
    """A separately retrieved complete paragraph sharing the dated paragraph's subject."""
    if not quotes or not terms:
        return None
    common = terms & content_anchors(text[slice(*date_span)])
    if not common:
        return None
    paragraphs = list(_PARAGRAPH.finditer(text))
    qualifiers = {p.span() for p in paragraphs if _QUALIFIER.search(p.group().strip())}
    best, best_hits = None, 1
    for paragraph in paragraphs:
        body = paragraph.group()
        if body not in quotes or not (paragraph.end() < date_span[0] or paragraph.start() > date_span[1]):
            continue
        hits = terms & content_anchors(body)
        if len(hits) <= best_hits or hits.isdisjoint(common):
            continue
        # A separated qualification or an open quotation needs more context
        # than two detached excerpts can supply. Keep the dated route alone.
        if qualifiers.difference((paragraph.span(), date_span)):
            continue
        if not _balanced_excerpt(text, *paragraph.span()) or not _balanced_excerpt(text, *date_span):
            continue
        best, best_hits = paragraph.span(), len(hits)
    return best


def scoped_paragraph(text, question, span):
    """Narrow a reachable paragraph under both full-letter and local participant gates."""
    foreign = foreign_clause_span(text, question)
    if foreign and not (foreign[0] <= span[0] and span[1] <= foreign[1]):
        return None
    local = foreign_clause_span(text[slice(*span)], question)
    return (span[0] + local[0], span[0] + local[1]) if local else span


def _balanced_excerpt(text, start, end):
    prefix, excerpt = text[:start], text[start:end]
    return all(prefix.count(opener) == prefix.count(closer) and excerpt.count(opener) == excerpt.count(closer)
               for opener, closer in (('“','”'),('「','」'),('『','』')))


def focused_passage(text, terms):
    """Prefer one contiguous original span only when the topic is localized.

    A repeated subject, a detached qualification, and a quotation crossing a
    paragraph boundary all keep the ordinary source window. Offsets refer to
    the untouched original, including CRLF and blank lines.
    """
    if len(terms) < 3 or len(text) < 240 or '\n' not in text:
        return None
    paragraphs = [m for m in _PARAGRAPH.finditer(text) if m.group().strip()]
    if len(paragraphs) < 3:
        return None
    # Count each term once per paragraph. Repetition within a paragraph
    # provides no evidence that it addresses more of the user's question.
    hits = [terms & content_anchors(p.group()) for p in paragraphs]
    peak = max(range(len(hits)), key=lambda i: len(hits[i]))
    if len(hits[peak]) < 3:
        return None
    left = right = peak
    for i, paragraph in enumerate(paragraphs):
        if i == peak:
            continue
        if _QUALIFIER.search(paragraph.group().strip()):
            if abs(i - peak) > 1:
                return None
            left, right = min(left,i), max(right,i)
        elif len(hits[i]) > 1 and (not hits[i].isdisjoint(hits[peak]) or 2 * len(hits[i]) > len(hits[peak])):
            return None
    start, end = paragraphs[left].start(), paragraphs[right].end()
    return (start,end) if end-start <= len(text)*0.65 and _balanced_excerpt(text, start, end) else None
