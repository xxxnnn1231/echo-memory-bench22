"""Read-time source validation. Derived indexes are never their own authority."""
from dataclasses import dataclass, asdict
from hashlib import sha256


@dataclass(frozen=True)
class SourceRef:
    namespace: str
    turn: int
    role: str
    digest: str
    start: int
    end: int

    def to_dict(self):
        return asdict(self)


def source_ref(namespace, turn, role, quote, sources):
    text = sources.get((int(turn), role))
    if not isinstance(quote, str) or not quote or text is None:
        return None
    start = text.find(quote)
    if start < 0:
        return None
    return SourceRef(namespace, int(turn), role, sha256(text.encode()).hexdigest(), start, start+len(quote))


def validate_derived(namespace, facts, slots, events):
    sources = {(int(e.turn), e.role): e.text for e in events}
    accepted_facts, accepted_slots, references = [], [], []
    for f in facts:
        role = 'bot' if f.subject == 'assistant' else 'user'
        ref = source_ref(namespace, f.source_turn, role, f.quote, sources)
        if ref is not None:
            accepted_facts.append(f)
            references.append(ref)
    for s in slots:
        ref = source_ref(namespace, s.get('source_turn', 0), 'user', s.get('quote'), sources)
        if ref is not None:
            accepted_slots.append(s)
            references.append(ref)
    diagnostics = dict(rejected_facts=len(facts)-len(accepted_facts),
                       rejected_slots=len(slots)-len(accepted_slots))
    return accepted_facts, accepted_slots, tuple(dict.fromkeys(references)), diagnostics
