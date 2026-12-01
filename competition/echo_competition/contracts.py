from dataclasses import dataclass, field


def source_number(value):
    """Parse an unambiguous positive JSON identifier; callers enforce membership."""
    if type(value) is int:
        return value if value>0 else None
    if (isinstance(value,str) and 0<len(value)<=12 and value.isascii()
            and value.isdecimal() and not value.startswith('0')):
        return int(value)
    return None


class System:
    """Structural interface used by the official evaluator."""


@dataclass
class Retrieval:
    prompt: str
    used_turns: list[int]
    meta: dict = field(default_factory=dict)
