"""Which engine answers a query, and who gets to say.

Three engines are selectable and they agree to float tolerance, so this is a
choice about METHOD and never about the answer. That is the whole reason it can
live in a document at all: see the `engine_config` section of the format document
for the line between settings that may be ignored and settings that may not.

    auto            the default, and the one to leave alone
    elimination     one posterior, cost is the largest clique
    junction_tree   every marginal in two passes, cost is every clique at once
    enumeration     the oracle: sums the whole joint

`auto` means elimination for a single posterior and a junction tree for every
marginal. There is no case where enumeration is the automatic choice: it is 42x
slower than looping elimination for all marginals and measurably the least
accurate of the three, so it stays selectable for anyone checking the others and
is never chosen for them.

WHERE A CHOICE COMES FROM, in order of precedence:

    1. the `engine=` argument to the call
    2. `graph.engine_config["engine"]`
    3. auto

AN UNKNOWN NAME IS TREATED DIFFERENTLY DEPENDING ON WHERE IT CAME FROM, and that
asymmetry is deliberate rather than an oversight. A per-call `engine=` RAISES: the
caller typed it a moment ago and a typo should surface now. A document's
`engine_config` WARNS and falls back to auto: that document may have been written
against a newer library, the setting changes only the method, and refusing to
answer a question we can answer correctly is the worse failure. It is the same
reasoning that makes unknown `engine_config` keys preserved rather than rejected.
"""

from __future__ import annotations

import warnings

AUTO = "auto"
ENUMERATION = "enumeration"
ELIMINATION = "elimination"
JUNCTION_TREE = "junction_tree"

#: Every value `engine` may take. `auto` is in here because it is a legal thing
#: to write down explicitly, not only a default.
NAMES = (AUTO, ENUMERATION, ELIMINATION, JUNCTION_TREE)

#: What `auto` resolves to, per kind of question.
_AUTO_FOR = {"posterior": ELIMINATION, "marginals": JUNCTION_TREE}


def choose(graph, kind: str, override=None) -> str:
    """The engine name to use for `kind`, which is "posterior" or "marginals"."""
    if override is not None:
        if override not in NAMES:
            raise ValueError(
                f"engine={override!r} is not one of {list(NAMES)}. A per-call "
                "engine is refused rather than ignored, because you wrote it "
                "here and a typo should not quietly give you a different engine."
            )
        name = override
    else:
        name = graph.engine_config.get("engine", AUTO)
        if name not in NAMES:
            warnings.warn(
                f"engine_config says engine={name!r}, which this version does "
                f"not know; it understands {list(NAMES)}. Falling back to "
                f"{AUTO!r}, because an engine is a choice of method rather than "
                "of answer, and a document written against a newer library "
                "should still get a correct answer out of an older one.",
                UserWarning,
                stacklevel=3,
            )
            name = AUTO

    if name == AUTO:
        return _AUTO_FOR[kind]
    return name


def limit(graph, key: str, default: int) -> int:
    """A budget from `engine_config`, or the library's default.

    These say where a graph stops being worth answering, so they move the line
    between an answer and a refusal rather than changing any answer. A document
    carrying one is a consumer with its own idea of how long it is willing to
    wait, which is not something this library can know for it.
    """
    value = graph.engine_config.get(key)
    return default if value is None else int(value)
