"""Shared contracts for seeded tool-calling data generation.

The first parameter name is its semantic identifier; subsequent names are
presentation aliases. Schema files provide cases, preparation, and resolution.
"""

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence
import random


class InvalidCombination(Exception):
    """A generated case cannot produce a valid interaction."""


@dataclass(frozen=True)
class Parameter:
    names: Sequence[str]


@dataclass(frozen=True)
class User:
    """One user turn with interchangeable text templates."""

    variants: Sequence[str]


@dataclass(frozen=True)
class Assistant:
    """One supervised assistant reply with interchangeable text templates."""

    variants: Sequence[str]


@dataclass(frozen=True, init=False)
class Call:
    """Invoke an offline tool and expose its result to later steps."""

    tool_id: str
    save_as: str
    arguments: dict[str, str] | None

    def __init__(self, tool_id: str, *, save_as: str = "result", **arguments: str) -> None:
        """Use prepared arguments when no explicit argument templates are supplied."""
        object.__setattr__(self, "tool_id", tool_id)
        object.__setattr__(self, "save_as", save_as)
        object.__setattr__(self, "arguments", arguments or None)


type Trace = Sequence[User | Assistant | Call]


@dataclass(frozen=True)
class Task:
    id: str
    traces: Sequence[Trace]
    cases: Callable[[random.Random, int], Iterable[dict]]
    case_count: int | None = None
    presentations_per_case: int | None = None


@dataclass(frozen=True)
class Decision:
    fields: dict
    arguments: dict


def direct_case(*, task_id: str, case: dict[str, str]) -> Decision:
    """Use the case fields directly as the tool's semantic arguments."""
    return Decision(fields=case, arguments=case)


@dataclass(frozen=True)
class Tool:
    """A schema-local tool with one or more presentations."""

    id: str
    names: Sequence[str]
    descriptions: Sequence[str]
    parameters: Sequence[Parameter]


@dataclass(frozen=True)
class Schema:
    id: str
    tools: Sequence[Tool]
    tasks: Sequence[Task]
    offer_all_tools: bool = False
