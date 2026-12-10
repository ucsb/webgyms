"""
Action data classes — the most depended-upon types in the package.

    from webgyms.actions.defs import ParamDef, ActionDef
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ParamDef:
    """Definition of a single action parameter."""
    name: str
    type: str  # "int" or "str"


@dataclass(frozen=True)
class ActionDef:
    """Definition of a single browser action."""
    id: int
    name: str
    category: str       # "page", "browser", or "control"
    params: tuple[ParamDef, ...]
    description: str
