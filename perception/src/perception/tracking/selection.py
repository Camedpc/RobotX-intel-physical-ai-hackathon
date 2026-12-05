"""What the user wants the VLA to look at: focused objects, hidden objects, everything else.

Clicking an object cycles it  normal -> focus -> hidden -> normal:

  focus   the object stays in colour; as soon as ANY object is focused, only focused objects are in colour
  hidden  the object is never shown in colour (greyed / blacked out) but is still tracked, so its id, state
          and position keep updating and it can be focused again
  normal  no opinion: shown in colour unless something else is focused

So "show only cube 1 and the cyan bowl" = focus both; "everything except cube 4" = hide cube 4 only.
Several objects can be in either state at once. `Selection.to_dict()` is what the live app writes to
`selection.json` for the VLA side to read.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

NORMAL, FOCUS, HIDDEN = "normal", "focus", "hidden"


def _order(key: str) -> tuple[bool, str, int]:
    """Cubes first, then bowls; numerically within a class."""
    cls, _, i = key.partition(":")
    return cls != "cube", cls, int(i) if i.isdigit() else 0


@dataclass
class Selection:
    focus: set[str] = field(default_factory=set)
    hidden: set[str] = field(default_factory=set)

    def state(self, key: str) -> str:
        return FOCUS if key in self.focus else HIDDEN if key in self.hidden else NORMAL

    def cycle(self, key: str) -> str:
        """Advance `key` one step (normal -> focus -> hidden -> normal); returns its new state."""
        new = {NORMAL: FOCUS, FOCUS: HIDDEN, HIDDEN: NORMAL}[self.state(key)]
        self.set(key, new)
        return new

    def set(self, key: str, state: str) -> None:
        self.focus.discard(key)
        self.hidden.discard(key)
        if state == FOCUS:
            self.focus.add(key)
        elif state == HIDDEN:
            self.hidden.add(key)

    def clear(self) -> None:
        self.focus.clear()
        self.hidden.clear()

    def prune(self, live_keys: Iterable[str]) -> list[str]:
        """Forget keys that no longer exist (a forgotten cube's number can go to a different cube)."""
        live = set(live_keys)
        gone = sorted((self.focus | self.hidden) - live, key=_order)
        self.focus -= set(gone)
        self.hidden -= set(gone)
        return gone

    @property
    def mode(self) -> str:
        return "focus" if self.focus else "all_but_hidden"

    def keep_keys(self) -> list[str] | None:
        """`keep` argument for render(): the focused keys, or None (= everything, minus `hidden`)."""
        return sorted(self.focus, key=_order) or None

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "focus": sorted(self.focus, key=_order),
            "hidden": sorted(self.hidden, key=_order),
        }

    def shown(self, live_keys: Iterable[str]) -> list[str]:
        """Which of `live_keys` appear in colour in the masked view."""
        keys = sorted(live_keys, key=_order)
        return [k for k in keys if k in self.focus] if self.focus else [k for k in keys if k not in self.hidden]
