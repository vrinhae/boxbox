"""What a system returns each lap, and what a system is. Own module so the replay
loop (also run as a script) and the systems share one Decision class."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from data.schema import LapSnapshot


@dataclass(frozen=True)
class Decision:
    box: bool = False             # True: next lap is the in-lap
    compound: str | None = None   # tyres to fit when boxing, e.g. "HARD"
    reason: str = ""


class System(Protocol):
    name: str

    def decide(self, snap: LapSnapshot) -> Decision: ...
