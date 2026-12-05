"""Frame source interface. Anything that yields `Frame`s can feed the tracker or the antiglare fuser."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np


@dataclass
class Frame:
    color: np.ndarray  # BGR uint8, HxWx3
    depth: np.ndarray | None = None  # float32 metres, aligned to `color`; None if unavailable
    timestamp: float = 0.0  # seconds
    index: int = 0
    source_id: str = ""


class FrameSource(ABC):
    """Iterable camera/file abstraction. Implementations must be safe to close() twice."""

    @abstractmethod
    def read(self) -> Frame | None:
        """Next frame, or None at end of stream."""

    def close(self) -> None:  # pragma: no cover - default no-op
        pass

    def __iter__(self) -> Iterator[Frame]:
        try:
            while (frame := self.read()) is not None:
                yield frame
        finally:
            self.close()

    def __enter__(self) -> "FrameSource":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
