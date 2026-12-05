"""Id-based masking: keep chosen objects in colour, grey-out or black-out the rest."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import cv2
import numpy as np

from .types import ObjectClass, Track, TrackState

Mode = Literal["grey", "black"]


def parse_key(key: str | tuple[ObjectClass, int]) -> tuple[ObjectClass, int]:
    if isinstance(key, tuple):
        return key
    cls, _, i = key.partition(":")
    return ObjectClass(cls), int(i)


def keep_mask(tracks: Iterable[Track], keep: Iterable[str] | None, dilate_px: int = 3) -> np.ndarray | None:
    """Union of the masks of the kept tracks that are visible in the current frame.

    `keep` is a list like ["cube:3", "basket:1"]; None keeps every track.
    A kept track that is currently hidden contributes nothing.
    """
    keys = None if keep is None else {parse_key(k) for k in keep}
    mask = None
    for t in tracks:
        if not t.seen or (keys is not None and (t.cls, t.id) not in keys):
            continue
        if mask is None:
            mask = np.zeros(t.mask.shape, np.uint8)
        mask[t.mask] = 255
    if mask is not None and dilate_px > 0:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1,) * 2))
    return mask


def render(
    frame: np.ndarray,
    tracks: Iterable[Track],
    keep: Iterable[str] | None,
    mode: Mode = "grey",
    dilate_px: int = 3,
    feather_px: float = 2.0,
) -> np.ndarray:
    """Return `frame` with everything except the kept objects greyed out or blacked out."""
    mask = keep_mask(tracks, keep, dilate_px)
    if mask is None:
        mask = np.zeros(frame.shape[:2], np.uint8)
    alpha = mask.astype(np.float32) / 255.0
    if feather_px > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), feather_px)
    if mode == "grey":
        bg = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    elif mode == "black":
        bg = np.zeros_like(frame)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    a = alpha[..., None]
    return (a * frame + (1.0 - a) * bg).astype(frame.dtype)


_STATE_COLOUR = {
    TrackState.VISIBLE: (0, 200, 0),
    TrackState.OCCLUDED: (0, 165, 255),
    TrackState.MOVED_UNSEEN: (0, 0, 255),
    TrackState.HELD: (255, 0, 255),
    TrackState.IN_BASKET: (255, 200, 0),
}


def draw_debug(frame: np.ndarray, tracks: Iterable[Track]) -> np.ndarray:
    """Overlay ids and states; hidden tracks are drawn at their remembered position."""
    out = frame.copy()
    for t in tracks:
        col = _STATE_COLOUR[t.state]
        if t.seen:
            cnts, _ = cv2.findContours(t.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnts, -1, col, 2)
        else:
            x, y, w, h = cv2.boundingRect(t.ref_mask.astype(np.uint8))
            cv2.rectangle(out, (x, y), (x + w, y + h), col, 1, cv2.LINE_AA)
        label = f"{t.key} {t.state.value}" + (f" in basket:{t.container}" if t.container else "")
        if t.ambiguous_with:  # id was a guess between same-colour bricks
            label += " ?" + ",".join(k.split(":")[1] for k in t.ambiguous_with)
        x, y = int(t.centroid[0]), int(t.centroid[1])
        cv2.putText(out, label, (x - 40, y - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, label, (x - 40, y - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    return out
