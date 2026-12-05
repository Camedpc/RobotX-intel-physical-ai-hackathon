"""Id-based masking, and the debug overlay with big, easy-to-read cube numbers."""

from __future__ import annotations

import math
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


def _painted(t: Track) -> np.ndarray | None:
    """The mask to paint for a kept track, or None when nothing should show.

    Seen: its mask. A bowl the detector lost: its remembered footprint (bowls do not move). A cube that
    dropped out for a moment (`show_last`, a fraction of a second): its last mask, so it does not blink."""
    if t.seen:
        return t.mask
    if t.cls is ObjectClass.BASKET:
        return t.ref_mask
    return t.mask if t.show_last else None


def keep_mask(
    tracks: Iterable[Track], keep: Iterable[str] | None, dilate_px: int = 3, hide: Iterable[str] = ()
) -> np.ndarray | None:
    """Union of the masks of the kept tracks that are visible in the current frame.

    `keep` is a list like ["cube:3", "basket:1"]; None keeps every track. `hide` lists tracks that are
    never shown (they are still tracked); hiding wins over keeping.
    A kept cube that is hidden contributes nothing, except for a short dropout (`TrackerConfig.hold_s`). A kept bowl that the detector lost
    (arm over it, pale bowl in shadow) is painted from its remembered footprint: bowls do not move,
    and the masked view must not flicker while the arm works above one.
    """
    keys = None if keep is None else {parse_key(k) for k in keep}
    hidden = {parse_key(k) for k in hide}
    tracks = list(tracks)
    mask = None
    for t in tracks:
        if (t.cls, t.id) in hidden or (keys is not None and (t.cls, t.id) not in keys):
            continue
        region = _painted(t)
        if region is None:
            continue
        if mask is None:
            mask = np.zeros(region.shape, np.uint8)
        mask[region] = 255
    if mask is not None and dilate_px > 0:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1,) * 2))
    if mask is not None and hidden:
        # Hiding wins over everything: a hidden brick lying inside a focused bowl is cut out of the bowl.
        cut = np.zeros(mask.shape, np.uint8)
        for t in tracks:
            if (t.cls, t.id) in hidden and t.cls is ObjectClass.CUBE and (r := _painted(t)) is not None:
                cut[r] = 255
        if cut.any():
            if dilate_px > 0:
                cut = cv2.dilate(cut, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1,) * 2))
            mask[cut > 0] = 0
    return mask


def render(
    frame: np.ndarray,
    tracks: Iterable[Track],
    keep: Iterable[str] | None,
    mode: Mode = "grey",
    dilate_px: int = 3,
    feather_px: float = 2.0,
    hide: Iterable[str] = (),
) -> np.ndarray:
    """Return `frame` with everything except the kept objects greyed out or blacked out.
    Objects in `hide` are greyed out too, even when `keep` is None (everything kept)."""
    mask = keep_mask(tracks, keep, dilate_px, hide)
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


# ---- debug overlay ----------------------------------------------------------

STATE_COLOUR = {
    TrackState.VISIBLE: (0, 200, 0),
    TrackState.OCCLUDED: (0, 165, 255),
    TrackState.MOVED_UNSEEN: (0, 0, 255),
    TrackState.HELD: (255, 0, 255),
    TrackState.IN_BASKET: (255, 200, 0),
}
_STATE_CAPTION = {
    TrackState.VISIBLE: "",
    TrackState.OCCLUDED: "hidden",
    TrackState.MOVED_UNSEEN: "moved",
    TrackState.HELD: "held",
    TrackState.IN_BASKET: "in basket",
}
SELECT_COLOUR = (0, 255, 255)  # yellow ring around selected objects


def _bbox(t: Track) -> tuple[int, int, int, int]:
    m = t.mask if t.seen else t.ref_mask
    return cv2.boundingRect(np.ascontiguousarray(m).view(np.uint8))


def badge_radius(t: Track) -> int:
    """Sized with the cube's apparent size: readable for far-away cubes, not swamping near ones."""
    return int(np.clip(0.55 * math.sqrt(max(t.ref_area, 1.0)), 16, 46))


def badge_layout(tracks: Iterable[Track], shape: tuple[int, int] | None = None) -> dict[str, tuple[int, int, int]]:
    """{cube key: (cx, cy, r)} - where each cube's number badge goes.

    Preferred spot is above the cube; if that overlaps another badge or leaves the frame, try below,
    right, left and the diagonals. Cubes are placed in id order so the layout is stable."""
    placed: dict[str, tuple[int, int, int]] = {}
    for t in sorted((t for t in tracks if t.cls is ObjectClass.CUBE), key=lambda t: t.id):
        x, y, w, h = _bbox(t)
        r, gap = badge_radius(t), 8
        mx, my = x + w // 2, y + h // 2
        spots = [
            (mx, y - r - gap), (mx, y + h + r + gap), (x + w + r + gap, my), (x - r - gap, my),
            (x + w + r, y - r), (x - r, y - r), (x + w + r, y + h + r), (x - r, y + h + r),
        ]

        def fits(c):
            cx, cy = c
            if shape is not None and not (r <= cx <= shape[1] - r and r <= cy <= shape[0] - r):
                return False
            return all(math.hypot(cx - px, cy - py) >= r + pr + 6 for px, py, pr in placed.values())

        cx, cy = next((c for c in spots if fits(c)), spots[0])
        placed[t.key] = (int(cx), int(cy), r)
    return placed


def hit_test(tracks: Iterable[Track], x: float, y: float, shape: tuple[int, int] | None = None) -> str | None:
    """Key of the track under pixel (x, y): a cube's badge or body, else a basket. Cubes win over baskets."""
    tracks = list(tracks)
    layout = badge_layout(tracks, shape)
    for t in tracks:
        if t.cls is not ObjectClass.CUBE:
            continue
        cx, cy, r = layout[t.key]
        bx, by, bw, bh = _bbox(t)
        if math.hypot(x - cx, y - cy) <= r + 4 or (bx - 6 <= x <= bx + bw + 6 and by - 6 <= y <= by + bh + 6):
            return t.key
    for t in tracks:
        if t.cls is ObjectClass.BASKET:
            bx, by, bw, bh = _bbox(t)
            if bx <= x <= bx + bw and by <= y <= by + bh:
                m = t.mask if t.seen else t.ref_mask
                if m[min(int(y), m.shape[0] - 1), min(int(x), m.shape[1] - 1)] or (bx <= x <= bx + 70 and by <= y <= by + 36):
                    return t.key
    return None


def _outlined_text(img, text, org, scale, colour, thickness):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, scale, colour, thickness, cv2.LINE_AA)


def _caption(out: np.ndarray, text: str, org: tuple[int, int], col) -> None:
    """Small readable label: coloured text on a solid dark pill."""
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.6, 1)
    x, y = org
    cv2.rectangle(out, (x - 5, y - th - 6), (x + tw + 5, y + 6), (0, 0, 0), -1)
    cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, 0.6, col, 1, cv2.LINE_AA)


HIDE_COLOUR = (60, 60, 235)  # red slash: "you hid this one from the VLA"


def _draw_badge(out: np.ndarray, t: Track, col, selected: bool, pos: tuple[int, int, int], hidden: bool = False) -> None:
    cx, cy, r = pos
    seen = t.seen
    x, y, w, h = _bbox(t)
    # pointer from the badge to the nearest point of the cube
    tip = (int(np.clip(cx, x, x + w)), int(np.clip(cy, y, y + h)))
    cv2.line(out, (cx, cy), tip, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.line(out, (cx, cy), tip, col, 2, cv2.LINE_AA)
    cv2.circle(out, (cx, cy), r + 4, (0, 0, 0), -1, cv2.LINE_AA)  # dark halo for contrast on any background
    cv2.circle(out, (cx, cy), r, col if seen else (45, 45, 45), -1, cv2.LINE_AA)
    cv2.circle(out, (cx, cy), r, (255, 255, 255) if seen else col, max(2, r // 8), cv2.LINE_AA)
    if selected:
        cv2.circle(out, (cx, cy), r + 8, SELECT_COLOUR, 4, cv2.LINE_AA)
        cv2.rectangle(out, (x - 4, y - 4), (x + w + 4, y + h + 4), SELECT_COLOUR, 3, cv2.LINE_AA)
    text, scale, thick = str(t.id), r / 13.0, max(2, int(r / 7))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
    _outlined_text(out, text, (cx - tw // 2, cy + th // 2), scale, (255, 255, 255), thick)
    caption = _STATE_CAPTION[t.state]
    if t.container:
        caption = f"in basket {t.container}" if t.state is TrackState.IN_BASKET else f"on basket {t.container}"
    if t.ambiguous_with:
        caption += " ?"
    if hidden:
        d = int(r * 0.72)
        cv2.line(out, (cx - d, cy + d), (cx + d, cy - d), (0, 0, 0), 9, cv2.LINE_AA)
        cv2.line(out, (cx - d, cy + d), (cx + d, cy - d), HIDE_COLOUR, 5, cv2.LINE_AA)
        caption = (caption + " | masked out").strip(" |")
    if caption:
        _caption(out, caption, (cx + r + 12, cy + 6), col)


def _draw_basket_tag(out: np.ndarray, t: Track, col, selected: bool, hidden: bool = False) -> None:
    x, y, w, h = _bbox(t)
    text = f"B{t.id}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.9, 2)
    x0, y0 = x + 6, y + 6
    cv2.rectangle(out, (x0, y0), (x0 + tw + 16, y0 + th + 14), (0, 0, 0), -1)
    cv2.rectangle(out, (x0 + 2, y0 + 2), (x0 + tw + 14, y0 + th + 12), col, -1)
    cv2.putText(out, text, (x0 + 8, y0 + th + 6), cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    if selected:
        cv2.rectangle(out, (x0 - 3, y0 - 3), (x0 + tw + 19, y0 + th + 17), SELECT_COLOUR, 3, cv2.LINE_AA)
    caption = _STATE_CAPTION[t.state]
    if hidden:
        cv2.line(out, (x0, y0 + th + 14), (x0 + tw + 16, y0), HIDE_COLOUR, 4, cv2.LINE_AA)
        caption = (caption + " | masked out").strip(" |")
    if caption:
        _caption(out, caption, (x0 + tw + 30, y0 + th + 4), col)


def draw_debug(
    frame: np.ndarray, tracks: Iterable[Track], selected: Iterable[str] = (), hidden: Iterable[str] = ()
) -> np.ndarray:
    """Overlay every track: cubes get a BIG numbered badge (their id), baskets a "B<n>" tag.

    The badge colour is the state (green visible, orange hidden under something, red moved away,
    magenta held, cyan in a basket); hidden tracks are drawn at their remembered spot with a dark
    badge. `selected` keys get a yellow ring; `hidden` keys (masked out of the VLA view but still tracked)
    get a red slash and a "masked out" caption."""
    out = frame.copy()
    sel = {parse_key(k) for k in selected}
    hid = {parse_key(k) for k in hidden}
    tracks = list(tracks)
    layout = badge_layout(tracks, frame.shape[:2])
    tracks.sort(key=lambda t: t.cls is ObjectClass.CUBE)  # baskets first, cubes on top
    for t in tracks:
        col = STATE_COLOUR[t.state]
        if t.seen:
            cnts, _ = cv2.findContours(np.ascontiguousarray(t.mask).view(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnts, -1, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.drawContours(out, cnts, -1, col, 2, cv2.LINE_AA)
        else:
            x, y, w, h = cv2.boundingRect(np.ascontiguousarray(t.ref_mask).view(np.uint8))
            cv2.rectangle(out, (x, y), (x + w, y + h), col, 2, cv2.LINE_AA)
        is_sel, is_hid = (t.cls, t.id) in sel, (t.cls, t.id) in hid
        if t.cls is ObjectClass.CUBE:
            _draw_badge(out, t, col, is_sel, layout[t.key], is_hid)
        else:
            _draw_basket_tag(out, t, col, is_sel, is_hid)
    return out
