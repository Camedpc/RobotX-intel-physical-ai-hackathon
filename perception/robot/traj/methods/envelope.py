"""Envelope chain: follow the lowest camera the arm can reach, all the way round the brick, in one wrist turn.

In plain words. The wrist roll turns once through its whole range at a steady speed (it never stops). While it turns,
the four other joints (pan, lift, elbow, wrist flex) keep moving so that, at each moment, the camera sits about as
low as the arm can put it on the side of the brick where the roll has carried it. Unlike the earlier attempts the
shoulder pan is used too: the arm's plane does not have to pass through the brick, so the wrist can lean "sideways"
relative to the brick even though it can only lean within the arm's own plane.

How the path is found, for one brick place:
 1. Candidates. The roll range is cut in 35 stops, 10 degrees apart. At each stop every combination of the four other
    joints on a 6 degree grid is tried (envelope_lib.grid) and kept when it is safe and shows the whole brick clear of
    the fingers, with margins on top of the harness's limits (envelope_lib.SOFT: 7 mm on the table/brick clearances,
    8 mm on the base, 18 px on the fingers, 15 px on the image border), because the real arm sags by a few mm.
    Per stop and per camera side (10 degree sectors) the 25 lowest cameras are kept.
    For a brick close to the base there are rolls at which no pose shows the brick (the camera would be too close to
    the base): those stops get poses that are only safe, a blind passage the arm crosses while the roll keeps turning.
 2. Chain. The walls' directions are shared out evenly, in turn, among the stops that see the brick: each stop is in
    charge of one wall direction. One candidate is chosen per stop by dynamic programming (shortest path): the cost of
    a candidate is how edge-on it sees its wall (squared, so the worst wall counts most), plus the joint travel from
    the previous stop, plus a heavy charge for a joint moving more than MAX_STEP degrees between two stops. Which wall
    the first stop takes is not known in advance: seven shifts are tried (7 chains) and marked as the harness would.
 3. Polish. The two best chains are nudged off the grid, stop by stop (small random steps, kept only when still within
    the margins, with the pose half way to each neighbour within half the margins), to see each wall more squarely.
    The better of the two is kept; if any of its frames is unsafe by the harness's limits, plan() returns None.
 4. Timing. The roll runs at ROLL_SPEED (34 deg/s, 10 s for the turn); where the other joints would exceed JOINT_SPEED
    the roll slows down for that stretch instead of stopping. The joints are interpolated between stops, lightly
    smoothed (5 frames), sampled at 30 per second.

The ceiling this is measured against (lowest camera per side with all five joints free) is computed by
envelope_ceiling.py and saved in outputs/traj/envelope/envelope.json.

Planning takes 5 to 8 seconds per brick place (grid search 2.5 s, chains and polish the rest). The result depends only
on where the brick is, so it can be tabulated: plan() writes the 35 stops it found in outputs/traj/envelope/table/ and,
with USE_TABLE = True, reads them back when asked for the same place again (then planning is a file read).
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import JOINTS, OUT, brick, evaluate
import envelope_lib as E

ROLL_SPEED, JOINT_SPEED, MAX_STEP, PER_SIDE, TRAVEL = 34.0, 70.0, 16.0, 25, 0.35   # deg/s, deg/s, deg per stop, candidates per stop and side, cost per deg of travel
OFFSETS = (-45, -30, -15, 0, 15, 30, 45)   # deg: shifts tried on which wall each roll stop is in charge of; the best path is kept
USE_TABLE = False
MID = {k: (E.HARD[k] + E.SOFT[k]) / 2 for k in E.HARD}          # asked between two stops: half the margins


def adiff(a, b): return (a - b + 180) % 360 - 180


def turn_sign(Q, L, p):
    """+1 / -1: which way the camera goes round the brick when the roll increases."""
    i = np.arange(0, len(Q), max(len(Q) // 300, 1)); Q2 = Q[i].copy(); Q2[:, 4] += 0.05
    return float(np.sign(np.median(adiff(E.looks(Q2, p)["az"], L["az"][i]))))


def wall_cost(az, el, seen, target):
    """Cost of a pose for the wall it is in charge of (the one facing `target`): 0 when seen square on, growing fast as
    the wall is seen more edge on, so that the worst served wall counts most."""
    w = np.degrees(np.arcsin(np.clip(np.cos(np.radians(el)) * np.cos(np.radians(az - target)), 0, 1))); return np.where(seen, (90 - w) ** 2 / 40, 90 ** 2 / 40)


def stops(Q, L, p):
    """Candidates per roll stop: [poses, azimuth, elevation, seen], and which stops see the brick at all. Where the
    brick cannot be seen at some roll (near the base the camera would come too close to it), the neighbouring stops'
    poses that are still safe serve as a passage."""
    rolls = np.linspace(E.QLO[4], E.QHI[4], 35); S = []
    for r in rolls:
        i = np.where(np.abs(Q[:, 4] - r) < 1e-5)[0]; side = np.round(L["az"][i] / 10).astype(int); keep = [np.zeros(0, int)]
        for b in np.unique(side): j = i[side == b]; keep.append(j[np.argsort(L["el"][j])[:PER_SIDE]])
        k = np.concatenate(keep); S.append([Q[k], L["az"][k], L["el"][k], np.ones(len(k), bool)])
    sees = np.array([len(s[0]) >= 60 for s in S])
    for order in (range(1, 35), range(33, -1, -1)):                      # fill thin stops from the left, then from the right
        for s in order:
            if sees[s]: continue
            src = S[s - 1] if order.start == 1 else S[s + 1]
            if not len(src[0]): continue
            C = src[0].copy(); C[:, 4] = rolls[s]; Lc = E.looks(C, p); ok = E.safe(Lc, E.SOFT); see = E.feasible(Lc, E.SOFT)
            S[s] = [np.r_[S[s][0], C[ok]], np.r_[S[s][1], Lc["az"][ok]], np.r_[S[s][2], Lc["el"][ok]], np.r_[S[s][3], see[ok]]]
    return S, sees


def targets(S, sees, sgn):
    """The wall each stop is in charge of when the walls are shared out evenly, in turn, among the stops that see the
    brick (deg, before the shift), and the shift that suits the arm best (where its low poses naturally are)."""
    rank = np.cumsum(sees) - 1; base = sgn * 360.0 / max(sees.sum(), 1) * rank; off = []
    for s in np.where(sees)[0]:
        k = S[s][3] & (S[s][2] <= np.median(S[s][2][S[s][3]])); off.append(np.radians(S[s][1][k] - base[s]))
    off = np.concatenate(off); return base, float(np.degrees(np.arctan2(np.sin(off).mean(), np.cos(off).mean())))


def travel(S):
    """Cost of the joint travel between every pair of candidates of two successive stops (the same whatever the targets)."""
    out = []
    for a, b in zip(S[:-1], S[1:]):
        d = np.degrees(np.abs(b[0][:, None, :4] - a[0][None, :, :4])).astype(np.float32); mx = d.max(-1); out.append(TRAVEL * d.sum(-1) + np.where(mx > MAX_STEP, 1e3 + 50 * (mx - MAX_STEP), 0.0).astype(np.float32))
    return out


def chain(S, TR, tg):
    """One candidate per roll stop, lowest total cost. Returns (poses (35, 5), seen (35,)) or None."""
    if any(len(s[0]) == 0 for s in S): return None
    node = [wall_cost(s[1], s[2], s[3], t) for s, t in zip(S, tg)]; cost = node[0].copy(); back = []
    for tr, nc in zip(TR, node[1:]):
        e = tr + cost[None]; k = e.argmin(1); back.append(k); cost = e[np.arange(len(k)), k] + nc
    k = int(cost.argmin()); path = [k]
    for s in range(len(S) - 2, -1, -1): k = int(back[s][k]); path.append(k)
    path = path[::-1]; return np.array([S[s][0][k] for s, k in enumerate(path)]), np.array([S[s][3][k] for s, k in enumerate(path)])


def polish(P, seen, p, tg, sweeps=6, n=300, rng=None):
    """Nudge each stop off the grid: a better angle on its wall, still within the margins, close to its neighbours, and
    the poses half way to both neighbours within half the margins."""
    rng = rng or np.random.default_rng(0); P = P.copy(); N = len(P)
    for s in range(sweeps):
        for par in (0, 1):
            idx = np.arange(par, N, 2); m = len(idx); C = np.clip(P[idx][:, None, :] + rng.normal(0, np.radians(2.5) * 0.75 ** s, (m, n, 5)) * [1, 1, 1, 1, 0], E.QLO, E.QHI); C[:, 0] = P[idx]
            Lc = E.looks(C.reshape(-1, 5), p); sv = seen[idx][:, None]
            sc = np.where(sv, wall_cost(Lc["az"].reshape(m, n), Lc["el"].reshape(m, n), True, tg[idx][:, None]) + np.where(E.feasible(Lc, E.SOFT), 0.0, 1e4).reshape(m, n), np.where(E.safe(Lc, E.SOFT), 0.0, 1e4).reshape(m, n))
            for side in (-1, 1):
                nb = idx + side; has = (nb >= 0) & (nb < N); nbc = np.clip(nb, 0, N - 1); Pn = P[nbc][:, None, :]
                d = np.degrees(np.abs(C[..., :4] - Pn[..., :4])); Lm = E.looks(((C + Pn) / 2).reshape(-1, 5), p); mx = d.max(-1)
                mid = np.where(sv & seen[nbc][:, None], E.feasible(Lm, MID).reshape(m, n), E.safe(Lm, MID).reshape(m, n))
                sc += np.where(has[:, None], TRAVEL * d.sum(-1) + np.where(mx > MAX_STEP, 1e3 + 50 * (mx - MAX_STEP), 0.0) + np.where(mid, 0.0, 1e3), 0.0)
            P[idx] = C[np.arange(m), sc.argmin(1)]
    return P


def mark(P, xy):
    m = evaluate(frames_of(P), xy); return m["wall_worst"] + 0.5 * m["wall_median"] - 0.1 * m["unseen"] - 1e3 * (m["unsafe"] + m["out_of_limits"])


def frames_of(P):
    """Stops -> frames at 30 per second: steady roll, slowed where the other joints need the time; corners rounded."""
    d4 = np.degrees(np.abs(np.diff(P[:, :4], axis=0))).max(1); dr = np.degrees(np.abs(np.diff(P[:, 4])))
    T = np.r_[0, np.cumsum(np.maximum(dr / ROLL_SPEED, d4 / JOINT_SPEED))]; t = np.arange(0, T[-1] + 1e-9, 1 / 30)
    Qf = np.array([np.interp(t, T, P[:, j]) for j in range(5)]).T; k = 2; pad = np.r_[np.repeat(Qf[:1], k, 0), Qf, np.repeat(Qf[-1:], k, 0)]
    Qf[:, :4] = np.array([np.convolve(pad[:, j], np.ones(2 * k + 1) / (2 * k + 1), "valid") for j in range(4)]).T
    return [dict(t=float(ti), q={j: float(v) for j, v in zip(JOINTS, q)}) for ti, q in zip(t, Qf)]


def plan(xy):
    key = OUT / "envelope" / "table" / f"{round(xy[0] * 1e4):+05d}_{round(xy[1] * 1e4):+05d}.json"
    if USE_TABLE and key.exists(): return frames_of(np.array(json.load(open(key))))
    p = brick(xy); Q, L = E.grid(p, E.SOFT)
    if not len(Q): return None
    sgn = turn_sign(Q, L, p); S, sees = stops(Q, L, p)
    if sees.sum() < 12 or any(len(s[0]) == 0 for s in S): return None
    TR = travel(S); base, off = targets(S, sees, sgn); tries = []
    for o in OFFSETS:
        c = chain(S, TR, base + off + o); tries.append((mark(c[0], xy), o, c))
    tries.sort(key=lambda t: -t[0]); best = None
    for _, o, c in tries[:2]:                                      # polish the two most promising, keep the better
        P = polish(c[0], c[1], p, base + off + o); mk = mark(P, xy)
        if best is None or mk > best[0]: best = (mk, P)
    if best[0] < -500: return None                                 # some frame is unsafe: no path rather than a risky one
    key.parent.mkdir(parents=True, exist_ok=True); json.dump(np.round(best[1], 5).tolist(), open(key, "w"))
    return frames_of(best[1])
