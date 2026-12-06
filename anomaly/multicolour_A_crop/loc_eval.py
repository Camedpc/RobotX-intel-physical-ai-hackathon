"""Local, light: localisation quality of brick_crop v1 and v2 on the 480 videos, no model involved.

    python loc_eval.py stats OUT.json [--only colour]         all captures, every frame
    python loc_eval.py sheet OUT.jpg scan [scan ...] [--n 8] [--frames 0,10,..]     yellow = v1, green = v2 (red when cut), magenta + = plan px
"""
import sys, os, json, cv2, numpy as np, argparse, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import brick_crop as B
CAP = os.environ.get("ANOM2_DATA") or os.path.join(HERE, "..", "..", "outputs", "dataset", "captures")
S = {s["scan"]: s for s in json.load(open(os.path.join(HERE, "manifest.json")))["scans"]}


def frames_of(sc):
    cap = cv2.VideoCapture(os.path.join(CAP, sc, "sweep_wrist.mp4")); fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(f)
    return fr


def both(sc):
    fr = frames_of(sc); hue = S[sc]["hue"]
    v1 = [B.find_brick(f, B.S480, B.C480, hue) for f in fr]; v1 = [None if v is None else v[0] for v in v1]
    v2 = B.localise(fr, hue)
    return fr, v1, v2


def track_stats(hulls, w=640, h=480):
    """found, area outliers against the running median (9 frames), centre jumps, median area."""
    a = np.array([cv2.contourArea(x) if x is not None else np.nan for x in hulls]); c = np.array([x.mean(0) if x is not None else (np.nan, np.nan) for x in hulls])
    ok = ~np.isnan(a); out = 0; jump = 0
    for k in np.nonzero(ok)[0]:
        win = a[max(0, k - 6):k + 7]; med = np.nanmedian(win)
        if not (0.8 <= a[k] / med <= 1.25): out += 1
    idx = np.nonzero(ok)[0]
    for i, j in zip(idx[:-1], idx[1:]):
        if np.hypot(*(c[j] - c[i])) > 12 * (j - i) + 8: jump += 1
    return dict(n=len(hulls), found=int(ok.sum()), area_out=int(out), jumps=int(jump), area_med=float(np.nanmedian(a)) if ok.any() else 0.0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what"); ap.add_argument("out"); ap.add_argument("scans", nargs="*"); ap.add_argument("--n", type=int, default=8); ap.add_argument("--frames", default=""); ap.add_argument("--only", default=""); a = ap.parse_args()
    if a.what == "stats":
        res = {}; t0 = time.time()
        for sc, s in S.items():
            if a.only and s["colour"] != a.only: continue
            fr, v1, v2 = both(sc)
            r = dict(colour=s["colour"], pose=s["pose"], label=s["label"], v1=track_stats(v1), v2=track_stats([x["hull"] if x else None for x in v2]))
            r["v2"]["cut"] = int(sum(bool(x and x["cut"]) for x in v2)); r["v2"]["missing_frames"] = [k for k, x in enumerate(v2) if x is None]; r["v1"]["missing_frames"] = [k for k, x in enumerate(v1) if x is None]
            r["v2"]["cut_frames"] = [k for k, x in enumerate(v2) if x and x["cut"]]
            # agreement: IoU of the two outlines where both exist
            iou = []
            for x, y in zip(v1, v2):
                if x is None or y is None: continue
                m1 = np.zeros((480, 640), np.uint8); m2 = m1.copy(); cv2.fillConvexPoly(m1, np.round(x).astype(np.int32), 1); cv2.fillConvexPoly(m2, np.round(y["hull"]).astype(np.int32), 1)
                iou.append(float((m1 & m2).sum()) / max(1, (m1 | m2).sum()))
            r["iou_lt_0.7"] = int(sum(i < 0.7 for i in iou)); r["iou_frames"] = [k for k, (x, y) in enumerate(zip(v1, v2)) if x is not None and y is not None][:0]
            res[sc] = r; print(sc, s["colour"], s["pose"], s["label"], "v1 %d/%d out %d jump %d | v2 %d out %d jump %d cut %d | iou<0.7 %d  area %.0f -> %.0f" % (r["v1"]["found"], r["v1"]["n"], r["v1"]["area_out"], r["v1"]["jumps"], r["v2"]["found"], r["v2"]["area_out"], r["v2"]["jumps"], r["v2"]["cut"], r["iou_lt_0.7"], r["v1"]["area_med"], r["v2"]["area_med"]), flush=True)
        json.dump(res, open(a.out, "w")); print("%.0f s" % (time.time() - t0))
    else:
        rows = []
        for sc in a.scans:
            s = S[sc]; fr, v1, v2 = both(sc); plan = json.load(open(os.path.join(CAP, sc, "plan.json")))["per_frame"]
            ks = [int(x) for x in a.frames.split(",")] if a.frames else np.linspace(0, len(fr) - 1, a.n).astype(int); row = []
            for k in ks:
                f = fr[k].copy()
                if v1[k] is not None: cv2.polylines(f, [np.round(v1[k]).astype(np.int32)], True, (0, 255, 255), 1)
                if v2[k] is not None: cv2.polylines(f, [np.round(v2[k]["hull"]).astype(np.int32)], True, (0, 0, 255) if v2[k]["cut"] else (0, 255, 0), 2)
                cv2.putText(f, "%s %s %s %s f%d%s%s" % (sc[-6:], s["colour"], s["pose"], s["label"], k, "" if v1[k] is not None else " v1MISS", "" if v2[k] is not None else " v2MISS"), (4, 16), 0, 0.5, (255, 255, 255), 1)
                row.append(cv2.resize(f, (320, 240)))
            rows.append(np.hstack(row))
        cv2.imwrite(a.out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
