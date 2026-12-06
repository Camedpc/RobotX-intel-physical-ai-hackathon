"""x-batch: fit an anomaly model on good captures of Duplo bricks (any colour), score held-out good and defect captures.

    python sweep.py --start A --end B --out DIR      (x-batch contract; one case = one entry of cases.json)
    python sweep.py --list

cases.json = {"cases": [ {...}, ... ]}. Keys of a case (defaults in DEFAULT):
  name         folder written in DIR
  colours      colours trained on and tested, e.g. ["red"] or ["blue", "red", "beige", "green"]
  train_poses  poses trained on (default all three); test always covers all poses of `colours`
  fold         0..4: the good captures with this fold number are held out (one per colour x pose); -1 = train on all goods
  res          "480" (sweep_wrist.mp4) or "1080" (sweep_1080.mp4)
  size, mode   crop side in px, crop mode (keep / mask / maskrot, see brick_crop.py)
  model        "patchcore" or "padim", or the name of a function in models_extra.py (see below)
  backbone, layers, bank, neighbors, n_features      model settings
  train_step, test_step   keep one frame in N
  save_maps    true: also write maps.npz (64 x 64 anomaly map of every test crop) and crops.npz (the test crops, 128 px)
  hue_tol      optional: width of the colour mask for non-blue bricks
  loc          "v2" (default: colour model learnt per capture + tracking) or "v1" (hue blob per frame), see brick_crop.py
  dilate, pad  outline widened by this fraction of the crop side (0.10); crop side / brick box side (1.15)
  drop_cut     true: frames whose outline touches the image border are left out (training and test)

A custom model: models_extra.py next to this file with  def NAME(case, train_crops) -> score(crops) -> (maps [n, h, w], image scores [n]).
train_crops / crops are lists of BGR uint8 arrays size x size.

Written in DIR/<name>/ : scores.csv (scan, frame, colour, pose, label, score, score_in_brick, crop geometry), meta.json
(timings, counts, frames where the brick was not found), maps.npz / crops.npz on request.
The data comes from the xstore entries anom2_480 / anom2_1080; set ANOM2_DATA to a folder holding <capture>/<video> to run elsewhere.
"""
import argparse, csv, json, os, subprocess, sys, tarfile, time

os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("HF_HOME", os.path.expanduser("~/venvs/anomalib_cpu/hf_cache")); os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
N_FOLDS, PRE_SUBSAMPLE, MAP_SIDE = 5, 300_000, 64
DEFAULT = dict(colours=["blue", "red", "beige", "green"], train_poses=["studs_up", "studs_down", "side"], fold=0, res="480", size=256, mode="mask", model="patchcore",
               backbone="wide_resnet50_2", layers=["layer2", "layer3"], bank=6000, neighbors=9, n_features=100, train_step=6, test_step=4, save_maps=False, loc="v2", dilate=0.10, pad=1.15, drop_cut=False)


def cases():
    return [dict(DEFAULT, **c) for c in json.load(open(os.path.join(HERE, "cases.json")))["cases"]]


def folds(manifest):
    """Fold of every good capture: within a colour x pose, captures in time order get folds 0, 1, 2, 3, 4, 0..."""
    by, fold = {}, {}
    for s in sorted(manifest["scans"], key=lambda s: s["scan"]):
        if s["label"] == "good": by.setdefault((s["colour"], s["pose"]), []).append(s["scan"])
    for k, v in by.items():
        for i, s in enumerate(v): fold[s] = i % N_FOLDS
    return fold


def data_root(res):
    if os.environ.get("ANOM2_DATA"): return os.environ["ANOM2_DATA"]
    tar = subprocess.check_output([os.path.expanduser("~/xstore/bin/xstore"), "get", "anom2_" + res], text=True).strip().splitlines()[-1]
    root = os.path.join("/tmp/camille_nuit/cache", "anom2_x", res)
    with tarfile.open(tar) as t:
        for m in t.getmembers():
            dst = os.path.join(root, m.name)
            if not m.isfile() or (os.path.exists(dst) and os.path.getsize(dst) == m.size): continue
            os.makedirs(os.path.dirname(dst), exist_ok=True); tmp = "%s.tmp.%d" % (dst, os.getpid())
            with open(tmp, "wb") as f:
                src = t.extractfile(m)
                while True:
                    b = src.read(1 << 20)
                    if not b: break
                    f.write(b)
            os.replace(tmp, dst)  # atomic: several tasks on one machine may extract at the same time
    return root


def builtin(case, train):
    """PatchCore / PaDiM torch models of Anomalib, fitted on the crops; returns score(crops) -> (maps, image scores)."""
    import numpy as np, torch
    from anomalib.models.components import KCenterGreedy
    from anomalib.models.image.padim.torch_model import PadimModel
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def batches(crops, bs=16):
        for i in range(0, len(crops), bs):
            yield (torch.from_numpy(np.stack(crops[i:i + bs])[..., ::-1].copy()).permute(0, 3, 1, 2).float() / 255.0 - mean) / std
    torch.manual_seed(0); np.random.seed(0); info = {}
    if case["model"] == "patchcore":
        model = PatchcoreModel(backbone=case["backbone"], layers=list(case["layers"]), pre_trained=True, num_neighbors=int(case["neighbors"])); model.train()
        kept, total = [], 0; gen = torch.Generator().manual_seed(0)
        with torch.no_grad(): first = model(next(batches(train[:1])))
        model.embedding_store.clear(); p = min(1.0, PRE_SUBSAMPLE / float(first.shape[0] * len(train)))
        for x in batches(train):
            with torch.no_grad(): e = model(x)
            model.embedding_store.clear(); total += e.shape[0]
            kept.append((e[torch.rand(e.shape[0], generator=gen) < p] if p < 1.0 else e).clone())
        emb = torch.vstack(kept); del kept
        model.memory_bank = KCenterGreedy(embedding=emb, sampling_ratio=min(1.0, case["bank"] / float(emb.shape[0]))).sample_coreset()
        info.update(patches_total=int(total), patches_before_coreset=int(emb.shape[0]), memory_bank=int(model.memory_bank.shape[0])); del emb
    else:
        model = PadimModel(backbone=case["backbone"], layers=list(case["layers"]), pre_trained=True, n_features=int(case["n_features"])); model.train()
        for x in batches(train):
            with torch.no_grad(): model(x)
        model.fit()
    model.eval()

    def score(crops):
        maps, sc = [], []
        for x in batches(crops):
            with torch.no_grad(): o = model(x)
            am = o.anomaly_map; am = am[:, 0] if am.dim() == 4 else am
            maps.append(am.numpy()); sc.append(o.pred_score.reshape(-1).numpy())
        return np.concatenate(maps), np.concatenate(sc)
    score.info = info
    return score


def run_case(case, out_dir):
    import cv2, numpy as np, torch
    import brick_crop as B
    torch.set_num_threads(1); cv2.setNumThreads(1)
    if case.get("hue_tol"): B.HUE_TOL = int(case["hue_tol"])
    B.LOC, B.DILATE, B.PAD, B.DROP_CUT = case["loc"], float(case["dilate"]), float(case["pad"]), bool(case["drop_cut"])
    manifest = json.load(open(os.path.join(HERE, "manifest.json"))); fold = folds(manifest); S = {s["scan"]: s for s in manifest["scans"]}
    mine = [s for s in manifest["scans"] if s["colour"] in case["colours"]]
    train_scans = [s["scan"] for s in mine if s["label"] == "good" and fold[s["scan"]] != case["fold"] and s["pose"] in case["train_poses"]]
    test_scans = [s["scan"] for s in mine if (s["label"] == "good" and fold[s["scan"]] == case["fold"]) or s["label"] == "defect"]
    meta = dict(case=case, train_scans=train_scans, test_scans=test_scans, host=os.uname().nodename if hasattr(os, "uname") else "local")
    t0 = time.time(); root = data_root(case["res"]); video = B.SOURCES[case["res"]][0]; meta["t_fetch_s"] = time.time() - t0
    t0 = time.time(); train, missing, native, locst = [], {}, [], {}
    for s in train_scans:
        idx, crops, masks, geoms, miss = B.read_crops(os.path.join(root, s, video), case["res"], case["mode"], case["size"], int(case["train_step"]), hue=S[s]["hue"], stats=locst.setdefault(s, {}))
        train += crops; missing[s] = miss; native += [g["side"] for g in geoms]
    test = []
    for s in test_scans:
        idx, crops, masks, geoms, miss = B.read_crops(os.path.join(root, s, video), case["res"], case["mode"], case["size"], int(case["test_step"]), hue=S[s]["hue"], stats=locst.setdefault(s, {}))
        test += [(s, k, c, m, g) for k, c, m, g in zip(idx, crops, masks, geoms)]; missing[s] = miss; native += [g["side"] for g in geoms]
    meta.update(t_decode_crop_s=time.time() - t0, n_train=len(train), n_test=len(test), frames_without_brick=missing, native_crop_side_px_median=float(np.median(native)) if native else None,
                loc={s: dict(frames=len(v["found"]), found=int(sum(v["found"])), cut=int(sum(v["cut"])), seeds=v["seeds"]) for s, v in locst.items() if v})
    print("crops: train %d test %d, frames without brick %d" % (len(train), len(test), sum(missing.values())), flush=True)
    t0 = time.time()
    if case["model"] in ("patchcore", "padim"): score = builtin(case, train)
    else:
        import models_extra
        score = getattr(models_extra, case["model"])(case, train)
    meta["t_train_s"] = time.time() - t0; meta.update(getattr(score, "info", {}) or {}); print("fit %.0f s" % meta["t_train_s"], flush=True)
    t0 = time.time(); maps, sc = [], []
    for i in range(0, len(test), 64):
        m, s_ = score([t[2] for t in test[i:i + 64]]); maps.append(np.asarray(m, np.float32)); sc.append(np.asarray(s_, np.float32)); print("XB_PROGRESS", min(i + 64, len(test)), len(test), flush=True)
    maps = np.concatenate(maps) if maps else np.zeros((0, 1, 1), np.float32); sc = np.concatenate(sc) if sc else np.zeros(0, np.float32)
    meta.update(t_score_s=time.time() - t0, score_ms_per_frame=1000.0 * (time.time() - t0) / max(1, len(test)))
    d = os.path.join(out_dir, case["name"]); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "scores.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["scan", "frame", "colour", "pose", "label", "score", "score_in_brick", "cx", "cy", "side", "angle", "cut"])
        for (s, k, _, mk, g), a, v in zip(test, maps, sc):
            mm = cv2.resize(mk, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            w.writerow([s, k, S[s]["colour"], S[s]["pose"], S[s]["label"], "%.6g" % v, "%.6g" % (a[mm].max() if mm.any() else float("nan")), "%.1f" % g["cx"], "%.1f" % g["cy"], "%.0f" % g["side"], "%.2f" % g["angle"], int(g.get("cut", False))])
    if case["save_maps"] and len(test):
        small = np.stack([cv2.resize(a, (MAP_SIDE, MAP_SIDE), interpolation=cv2.INTER_AREA) for a in maps]).astype(np.float16)
        np.savez_compressed(os.path.join(d, "maps.npz"), maps=small, scan=np.array([t[0] for t in test]), frame=np.array([t[1] for t in test]),
                            geom=np.array([[t[4]["cx"], t[4]["cy"], t[4]["side"], t[4]["angle"]] for t in test], np.float32))
        np.savez_compressed(os.path.join(d, "crops.npz"), crops=np.stack([cv2.resize(t[2], (128, 128), interpolation=cv2.INTER_AREA) for t in test]),
                            masks=np.stack([cv2.resize(t[3], (128, 128), interpolation=cv2.INTER_NEAREST) for t in test]))
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
    print(case["name"], "train %.0f s, score %.0f s" % (meta["t_train_s"], meta["t_score_s"]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--start", type=int); ap.add_argument("--end", type=int); ap.add_argument("--out"); ap.add_argument("--list", action="store_true"); a = ap.parse_args()
    cs = cases()
    if a.list:
        for i, c in enumerate(cs): print(i, c["name"])
        sys.exit(0)
    for n, i in enumerate(range(a.start, min(a.end, len(cs)))):
        run_case(cs[i], a.out); print("XB_CAS", n + 1, flush=True)
