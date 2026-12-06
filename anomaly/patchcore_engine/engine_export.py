"""x-batch: train PatchCore with Anomalib's own Engine on the good scans, export it with Anomalib's OpenVINO exporter.

    python engine_export.py --start K --end K+1 --out DIR      case 0: resnet18, case 1: wide_resnet50_2

Run through x-batch with the environment ~/venvs/anomalib_cpu (anomalib 2.8.0, torch CPU); see README.md.
Set ANOMSWEEP_DATA to a folder holding <scan>/sweep_wrist.mp4 to run it elsewhere.

Data: tight masked 256 px crops of the brick from the 640x480 videos, written as an Anomalib Folder dataset
(good/ = frames of the 20 good scans, defect/ = frames of the 5 defect scans, used only for the test figures).
Output: openvino/ (model.xml, model.bin, metadata), info.json, reference.npz (crops with the torch model's maps).
"""
import argparse, json, os, subprocess, sys, time, traceback, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument("--start", type=int); ap.add_argument("--end", type=int); ap.add_argument("--out")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
BACKBONES = ["resnet18", "wide_resnet50_2"]; TRAIN_STEP, TEST_STEP, BANK, SIZE = 24, 10, 6000, 256
os.environ.setdefault("OMP_NUM_THREADS", "1")
# the exporter needs onnx and openvino, which the environment lacks: install them outside the home, for this job only
PKG = "/tmp/camille_nuit/pkgs_ov"
try:
    import onnx, openvino, onnxscript  # noqa
except Exception:
    os.makedirs(PKG, exist_ok=True); sys.path.insert(0, PKG)
    try:
        import onnx, openvino, onnxscript  # noqa
    except Exception:
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--target", PKG, "--cache-dir", "/tmp/camille_nuit/pipcache", "onnx", "openvino", "onnxscript", "onnx-ir", "openvino-telemetry", "ml_dtypes", "protobuf"], check=False)
        import importlib; importlib.invalidate_caches()
        for m in [m for m in sys.modules if m.split(".")[0] in ("onnx", "onnxscript", "onnx_ir", "openvino", "google")]: del sys.modules[m]
import cv2, numpy as np, torch
import tarfile
import brick_crop as B
torch.set_num_threads(1); cv2.setNumThreads(1)


def data_root(res):
    """Folder holding <group>/<scan>/<video> for this resolution; fetched once per machine through xstore."""
    if os.environ.get("ANOMSWEEP_DATA"):
        return os.environ["ANOMSWEEP_DATA"]
    tar = subprocess.check_output([os.path.expanduser("~/xstore/bin/xstore"), "get", "anomsweep_" + res], text=True).strip().splitlines()[-1]
    root = os.path.join("/tmp/camille_nuit/cache", "anomsweep_x", res)
    with tarfile.open(tar) as t:
        for m in t.getmembers():
            dst = os.path.join(root, m.name)
            if not m.isfile() or (os.path.exists(dst) and os.path.getsize(dst) == m.size):
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            tmp = "%s.tmp.%d" % (dst, os.getpid())
            with open(tmp, "wb") as f:
                src = t.extractfile(m)
                while True:
                    b = src.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            os.replace(tmp, dst)  # atomic: several tasks on one machine may extract at the same time
    return root


def run(k):
    backbone = BACKBONES[k]; out = os.path.join(a.out, backbone); os.makedirs(out, exist_ok=True); info = dict(backbone=backbone, torch=torch.__version__)
    import anomalib; info["anomalib"] = anomalib.__version__
    manifest = json.load(open(os.path.join(HERE, "manifest.json"))); root = data_root("480"); video = B.SOURCES["480"][0]
    data = "/tmp/camille_nuit/cache/engine_ds_%d_%d" % (k, os.getpid()); shutil.rmtree(data, ignore_errors=True); n = dict(good=0, defect=0); ref = []
    for s in manifest["scans"]:
        lab = s["label"]; os.makedirs(os.path.join(data, lab), exist_ok=True)
        idx, crops, masks, geoms, _ = B.read_crops(os.path.join(root, s["scan"], video), "480", "mask", SIZE, TRAIN_STEP if lab == "good" else TEST_STEP)
        for i, c in zip(idx, crops): cv2.imwrite(os.path.join(data, lab, "%s_%04d.png" % (s["scan"].replace("/", "__"), i)), c); n[lab] += 1
        ref += [(s["scan"], i, c, m) for i, c, m in zip(idx, crops, masks)][::max(1, len(idx) // 2)][:2]
    info["images"] = n; print("dataset", n, flush=True)
    from anomalib.data import Folder
    from anomalib.engine import Engine
    from anomalib.models import Patchcore
    from anomalib.deploy import ExportType
    from torchvision.transforms import v2
    kw = dict(backbone=backbone, layers=["layer2", "layer3"], coreset_sampling_ratio=min(1.0, BANK / float(n["good"] * 0.9 * 32 * 32)))
    try:   # the crops are already 256 px and tight: keep the whole crop (Anomalib's default cuts the centre 224)
        from anomalib.pre_processing import PreProcessor
        model = Patchcore(pre_processor=PreProcessor(transform=v2.Compose([v2.Resize((SIZE, SIZE), antialias=True), v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])), **kw); info["pre"] = "resize 256, no centre crop"
    except Exception:
        info["pre_err"] = traceback.format_exc()[-400:]; model = Patchcore(**kw); info["pre"] = "anomalib default"
    dm = Folder(name="brick", root=data, normal_dir="good", abnormal_dir="defect", normal_split_ratio=0.1, train_batch_size=16, eval_batch_size=16, num_workers=0, seed=0)
    eng = Engine(default_root_dir=os.path.join(out, "run"), accelerator="cpu", devices=1, enable_progress_bar=False)
    t0 = time.time(); eng.fit(model=model, datamodule=dm); info["t_fit_s"] = round(time.time() - t0); print("fit done", info["t_fit_s"], "s", flush=True)
    try: info["bank"] = list(model.model.memory_bank.shape)
    except Exception: pass
    try: info["test"] = [{k2: float(v) for k2, v in r.items()} for r in eng.test(model=model, datamodule=dm)]
    except Exception: info["test_err"] = traceback.format_exc()[-600:]
    try:
        info["post"] = {k2: float(getattr(model.post_processor, k2)) for k2 in ("image_threshold", "pixel_threshold", "image_min", "image_max", "pixel_min", "pixel_max") if hasattr(model.post_processor, k2)}
    except Exception: info["post_err"] = traceback.format_exc()[-300:]
    for name, et in (("openvino", ExportType.OPENVINO), ("onnx", ExportType.ONNX)):
        try: info["export_" + name] = str(eng.export(model=model, export_type=et, export_root=os.path.join(out, "export_" + name)))
        except Exception: info["export_%s_err" % name] = traceback.format_exc()[-900:]
    if "export_openvino" not in info:
        try: eng.trainer.save_checkpoint(os.path.join(out, "model.ckpt")); info["ckpt"] = "saved because the export failed"
        except Exception: info["ckpt_err"] = traceback.format_exc()[-300:]
    try:   # reference: what the trained torch model gives on a few crops, to check the exported model against
        x = torch.from_numpy(np.stack([r[2] for r in ref])[..., ::-1].copy()).permute(0, 3, 1, 2).float() / 255.0; model.eval()
        with torch.no_grad(): o = model(x)
        g = lambda v: None if v is None else v.detach().float().cpu().numpy()
        np.savez_compressed(os.path.join(out, "reference.npz"), crops=np.stack([r[2] for r in ref]), masks=np.stack([r[3] for r in ref]), scan=np.array([r[0] for r in ref]), frame=np.array([r[1] for r in ref]),
                            **{k2: g(getattr(o, k2)) for k2 in ("anomaly_map", "pred_score", "pred_label") if getattr(o, k2, None) is not None})
    except Exception: info["ref_err"] = traceback.format_exc()[-600:]
    shutil.rmtree(os.path.join(out, "run"), ignore_errors=True); shutil.rmtree(data, ignore_errors=True)
    info["files"] = {os.path.relpath(os.path.join(d, f), out): os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs}
    json.dump(info, open(os.path.join(out, "info.json"), "w"), indent=1); print(json.dumps({k2: (v if len(str(v)) < 300 else str(v)[-300:]) for k2, v in info.items()}), flush=True)


for k in range(a.start, a.end):
    run(k); print("XB_CAS", k - a.start + 1, flush=True)
