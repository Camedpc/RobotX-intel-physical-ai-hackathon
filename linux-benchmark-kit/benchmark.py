"""Run the same exported PatchCore and YOLOv8n models on each OpenVINO device."""

import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import openvino as ov
from PIL import Image, ImageOps

from telemetry import discover, read, summarize


ROOT = Path(__file__).resolve().parent
MODELS = {
    "patchcore": ("models/patchcore/model.xml", 224, "examples/patchcore-anomaly-samples.jpg"),
    "yolo": ("models/yolo/hand_yolov8n_ft2.xml", 640, "examples/hands_rec3500_640x360.jpg"),
}


def command(*args):
    if not shutil.which(args[0]):
        return None
    try:
        output = subprocess.run(args, capture_output=True, text=True, timeout=10)
        return output.stdout.strip() if output.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def properties(target, keys):
    result = {}
    for key in keys:
        try:
            result[key] = target(key)
        except (RuntimeError, ValueError):
            result[key] = None
    return result


def inputs_for(side, fixture):
    rng = np.random.default_rng(20261205)
    shape = (1, 3, side, side)
    with Image.open(ROOT / fixture) as image:
        if side == 640:
            picture = ImageOps.pad(image.convert("RGB"), (side, side), Image.Resampling.BILINEAR, color=(114,) * 3)
        else:
            picture = image.convert("RGB").resize((side, side), Image.Resampling.BILINEAR)
        example = np.ascontiguousarray(np.asarray(picture).transpose(2, 0, 1)[None], dtype=np.float32) / 255
    return [example, *(rng.random(shape, dtype=np.float32) for _ in range(15))]


def run_window(request, inputs, sensors, duration, sample_interval):
    clock = time.perf_counter
    start = clock()
    stop = threading.Event()
    samples = []

    def sample():
        offset = clock() - start
        samples.append({"t_s": offset, "values": [sensor.sample() for sensor in sensors]})

    def monitor():
        while not stop.wait(sample_interval):
            sample()

    sample()
    thread = threading.Thread(target=monitor)
    thread.start()
    timings = []
    try:
        if request is None:
            time.sleep(max(0, start + duration - clock()))
        else:
            while (begin := clock()) < start + duration:
                request.infer(inputs[len(timings) % len(inputs)])
                end = clock()
                timings.append((begin - start, (end - begin) * 1000))
    finally:
        finish = clock()
        stop.set()
        thread.join()
        sample()
    elapsed = finish - start
    return elapsed, timings, samples


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hash_stream(file)


def hash_stream(file):
    digest = hashlib.sha256()
    for block in iter(lambda: file.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def power_state():
    return {item.name: {key: read(item / key) for key in ("type", "online", "status")}
            for item in Path("/sys/class/power_supply").glob("*")}


def run_case(core, model, inputs, device, sensors, seconds, warmup, sample_interval):
    row = {}
    request = None
    if model is not None:
        start = time.perf_counter()
        compiled = core.compile_model(model, device, {"PERFORMANCE_HINT": "LATENCY"})
        row["compile_ms"] = (time.perf_counter() - start) * 1000
        row.update(properties(compiled.get_property, ("EXECUTION_DEVICES", "INFERENCE_PRECISION_HINT")))
        request = compiled.create_infer_request()
        start = time.perf_counter()
        output = request.infer(inputs[0])
        row["first_inference_ms"] = (time.perf_counter() - start) * 1000
        row["fixture_output_shapes"] = [list(value.shape) for value in output.values()]
        if not all(np.isfinite(value).all() for value in output.values()):
            raise ValueError("Non-finite output for the bundled example")
        deadline = time.perf_counter() + warmup
        for image in inputs:
            if not all(np.isfinite(value).all() for value in request.infer(image).values()):
                raise ValueError("Non-finite output on a benchmark input")
        count = 0
        while time.perf_counter() < deadline:
            request.infer(inputs[count % len(inputs)])
            count += 1

    row["power_supply_start"] = power_state()
    elapsed, timings, samples = run_window(request, inputs, sensors, seconds, sample_interval)
    row["power_supply_end"] = power_state()
    frames = len(timings)
    row.update(duration_s=elapsed, images=frames, images_per_s=frames / elapsed,
               timing_columns=["request_start_s", "latency_ms"], timings=timings, telemetry=samples)
    row["sensor_summary"] = [
        summarize(sensor, [(sample["t_s"], sample["values"][index]) for sample in samples], elapsed, frames)
        for index, sensor in enumerate(sensors)
    ]
    if frames:
        latencies = np.asarray(timings)[:, 1]
        row.update(median_ms=float(np.median(latencies)), p95_ms=float(np.percentile(latencies, 95)),
                   mean_ms=float(np.mean(latencies)))
    return row


def export_csv(output, summaries, sensor_rows):
    for filename, rows, columns in (
        ("performance.csv", summaries, ["pass", "model", "device", "duration_s", "images", "images_per_s",
                                        "median_ms", "p95_ms", "mean_ms", "compile_ms", "first_inference_ms", "error"]),
        ("telemetry_summary.csv", sensor_rows, ["pass", "model", "device", "sensor_id", "label", "scope", "kind",
                                              "samples", "sampled_duration_s", "energy_j", "mean_w", "images_per_j",
                                              "start_c", "end_c", "max_c"]),
    ):
        with (output / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="default", help="Run label, e.g. performance or quiet")
    parser.add_argument("--devices", nargs="+", help="OpenVINO device IDs. Default: all detected CPU, GPU and NPU IDs.")
    parser.add_argument("--models", nargs="+", choices=tuple(MODELS), default=list(MODELS))
    parser.add_argument("--seconds", type=float, default=20, help="Duration per measured model/device window")
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--warmup", type=float, default=5)
    parser.add_argument("--idle-seconds", type=float, default=15)
    parser.add_argument("--sample-interval", type=float, default=1)
    parser.add_argument("--wall-meter-file", type=Path, help="Optional external logger's live reading in watts")
    parser.add_argument("--list-devices", action="store_true")
    args = parser.parse_args()
    durations = (args.seconds, args.sample_interval, args.idle_seconds, args.warmup)
    if (not all(map(math.isfinite, durations)) or min(durations[:3]) <= 0
            or args.passes < 1 or args.warmup < 0):
        parser.error("Durations and pass count must be positive. Warm-up can be zero.")
    if args.wall_meter_file and not args.wall_meter_file.is_file():
        parser.error("The wall meter file must exist and contain a live reading in watts.")
    core = ov.Core()
    available = [device for device in core.available_devices if device.split(".")[0] in {"CPU", "GPU", "NPU"}]
    info = {device: properties(lambda key: core.get_property(device, key), ("FULL_DEVICE_NAME", "DEVICE_TYPE",
                                                                          "DEVICE_UUID", "DRIVER_VERSION"))
            for device in available}
    print(json.dumps(info, indent=2, default=str), flush=True)
    if args.list_devices:
        return 0
    devices = list(dict.fromkeys(args.devices or available))
    if not devices:
        parser.error("OpenVINO did not detect a CPU, GPU or NPU.")
    models = {}
    assets = {}
    for name in dict.fromkeys(args.models):
        model_file, side, fixture = MODELS[name]
        model = core.read_model(ROOT / model_file)
        model.reshape([1, 3, side, side])
        models[name] = (model, inputs_for(side, fixture))
        files = [ROOT / model_file, (ROOT / model_file).with_suffix(".bin"), ROOT / fixture]
        assets[name] = dict(input_shape=[1, 3, side, side], files={p.relative_to(ROOT).as_posix(): sha256(p) for p in files})

    sensors = discover(args.wall_meter_file.resolve() if args.wall_meter_file else None)
    sensor_info = [dict(id=index, **sensor.describe()) for index, sensor in enumerate(sensors)]
    timestamp = datetime.now(timezone.utc)
    output = ROOT / "results" / timestamp.strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True)
    profile = command("powerprofilesctl", "get")
    metadata = dict(started_utc=timestamp.isoformat(), label=args.label, detected_profile=profile,
                    os=platform.platform(), cpu_info=command("lscpu"), pci_devices=command("lspci", "-nnk"),
                    openvino=ov.__version__, numpy=np.__version__, pillow=Image.__version__,
                    python=platform.python_version(), power_supply=power_state(),
                    devices=info, requested_devices=devices, settings=vars(args), models=assets, sensors=sensor_info)
    write_json(output / "metadata.json", metadata)
    print(f"Recording {len(sensors)} telemetry channels. Results: {output}", flush=True)
    summary, sensor_rows = [], []
    cases = [(name, device) for name in models for device in devices]
    try:
        for pass_number in range(1, args.passes + 1):
            order = cases if pass_number % 2 else reversed(cases)
            for index, (name, device) in enumerate([("idle", "idle"), *order]):
                brief = {"pass": pass_number, "model": name, "device": device}
                print(f"Pass {pass_number}: {name} on {device}", flush=True)
                try:
                    model, inputs = models.get(name, (None, None))
                    duration = args.idle_seconds if name == "idle" else args.seconds
                    row = run_case(core, model, inputs, device, sensors, duration, args.warmup, args.sample_interval)
                except (RuntimeError, ValueError, OSError) as error:
                    row = {"error": str(error)}
                    print(f"  Failed: {error}", flush=True)
                else:
                    print(f"  {row['images_per_s']:.2f} images/s", flush=True)
                write_json(output / f"pass-{pass_number:02d}-run-{index:02d}.json", dict(brief, **row))
                summary.append(dict(brief, **{k: v for k, v in row.items()
                                             if k not in {"telemetry", "timings", "sensor_summary"}}))
                for spec, metrics in zip(sensor_info, row.get("sensor_summary", [])):
                    sensor_rows.append(dict(brief, sensor_id=spec["id"], label=spec["label"], scope=spec["scope"],
                                            kind=spec["kind"], **metrics))
                export_csv(output, summary, sensor_rows)
    finally:
        metadata.update(ended_utc=datetime.now(timezone.utc).isoformat(),
                        final_profile=command("powerprofilesctl", "get"), completed_cases=len(summary),
                        expected_cases=args.passes * (len(cases) + 1))
        write_json(output / "metadata.json", metadata)
        archive = shutil.make_archive(str(output), "zip", output.parent, output.name)
        print(f"Copy this file back: {archive}", flush=True)
    return int(any("error" in row for row in summary))


if __name__ == "__main__":
    raise SystemExit(main())
