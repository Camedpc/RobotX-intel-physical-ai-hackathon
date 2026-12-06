# RobotX Linux benchmark kit

Benchmark the RobotX YOLOv8n hand detector and PatchCore anomaly detector on the CPU, GPU, and NPU exposed by OpenVINO. The runner writes latency samples, throughput, and available power and temperature telemetry to a results ZIP.

## Run on the target PC

1. Download the [complete benchmark kit](https://github.com/Camedpc/RobotX-intel-physical-ai-hackathon/releases/download/linux-benchmark-kit-v1.0.0/linux-benchmark-kit.zip) and extract it.
2. From the parent directory, run `bash linux-benchmark-kit/run.sh`.
3. Bring back the results ZIP printed by the script.

The release archive includes the models, example images, PatchCore checkpoint, and offline dependencies for Linux x86-64 with Python 3.12. See [START-HERE.txt](START-HERE.txt) for driver checks, power profiles, and sensor coverage.
