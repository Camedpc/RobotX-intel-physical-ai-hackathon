r"""Build model/embed.xml (OpenVINO) from the ResNet-18 weights returned by the X export job: image -> PatchCore embedding.

    C:\Users\camille\code\.venv-station-x64\Scripts\python.exe build_embed.py RESULT_DIR
"""
import shutil, sys
from pathlib import Path
import numpy as np, openvino as ov
import openvino.opset11 as o
src = Path(sys.argv[1]); dst = Path(__file__).resolve().parents[2] / "outputs/scans3/model"; dst.mkdir(parents=True, exist_ok=True)
W = dict(np.load(src / "weights.npz")); pre = "" if "conv1.weight" in W else next(k for k in W if k.endswith("conv1.weight") and "layer" not in k)[:-len("conv1.weight")]


def conv(x, c, b, stride=1, pad=0):
    """Convolution with its batch norm folded in."""
    w = W[pre + c + ".weight"]; s = W[pre + b + ".weight"] / np.sqrt(W[pre + b + ".running_var"] + 1e-5)
    y = o.convolution(x, o.constant((w * s[:, None, None, None]).astype(np.float32)), [stride] * 2, [pad] * 2, [pad] * 2, [1, 1])
    return o.add(y, o.constant((W[pre + b + ".bias"] - W[pre + b + ".running_mean"] * s).astype(np.float32).reshape(1, -1, 1, 1)))


def block(x, name, stride):
    y = o.relu(conv(x, name + ".conv1", name + ".bn1", stride, 1)); y = conv(y, name + ".conv2", name + ".bn2", 1, 1)
    if pre + name + ".downsample.0.weight" in W: x = conv(x, name + ".downsample.0", name + ".downsample.1", stride, 0)
    return o.relu(o.add(y, x))


x = o.parameter([-1, 3, 256, 256], np.float32, name="x"); y = o.relu(conv(x, "conv1", "bn1", 2, 3))
y = o.max_pool(y, [2, 2], [1, 1], [1, 1], [1, 1], [3, 3]).output(0)
for L, st in (("layer1", 1), ("layer2", 2)):
    y = block(block(y, L + ".0", st), L + ".1", 1)
l2 = y; l3 = block(block(l2, "layer3.0", 2), "layer3.1", 1)
pool = lambda t: o.avg_pool(t, [1, 1], [1, 1], [1, 1], [3, 3], exclude_pad=False)
up = o.interpolate(pool(l3), o.constant(np.array([32, 32], np.int64)), "linear_onnx", "sizes", coordinate_transformation_mode="half_pixel", axes=o.constant(np.array([2, 3], np.int64)))
m = ov.Model([o.concat([pool(l2), up], 1)], [x], "patchcore_embed"); ov.save_model(m, str(dst / "embed.xml")); shutil.copy(src / "memory_bank.npy", dst / "memory_bank.npy")
z = np.load(src / "reference.npz"); xin = ((z["crops"][:1][..., ::-1].astype(np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(0, 3, 1, 2).astype(np.float32)
e = ov.Core().compile_model(str(dst / "embed.xml"), "CPU")(xin)[0][0]; print("embedding: largest difference to torch", float(np.abs(e - z["embedding0"]).max()), "of a range", float(np.abs(z["embedding0"]).max()))
