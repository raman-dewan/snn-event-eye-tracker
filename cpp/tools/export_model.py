"""Convert a trained checkpoint to a .snnw file for the C++ engine.

python cpp/tools/export_model.py --checkpoint runs/snn_base.pt --out snn_base.snnw
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import torch

LAYERS = ("conv1", "conv2", "conv3", "fc1", "fc2")


def write_snnw(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Write named float32 arrays (little endian); the layout is described in cpp/docs/DESIGN.md."""
    with open(path, "wb") as f:
        f.write(b"SNNW" + struct.pack("<II", 1, len(tensors)))
        for name, array in tensors.items():
            array = np.atleast_1d(np.asarray(array, dtype="<f4"))
            raw = name.encode()
            f.write(struct.pack("<I", len(raw)) + raw)
            f.write(struct.pack(f"<I{array.ndim}I", array.ndim, *array.shape))
            f.write(array.tobytes())


def collect_tensors(state: dict[str, torch.Tensor], n_bins: int) -> dict[str, np.ndarray]:
    """Pick the weights and neuron constants the engine needs from a model state dict."""
    if "rec.weight" in state:
        raise SystemExit("the recurrent variant is not supported by the C++ engine")
    out = {}
    for layer in LAYERS:
        for kind in ("weight", "bias"):
            out[f"{layer}.{kind}"] = state[f"{layer}.{kind}"].numpy()
    for i in range(1, 5):
        out[f"lif{i}.beta"] = state[f"lif{i}.beta"].clamp(0, 1).numpy()
        out[f"lif{i}.threshold"] = state[f"lif{i}.threshold"].numpy()
    out["readout.beta"] = torch.sigmoid(state["readout_logit_beta"]).numpy()
    out["meta.n_bins"] = np.float32(n_bins)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    blob = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    tensors = collect_tensors(blob["model"], blob["cfg"]["model"].get("n_bins", 5))
    write_snnw(args.out, tensors)
    print(f"wrote {args.out} ({sum(np.size(t) for t in tensors.values())} numbers)")


if __name__ == "__main__":
    main()
