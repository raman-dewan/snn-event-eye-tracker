"""Demo GIF: event frames with ground-truth (green) and predicted (red) pupil centre.

``python scripts/make_demo_gif.py --checkpoint runs/snn_base.pt --recording 3_1 --out figures/demo.gif``
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from snn_eye_tracker.config import representation
from snn_eye_tracker.data import HEIGHT, WIDTH, load_split
from snn_eye_tracker.evaluation import predict_frames
from snn_eye_tracker.training import load_checkpoint, resolve_device

SCALE = 6


def frame_image(
    counts: np.ndarray, gt: tuple[float, float], pred: tuple[float, float]
) -> Image.Image:
    """Render accumulated polarity counts (2, H, W) with GT / prediction markers."""
    img = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    pos, neg = counts[1] > 0, counts[0] > 0
    img[neg] = (30, 60, 200)  # negative events: blue
    img[pos] = (200, 40, 40)  # positive events: red-ish
    im = Image.fromarray(img).resize((WIDTH * SCALE, HEIGHT * SCALE), Image.NEAREST)
    d = ImageDraw.Draw(im)
    for (x, y), col in ((gt, (0, 160, 0)), (pred, (0, 0, 0))):
        cx, cy, r = x * SCALE, y * SCALE, 6
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=3)
    d.text((6, 4), "green: ground truth   black: prediction", fill=(0, 0, 0))
    return im


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--recording", required=True)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--start", type=int, default=0, help="first label step")
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--accumulate", type=int, default=3, help="label steps (10 ms) per GIF frame")
    ap.add_argument("--out", default="figures/demo.gif")
    args = ap.parse_args()
    device = resolve_device("cpu")
    model, cfg = load_checkpoint(Path(args.checkpoint), device)
    rep, n_bins = representation(cfg["model"])
    data_dir = Path(args.data_dir or cfg["data_dir"])
    rec = load_split(data_dir, Path(cfg["cache_dir"]), [args.recording])[0]
    df = predict_frames(model, [rec], rep, n_bins, device, cfg["train"]["seq_len"])
    frames = []
    a = args.accumulate
    for i in range(args.frames):
        s = args.start + i * a
        if s + a > rec.n_steps:
            break
        counts = rec.tensor(s, a, "count", 1)[:, 0].sum(0)  # (2, H, W)
        row = df[df.step == s + a - 1].iloc[0]
        frames.append(
            frame_image(counts, (row.true_x, row.true_y), (row.pred_x, row.pred_y)).convert("P")
        )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        args.out,
        save_all=True,
        append_images=frames[1:],
        duration=a * 10 * 3,
        loop=0,
        optimize=True,
    )
    print(f"{args.out}: {Path(args.out).stat().st_size / 1e6:.2f} MB, {len(frames)} frames")


if __name__ == "__main__":
    main()
