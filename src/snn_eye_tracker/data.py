"""Recording I/O, on-disk caching, participant-level splits and the sequence dataset.

Official layout (read from the challenge code): ``<data_dir>/train/<name>/<name>.h5`` (dataset
``events`` with fields t [us], x, y, p in {0,1} at 640x480) and ``label.txt`` with lines
``(x, y, close)`` at 100 Hz in sensor pixels; the test folder has ``label_zeros.txt`` placeholders.
Recording names are ``<subject>_<session>``.

To fit in a few GB of RAM each recording is converted once to memory-mappable arrays
(downsampled pixel index, polarity, time relative to the first event), and tensors are built
on the fly from the slice of events for each sequence.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from snn_eye_tracker.events import (
    STEP_US,
    count_tensor,
    downsample_xy,
    step_pointers,
    voxel_grid_tensor,
)

FACTOR = 8
WIDTH, HEIGHT = 640 // FACTOR, 480 // FACTOR  # 80 x 60


def subject_of(name: str) -> int:
    """Subject id of a recording name like ``"3_2"``."""
    return int(name.split("_")[0])


def read_labels(path: Path) -> np.ndarray:
    """Parse ``(x, y, close)`` lines into a float32 array (N, 3) in sensor pixels."""
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rows.append([float(v) for v in re.sub(r"[()]", "", line).split(",")])
    return np.asarray(rows, dtype=np.float32)


CHUNK = 4_000_000  # events per chunk when converting (keeps RAM use small)


def cache_recording(data_dir: Path, split: str, name: str, cache_dir: Path) -> Path:
    """Convert one recording to memory-mappable arrays in chunks (idempotent).

    Labels of the ``test`` split are **never read**: the unlabelled-test protocol of the challenge
    must not be circumvented, so for ``test`` only the number of label lines is used (zero labels).
    Returns the cache folder.
    """
    out = Path(cache_dir) / split / name
    if (out / "meta.json").exists():
        return out
    src = Path(data_dir) / split / name
    out.mkdir(parents=True, exist_ok=True)
    with h5py.File(src / f"{name}.h5", "r") as f:
        ds = f["events"]
        n = ds.shape[0]
        t_out = np.lib.format.open_memmap(out / "t.npy", "w+", np.uint32, (n,))
        pix_out = np.lib.format.open_memmap(out / "pix.npy", "w+", np.uint16, (n,))
        p_out = np.lib.format.open_memmap(out / "p.npy", "w+", np.uint8, (n,))
        t0, prev = None, -1
        for a in range(0, n, CHUNK):
            ev = ds[a : a + CHUNK]
            t = ev["t"].astype(np.int64)
            if t0 is None:
                t0 = int(t[0])
            if t[0] < prev or not np.all(np.diff(t) >= 0):
                raise ValueError(f"{name}: events are not sorted by time")
            prev = int(t[-1])
            x, y = downsample_xy(ev["x"].astype(np.int64), ev["y"].astype(np.int64), FACTOR)
            t_out[a : a + len(ev)] = (t - t0).astype(np.uint32)
            pix_out[a : a + len(ev)] = (y * WIDTH + x).astype(np.uint16)
            p_out[a : a + len(ev)] = (ev["p"] > 0).astype(np.uint8)
        for m in (t_out, pix_out, p_out):
            m.flush()
    lab_file = src / (
        "label_zeros.txt" if split == "test" and (src / "label_zeros.txt").exists() else "label.txt"
    )
    if split == "test":
        n_labels = sum(1 for line in lab_file.read_text().splitlines() if line.strip())
        labels = np.zeros((n_labels, 3), np.float32)
    else:
        labels = read_labels(lab_file)
        labels[:, 0] /= FACTOR * WIDTH
        labels[:, 1] /= FACTOR * HEIGHT  # normalised to [0, 1]
    np.save(out / "labels.npy", labels)
    (out / "meta.json").write_text(
        json.dumps({"n_events": n, "t0": t0, "n_labels": len(labels), "labelled": split != "test"})
    )
    return out


@dataclass
class Recording:
    """A cached recording: memory-mapped events plus 100 Hz labels (normalised x, y and blink)."""

    name: str
    t: np.ndarray
    pix: np.ndarray
    p: np.ndarray
    labels: np.ndarray  # (N, 3): x/80, y/60, close
    ptr: np.ndarray  # first event of each label step, length N + 1

    @property
    def n_steps(self) -> int:
        return len(self.labels)

    @classmethod
    def load(cls, cache_path: Path, name: str) -> Recording:
        t = np.load(cache_path / "t.npy", mmap_mode="r")
        labels = np.load(cache_path / "labels.npy")
        ptr = step_pointers(np.asarray(t), len(labels))
        return cls(
            name,
            t,
            np.load(cache_path / "pix.npy", mmap_mode="r"),
            np.load(cache_path / "p.npy", mmap_mode="r"),
            labels,
            ptr,
        )

    def tensor(self, first_step: int, n_steps: int, representation: str, n_bins: int) -> np.ndarray:
        """Input tensor for ``n_steps`` consecutive label steps starting at ``first_step``."""
        a = self.ptr[first_step]
        b = self.ptr[min(first_step + n_steps, self.n_steps)]
        t = np.asarray(self.t[a:b]).astype(np.int64)
        pix = np.asarray(self.pix[a:b]).astype(np.int64)
        p = np.asarray(self.p[a:b])
        x, y = pix % WIDTH, pix // WIDTH
        fn = count_tensor if representation == "count" else voxel_grid_tensor
        return fn(t, x, y, p, first_step, n_steps, n_bins, WIDTH, HEIGHT, STEP_US)


def participant_split(
    names: list[str], n_val_subjects: int = 2, n_test_subjects: int = 3, seed: int = 0
) -> dict[str, list[str]]:
    """Split recordings into train/val/heldout so that **no subject appears in two splits**.

    Splitting by frame (or even by recording) would leak the subject's eye appearance and
    behaviour between training and evaluation; the model would be rewarded for recognising a
    person, not for tracking pupils.
    """
    subjects = sorted({subject_of(n) for n in names})
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(subjects))
    held = {int(s) for s in perm[:n_test_subjects]}
    val = {int(s) for s in perm[n_test_subjects : n_test_subjects + n_val_subjects]}
    out: dict[str, list[str]] = {"train": [], "val": [], "heldout": []}
    for n in sorted(names):
        s = subject_of(n)
        out["heldout" if s in held else "val" if s in val else "train"].append(n)
    return out


class SequenceDataset(Dataset):
    """Fixed-length sequences of consecutive label steps (inputs and normalised targets).

    Item: ``inputs`` of shape ``(L, n_bins, H, W)`` (voxel) or ``(L, n_bins, 2, H, W)`` (count) and
    ``targets`` ``(L, 3)`` = (x/80, y/60, blink). ``stride == length`` gives non-overlapping
    sequences covering each recording once; the last partial sequence is zero-padded when
    ``cover_all`` is True and its padding is marked by ``valid``.
    """

    def __init__(
        self,
        recordings: list[Recording],
        length: int = 30,
        stride: int = 15,
        representation: str = "voxel",
        n_bins: int = 3,
        cover_all: bool = False,
    ):
        self.recs, self.length = recordings, length
        self.representation, self.n_bins = representation, n_bins
        self.index: list[tuple[int, int]] = []
        for ri, r in enumerate(recordings):
            stop = r.n_steps if cover_all else r.n_steps - length + 1
            self.index += [(ri, s) for s in range(0, max(stop, 0), stride)]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int):
        ri, s = self.index[i]
        r = self.recs[ri]
        n = min(self.length, r.n_steps - s)
        x = r.tensor(s, n, self.representation, self.n_bins)
        y = r.labels[s : s + n]
        valid = np.ones(self.length, bool)
        if n < self.length:  # zero-pad the tail of the last sequence
            pad = self.length - n
            x = np.concatenate([x, np.zeros((pad, *x.shape[1:]), np.float32)])
            y = np.concatenate([y, np.zeros((pad, 3), np.float32)])
            valid[n:] = False
        return (
            torch.from_numpy(x),
            torch.from_numpy(np.ascontiguousarray(y)),
            torch.from_numpy(valid),
        )


def load_split(
    data_dir: Path, cache_dir: Path, names: list[str], split_dir: str = "train"
) -> list[Recording]:
    """Cache (if needed) and load the named recordings."""
    return [Recording.load(cache_recording(data_dir, split_dir, n, cache_dir), n) for n in names]


def list_recordings(data_dir: Path, split_dir: str = "train") -> list[str]:
    """Recording names present under ``<data_dir>/<split_dir>``, in natural order."""
    base = Path(data_dir) / split_dir
    names = [p.name for p in base.iterdir() if p.is_dir()] if base.exists() else []
    return sorted(names, key=lambda n: tuple(int(v) for v in n.split("_")))
