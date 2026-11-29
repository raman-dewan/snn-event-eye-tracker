import pytest
import torch

from snn_eye_tracker.config import load_config
from snn_eye_tracker.data import (
    Recording,
    SequenceDataset,
    cache_recording,
    list_recordings,
    load_split,
    participant_split,
    read_labels,
)
from snn_eye_tracker.synthetic import make_dataset


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    names = make_dataset(root / "raw", n_subjects=5, sessions=2, seconds=6.0, seed=1)
    return root, names


def test_read_labels_parses_challenge_format(tmp_path):
    f = tmp_path / "label.txt"
    f.write_text("(320.5, 240.0, 0)\n(8.0, 16.0, 1)\n")
    lab = read_labels(f)
    assert lab.shape == (2, 3) and lab[0, 0] == 320.5 and lab[1, 2] == 1


def test_participant_split_never_shares_a_subject():
    names = [f"{s}_{r}" for s in range(1, 14) for r in (1, 2, 3)]
    sp = participant_split(names, n_val_subjects=2, n_test_subjects=3, seed=0)
    subj = {k: {int(n.split("_")[0]) for n in v} for k, v in sp.items()}
    assert not (
        subj["train"] & subj["val"]
        or subj["train"] & subj["heldout"]
        or subj["val"] & subj["heldout"]
    )
    assert len(subj["heldout"]) == 3 and len(subj["val"]) == 2
    assert sorted(sum(sp.values(), [])) == sorted(names)


def test_cache_and_dataset_shapes_and_event_accounting(synth):
    root, names = synth
    assert sorted(list_recordings(root / "raw", "train")) == sorted(names)
    rec = Recording.load(cache_recording(root / "raw", "train", names[0], root / "cache"), names[0])
    assert (
        rec.labels.shape == (rec.n_steps, 3)
        and 0 <= rec.labels[:, :2].min() <= rec.labels[:, :2].max() <= 1
    )
    assert rec.ptr[0] == 0 and rec.ptr[-1] <= len(rec.t)
    # counts in a sequence equal the number of events in those label steps
    n = 10
    cnt = rec.tensor(5, n, "count", 4)
    assert cnt.shape == (n, 4, 2, 60, 80)
    assert cnt.sum() == rec.ptr[5 + n] - rec.ptr[5]
    vox = rec.tensor(5, n, "voxel", 3)
    assert vox.shape == (n, 3, 60, 80)

    ds = SequenceDataset([rec], length=30, stride=15, representation="count", n_bins=2)
    x, y, valid = ds[0]
    assert x.shape == (30, 2, 2, 60, 80) and y.shape == (30, 3) and valid.all()
    full = SequenceDataset([rec], 30, 30, "count", 2, cover_all=True)
    assert sum(int(full[i][2].sum()) for i in range(len(full))) == rec.n_steps


def test_load_split_roundtrip(synth):
    root, names = synth
    recs = load_split(root / "raw", root / "cache2", names[:2])
    assert [r.name for r in recs] == names[:2]


def test_config_overrides():
    cfg = load_config(None, ["train.lr=0.5", "model.type=snn", "model.n_bins=7"])
    assert cfg["train"]["lr"] == 0.5 and cfg["model"] == {
        **cfg["model"],
        "type": "snn",
        "n_bins": 7,
    }
    assert cfg["train"]["epochs"] == 20  # untouched default
    assert torch.__version__


def test_test_split_labels_are_never_read(tmp_path):
    """Even if a test folder ships a label.txt, the cache must contain zeros, not its values."""
    from snn_eye_tracker.synthetic import write_recording

    write_recording(tmp_path / "raw", "test", "1_1", seconds=3.0, seed=2, labelled=True)
    rec = Recording.load(cache_recording(tmp_path / "raw", "test", "1_1", tmp_path / "c"), "1_1")
    assert rec.n_steps == 300 and not rec.labels.any()
