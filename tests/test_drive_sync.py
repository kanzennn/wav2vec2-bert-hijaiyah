"""Tes penyimpanan otomatis ke Drive: sesi Colab yang terputus bisa dilanjutkan dari salinan di Drive."""
import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from ta.drive_sync import DriveMirror, find_unfinished
from ta.train_dl import FbankData, run_unit, train_model

TINY = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64, output_hidden_size=32,
            feature_projection_input_dim=160, conv_depthwise_kernel_size=3)
CFG = {"model": {"type": "w2v_bert", "params": {"random_init_config": TINY, "gradient_checkpointing": False}},
       "train": {"batch_size": 8, "grad_accum": 2, "optimizer": "adamw", "amp_dtype": "none", "max_epochs": 4,
                 "patience": 4}}
KEY = "S1_seed42_cv_1"


class Disconnected(Exception):
    pass


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    F = rng.normal(size=(48, 10, 160)).astype(np.float16)
    return FbankData(F, rng.integers(3, 11, size=48), (F[:, 0, 0] > 0).astype(int), torch.device("cpu"))


def _train(data, ckpt, hook=None):
    return train_model(CFG, data, np.arange(40), seed=1, va=np.arange(40, 48), ckpt=ckpt, on_checkpoint=hook)


def _interrupted_run(tmp_path, data, after_epoch):
    """Run yang mati setelah `after_epoch` tersalin ke Drive; disk lokalnya lalu hilang."""
    run = tmp_path / "local" / "20270101-000000_w2v_bert_all"
    (run / "checkpoints").mkdir(parents=True)
    (run / "run_args.json").write_text("{}", encoding="utf-8")
    mirror = DriveMirror(tmp_path / "drive", run)

    def hook(ckpt, epoch, best_path, best_epoch):
        mirror.save_checkpoint(ckpt, epoch, best_path, best_epoch)
        if epoch == after_epoch:
            raise Disconnected
    with pytest.raises(Disconnected):
        _train(data, run / "checkpoints" / f"{KEY}.pt", hook)
    shutil.rmtree(run)
    return run, mirror


def _assert_resumes_identically(tmp_path, data, run):
    full, ep_full, log_full = _train(data, tmp_path / "full.pt")
    res, ep_res, log_res = _train(data, run / "checkpoints" / f"{KEY}.pt")
    assert (ep_res, log_res) == (ep_full, log_full)
    for k, v in full.state_dict().items():
        assert torch.equal(v, res.state_dict()[k])


def test_restore_after_disconnect(tmp_path, data):
    run, mirror = _interrupted_run(tmp_path, data, after_epoch=2)
    mirror.restore()
    assert torch.load(run / "checkpoints" / f"{KEY}.pt", weights_only=False)["epoch"] == 2
    _assert_resumes_identically(tmp_path, data, run)


@pytest.mark.parametrize("damage", ["truncated", "same_size", "missing"])
def test_damaged_copy_falls_back_to_previous_epoch(tmp_path, data, damage):
    run, mirror = _interrupted_run(tmp_path, data, after_epoch=3)
    p = mirror.ckpts / f"{KEY}.ep3.pt"
    if damage == "missing":
        p.unlink()
    else:
        raw = p.read_bytes()
        p.write_bytes(raw[:100] if damage == "truncated" else bytes(len(raw)))
    mirror.restore()
    assert torch.load(run / "checkpoints" / f"{KEY}.pt", weights_only=False)["epoch"] == 2
    _assert_resumes_identically(tmp_path, data, run)


def test_only_last_checkpoints_kept_and_cleared_after_unit(tmp_path, data):
    run, mirror = _interrupted_run(tmp_path, data, after_epoch=3)
    assert sorted(p.name for p in mirror.ckpts.glob("*.ep*.pt")) == [f"{KEY}.ep2.pt", f"{KEY}.ep3.pt"]
    mirror.restore()
    calls = []

    def fit(ckpt):
        calls.append(ckpt)
        return pd.DataFrame({"source_id": ["a"], "item": ["1"], "fold": ["1"]}), {"epochs": 1}
    run_unit(run, KEY, fit, mirror)
    assert list(mirror.ckpts.iterdir()) == []
    shutil.rmtree(run)
    mirror.restore()
    run_unit(run, KEY, fit, mirror)          # unit yang sudah selesai tidak dilatih lagi
    assert len(calls) == 1


def test_drive_error_does_not_stop_training(tmp_path, capsys):
    run = tmp_path / "local" / "r"
    run.mkdir(parents=True)
    mirror = DriveMirror(tmp_path / "drive", run)
    mirror.save_checkpoint(run / "tidak_ada.pt", 1)
    assert "PERINGATAN" in capsys.readouterr().out


def test_find_unfinished(tmp_path):
    for name, done in (("1_w2v_bert_all", True), ("2_w2v_bert_all", False), ("3_w2v_bert_frozen_all", False)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "run_args.json").write_text("{}")
        if done:
            (tmp_path / name / "metrics.json").write_text("{}")
    assert find_unfinished(tmp_path, "w2v_bert_all") == "2_w2v_bert_all"
    assert find_unfinished(tmp_path, "xgb_mfcc_all") is None
