"""Tes dukungan Mac (MPS): pemilihan device, autocast, optimizer tanpa bitsandbytes, dan config Mac yang hanya
berbeda di name dan optimizer dari config CUDA."""
import sys

import pytest
import torch
import yaml

from ta.paths import ROOT
from ta.train_dl import _amp, check_device, make_optimizer, pick_device


def test_pick_device_order(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert pick_device().type == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert pick_device().type == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert pick_device().type == "cpu"


@pytest.mark.parametrize("dev,amp,on", [
    ("cuda", "bf16", True), ("cuda", "fp16", True), ("cuda", "none", False),
    ("mps", "bf16", True), ("mps", "fp16", False), ("mps", "none", False),
    ("cpu", "bf16", False),
])
def test_amp_per_device(dev, amp, on):
    assert _amp({"amp_dtype": amp}, torch.device(dev))[0] is on


def test_adamw_does_not_import_bitsandbytes(monkeypatch):
    monkeypatch.setitem(sys.modules, "bitsandbytes", None)   # import bitsandbytes akan gagal
    opt = make_optimizer(torch.nn.Linear(4, 2), {"optimizer": "adamw", "lr": 1e-3, "weight_decay": 0.01})
    assert type(opt) is torch.optim.AdamW


def test_mps_config_differs_only_in_name_and_optimizer():
    load = lambda n: yaml.safe_load((ROOT / "configs" / n).read_text(encoding="utf-8"))
    cuda, mps = load("w2v_bert_frozen.yaml"), load("w2v_bert_frozen_mps.yaml")
    assert (cuda["name"], mps["name"]) == ("w2v_bert_frozen", "w2v_bert_frozen_mps")
    assert (cuda["train"]["optimizer"], mps["train"]["optimizer"]) == ("adamw8bit", "adamw")
    for c in (cuda, mps):
        del c["name"], c["train"]["optimizer"]
    assert cuda == mps


def test_detect_device_matches_pick_device(monkeypatch):
    from ta.utils import detect_device
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert detect_device() == "mps" == pick_device().type   # metadata run tidak boleh tertulis "cpu" di Mac


def test_cuda_config_refused_off_cuda():
    tc = {"optimizer": "adamw8bit", "amp_dtype": "bf16"}
    check_device(torch.device("cuda"), tc)                  # CUDA: tidak berubah
    with pytest.raises(SystemExit, match="adamw8bit"):
        check_device(torch.device("mps"), tc)
    check_device(torch.device("cpu"), {"optimizer": "adamw", "amp_dtype": "bf16"})


def test_mps_bf16_needs_macos14(monkeypatch):
    import platform
    tc = {"optimizer": "adamw", "amp_dtype": "bf16"}
    monkeypatch.setattr(platform, "mac_ver", lambda: ("13.6", ("", "", ""), "arm64"))
    with pytest.raises(SystemExit, match="macOS 14"):
        check_device(torch.device("mps"), tc)
    monkeypatch.setattr(platform, "mac_ver", lambda: ("14.5", ("", "", ""), "arm64"))
    check_device(torch.device("mps"), tc)


def test_frozen_head_below_bnb_8bit_threshold():
    """Alasan adamw setara adamw8bit di probe beku: semua parameter terlatih < min_8bit_size bitsandbytes (4096),
    sehingga bitsandbytes pun memakai state 32-bit untuk kepala ini."""
    from ta.models.wav2vec_bert import W2VBertClassifier
    tiny = dict(hidden_size=1024, num_hidden_layers=1, num_attention_heads=4, intermediate_size=64,
                output_hidden_size=1024, conv_depthwise_kernel_size=3, add_adapter=False)
    model = W2VBertClassifier(random_init_config=tiny, freeze_backbone=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in trainable) == 1024 * 2 + 2
    assert max(p.numel() for p in trainable) < 4096
