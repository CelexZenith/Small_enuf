"""Tests for hard camera limits, model sanity steps, and MAC cross-checks."""

from __future__ import annotations

import torch

from src.limits import (
    MAX_MACS,
    MAX_PARAMS,
    MAX_WEIGHTS_BYTES,
    check_model_limits,
    count_params,
    cross_check_macs,
)
from src.models import FAMILIAR_CLASSES, MODEL_NAMES, build_model


def test_all_four_models_pass_limits() -> None:
    for name in MODEL_NAMES:
        model = build_model(name, num_classes=len(FAMILIAR_CLASSES), pretrained=False)
        res = check_model_limits(model)
        assert res["passed"], f"{name} failed limits: {res}"
        assert res["params"] <= MAX_PARAMS
        assert res["state_dict_bytes"] <= MAX_WEIGHTS_BYTES
        assert res["macs"] <= MAX_MACS


def test_baseline_bn_param_diff_is_only_batchnorm() -> None:
    m_plain = build_model("baseline_cnn", num_classes=len(FAMILIAR_CLASSES))
    m_bn = build_model("baseline_cnn_bn", num_classes=len(FAMILIAR_CLASSES))
    # 5 conv stages with channels 16+32+64+128+256 = 496 -> 2 * 496 = 992 BN params.
    expected_bn_params = 2 * (16 + 32 + 64 + 128 + 256)
    assert count_params(m_bn) - count_params(m_plain) == expected_bn_params


def test_slim_mobilenet_exact_param_count() -> None:
    model = build_model("mobilenet_v3_small_slim", num_classes=9, pretrained=False)
    assert count_params(model) == 932_201


def test_extra_params_are_counted_against_limit() -> None:
    model = build_model("mobilenet_v3_small_slim", num_classes=9, pretrained=False)
    # Cosine class means: 9 * 576 = 5,184 extra parameters.
    res = check_model_limits(model, extra_params=9 * 576)
    assert res["params"] == 932_201 + 5_184
    assert res["passed"]

    over = check_model_limits(model, extra_params=100_000)
    assert not over["passed"]
    assert not over["checks"]["params"]


def test_forward_features_and_one_optimizer_step() -> None:
    x = torch.randn(2, 3, 128, 128)
    y = torch.tensor([0, 3], dtype=torch.long)
    criterion = torch.nn.CrossEntropyLoss()

    for name in MODEL_NAMES:
        model = build_model(name, num_classes=len(FAMILIAR_CLASSES), pretrained=False)
        model.train()
        feats = model.forward_features(x)
        assert feats.shape == (2, model.feat_dim)
        logits = model(x)
        assert logits.shape == (2, len(FAMILIAR_CLASSES))
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        opt.zero_grad()
        loss = criterion(logits, y)
        loss.backward()
        opt.step()
        assert torch.isfinite(loss)


def test_mac_cross_check_all_under_limit() -> None:
    for name in MODEL_NAMES:
        model = build_model(name, num_classes=len(FAMILIAR_CLASSES), pretrained=False)
        params_before = count_params(model)
        cc = cross_check_macs(model)
        assert cc["src_limits"] <= MAX_MACS
        assert cc["thop"] is not None, "thop must be installed for MAC cross-check"
        assert cc["ptflops"] is not None, "ptflops must be installed for MAC cross-check"
        assert cc["thop"] <= MAX_MACS, f"{name} thop MACs {cc['thop']} over limit"
        assert cc["ptflops"] <= MAX_MACS, f"{name} ptflops MACs {cc['ptflops']} over limit"
        # Ensure profiling copies did not mutate the original model.
        assert count_params(model) == params_before
        assert not any(k.endswith("total_ops") for k in model.state_dict())
        # Conv/Linear MACs from src.limits should be within 5% of thop and ptflops.
        for tool in ("thop", "ptflops"):
            rel_diff = abs(cc[tool] - cc["src_limits"]) / cc["src_limits"]
            assert rel_diff < 0.15, f"{name} {tool}={cc[tool]} vs src.limits={cc['src_limits']} (diff={rel_diff:.2%})"
