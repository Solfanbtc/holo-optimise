"""Unit tests for Full-Spectrum V2 Distillation (GUI-SD 10:3:1, GKD Reverse-KL, Hidden Alignment, Top-K Cache)."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from train.cache_teacher_logits import pack_topk_logits, sparse_topk_kl_loss
from train.distill_v2_opd import digit_position_weights, hidden_cosine_loss, weighted_opd_loss


def test_digit_position_weights_assigns_10_3_1_hierarchy():
    # '{"x":965,"y":61}' tokenized digit-by-digit
    toks = ['{"', 'x', '":', '9', '6', '5', ',"', 'y', '":', '6', '1', '}']
    w = digit_position_weights(toks)
    assert len(w) == len(toks)
    assert sum(w) / len(w) == pytest.approx(1.0, rel=1e-4)
    # Hundreds digit ('9') > tens digit ('6') > ones digit ('5') > punctuation ('{')
    assert w[3] > w[4] > w[5] > w[0]
    assert w[3] / w[5] == pytest.approx(10.0, rel=1e-4)
    assert w[4] / w[5] == pytest.approx(3.0, rel=1e-4)
    # For 2-digit '61': tens ('6') = 3x ones ('1')
    assert w[9] / w[10] == pytest.approx(3.0, rel=1e-4)


def test_weighted_opd_loss_reverse_kl_zero_when_identical_and_differentiable():
    torch.manual_seed(0)
    t_logits = torch.randn(1, 8, 50)
    s_logits = t_logits.clone().detach().requires_grad_(True)
    labels = torch.tensor([[-100, -100, -100, 5, 10, 15, 20, 25]])
    w = [10.0, 3.0, 1.0, 3.0, 1.0]

    loss_id, _, kl_id = weighted_opd_loss(s_logits, t_logits, labels, w, use_ce=False, kl_mode="reverse_kl")
    assert kl_id == pytest.approx(0.0, abs=1e-5)

    s_diff = (t_logits + torch.randn_like(t_logits)).detach().requires_grad_(True)
    loss, ce_v, kl_v = weighted_opd_loss(s_diff, t_logits, labels, w, use_ce=True, alpha_kl=0.7, kl_mode="reverse_kl")
    assert kl_v > 0.0 and ce_v > 0.0
    loss.backward()
    assert s_diff.grad is not None and float(s_diff.grad.abs().sum()) > 0.0


def test_hidden_cosine_loss_aligns_student_and_teacher_dimensions():
    torch.manual_seed(1)
    s_h = torch.randn(1, 6, 32, requires_grad=True)
    t_h = torch.randn(1, 6, 64)
    proj = nn.Linear(32, 64, bias=False)
    loss = hidden_cosine_loss(s_h, t_h, proj)
    assert 0.0 <= float(loss.item()) <= 2.0
    loss.backward()
    assert s_h.grad is not None and proj.weight.grad is not None


def test_pack_topk_logits_and_sparse_kl_loss():
    torch.manual_seed(2)
    t_logits = torch.randn(5, 200)
    packed = pack_topk_logits(t_logits, k=32)
    assert packed["indices"].shape == (5, 32)
    assert packed["values"].dtype == torch.float16

    s_logits = torch.randn(5, 200, requires_grad=True)
    loss = sparse_topk_kl_loss(s_logits, packed["indices"], packed["values"], token_weights=[10, 3, 1, 3, 1])
    assert float(loss.item()) > 0.0
    loss.backward()
    assert s_logits.grad is not None


def test_taid_and_skew_rkl_losses_finite_and_bounded() -> None:
    import torch
    from train.distill_v2_opd import weighted_opd_loss

    torch.manual_seed(0)
    s = torch.randn(1, 6, 32, requires_grad=True)
    # Extreme sharp teacher logits (simulating 27B -> 0.8B gap)
    t = torch.zeros(1, 6, 32)
    t[:, :, 5] = 40.0
    labels = torch.tensor([[-100, -100, 5, 5, 5, 5]])

    loss_skew, _, kl_skew = weighted_opd_loss(s, t, labels, None, kl_mode="skew_rkl", taid_alpha=0.5)
    loss_rkl, _, kl_rkl = weighted_opd_loss(s, t, labels, None, kl_mode="reverse_kl", taid_alpha=1.0)
    assert torch.isfinite(loss_skew)
    # TAID + Skew-RKL dramatically dampens raw reverse-KL explosion on 34x capacity gaps!
    assert kl_skew < kl_rkl
    loss_skew.backward()
    assert s.grad is not None and torch.isfinite(s.grad).all()
