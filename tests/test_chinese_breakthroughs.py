"""Unit tests for Tsinghua/ByteDance W2S-OPD & MSRA GUI-Actor + Ant Group V2P spatial head."""

from __future__ import annotations

import pytest
import torch

from train.distill_v2_opd import w2s_proxy_teacher_logits
from train.gui_actor_v2p import GUIActorAttentionHead, build_v2p_fitts_target, v2p_grounding_loss


def test_w2s_proxy_teacher_isolates_contrast_and_anchors_on_student() -> None:
    s_base = torch.tensor([[[1.0, 2.0, 3.0]]])
    t_pos = torch.tensor([[[5.0, 10.0, 4.0]]])
    t_neg = torch.tensor([[[5.0, 4.0, 4.0]]])  # Only token 1 improved under spotlight (+6.0)
    proxy = w2s_proxy_teacher_logits(s_base, t_pos, t_neg, beta=0.5)
    # Token 0 & 2 unchanged from student_base (zero grammar drift!); token 1 boosted by +3.0!
    assert proxy[0, 0, 0].item() == pytest.approx(1.0)
    assert proxy[0, 0, 1].item() == pytest.approx(5.0)
    assert proxy[0, 0, 2].item() == pytest.approx(3.0)


def test_v2p_fitts_target_and_background_suppression_loss() -> None:
    # Micro-icon at top-left quadrant center (0.25, 0.25)
    t_prob, fg = build_v2p_fitts_target(10, 10, (0.23, 0.23, 0.27, 0.27))
    assert t_prob.shape == (100,)
    assert float(t_prob.sum()) == pytest.approx(1.0, rel=1e-4)
    assert float(fg.sum()) >= 1.0

    # Logits peaked on the right patch must have much lower loss & bg_mass than logits peaked elsewhere!
    good_logits = torch.full((100,), -5.0)
    good_logits[int(torch.argmax(t_prob))] = 8.0
    bad_logits = torch.full((100,), -5.0)
    bad_logits[99] = 8.0

    loss_good, _, bg_good = v2p_grounding_loss(good_logits, 10, 10, (0.23, 0.23, 0.27, 0.27))
    loss_bad, _, bg_bad = v2p_grounding_loss(bad_logits, 10, 10, (0.23, 0.23, 0.27, 0.27))
    assert float(loss_good) < float(loss_bad)
    assert bg_good < 0.05 and bg_bad > 0.90


def test_gui_actor_attention_head_trains_and_predicts_topk_regions() -> None:
    torch.manual_seed(0)
    head = GUIActorAttentionHead.build(d_model=32, d_proj=16)
    opt = torch.optim.AdamW(head.parameters(), lr=5e-2)
    actor_h = torch.randn(32)
    patch_h = torch.randn(64, 32)  # 8x8 patch grid
    bbox = (0.70, 0.70, 0.80, 0.80)

    init_loss, _, _ = v2p_grounding_loss(head(actor_h, patch_h), 8, 8, bbox)
    for _ in range(40):
        opt.zero_grad()
        loss, _, _ = v2p_grounding_loss(head(actor_h, patch_h), 8, 8, bbox)
        loss.backward()
        opt.step()
    final_loss, _, final_bg = v2p_grounding_loss(head(actor_h, patch_h), 8, 8, bbox)
    assert float(final_loss.item()) < float(init_loss.item()) * 0.25
    assert final_bg < 0.10

    regions = head.topk_regions(head(actor_h, patch_h), 8, 8, 1000, 1000, k=2)
    assert len(regions) == 2
    # Top-1 predicted pixel center must land right inside [700, 800] x [700, 800]
    (px, py), _ = regions[0]
    assert 650.0 <= px <= 850.0 and 650.0 <= py <= 850.0
