"""Unit tests for GRPO/DAPO mathematical objectives and resumable TrainerState."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from prismsearch.rlvr.objectives import (
    TrainerState,
    compute_group_advantages_np,
    compute_grpo_clipped_loss_np,
    compute_grpo_loss_denominator,
)


def test_group_advantages_zero_variance_and_standard_norm() -> None:
    adv_single, ok_single = compute_group_advantages_np(np.array([1.0], dtype=np.float32))
    assert not ok_single and adv_single.shape == (1,) and float(adv_single[0]) == 0.0

    adv_flat, ok_flat = compute_group_advantages_np(np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32))
    assert not ok_flat and np.all(adv_flat == 0.0)

    rewards = np.array([0.0, 0.4, 0.8, 1.2], dtype=np.float32)
    adv, ok = compute_group_advantages_np(rewards)
    assert ok
    assert abs(float(np.mean(adv))) < 1e-6
    assert abs(float(np.std(adv, ddof=1)) - 1.0) < 1e-4
    assert adv[0] < adv[1] < adv[2] < adv[3]


def test_grpo_asymmetric_clip_higher_and_non_negative_kl() -> None:
    old_lp = np.array([-1.0, -1.0, -1.0], dtype=np.float32)
    mask = np.array([1.0, 1.0, 0.0], dtype=np.float32)

    # Positive advantage clipped above 1 + eps_high = 1.28 when kl_beta = 0.
    cur_above_1 = old_lp + np.log(1.35).astype(np.float32)
    cur_above_2 = old_lp + np.log(2.40).astype(np.float32)
    loss_hi_1 = compute_grpo_clipped_loss_np(
        cur_above_1, old_lp, cur_above_1, mask, advantage=1.5, total_group_tokens=10.0, kl_beta=0.0
    )
    loss_hi_2 = compute_grpo_clipped_loss_np(
        cur_above_2, old_lp, cur_above_2, mask, advantage=1.5, total_group_tokens=10.0, kl_beta=0.0
    )
    expected_hi = -(1.28 * 1.5 * 2.0) / 10.0
    assert abs(loss_hi_1 - expected_hi) < 1e-5
    assert abs(loss_hi_2 - expected_hi) < 1e-5

    # Negative advantage clipped below 1 - eps_low = 0.80 when kl_beta = 0.
    cur_below_1 = old_lp + np.log(0.70).astype(np.float32)
    cur_below_2 = old_lp + np.log(0.30).astype(np.float32)
    loss_lo_1 = compute_grpo_clipped_loss_np(
        cur_below_1, old_lp, cur_below_1, mask, advantage=-1.5, total_group_tokens=10.0, kl_beta=0.0
    )
    loss_lo_2 = compute_grpo_clipped_loss_np(
        cur_below_2, old_lp, cur_below_2, mask, advantage=-1.5, total_group_tokens=10.0, kl_beta=0.0
    )
    expected_lo = -(0.80 * (-1.5) * 2.0) / 10.0
    assert abs(loss_lo_1 - expected_lo) < 1e-5
    assert abs(loss_lo_2 - expected_lo) < 1e-5

    # Non-negative KL estimator: 0 when ref == cur, strictly positive when ref != cur.
    kl_zero = compute_grpo_clipped_loss_np(
        old_lp, old_lp, old_lp, mask, advantage=0.0, total_group_tokens=2.0, kl_beta=1.0
    )
    kl_pos_a = compute_grpo_clipped_loss_np(
        old_lp - 0.5, old_lp, old_lp, mask, advantage=0.0, total_group_tokens=2.0, kl_beta=1.0
    )
    kl_pos_b = compute_grpo_clipped_loss_np(
        old_lp + 0.5, old_lp, old_lp, mask, advantage=0.0, total_group_tokens=2.0, kl_beta=1.0
    )
    assert abs(kl_zero) < 1e-7
    assert kl_pos_a > 0.0 and kl_pos_b > 0.0


def test_trainer_state_atomic_roundtrip(tmp_path: Path) -> None:
    state_file = tmp_path / "ckpts" / "trainer_state.json"
    assert TrainerState.load(state_file) is None

    st = TrainerState(
        epoch=1,
        next_sample_idx=48,
        total_steps=96,
        skipped_zero_var=14,
        best_dev_em=0.475,
        last_ckpt_dir="checkpoints/grpo_3act/step_96",
    )
    st.save(state_file)
    loaded = TrainerState.load(state_file)
    assert loaded == st


def test_dr_grpo_unbiased_advantage_and_constant_denominator() -> None:
    rewards_easy = np.array([1.0, 1.0, 1.0, 0.8], dtype=np.float32)
    rewards_hard = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    adv_easy, ok_e = compute_group_advantages_np(rewards_easy, normalize_std=False)
    adv_hard, ok_h = compute_group_advantages_np(rewards_hard, normalize_std=False)
    assert ok_e and ok_h
    # Dr.GRPO preserves true reward margin without inflating near-saturated low-std groups
    assert float(adv_hard[0] - adv_hard[1]) == 1.0
    assert abs(float(adv_easy[0] - adv_easy[3]) - 0.2) < 1e-6

    denom_dr = compute_grpo_loss_denominator(180.0, loss_norm="dr_grpo", group_size=8, max_tokens_budget=1024)
    denom_dapo = compute_grpo_loss_denominator(
        180.0, loss_norm="dapo_token", group_size=8, max_tokens_budget=1024
    )
    assert denom_dr == 8192.0
    assert denom_dapo == 180.0
