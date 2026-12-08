"""Ví dụ tính tay cho Dr. GRPO.

Nhóm G = 4 có reward [1, 0, 0, 1], trung bình 0,5.
- Dr. GRPO: advantage = reward - 0,5 = [0,5; -0,5; -0,5; 0,5].
- GRPO: chia thêm std mẫu 0,57735 nên được khoảng ±0,866.

Hai completion sai (advantage -0,5, ratio = 1 nên loss mỗi token = 0,5):
A dài 2 token, B dài 4 token, max_len = 4.
- GRPO: mỗi token của A nặng 1/(2×2) = 0,25; của B nặng 1/(2×4) = 0,125.
- Dr. GRPO: mọi token nặng 1/(2×4) = 0,125.
"""

import pytest

from rlvr.objectives import aggregate_loss, clipped_token_loss, group_advantages
from submission.stretch.dr_grpo import dr_grpo_loss


def test_advantage_without_std():
    advantages, _ = group_advantages([1, 0, 0, 1], G=4, scale="none")
    assert advantages == [0.5, -0.5, -0.5, 0.5]
    scaled, _ = group_advantages([1, 0, 0, 1], G=4, scale="group")
    assert scaled[0] == pytest.approx(0.865875, abs=1e-6)


def test_hand_computed_loss():
    token = clipped_token_loss(1.0, -0.5)
    assert token == 0.5
    per_token, mask = [[token] * 2, [token] * 4], [[1] * 2, [1] * 4]
    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(0.5)  # (0,5 + 0,5) / 2
    assert dr_grpo_loss(per_token, mask, max_len=4) == pytest.approx(0.375)  # 6 × 0,5 / 8


def test_length_bias_removed():
    """Cùng một token bị phạt: GRPO phụ thuộc độ dài completion, Dr. GRPO thì không."""
    short, long = [[0.5]], [[0.5, 0, 0, 0]]
    assert aggregate_loss(short, [[1]], "grpo") == 4 * aggregate_loss(long, [[1] * 4], "grpo")
    assert dr_grpo_loss(short, [[1]], 4) == dr_grpo_loss(long, [[1] * 4], 4)


def test_invalid_length():
    with pytest.raises(ValueError):
        dr_grpo_loss([[0.5, 0.5]], [[1, 1]], max_len=1)
