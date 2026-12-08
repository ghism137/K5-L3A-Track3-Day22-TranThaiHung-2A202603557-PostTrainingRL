"""Bonus S4: biến thể objective Dr. GRPO.

Khác GRPO ở hai điểm:
1. Advantage chỉ trừ trung bình nhóm, không chia cho std (scale="none").
2. Loss chia cho một hằng số (số completion × max_len), không chia cho độ dài
   của từng completion.
"""

from rlvr.objectives import aggregate_loss


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len phải là int dương")
    # Dùng lại kiểm tra dữ liệu của aggregate_loss
    aggregate_loss(per_token, mask, "grpo")
    if any(len(row) > max_len for row in per_token):
        raise ValueError("Completion dài hơn max_len")
    if not per_token:
        return 0.0
    kept = sum(loss for row, flags in zip(per_token, mask) for loss, m in zip(row, flags) if m)
    return kept / (len(per_token) * max_len)
