"""Scalar exercises for grouped policy objectives."""

import math


_VALID_SCALES = frozenset({"group", "batch", "none"})
_VALID_LOSS_TYPES = frozenset({"grpo", "dapo"})


def _validate_finite_number(value: object, name: str) -> float:
    """Kiểm tra value là số hữu hạn (int hoặc float, từ chối bool) và ép sang float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} phải là số thực hoặc số nguyên (không phải bool)")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} phải là số hữu hạn (không nhận NaN hoặc Inf)")
    return val


def _sample_std(values: list[float]) -> float:
    """Tính độ lệch chuẩn mẫu (chia cho N - 1); trả về 0.0 nếu N <= 1."""
    n = len(values)
    if n <= 1:
        return 0.0
    mean = sum(values) / n
    variance = sum((x - mean) ** 2 for x in values) / (n - 1)
    return math.sqrt(variance)


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    # 1. Kiểm tra kiểu và miền giá trị của toàn bộ tham số trước khi xử lý
    if not isinstance(rewards, list):
        raise ValueError("rewards phải là một list")

    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là số nguyên dương (không phải bool)")

    if not isinstance(scale, str) or scale not in _VALID_SCALES:
        raise ValueError("scale phải thuộc {'group', 'batch', 'none'}")

    eps_val = _validate_finite_number(eps, "eps")
    if eps_val < 0.0:
        raise ValueError("eps phải không âm")

    validated_rewards = [_validate_finite_number(r, "reward") for r in rewards]

    if len(validated_rewards) % G != 0:
        raise ValueError("Độ dài của rewards phải là bội số của G")

    # Trường hợp batch rỗng
    if not validated_rewards:
        return ([], 0.0)

    # 2. Nếu chuẩn hóa theo toàn batch, tính trước sample std trên toàn bộ rewards
    batch_std = _sample_std(validated_rewards) if scale == "batch" else 0.0

    advantages: list[float] = []
    zero_std_groups = 0
    num_groups = len(validated_rewards) // G

    # 3. Duyệt từng nhóm G phần tử liên tiếp
    for start in range(0, len(validated_rewards), G):
        group = validated_rewards[start : start + G]
        group_mean = sum(group) / G
        group_std = _sample_std(group)

        # Chọn std để kiểm tra điều kiện zero-std (ngưỡng <= 1e-8 theo log TRL)
        check_std = batch_std if scale == "batch" else group_std
        if check_std <= 1e-8:
            zero_std_groups += 1

        # Xác định mẫu số chuẩn hóa theo từng chế độ scale
        if scale == "group":
            denom = group_std + eps_val
        elif scale == "batch":
            denom = batch_std + eps_val
        else:  # scale == "none"
            denom = 1.0

        # Tránh chia cho 0 khi std == 0 và eps == 0
        if denom == 0.0:
            advantages.extend([0.0] * G)
        else:
            advantages.extend((r - group_mean) / denom for r in group)

    # 4. Trả về danh sách advantage và tỷ lệ nhóm có zero-std
    return (advantages, float(zero_std_groups / num_groups))


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    # 1. Kiểm tra miền của ratio, adv, eps_low và eps_high (từ chối bool và NaN/Inf)
    ratio_val = _validate_finite_number(ratio, "ratio")
    if ratio_val < 0.0:
        raise ValueError("ratio phải không âm")

    adv_val = _validate_finite_number(adv, "adv")

    eps_low_val = _validate_finite_number(eps_low, "eps_low")
    if eps_low_val < 0.0:
        raise ValueError("eps_low phải không âm")

    if eps_high is None:
        eps_high_val = eps_low_val
    else:
        eps_high_val = _validate_finite_number(eps_high, "eps_high")
        if eps_high_val < 0.0:
            raise ValueError("eps_high phải không âm")

    # 2. Cắt (clamp) tỷ lệ xác suất ratio vào đoạn bất đối xứng [1 - eps_low, 1 + eps_high]
    lower_bound = 1.0 - eps_low_val
    upper_bound = 1.0 + eps_high_val
    clipped_ratio = min(max(ratio_val, lower_bound), upper_bound)

    # 3. Tính mục tiêu bi quan (pessimistic surrogate objective) và đổi dấu thành loss
    unclipped_obj = ratio_val * adv_val
    clipped_obj = clipped_ratio * adv_val
    loss = -min(unclipped_obj, clipped_obj)

    # Chuẩn hóa -0.0 thành 0.0 nếu adv == 0
    return 0.0 if loss == 0.0 else float(loss)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    # 1. Kiểm tra loss_type và cấu trúc 2 chiều của per_token và mask
    if not isinstance(loss_type, str) or loss_type not in _VALID_LOSS_TYPES:
        raise ValueError("loss_type phải là 'grpo' hoặc 'dapo'")

    if not isinstance(per_token, list) or not isinstance(mask, list):
        raise ValueError("per_token và mask phải là list")

    if len(per_token) != len(mask):
        raise ValueError("per_token và mask phải có cùng số hàng (batch size)")

    seq_means: list[float] = []
    total_kept_loss = 0.0
    total_kept_tokens = 0

    # 2. Duyệt từng cặp (chuỗi token loss, chuỗi mask) trong batch
    for row_losses, row_mask in zip(per_token, mask):
        if not isinstance(row_losses, list) or not isinstance(row_mask, list):
            raise ValueError("Mỗi phần tử của per_token và mask phải là một list")

        if len(row_losses) != len(row_mask):
            raise ValueError("Từng hàng của per_token và mask phải có cùng độ dài")

        seq_kept_loss = 0.0
        seq_kept_count = 0

        for token_loss, m in zip(row_losses, row_mask):
            loss_val = _validate_finite_number(token_loss, "token_loss")
            # mask bắt buộc phải là số nguyên 0 hoặc 1 (từ chối bool và float)
            if isinstance(m, bool) or not isinstance(m, int) or m not in (0, 1):
                raise ValueError("Phần tử trong mask phải là int 0 hoặc 1")

            if m == 1:
                seq_kept_loss += loss_val
                seq_kept_count += 1

        # Với GRPO: completion rỗng hoặc toàn mask 0 có loss trung bình là 0.0
        seq_means.append(seq_kept_loss / seq_kept_count if seq_kept_count > 0 else 0.0)
        total_kept_loss += seq_kept_loss
        total_kept_tokens += seq_kept_count

    if not per_token:
        return 0.0

    # 3. Gộp loss theo chiến lược GRPO (sequence-level mean) hoặc DAPO (token-level mean)
    if loss_type == "grpo":
        return float(sum(seq_means) / len(seq_means))

    # loss_type == "dapo"
    if total_kept_tokens == 0:
        return 0.0
    return float(total_kept_loss / total_kept_tokens)