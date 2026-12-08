"""Online Dynamic Sampling of DAPO as a pure-Python batch planner.

`gpu/dynamic_sampling.py` gọi đúng lớp này bên trong GRPOTrainer: mỗi vòng sinh, trainer đưa
reward từng nhóm vào `offer`, hỏi `done` để biết có cần sinh thêm prompt mới không, rồi lấy
`take` để ghép batch huấn luyện. Lớp không biết gì về tensor hay model, nên chấm được trên CPU.
"""

import math


def _validate_finite_number(value: object, name: str) -> float:
    """Kiểm tra value là số thực/nguyên hữu hạn (từ chối bool) và ép sang float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} phải là số thực hoặc số nguyên (không phải bool)")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} phải là số hữu hạn (không nhận NaN hoặc Inf)")
    return val


def _validate_positive_int(value: object, name: str) -> int:
    """Kiểm tra value là số nguyên dương >= 1 (từ chối bool)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} phải là số nguyên dương (không phải bool)")
    return value


def is_signal_group(rewards: list[float], tol: float = 1e-6) -> bool:
    """Trả True nếu nhóm có tín hiệu học (signal group), xem slide 57 và 62.

    rewards là list số hữu hạn, dài ít nhất 2; tol hữu hạn và không âm.
    Không nhận bool. Ngoài miền gây ValueError. Nhóm có tín hiệu khi
    max(rewards) - min(rewards) > tol, tức advantage theo nhóm không
    đồng loạt bằng 0. Ví dụ [1, 0, 0, 1] cho True, [1, 1, 1, 1] cho False.
    """
    # 1. Kiểm tra kiểu và miền giá trị của rewards (từ chối bool, NaN/Inf, độ dài < 2)
    if not isinstance(rewards, list) or len(rewards) < 2:
        raise ValueError("rewards phải là một list có ít nhất 2 phần tử")

    validated_rewards = [_validate_finite_number(r, "reward") for r in rewards]

    # Kiểm tra tol là số hữu hạn không âm (từ chối bool)
    tol_val = _validate_finite_number(tol, "tol")
    if tol_val < 0.0:
        raise ValueError("tol phải không âm")

    # 2. Nhóm có tín hiệu học khi biên độ phần thưởng vượt ngưỡng tol
    return (max(validated_rewards) - min(validated_rewards)) > tol_val


class DynamicSampler:
    """Gom nhóm có tín hiệu cho đến khi đủ `need` nhóm hoặc hết `max_rounds` vòng sinh.

    need và max_rounds là int dương (không nhận bool); tol hữu hạn, không âm như ở
    is_signal_group. Ngoài miền gây ValueError.
    Thuộc tính công khai:
      need              số nhóm cần cho một batch huấn luyện
      rounds            số lần `offer` đã được gọi
      groups_generated  tổng số nhóm đã nhận qua mọi vòng
    Một vòng là một lần trainer sinh completion cho một loạt prompt.
    """

    def __init__(self, need: int, max_rounds: int = 3, tol: float = 1e-6):
        # 1. Kiểm tra tham số khởi tạo (từ chối bool và giá trị ngoài miền)
        self.need: int = _validate_positive_int(need, "need")
        self.max_rounds: int = _validate_positive_int(max_rounds, "max_rounds")

        tol_val = _validate_finite_number(tol, "tol")
        if tol_val < 0.0:
            raise ValueError("tol phải không âm")
        self.tol: float = tol_val

        # 2. Khởi tạo bộ đếm vòng sinh và tổng số nhóm đã nhận
        self.rounds: int = 0
        self.groups_generated: int = 0

        # 3. Lưu chỉ số toàn cục của nhóm có tín hiệu (kept) và nhóm zero-std dự phòng (spare)
        self._kept: list[int] = []
        self._spare: list[int] = []

    def offer(self, group_rewards: list[list[float]]) -> list[int]:
        """Nhận reward của các nhóm trong một vòng, trả chỉ số toàn cục của nhóm được giữ.

        Chỉ số toàn cục đánh liên tiếp qua các vòng: vòng đầu 0..k-1, vòng sau tiếp
        từ k. Nhóm có tín hiệu được giữ theo thứ tự đến cho tới khi đủ need; nhóm
        zero-std được nhớ làm dự phòng. Gọi sau khi `done()` đã True gây
        RuntimeError. Danh sách rỗng là một vòng hợp lệ không có nhóm nào.
        """
        # 1. Không cho phép nạp thêm nhóm khi bộ lập lịch đã kết thúc
        if self.done():
            raise RuntimeError("Không thể gọi offer() sau khi done() đã trả về True")

        if not isinstance(group_rewards, list):
            raise ValueError("group_rewards phải là một list các list reward")

        # Kiểm tra trước toàn bộ nhóm trong vòng để tránh làm hỏng trạng thái nếu có lỗi dữ liệu
        signals = [is_signal_group(rewards, self.tol) for rewards in group_rewards]

        # 2. Phân loại từng nhóm theo chỉ số toàn cục liên tiếp qua các vòng
        newly_kept: list[int] = []
        base_idx = self.groups_generated

        for offset, has_signal in enumerate(signals):
            global_idx = base_idx + offset
            if has_signal:
                if len(self._kept) < self.need:
                    self._kept.append(global_idx)
                    newly_kept.append(global_idx)
            else:
                # Nhóm zero-std được lưu lại để bù nếu hết max_rounds mà vẫn thiếu nhóm tín hiệu
                self._spare.append(global_idx)

        # 3. Cập nhật số vòng và tổng số nhóm đã sinh
        self.rounds += 1
        self.groups_generated += len(group_rewards)

        # 4. Trả về danh sách chỉ số toàn cục được giữ mới trong vòng này
        return newly_kept

    def done(self) -> bool:
        """True khi đã giữ đủ need nhóm có tín hiệu hoặc đã dùng hết max_rounds vòng."""
        return len(self._kept) >= self.need or self.rounds >= self.max_rounds

    def missing(self) -> int:
        """Số nhóm có tín hiệu còn thiếu để đủ need (không âm)."""
        return max(0, self.need - len(self._kept))

    def take(self) -> dict:
        """Trả kế hoạch ghép batch, chỉ gọi được khi done() là True (nếu không: RuntimeError).

        Kết quả là dict mới:
          kept     chỉ số toàn cục của tối đa need nhóm có tín hiệu, theo thứ tự đến
          filled   chỉ số nhóm zero-std bù vào cho đủ need, theo thứ tự đến;
                   rỗng khi kept đã đủ. Nếu tổng nhóm đã thấy vẫn chưa đủ need,
                   trả ít hơn need và để trainer báo lỗi.
          rounds, groups_generated, need   như thuộc tính
          signal_rate  len(kept) / need
        Ví dụ need=2, vòng 1 [[1,1],[0,1]], vòng 2 [[0,0],[1,0]] cho kept [1, 3],
        filled [], rounds 2, groups_generated 4.
        """
        # 1. Chỉ được lấy kế hoạch ghép batch sau khi quá trình lấy mẫu động hoàn tất
        if not self.done():
            raise RuntimeError("Chỉ được gọi take() khi done() là True")

        # 2. Lấy các nhóm zero-std từ danh sách dự phòng để bù phần còn thiếu (nếu có)
        deficit = self.need - len(self._kept)
        filled = list(self._spare[:deficit])

        # 3. Trả về bản sao dict kế hoạch mới để tránh tác dụng phụ nếu bên ngoài thay đổi dữ liệu
        return {
            "kept": list(self._kept),
            "filled": filled,
            "rounds": self.rounds,
            "groups_generated": self.groups_generated,
            "need": self.need,
            "signal_rate": float(len(self._kept) / self.need),
        }