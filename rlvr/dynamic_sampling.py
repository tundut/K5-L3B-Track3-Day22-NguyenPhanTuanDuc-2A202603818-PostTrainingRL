"""Online Dynamic Sampling of DAPO as a pure-Python batch planner.

`gpu/dynamic_sampling.py` gọi đúng lớp này bên trong GRPOTrainer: mỗi vòng sinh, trainer đưa
reward từng nhóm vào `offer`, hỏi `done` để biết có cần sinh thêm prompt mới không, rồi lấy
`take` để ghép batch huấn luyện. Lớp không biết gì về tensor hay model, nên chấm được trên CPU.
"""

import math


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_real(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def is_signal_group(rewards: list[float], tol: float = 1e-6) -> bool:
    """Trả True nếu nhóm có tín hiệu học (signal group), xem slide 57 và 62.

    rewards là list số hữu hạn, dài ít nhất 2; tol hữu hạn và không âm.
    Không nhận bool. Ngoài miền gây ValueError. Nhóm có tín hiệu khi
    max(rewards) - min(rewards) > tol, tức advantage theo nhóm không
    đồng loạt bằng 0. Ví dụ [1, 0, 0, 1] cho True, [1, 1, 1, 1] cho False.
    """
    if not isinstance(rewards, list) or len(rewards) < 2:
        raise ValueError("rewards must be a list of at least 2 finite numbers")
    if not all(_is_finite_real(r) for r in rewards):
        raise ValueError("rewards must contain only finite real numbers")
    if not _is_finite_real(tol) or tol < 0.0:
        raise ValueError("tol must be a finite non-negative number")
    return float(max(rewards) - min(rewards)) > float(tol)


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
        if not _is_strict_int(need) or need < 1:
            raise ValueError("need must be a positive int")
        if not _is_strict_int(max_rounds) or max_rounds < 1:
            raise ValueError("max_rounds must be a positive int")
        if not _is_finite_real(tol) or tol < 0.0:
            raise ValueError("tol must be a finite non-negative number")
        self.need = need
        self._max_rounds = max_rounds
        self._tol = float(tol)
        self.rounds = 0
        self.groups_generated = 0
        self._kept: list[int] = []
        self._spare: list[int] = []

    def offer(self, group_rewards: list[list[float]]) -> list[int]:
        """Nhận reward của các nhóm trong một vòng, trả chỉ số toàn cục của nhóm được giữ.

        Chỉ số toàn cục đánh liên tiếp qua các vòng: vòng đầu 0..k-1, vòng sau tiếp
        từ k. Nhóm có tín hiệu được giữ theo thứ tự đến cho tới khi đủ need; nhóm
        zero-std được nhớ làm dự phòng. Gọi sau khi `done()` đã True gây
        RuntimeError. Danh sách rỗng là một vòng hợp lệ không có nhóm nào.
        """
        if self.done():
            raise RuntimeError("Cannot call offer() after DynamicSampler is done")
        if not isinstance(group_rewards, list):
            raise ValueError("group_rewards must be a list of reward lists")

        signals = [is_signal_group(group, self._tol) for group in group_rewards]
        base_idx = self.groups_generated
        kept_this_round: list[int] = []
        for offset, is_sig in enumerate(signals):
            global_idx = base_idx + offset
            if is_sig:
                if len(self._kept) < self.need:
                    self._kept.append(global_idx)
                    kept_this_round.append(global_idx)
            else:
                self._spare.append(global_idx)

        self.rounds += 1
        self.groups_generated += len(group_rewards)
        return kept_this_round

    def done(self) -> bool:
        """True khi đã giữ đủ need nhóm có tín hiệu hoặc đã dùng hết max_rounds vòng."""
        return len(self._kept) >= self.need or self.rounds >= self._max_rounds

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
        if not self.done():
            raise RuntimeError("Cannot call take() before DynamicSampler is done")
        filled = list(self._spare[: self.missing()])
        kept = list(self._kept)
        return {
            "kept": kept,
            "filled": filled,
            "rounds": self.rounds,
            "groups_generated": self.groups_generated,
            "need": self.need,
            "signal_rate": len(kept) / self.need,
        }
