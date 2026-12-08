"""Build default GRPO and DAPO trainer configuration."""

import copy
import json
from pathlib import Path


_VALID_PROFILES = frozenset({"grpo", "dapo"})

# Cấu hình đặc trưng phân biệt giữa hai thuật toán GRPO và DAPO cho TRL 1.19.0:
# - GRPO: gộp loss theo từng completion ('grpo'), clip đối xứng [0.8, 1.2],
#         giữ cả completion bị cắt ngắn trong tính toán loss.
# - DAPO: gộp loss trên toàn bộ token ('dapo'), Clip-Higher bất đối xứng [0.8, 1.28]
#         để tránh sụp đổ entropy, và loại completion bị cắt ngắn khỏi loss (Overlong Filtering).
_PROFILE_SPECIFIC_CONFIG: dict[str, dict[str, object]] = {
    "grpo": {
        "loss_type": "grpo",
        "epsilon": 0.2,
        "epsilon_high": 0.2,
        "mask_truncated_completions": False,
    },
    "dapo": {
        "loss_type": "dapo",
        "epsilon": 0.2,
        "epsilon_high": 0.28,
        "mask_truncated_completions": True,
    },
}

# Danh sách tên callback trong rlvr/rewards.py theo đúng thứ tự khai báo trong tệp đó
_REWARD_CALLBACKS: dict[str, tuple[str, ...]] = {
    "grpo": ("correctness_reward", "format_reward"),
    "dapo": ("correctness_reward", "format_reward", "overlong_penalty"),
}


def _load_common_profile_fields() -> dict[str, object]:
    """Đọc các khóa hạ tầng chung từ tests/fixtures/cp3/profile_fields.json."""
    here = Path(__file__).resolve().parent
    candidate_paths = (
        here.parent / "tests" / "fixtures" / "cp3" / "profile_fields.json",
        here / "tests" / "fixtures" / "cp3" / "profile_fields.json",
        Path.cwd() / "tests" / "fixtures" / "cp3" / "profile_fields.json",
    )

    fixture_path = next((path for path in candidate_paths if path.is_file()), None)
    if fixture_path is None:
        raise FileNotFoundError("Không tìm thấy tệp tests/fixtures/cp3/profile_fields.json")

    with fixture_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("profile_fields.json phải chứa một JSON object ở cấp cao nhất")

    return copy.deepcopy(data)


def build_profile(name: str, out_dir: str, seed: int = 22) -> dict:
    """Trả dict mới chứa đúng kwargs GRPOConfig, xem slide 80–81.

    name là grpo hoặc dapo, out_dir là str khác rỗng và seed là int
    không âm (không nhận bool). Ngoài miền gây ValueError. Gán output_dir
    và seed theo đối số.

    Khóa hạ tầng chung (batch, sinh, optimizer, logging, template) lấy đúng
    tên và giá trị trong tests/fixtures/cp3/profile_fields.json; giữ
    fp16=False, bf16=False vì runner đặt precision và reward_weights sau.
    Batch sinh mỗi bước phải chia hết cho num_generations.

    Phần bạn tự quyết, mỗi profile đều phải có đủ bốn khóa:
      loss_type                   cách gộp loss của profile, dùng giá trị TRL
                                  khớp với aggregate_loss ở CP2
      epsilon, epsilon_high       cận clip dưới và trên; GRPO clip đối xứng,
                                  DAPO dùng Clip-Higher (slide 61 và bài báo DAPO)
      mask_truncated_completions  bool; DAPO loại completion bị cắt khỏi loss
    Tên trường theo GRPOConfig của TRL 1.19.0.
    """
    # 1. Kiểm tra chặt kiểu dữ liệu và miền giá trị của name, out_dir và seed
    if not isinstance(name, str) or name not in _VALID_PROFILES:
        raise ValueError("name phải là 'grpo' hoặc 'dapo'")

    if not isinstance(out_dir, str) or len(out_dir.strip()) == 0:
        raise ValueError("out_dir phải là chuỗi str khác rỗng")

    # Từ chối bool vì trong Python isinstance(True, int) == True
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed phải là số nguyên không âm (không phải bool)")

    # 2. Nạp bản sao mới các khóa hạ tầng chung từ fixture
    config = _load_common_profile_fields()

    # Kiểm tra ràng buộc batch sinh mỗi bước chia hết cho num_generations
    num_generations = config.get("num_generations")
    if isinstance(num_generations, int) and num_generations > 0:
        gen_batch_size = config.get("generation_batch_size")
        if gen_batch_size is None:
            per_device_bs = config.get("per_device_train_batch_size")
            steps = config.get("steps_per_generation") or config.get("gradient_accumulation_steps", 1)
            if isinstance(per_device_bs, int) and isinstance(steps, int):
                gen_batch_size = per_device_bs * steps
        if isinstance(gen_batch_size, int) and gen_batch_size % num_generations != 0:
            raise ValueError("Batch sinh mỗi bước phải chia hết cho num_generations")

    # 3. Gán thư mục xuất, hạt giống ngẫu nhiên và tắt cờ precision mặc định để runner tự cấu hình
    config["output_dir"] = out_dir
    config["seed"] = seed
    config["fp16"] = False
    config["bf16"] = False

    # 4. Cập nhật 4 siêu tham số đặc trưng của profile ('grpo' hoặc 'dapo')
    config.update(_PROFILE_SPECIFIC_CONFIG[name])

    return config


def reward_setup(name: str) -> tuple[list[str], list[float]]:
    """Trả hai list mới gồm tên callback và trọng số, xem slide 64 và 79–81.

    name là grpo hoặc dapo, ngoài miền gây ValueError. Tên callback là tên
    hàm trong rlvr/rewards.py, xếp theo thứ tự khai báo trong tệp đó. GRPO
    chỉ dùng reward kiểm chứng và định dạng; DAPO thêm reward định hình độ
    dài. Trọng số là float, cùng chỉ số với callback, và mọi callback có
    trọng số bằng nhau, 1.0.
    """
    # 1. Kiểm tra tên profile hợp lệ
    if not isinstance(name, str) or name not in _VALID_PROFILES:
        raise ValueError("name phải là 'grpo' hoặc 'dapo'")

    # 2. Tạo danh sách mới tên các hàm reward theo đúng thứ tự khai báo trong rlvr/rewards.py
    names = list(_REWARD_CALLBACKS[name])

    # 3. Gán trọng số 1.0 (float) đồng đều cho tất cả callback được chọn
    weights = [1.0] * len(names)

    return names, weights