"""Build default GRPO and DAPO trainer configuration."""

import copy

_SHARED_PROFILE_FIELDS = {
    "beta": 0.0,
    "chat_template_kwargs": {"enable_thinking": False},
    "gradient_accumulation_steps": 4,
    "gradient_checkpointing": True,
    "importance_sampling_level": "token",
    "learning_rate": 2e-05,
    "logging_steps": 1,
    "max_completion_length": 128,
    "max_steps": 60,
    "num_generations": 8,
    "num_iterations": 2,
    "optim": "adamw_torch",
    "per_device_train_batch_size": 8,
    "remove_unused_columns": False,
    "report_to": "none",
    "scale_rewards": "group",
    "temperature": 0.8,
    "top_k": 0,
    "top_p": 1.0,
    "use_vllm": False,
}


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
    if name not in ("grpo", "dapo"):
        raise ValueError(f"Unsupported profile name: {name!r}")
    if not isinstance(out_dir, str) or not out_dir.strip():
        raise ValueError("out_dir must be a non-empty str")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative int")

    config = copy.deepcopy(_SHARED_PROFILE_FIELDS)
    config["output_dir"] = out_dir
    config["seed"] = seed
    config["fp16"] = False
    config["bf16"] = False

    if name == "grpo":
        config["loss_type"] = "grpo"
        config["epsilon"] = 0.2
        config["epsilon_high"] = 0.2
        config["mask_truncated_completions"] = False
    else:
        config["loss_type"] = "dapo"
        config["epsilon"] = 0.2
        config["epsilon_high"] = 0.28
        config["mask_truncated_completions"] = True

    return config


def reward_setup(name: str) -> tuple[list[str], list[float]]:
    """Trả hai list mới gồm tên callback và trọng số, xem slide 64 và 79–81.

    name là grpo hoặc dapo, ngoài miền gây ValueError. Tên callback là tên
    hàm trong rlvr/rewards.py, xếp theo thứ tự khai báo trong tệp đó. GRPO
    chỉ dùng reward kiểm chứng và định dạng; DAPO thêm reward định hình độ
    dài. Trọng số là float, cùng chỉ số với callback, và mọi callback có
    trọng số bằng nhau, 1.0.
    """
    if name == "grpo":
        names = ["correctness_reward", "format_reward"]
    elif name == "dapo":
        names = ["correctness_reward", "format_reward", "overlong_penalty"]
    else:
        raise ValueError(f"Unsupported profile name: {name!r}")
    return names, [1.0] * len(names)
