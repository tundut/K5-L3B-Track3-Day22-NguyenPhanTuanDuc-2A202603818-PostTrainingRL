"""Conversational reward callbacks for TRL."""

from rlvr.verifiers import parse_final_line, verify_final_line


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _extract_content(completion) -> str:
    if not isinstance(completion, list) or len(completion) != 1:
        raise ValueError("Each completion must be a single-message list")
    msg = completion[0]
    if not isinstance(msg, dict) or not isinstance(msg.get("content"), str):
        raise ValueError("Completion message must be a dict with str content")
    return msg["content"]


def _validate_token_ids(ids) -> list[int]:
    if not isinstance(ids, list):
        raise ValueError("Each completion_ids entry must be a list")
    for tok in ids:
        if not _is_strict_int(tok) or tok < 0:
            raise ValueError("Each token ID must be a non-negative int")
    return ids


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79.

    completions là list completion hội thoại, mỗi phần tử là list một
    message có content kiểu str. Role có thể vắng. answer là list chuỗi
    đáp án C0 và completion_ids là list các list token ID. Ghép ba list
    với độ dài bằng nhau, lệch độ dài gây ValueError. args tùy chọn
    trong kwargs gồm max_len (mặc định 128), eos_token_id (mặc định None)
    và eos_token_ids (list EOS hoặc None). Hợp các EOS đã cung cấp.
    Nếu thiếu mọi EOS, coi như chưa gặp EOS. Dùng cùng miền token và
    giới hạn như is_truncated. Dữ liệu cấu trúc completion/token sai
    gây ValueError. Bỏ qua kwargs dư. Batch rỗng trả [].
    Ví dụ [[{'content': 'Đáp số: 12'}]], ['12'], [[4, 1]] với EOS 1
    và max_len=2 trả [1.0].
    """
    if not isinstance(completions, list) or not isinstance(answer, list) or not isinstance(completion_ids, list):
        raise ValueError("completions, answer, and completion_ids must be lists")
    if not (len(completions) == len(answer) == len(completion_ids)):
        raise ValueError("completions, answer, and completion_ids must have equal length")

    max_len = kwargs.get("max_len", 128)
    if not _is_strict_int(max_len) or max_len < 1:
        raise ValueError("max_len must be a positive int")

    eos_set: set[int] = set()
    eos_token_id = kwargs.get("eos_token_id", None)
    if eos_token_id is not None:
        if not _is_strict_int(eos_token_id) or eos_token_id < 0:
            raise ValueError("eos_token_id must be a non-negative int or None")
        eos_set.add(eos_token_id)

    eos_token_ids = kwargs.get("eos_token_ids", None)
    if eos_token_ids is not None:
        if not isinstance(eos_token_ids, list):
            raise ValueError("eos_token_ids must be a list of non-negative ints or None")
        for tok in eos_token_ids:
            if not _is_strict_int(tok) or tok < 0:
                raise ValueError("Each entry in eos_token_ids must be a non-negative int")
            eos_set.add(tok)

    scores: list[float] = []
    for comp, ans, ids in zip(completions, answer, completion_ids):
        text = _extract_content(comp)
        valid_ids = _validate_token_ids(ids)
        truncated = len(valid_ids) >= max_len and not any(tok in eos_set for tok in valid_ids)
        scores.append(float(verify_final_line(text, ans, truncated)))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    if not isinstance(completions, list):
        raise ValueError("completions must be a list")
    scores: list[float] = []
    for comp in completions:
        text = _extract_content(comp)
        scores.append(0.1 if parse_final_line(text) is not None else 0.0)
    return scores


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    if not _is_strict_int(max_len) or not _is_strict_int(cache) or not (1 <= cache <= max_len):
        raise ValueError("max_len and cache must be ints with 1 <= cache <= max_len")
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids must be a list of token ID lists")

    start = max_len - cache
    penalties: list[float] = []
    for ids in completion_ids:
        valid_ids = _validate_token_ids(ids)
        length = len(valid_ids)
        if length <= start:
            penalties.append(0.0)
        elif length >= max_len:
            penalties.append(-1.0)
        else:
            penalties.append(float((start - length) / cache))
    return penalties
