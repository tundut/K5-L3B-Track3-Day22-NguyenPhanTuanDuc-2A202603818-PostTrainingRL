"""Split tasks and calibrate offline group sampling."""

from collections import deque
import json
import math

from rlvr.prompting import prompt_hash

_ASCII_DIGITS = frozenset("0123456789")
_VALID_SPLITS = frozenset({"train_pool", "dev", "heldout"})
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_real(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _parse_expr_canonical(expr: str) -> str:
    n = len(expr)
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < n and expr[pos].isspace():
            pos += 1

    def parse_add() -> str:
        nonlocal pos
        left = parse_mul()
        while True:
            skip_ws()
            if pos < n and expr[pos] in ("+", "-"):
                op = expr[pos]
                pos += 1
                right = parse_mul()
                if op == "+" and left > right:
                    left, right = right, left
                left = f"({left}{op}{right})"
            else:
                break
        return left

    def parse_mul() -> str:
        nonlocal pos
        left = parse_factor()
        while True:
            skip_ws()
            if pos < n and expr[pos] == "*":
                pos += 1
                right = parse_factor()
                if left > right:
                    left, right = right, left
                left = f"({left}*{right})"
            else:
                break
        return left

    def parse_factor() -> str:
        nonlocal pos
        skip_ws()
        if pos >= n:
            raise ValueError("Unexpected end of expression")
        ch = expr[pos]
        if ch == "(":
            pos += 1
            inner = parse_add()
            skip_ws()
            if pos >= n or expr[pos] != ")":
                raise ValueError("Missing closing parenthesis")
            pos += 1
            return inner
        start = pos
        if ch == "-":
            pos += 1
            if pos >= n or expr[pos] not in _ASCII_DIGITS:
                raise ValueError("Unary minus must immediately precede an ASCII integer literal")
        if pos < n and expr[pos] in _ASCII_DIGITS:
            while pos < n and expr[pos] in _ASCII_DIGITS:
                pos += 1
            return str(int(expr[start:pos]))
        raise ValueError(f"Unexpected character {ch!r} at position {pos}")

    result = parse_add()
    skip_ws()
    if pos != n:
        raise ValueError(f"Unexpected trailing character {expr[pos]!r} at position {pos}")
    return result


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr must be a str")
    return _parse_expr_canonical(expr)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if isinstance(heldout_families, (str, bytes)) or not isinstance(
        heldout_families, (tuple, list, set, frozenset)
    ):
        raise ValueError("heldout_families must be a collection of non-empty strings")
    heldout_set: set[str] = set()
    for fam in heldout_families:
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("heldout_families entries must be non-empty strings")
        heldout_set.add(fam)

    prepared: list[tuple[tuple[str, int, str], dict, str, str, str]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        row_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        raw_split = row.get("split")

        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError("Row id must be a non-empty str")
        if not isinstance(family, str) or not family.strip():
            raise ValueError("Row family must be a non-empty str")
        if not isinstance(expr, str):
            raise ValueError("Row expr must be a str")
        fp = expr_fingerprint(expr)
        if not isinstance(prompt, list) or not all(isinstance(m, dict) for m in prompt):
            raise ValueError("Row prompt must be a list of message dicts")
        if not isinstance(raw_split, str) or raw_split not in _VALID_SPLITS:
            raise ValueError(f"Invalid split: {raw_split!r}")

        if family in heldout_set:
            target_split = "heldout"
        else:
            if raw_split not in ("train_pool", "dev"):
                raise ValueError(f"Non-heldout family {family!r} cannot have split {raw_split!r}")
            target_split = raw_split

        try:
            ph = prompt_hash(prompt)
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValueError("Row is not JSON-serializable") from exc

        sort_key = (row_id, _SPLIT_PRIORITY[target_split], canonical_json)
        prepared.append((sort_key, row, target_split, ph, fp))

    prepared.sort(key=lambda item: item[0])

    splits: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for _, row, target_split, ph, fp in prepared:
        row_id = row["id"]
        if row_id in seen_ids or ph in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(ph)
        seen_fps.add(fp)
        splits[target_split].append(row)

    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if not _is_finite_real(p) or p < 0.0 or p > 1.0:
        raise ValueError("p must be a finite real number in [0, 1]")
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G must be an integer >= 1")
    pf = float(p)
    if G == 1 or pf == 0.0 or pf == 1.0:
        return 1.0
    return float((pf**G) + ((1.0 - pf) ** G))


def _validate_passrates(passrates: list[dict]) -> list[tuple[str, str, int]]:
    if not isinstance(passrates, list):
        raise ValueError("passrates must be a list")
    validated: list[tuple[str, str, int]] = []
    seen_ids: set[str] = set()
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Each passrate row must be a dict")
        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError("Passrate row id must be a non-empty str")
        if row_id in seen_ids:
            raise ValueError(f"Duplicate id in passrates: {row_id!r}")
        if not isinstance(family, str) or not family.strip():
            raise ValueError("Passrate row family must be a non-empty str")
        if not _is_strict_int(c) or c < 0 or c > 8:
            raise ValueError("Passrate row c must be an int in [0, 8]")
        if "n" in row:
            row_n = row["n"]
            if not _is_strict_int(row_n) or row_n != 8:
                raise ValueError("Passrate row n, if present, must be 8")
        seen_ids.add(row_id)
        validated.append((row_id, family, c))
    return validated


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_strict_int(n) or n < 0:
        raise ValueError("n must be a non-negative int")
    if not _is_strict_int(lo) or not _is_strict_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo and hi must be ints with 0 <= lo <= hi <= 8")
    if not isinstance(per_family, bool):
        raise ValueError("per_family must be a bool")

    validated = _validate_passrates(passrates)
    eligible = [item for item in validated if lo <= item[2] <= hi]
    eligible.sort(key=lambda item: (abs(item[2] - 4), item[0]))

    if len(eligible) < n:
        raise ValueError(f"Not enough eligible rows: {len(eligible)} < {n}")
    if n == 0:
        return []
    if not per_family:
        return [item[0] for item in eligible[:n]]

    by_family: dict[str, deque[str]] = {}
    for row_id, family, _ in eligible:
        by_family.setdefault(family, deque()).append(row_id)

    family_names = sorted(by_family)
    selected: list[str] = []
    while len(selected) < n:
        for fam in family_names:
            queue = by_family[fam]
            if queue:
                selected.append(queue.popleft())
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G must be an integer >= 1")
    if not isinstance(ids, list):
        raise ValueError("ids must be a list of strings")

    validated = _validate_passrates(passrates)
    id_to_c = {row_id: c for row_id, _, c in validated}

    seen_query: set[str] = set()
    for row_id in ids:
        if not isinstance(row_id, str) or row_id in seen_query or row_id not in id_to_c:
            raise ValueError(f"Invalid, duplicate, or missing id: {row_id!r}")
        seen_query.add(row_id)

    if not ids:
        return 0.0
    total = sum(zero_std_prob(id_to_c[row_id] / 8.0, G) for row_id in ids)
    return float(total / len(ids))
