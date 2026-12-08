"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_real(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_strict_int(n) and _is_strict_int(c) and _is_strict_int(k)):
        raise ValueError("n, c, and k must be ints (not bool)")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Require 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, and families must be dicts")
    if not a or set(a.keys()) != set(b.keys()) or set(a.keys()) != set(families.keys()):
        raise ValueError("a, b, and families must be non-empty dicts with identical keys")
    if not _is_strict_int(iters) or iters < 1:
        raise ValueError("iters must be a positive int")
    if not _is_strict_int(seed):
        raise ValueError("seed must be an int")

    by_family: dict[str, list[str]] = {}
    for item_id in a:
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError("All IDs must be non-empty strings")
        if not _is_finite_real(a[item_id]) or not _is_finite_real(b[item_id]):
            raise ValueError("Values in a and b must be finite real numbers")
        fam = families[item_id]
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("Family names must be non-empty strings")
        by_family.setdefault(fam, []).append(item_id)

    sorted_fams = sorted(by_family)
    fam_deltas: list[list[float]] = []
    all_deltas: list[float] = []
    for fam in sorted_fams:
        ids_in_fam = sorted(by_family[fam])
        deltas = [float(a[item_id]) - float(b[item_id]) for item_id in ids_in_fam]
        fam_deltas.append(deltas)
        all_deltas.extend(deltas)

    total_n = len(all_deltas)
    point = sum(all_deltas) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for deltas in fam_deltas:
            m = len(deltas)
            for _ in range(m):
                total += deltas[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = min(max(math.ceil(0.025 * iters) - 1, 0), iters - 1)
    hi_idx = min(max(math.ceil(0.975 * iters) - 1, 0), iters - 1)
    return float(point), float(boot_means[lo_idx]), float(boot_means[hi_idx])


def _aggregate_group(group_ids: dict[str, list[dict]], ks: list[int]) -> dict:
    all_rows = [row for rows in group_ids.values() for row in rows]
    greedy_rows = [row for row in all_rows if row["greedy"]]
    result: dict = {}
    for k in ks:
        scores = []
        for rows in group_ids.values():
            sampled = [row for row in rows if not row["greedy"]]
            c = sum(row["correct"] for row in sampled)
            scores.append(pass_at_k(len(sampled), c, k))
        result[f"pass_at_{k}"] = float(sum(scores) / len(scores))
    result["greedy_accuracy"] = float(sum(row["correct"] for row in greedy_rows) / len(greedy_rows))
    result["format_rate"] = float(sum(1 for row in all_rows if row["formatted"]) / len(all_rows))
    result["truncation_rate"] = float(sum(1 for row in all_rows if row["truncated"]) / len(all_rows))
    result["mean_length"] = float(sum(row["length"] for row in all_rows) / len(all_rows))
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if isinstance(k_list, (str, bytes, dict)):
        raise ValueError("k_list must be a sequence of unique positive ints")
    try:
        ks = list(k_list)
    except TypeError as exc:
        raise ValueError("k_list must be iterable") from exc
    if not ks or any(not _is_strict_int(k) or k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("k_list must contain unique positive ints")

    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not rows:
        return {}

    by_cp: dict[str, dict[str, list[dict]]] = {}
    pair_family: dict[tuple[str, str], str] = {}
    pair_sample_idxs: dict[tuple[str, str], set[int]] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        cp = row.get("checkpoint")
        fam = row.get("family")
        item_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not isinstance(cp, str) or not cp.strip():
            raise ValueError("checkpoint must be a non-empty str")
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("family must be a non-empty str")
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError("id must be a non-empty str")
        if not _is_strict_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx must be a non-negative int")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, and truncated must be bool")
        if not _is_strict_int(correct) or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if not _is_strict_int(length) or length < 0:
            raise ValueError("length must be a non-negative int")

        pair = (cp, item_id)
        if pair in pair_family and pair_family[pair] != fam:
            raise ValueError(f"Inconsistent family for {pair}")
        pair_family[pair] = fam

        seen_idxs = pair_sample_idxs.setdefault(pair, set())
        if sample_idx in seen_idxs:
            raise ValueError(f"Duplicate sample_idx {sample_idx} for {pair}")
        seen_idxs.add(sample_idx)

        by_cp.setdefault(cp, {}).setdefault(item_id, []).append(row)

    max_k = max(ks)
    for cp, id_map in by_cp.items():
        for item_id, item_rows in id_map.items():
            greedy_count = sum(1 for r in item_rows if r["greedy"])
            sampled_count = len(item_rows) - greedy_count
            if greedy_count != 1:
                raise ValueError(f"Pair ({cp}, {item_id}) must have exactly 1 greedy row, got {greedy_count}")
            if sampled_count < 1 or max_k > sampled_count:
                raise ValueError(f"Pair ({cp}, {item_id}) has {sampled_count} sampled rows, need >= {max_k}")

    summary: dict = {}
    for cp in sorted(by_cp):
        id_map = by_cp[cp]
        cp_metrics = _aggregate_group(id_map, ks)
        by_fam_ids: dict[str, dict[str, list[dict]]] = {}
        for item_id, item_rows in id_map.items():
            fam = pair_family[(cp, item_id)]
            by_fam_ids.setdefault(fam, {})[item_id] = item_rows
        cp_metrics["by_family"] = {
            fam: _aggregate_group(by_fam_ids[fam], ks) for fam in sorted(by_fam_ids)
        }
        summary[cp] = cp_metrics
    return summary
