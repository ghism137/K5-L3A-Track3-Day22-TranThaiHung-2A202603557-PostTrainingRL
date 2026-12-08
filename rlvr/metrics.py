"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_name(value) -> bool:
    return isinstance(value, str) and value != ""


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not all(_is_int(v) for v in (n, c, k)) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Cần số nguyên với 1 <= k <= n và 0 <= c <= n")
    # math.comb trả 0 khi n - c < k, nên khi đó kết quả tự bằng 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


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
    if not all(isinstance(d, dict) for d in (a, b, families)):
        raise ValueError("a, b, families phải là dict")
    if not a or not (a.keys() == b.keys() == families.keys()):
        raise ValueError("Ba dict phải có cùng tập ID, ít nhất một ID")
    if not all(_is_name(i) and _is_name(families[i]) for i in a):
        raise ValueError("ID và tên họ phải là str khác rỗng")
    for value in (*a.values(), *b.values()):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("a và b phải chứa số hữu hạn")
    if not _is_int(iters) or iters < 1 or not _is_int(seed):
        raise ValueError("iters phải là int dương, seed phải là int")

    # Gom delta theo họ; duyệt ID tăng dần để kết quả không phụ thuộc thứ tự dict
    groups = defaultdict(list)
    for task_id in sorted(a):
        groups[families[task_id]].append(a[task_id] - b[task_id])
    strata = [groups[name] for name in sorted(groups)]

    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        drawn = [deltas[rng.randrange(len(deltas))] for deltas in strata for _ in deltas]
        means.append(math.fsum(drawn) / len(drawn))
    means.sort()

    # Phân vị nearest-rank, không nội suy
    lo, hi = (means[math.ceil(p * iters) - 1] for p in (0.025, 0.975))
    point = math.fsum(d for deltas in strata for d in deltas) / len(a)
    return point, lo, hi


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
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    if not isinstance(k_list, (list, tuple)) or not all(_is_int(k) and k >= 1 for k in k_list)             or len(set(k_list)) != len(k_list):
        raise ValueError("k_list phải là dãy int dương không trùng")

    pairs = defaultdict(list)  # (checkpoint, id) -> các dòng
    for row in rows:
        _check_row(row)
        pairs[row["checkpoint"], row["id"]].append(row)

    for group in pairs.values():
        if len({row["family"] for row in group}) != 1:
            raise ValueError("Mỗi cặp checkpoint và id chỉ thuộc một họ")
        if len({row["sample_idx"] for row in group}) != len(group):
            raise ValueError("sample_idx bị trùng trong một cặp checkpoint và id")
        greedy = sum(row["greedy"] for row in group)
        sampled = len(group) - greedy
        if greedy != 1 or sampled < 1 or any(k > sampled for k in k_list):
            raise ValueError("Mỗi cặp cần đúng một greedy và đủ mẫu thường cho k_list")

    result = {}
    for checkpoint in sorted({key[0] for key in pairs}):
        groups = [group for key, group in sorted(pairs.items()) if key[0] == checkpoint]
        by_family = defaultdict(list)
        for group in groups:
            by_family[group[0]["family"]].append(group)
        result[checkpoint] = _scores(groups, k_list) | {
            "by_family": {name: _scores(by_family[name], k_list) for name in sorted(by_family)}
        }
    return result


def _check_row(row) -> None:
    """Kiểm schema và miền của một dòng completion đã chấm."""
    try:
        valid = (
            all(_is_name(row[key]) for key in ("checkpoint", "family", "id"))
            and all(isinstance(row[key], bool) for key in ("greedy", "formatted", "truncated"))
            and all(_is_int(row[key]) and row[key] >= 0 for key in ("sample_idx", "length", "correct"))
            and row["correct"] <= 1
        )
    except (KeyError, TypeError) as error:
        raise ValueError("Dòng thiếu trường hoặc không phải dict") from error
    if not valid:
        raise ValueError("Dòng có giá trị sai kiểu hoặc ngoài miền")


def _scores(groups: list[list[dict]], k_list) -> dict:
    """Tính các chỉ số trên một tập bài; mỗi phần tử của groups là các dòng của một ID."""
    rows = [row for group in groups for row in group]
    scores = {}
    for k in k_list:
        values = []
        for group in groups:
            sampled = [row["correct"] for row in group if not row["greedy"]]
            values.append(pass_at_k(len(sampled), sum(sampled), k))
        scores[f"pass_at_{k}"] = math.fsum(values) / len(values)
    greedy = [row["correct"] for row in rows if row["greedy"]]
    scores["greedy_accuracy"] = sum(greedy) / len(greedy)
    scores["format_rate"] = sum(row["formatted"] for row in rows) / len(rows)
    scores["truncation_rate"] = sum(row["truncated"] for row in rows) / len(rows)
    scores["mean_length"] = sum(row["length"] for row in rows) / len(rows)
    return scores
