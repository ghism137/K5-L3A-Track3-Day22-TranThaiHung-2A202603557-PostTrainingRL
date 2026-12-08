"""Split tasks and calibrate offline group sampling."""

import ast
from collections import defaultdict, deque
import copy
import json
import math

from rlvr.prompting import prompt_hash


# Tập ký tự ASCII hợp lệ trong biểu thức số học của expr_fingerprint
_ALLOWED_EXPR_CHARS = frozenset("0123456789+-*() \t\n\r\x0b\x0c")
# Thứ tự ưu tiên split khi hai dòng bị trùng id trong build_splits
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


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
    # 1. Kiểm tra kiểu dữ liệu đầu vào: bắt buộc phải là str
    if not isinstance(expr, str):
        raise TypeError("expr phải là chuỗi (str)")

    # 2. Loại bỏ ký tự ngoài miền cho phép (chữ cái, hex 0x..., dấu gạch dưới 1_000, ký tự Unicode...)
    if not expr or any(ch not in _ALLOWED_EXPR_CHARS for ch in expr):
        raise ValueError("Biểu thức rỗng hoặc chứa ký tự không hợp lệ")

    # Cắt khoảng trắng đầu/cuối để tránh IndentationError khi gọi ast.parse
    stripped = expr.strip()
    if not stripped:
        raise ValueError("Biểu thức chỉ chứa khoảng trắng")

    try:
        tree = ast.parse(stripped, mode="eval")
    except SyntaxError as exc:
        raise ValueError("Biểu thức sai cú pháp") from exc

    def _canonical(node: ast.AST) -> str:
        # Trường hợp 1: Hằng số nguyên dương hoặc 0
        if isinstance(node, ast.Constant):
            # Loại trừ bool vì trong Python isinstance(True, int) == True
            if type(node.value) is not int:
                raise ValueError("Literal phải là số nguyên")
            return str(int(node.value))

        # Trường hợp 2: Dấu âm một ngôi liền trước literal số nguyên (ví dụ: -5)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            if not isinstance(node.operand, ast.Constant) or type(node.operand.value) is not int:
                raise ValueError("Dấu âm chỉ được đặt trước literal số nguyên")
            # Kiểm tra dấu '-' nằm liền kề ngay trước chữ số (không cách khoảng trắng hay ngoặc)
            if (
                node.lineno != node.operand.lineno
                or node.operand.col_offset != node.col_offset + 1
            ):
                raise ValueError("Dấu âm phải đứng liền trước literal số nguyên")
            return str(-int(node.operand.value))

        # Trường hợp 3: Phép toán nhị phân +, -, *
        if isinstance(node, ast.BinOp):
            left = _canonical(node.left)
            right = _canonical(node.right)

            if isinstance(node.op, ast.Add):
                # Phép cộng có tính giao hoán -> sắp xếp theo thứ tự từ điển
                a, b = sorted((left, right))
                return f"({a}+{b})"

            if isinstance(node.op, ast.Mult):
                # Phép nhân có tính giao hoán -> sắp xếp theo thứ tự từ điển
                a, b = sorted((left, right))
                return f"({a}*{b})"

            if isinstance(node.op, ast.Sub):
                # Phép trừ không giao hoán -> giữ nguyên thứ tự trái - phải
                return f"({left}-{right})"

            raise ValueError("Toán tử nhị phân ngoài miền (chỉ hỗ trợ +, -, *)")

        # Mọi cấu trúc AST khác (UnaryAdd, phép chia, hàm, biến...) đều bị từ chối
        raise ValueError("Cấu trúc biểu thức không được hỗ trợ")

    return _canonical(tree.body)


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
    if not isinstance(rows, list) or not isinstance(heldout_families, (tuple, list, set, frozenset)):
        raise ValueError("rows phải là list và heldout_families phải là collection các chuỗi")

    # Kiểm tra các tên họ trong heldout_families đều là str khác rỗng
    heldout_set: set[str] = set()
    for fam in heldout_families:
        if not isinstance(fam, str) or len(fam) == 0:
            raise ValueError("Tên họ trong heldout_families phải là str khác rỗng")
        heldout_set.add(fam)

    required_keys = {"id", "family", "expr", "prompt", "split"}
    # Lưu tuple (row_gốc, prompt_sha256, expr_fp) sau khi đã validate toàn bộ rows
    validated_items: list[tuple[dict, str, str]] = []

    for row in rows:
        if not isinstance(row, dict) or not required_keys.issubset(row.keys()):
            raise ValueError("Mỗi dòng phải là dict và đủ các trường: id, family, expr, prompt, split")

        row_id = row["id"]
        family = row["family"]
        expr = row["expr"]
        prompt = row["prompt"]
        split = row["split"]

        # Kiểm tra id và family là str khác rỗng
        if not isinstance(row_id, str) or len(row_id) == 0:
            raise ValueError("Trường id phải là str khác rỗng")
        if not isinstance(family, str) or len(family) == 0:
            raise ValueError("Trường family phải là str khác rỗng")

        # Kiểm tra split hợp lệ và khớp quy tắc họ heldout
        if not isinstance(split, str) or split not in _SPLIT_PRIORITY:
            raise ValueError("Trường split phải thuộc {'train_pool', 'dev', 'heldout'}")
        if family not in heldout_set and split == "heldout":
            raise ValueError("Họ không nằm trong heldout_families thì không được có split='heldout'")

        # Kiểm tra expr và tính fingerprint (sẽ ném ValueError nếu biểu thức lỗi)
        if not isinstance(expr, str):
            raise ValueError("Trường expr phải là chuỗi")
        fp = expr_fingerprint(expr)

        # Kiểm tra prompt là danh sách các message dict và tính SHA-256 hash
        if not isinstance(prompt, list) or len(prompt) == 0 or not all(isinstance(m, dict) for m in prompt):
            raise ValueError("Trường prompt phải là danh sách message không rỗng")
        try:
            p_hash = prompt_hash(prompt)
        except Exception as exc:
            raise ValueError("Không thể băm trường prompt") from exc

        validated_items.append((row, p_hash, fp))

    # Sắp xếp trước khi lọc trùng:
    # 1. id tăng dần
    # 2. Với cùng id: ưu tiên heldout (0) -> dev (1) -> train_pool (2)
    # 3. Nếu vẫn hòa: sắp tăng theo chuỗi JSON chuẩn của cả dòng
    validated_items.sort(
        key=lambda item: (
            item[0]["id"],
            _SPLIT_PRIORITY[item[0]["split"]],
            json.dumps(item[0], ensure_ascii=False, sort_keys=True),
        )
    )

    seen_ids: set[str] = set()
    seen_prompt_hashes: set[str] = set()
    seen_fingerprints: set[str] = set()

    # Khởi tạo dict kết quả đúng thứ tự 3 khóa theo yêu cầu
    result: dict[str, list[dict]] = {
        "train_pool": [],
        "dev": [],
        "heldout": [],
    }

    for row, p_hash, fp in validated_items:
        row_id = row["id"]
        # Bỏ qua nếu trùng id, trùng prompt hash hoặc trùng fingerprint ở bất kỳ split nào
        if row_id in seen_ids or p_hash in seen_prompt_hashes or fp in seen_fingerprints:
            continue

        seen_ids.add(row_id)
        seen_prompt_hashes.add(p_hash)
        seen_fingerprints.add(fp)

        # Họ thuộc heldout_families luôn đưa vào nhóm heldout; ngược lại dùng split gốc
        target_split = "heldout" if row["family"] in heldout_set else row["split"]
        # Deepcopy để đảm bảo giữ nguyên mọi trường gốc và không làm biến đổi rows đầu vào
        result[target_split].append(copy.deepcopy(row))

    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Từ chối bool vì bool kế thừa int trong Python
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        raise ValueError("p phải là số thực (không phải bool)")
    p_val = float(p)
    if not math.isfinite(p_val) or p_val < 0.0 or p_val > 1.0:
        raise ValueError("p phải là số hữu hạn nằm trong đoạn [0, 1]")

    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là số nguyên (không phải bool) lớn hơn hoặc bằng 1")

    # Trường hợp biên: chắc chắn 100% cả nhóm đồng nhất reward
    if G == 1 or p_val == 0.0 or p_val == 1.0:
        return 1.0

    # P(toàn đúng) + P(toàn sai) = p^G + (1 - p)^G
    return float((p_val ** G) + ((1.0 - p_val) ** G))


def _validate_passrates_rows(passrates: list[dict]) -> dict[str, dict]:
    """Kiểm tra cấu trúc và tính duy nhất của ID trong danh sách passrates.

    Trả về ánh xạ id -> row đã kiểm tra hợp lệ.
    """
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là một list các dict")

    by_id: dict[str, dict] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong passrates phải là dict")

        row_id = row.get("id")
        family = row.get("family")
        c = row.get("c")

        if not isinstance(row_id, str) or len(row_id) == 0:
            raise ValueError("Trường id phải là str khác rỗng")
        if row_id in by_id:
            raise ValueError(f"ID bị lặp trong passrates: {row_id}")

        if not isinstance(family, str) or len(family) == 0:
            raise ValueError("Trường family phải là str khác rỗng")

        # Kiểm tra c là số nguyên trong [0, 8], từ chối bool
        if isinstance(c, bool) or not isinstance(c, int) or not (0 <= c <= 8):
            raise ValueError("Trường c phải là số nguyên trong đoạn [0, 8]")

        # Nếu dòng có trường "n", bắt buộc phải là số nguyên đúng bằng 8
        if "n" in row:
            n_val = row["n"]
            if isinstance(n_val, bool) or type(n_val) is not int or n_val != 8:
                raise ValueError("Trường 'n' của dòng, nếu có, phải là số nguyên bằng 8")

        by_id[row_id] = row

    return by_id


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
    # 1. Kiểm tra tính hợp lệ của các tham số điều khiển
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("n phải là số nguyên không âm (không phải bool)")
    if isinstance(lo, bool) or not isinstance(lo, int):
        raise ValueError("lo phải là số nguyên (không phải bool)")
    if isinstance(hi, bool) or not isinstance(hi, int):
        raise ValueError("hi phải là số nguyên (không phải bool)")
    if not (0 <= lo <= hi <= 8):
        raise ValueError("Yêu cầu 0 <= lo <= hi <= 8")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool")

    # 2. Kiểm tra toàn bộ dữ liệu đầu vào trước khi lọc
    _validate_passrates_rows(passrates)

    # 3. Lọc các mẫu có độ khó nằm trong khoảng [lo, hi]
    eligible = [row for row in passrates if lo <= row["c"] <= hi]
    if len(eligible) < n:
        raise ValueError(f"Số dòng đủ điều kiện ({len(eligible)}) nhỏ hơn n ({n})")

    if n == 0:
        return []

    # Sắp xếp ưu tiên các mẫu có tỷ lệ đỗ gần 50% nhất (c gần 4), hòa thì xếp theo id tăng dần
    eligible.sort(key=lambda r: (abs(r["c"] - 4), r["id"]))

    # 4a. Không cân bằng theo họ: lấy trực tiếp n ID đứng đầu
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    # 4b. Cân bằng theo họ (round-robin): gom ID theo từng family (giữ nguyên thứ tự đã sort)
    queues_by_family: dict[str, deque[str]] = defaultdict(deque)
    for row in eligible:
        queues_by_family[row["family"]].append(row["id"])

    sorted_families = sorted(queues_by_family.keys())
    selected: list[str] = []

    # Duyệt từng vòng qua các họ theo tên tăng dần, lấy 1 ID đầu hàng đợi mỗi họ
    while len(selected) < n:
        for fam in sorted_families:
            if queues_by_family[fam]:
                selected.append(queues_by_family[fam].popleft())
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
    # Kiểm tra G hợp lệ thông qua zero_std_prob
    zero_std_prob(0.5, G)

    # Kiểm tra passrates và lập bảng tra cứu id -> row
    by_id = _validate_passrates_rows(passrates)

    if not isinstance(ids, list):
        raise ValueError("ids phải là một list các chuỗi")

    # Kiểm tra từng ID được yêu cầu: không rỗng, không lặp và phải tồn tại trong passrates
    seen_ids: set[str] = set()
    for req_id in ids:
        if not isinstance(req_id, str) or len(req_id) == 0:
            raise ValueError("Mỗi ID trong ids phải là str khác rỗng")
        if req_id in seen_ids:
            raise ValueError(f"ID bị lặp trong danh sách ids: {req_id}")
        if req_id not in by_id:
            raise ValueError(f"ID không tồn tại trong passrates: {req_id}")
        seen_ids.add(req_id)

    if not ids:
        return 0.0

    # Tính trung bình cộng xác suất zero-std với p = c / 8 cho từng ID
    total_prob = sum(zero_std_prob(by_id[req_id]["c"] / 8.0, G) for req_id in ids)
    return float(total_prob / len(ids))