"""Bonus S3: verifier cho đầu ra JSON dạng {"net_quantity": <số nguyên>}.

Hợp đồng: toàn bộ completion là một JSON object có đúng một khóa net_quantity,
giá trị là số nguyên JSON (không nhận bool, số thực, chuỗi, null). Khóa trùng,
văn bản thừa quanh JSON và completion bị cắt đều nhận 0 điểm.
"""

import json


def _unique_keys(pairs):
    # json.loads mặc định giữ giá trị cuối khi trùng khóa, nên phải tự chặn.
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("Khóa JSON bị trùng")
    return dict(pairs)


def parse_net_quantity(text) -> int | None:
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text, object_pairs_hook=_unique_keys)
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict) or set(value) != {"net_quantity"}:
        return None
    quantity = value["net_quantity"]
    # type() thay cho isinstance() vì bool là lớp con của int.
    return quantity if type(quantity) is int else None


def verify_json(text, answer: str, truncated: bool = False) -> float:
    if truncated is not False:
        return 0.0
    quantity = parse_net_quantity(text)
    return float(quantity is not None and str(quantity) == answer)
