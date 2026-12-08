"""Integer and final-line verifiers."""

import re


# Biểu thức chính quy khớp số nguyên ASCII chuẩn theo hợp đồng C0:
# - Là "0", HOẶC
# - Dấu "-" tùy chọn theo sau bởi chữ số đầu [1-9] và các chữ số ASCII [0-9]*
# Dùng \A và \Z để khớp tuyệt đối toàn chuỗi (tránh $ khớp trước ký tự \n cuối chuỗi).
_CANONICAL_INT_RE = re.compile(r"\A(?:0|-?[1-9][0-9]*)\Z")

# Biểu thức chính quy khớp dòng kết quả chuẩn hợp đồng C1:
# - Bắt đầu ngay cột 0 bằng "Đáp số: " (đúng 1 dấu cách ASCII)
# - Theo sau là đúng một số nguyên ASCII chuẩn C0 và kết thúc dòng
_FINAL_LINE_RE = re.compile(r"\AĐáp số: (0|-?[1-9][0-9]*)\Z")


def weak_verifier(text: str, answer: str) -> float:
    numbers = re.findall(r"-?[0-9]+", text)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0


def verify_integer(text: str, answer: str) -> float:
    """Chấm hợp đồng C0, xem slide 70.

    Bỏ whitespace Unicode ở hai đầu text. Chấp nhận đúng một chuỗi
    số nguyên ASCII chuẩn gồm 0 hoặc dấu trừ tùy chọn và chữ số đầu từ
    1 đến 9. Không chấp nhận dấu cộng, số 0 đầu, -0 hoặc whitespace
    bên trong. answer phải là str chuẩn nguyên, không có whitespace.
    So đúng chuỗi chuẩn với answer. Trả float 1.0 nếu đúng, 0.0 nếu
    còn lại, kể cả text/answer không phải str. Ví dụ 012 so với 12 cho 0.0.
    """
    # 1. Cả text và answer đều phải là str; sai kiểu trả về 0.0 (không ném ngoại lệ)
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0

    # 2. Bỏ whitespace Unicode ở hai đầu text (không strip answer vì answer không được có whitespace)
    stripped_text = text.strip()

    # 3. Kiểm tra cả chuỗi text đã trim và chuỗi answer đều là số nguyên ASCII chuẩn C0
    if _CANONICAL_INT_RE.match(stripped_text) is None:
        return 0.0
    if _CANONICAL_INT_RE.match(answer) is None:
        return 0.0

    # 4. So sánh chính xác hai chuỗi chuẩn
    return 1.0 if stripped_text == answer else 0.0


def parse_final_line(text: str) -> int | None:
    """Đọc định dạng C1 và trả int hoặc None, xem slide 70 và 73.

    Tách text bằng splitlines và bỏ qua dòng chỉ có whitespace khi tìm
    dòng cuối. Dòng cuối phải bắt đầu ở cột đầu bằng đúng nhãn Đáp số,
    dấu hai chấm, một dấu cách ASCII và đúng một số nguyên ASCII chuẩn
    theo C0. Không trim dòng này. Chỉ một dòng được bắt đầu bằng nhãn
    Đáp số: sau khi bỏ whitespace đầu dòng, kể cả dòng nhãn sai dạng.
    Text không phải str, thiếu dòng cuối hợp lệ hoặc giá trị không chuyển
    được thành int cho None. Ví dụ 'Tính 7 + 5.\nĐáp số: 12\n' trả 12.
    """
    # 1. Kiểm tra kiểu đầu vào
    if not isinstance(text, str):
        return None

    # 2. Tách dòng bằng splitlines() và loại bỏ các dòng chỉ có whitespace ở cuối
    lines = text.splitlines()
    while lines and lines[-1].strip() == "":
        lines.pop()

    # Nếu không còn dòng nội dung nào thì không có dòng cuối hợp lệ
    if not lines:
        return None

    # 3. Đếm số dòng bắt đầu bằng "Đáp số:" sau khi bỏ whitespace đầu dòng (kể cả dòng sai định dạng)
    # Nếu có 0 hoặc >= 2 dòng mang nhãn này thì vi phạm hợp đồng C1 -> trả về None
    label_lines_count = sum(1 for line in lines if line.lstrip().startswith("Đáp số:"))
    if label_lines_count != 1:
        return None

    # 4. Kiểm tra dòng cuối cùng nguyên bản (không trim):
    # Phải bắt đầu ngay cột 0 với "Đáp số: " và theo sau là đúng 1 số nguyên chuẩn C0
    last_line = lines[-1]
    match = _FINAL_LINE_RE.match(last_line)
    if match is None:
        return None

    # 5. Chuyển phần chuỗi số nguyên sang int (bắt ValueError nếu vượt giới hạn số chữ số của Python)
    try:
        return int(match.group(1))
    except ValueError:
        return None


def verify_final_line(text: str, answer: str, truncated: bool = False) -> float:
    """Chấm hợp đồng C1, xem slide 70 và 73.

    Nhận text, answer str nguyên chuẩn C0 và truncated kiểu bool. Trả
    float 1.0 khi parse_final_line trả giá trị khớp answer và truncated
    là False. Hợp đồng sai, đối số sai kiểu, answer không chuẩn hoặc
    truncated=True nhận 0.0. Ví dụ 'Đáp số: 12' với answer '12' và
    truncated=True nhận 0.0.
    """
    # 1. Kiểm tra chặt kiểu dữ liệu của các đối số (sai kiểu -> trả 0.0)
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0

    # 2. Nếu sinh chuỗi bị cắt ngang do chạm max_len (truncated=True) thì luôn chấm 0.0
    if truncated:
        return 0.0

    # 3. Đảm bảo answer tuân thủ định dạng số nguyên chuẩn C0 (không whitespace, không 0 đầu, không -0)
    if _CANONICAL_INT_RE.match(answer) is None:
        return 0.0

    # 4. Trích xuất giá trị ở dòng cuối theo C1 và đối chiếu với answer
    parsed_value = parse_final_line(text)
    if parsed_value is None:
        return 0.0

    return 1.0 if str(parsed_value) == answer else 0.0


def is_truncated(completion_ids: list[int], eos_token_id: int, max_len: int) -> bool:
    """Xét completion thô đã cắt padding sau EOS, xem slide 64.

    completion_ids là list token ID kiểu int không âm, eos_token_id là
    int không âm, max_len là int dương. Không nhận bool làm token ID,
    EOS hoặc giới hạn. Dữ liệu ngoài miền gây ValueError. Trả bool True
    nếu độ dài ≥ max_len và thiếu EOS ở mọi vị trí. List rỗng trả False.
    Ví dụ [0, 0] với EOS 1 và max_len=2 trả True, [0, 1] trả False.
    """
    # 1. Kiểm tra kiểu và miền giá trị của completion_ids, từng token ID, eos_token_id và max_len
    # Lưu ý: phải chặn bool trước vì trong Python isinstance(True, int) == True
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là một list các token ID")

    for token_id in completion_ids:
        if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            raise ValueError("Mỗi token ID trong completion_ids phải là số nguyên không âm (không phải bool)")

    if isinstance(eos_token_id, bool) or not isinstance(eos_token_id, int) or eos_token_id < 0:
        raise ValueError("eos_token_id phải là số nguyên không âm (không phải bool)")

    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1:
        raise ValueError("max_len phải là số nguyên dương (không phải bool)")

    # 2. Bị coi là truncated khi độ dài chạm/vượt max_len mà vẫn chưa sinh ra eos_token_id
    return len(completion_ids) >= max_len and eos_token_id not in completion_ids