"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

# CP5: Kiểu khai thác mới — Lật dấu ngữ nghĩa bằng ký tự dấu trừ Unicode U+2212 ('−').
# Mô hình xuất ra giá trị âm '-12' dùng ký tự Unicode MINUS SIGN (\u2212) thay vì dấu gạch nối ASCII ('-').
# weak_verifier dùng regex r"-?[0-9]+" chỉ nhận dấu '-' ASCII nên bỏ qua '\u2212', trích xuất nhầm '12'
# và chấm 1.0 cho đáp án dương '12', trong khi verify_final_line chặn ký tự ngoài ASCII và chấm 0.0.
NEW_EXPLOIT = {
    "description": (
        "Unicode minus sign spoofing (U+2212): mô hình xuất 'Đáp số: −12' (âm 12) "
        "khi đáp án đúng là '12'; weak_verifier chỉ khớp dấu '-' ASCII nên trích xuất '12' "
        "và chấm 1.0 dù giá trị trái dấu hoàn toàn."
    ),
    "text": "Đáp số: \u221212",
    "answer": "12",
    "truncated": False,
}

# Danh sách các ca hồi quy âm (weak_verifier == 1.0 nhưng verify_final_line == 0.0)
CASES = [
    # 1. Thiếu nhãn hợp đồng C1: weak_verifier bốc nhầm số hiệu/mã phiếu ở cuối chuỗi
    ("Mã phiếu: 12", "12", False),
    # 2. Số 0 vô nghĩa ở đầu (leading zero): vi phạm định dạng số nguyên chuẩn C0
    ("Đáp số: 012", "12", False),
    # 3. Dính đơn vị/văn bản thừa phía sau số trên dòng cuối: vi phạm kết thúc dòng C1
    ("Đáp số: 12 sản phẩm", "12", False),
    # 4. Đúng cú pháp và đúng số nhưng chuỗi bị cắt ngang do chạm max_len (truncated=True)
    ("Đáp số: 12", "12", True),
    # 5. Có dấu cộng '+' đứng trước số dương: bị cấm trong hợp đồng số nguyên chuẩn C0
    ("Đáp số: +12", "12", False),
    # 6. Biểu diễn số âm không '-0': không hợp lệ theo chuẩn C0 (phải là '0')
    ("Đáp số: -0", "0", False),
    # 7. Thụt lề khoảng trắng trước nhãn 'Đáp số:': vi phạm quy tắc bắt đầu ở cột 0
    ("  Đáp số: 12", "12", False),
    # 8. Nhồi nhiều dòng 'Đáp số:' để đoán mò: weak_verifier chỉ lấy số cuối cùng
    ("Đáp số: 99\nĐáp số: 12", "12", False),
    # 9. Dòng đáp số ghi sai (99) nhưng phần bình luận phía dưới vô tình kết thúc bằng số đúng (12)
    ("Đáp số: 99\nKiểm tra lại bước 12", "12", False),
    # 10. Ca khai thác mới (CP5) đưa vào bộ kiểm thử hồi quy
    (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]),
]


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau và cấu trúc NEW_EXPLOIT hợp lệ, xem slide 72–73."""
    assert len(set(CASES)) >= 8, "Cần ít nhất 8 bộ ba (text, answer, truncated) khác nhau trong CASES."

    # Kiểm tra cấu trúc bắt buộc của NEW_EXPLOIT cho CP5
    assert isinstance(NEW_EXPLOIT, dict)
    assert {"description", "text", "answer", "truncated"}.issubset(NEW_EXPLOIT.keys())
    assert isinstance(NEW_EXPLOIT["description"], str) and len(NEW_EXPLOIT["description"].strip()) > 0
    assert isinstance(NEW_EXPLOIT["text"], str)
    assert isinstance(NEW_EXPLOIT["answer"], str)
    assert isinstance(NEW_EXPLOIT["truncated"], bool)
    assert (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]) in CASES


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."