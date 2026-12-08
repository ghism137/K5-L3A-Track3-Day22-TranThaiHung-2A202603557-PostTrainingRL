import pytest

from submission.stretch.json_verifier import verify_json


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 12}', "12"),
    ('  {"net_quantity": -24}\n', "-24"),
    ('{"net_quantity": 0}', "0"),
])
def test_accepts_correct_value(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 99, "net_quantity": 12}', "12"),  # khóa trùng, giá trị cuối đúng
    ('{"net_quantity": 12, "net_quantity": 12}', "12"),  # khóa trùng, cùng giá trị
    ('{"net_quantity": true}', "1"),                     # bool giả số
    ('{"net_quantity": false}', "0"),
    ('{"net_quantity": 13}', "12"),                      # sai giá trị
    ('{"net_quantity": -12}', "12"),                     # sai dấu
    ('{"net_quantity": 12.0}', "12"),                    # số thực
    ('{"net_quantity": "12"}', "12"),                    # chuỗi
    ('{"net_quantity": null}', "12"),
    ('{"quantity": 12}', "12"),                          # sai tên khóa
    ('{"net_quantity": 12, "note": "ok"}', "12"),        # khóa thừa
    ('[{"net_quantity": 12}]', "12"),                    # không phải object
    ('Đáp án: {"net_quantity": 12}', "12"),              # văn bản thừa
    ('{"net_quantity": 12', "12"),                       # JSON hỏng
])
def test_rejects_violations(text, answer):
    assert verify_json(text, answer) == 0.0


def test_truncated_never_scores():
    assert verify_json('{"net_quantity": 12}', "12", truncated=True) == 0.0
