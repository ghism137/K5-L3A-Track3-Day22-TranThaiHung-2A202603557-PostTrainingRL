"""Conversational reward callbacks for TRL."""

try:
    from rlvr.verifiers import parse_final_line, verify_final_line
except ImportError:
    from verifiers import parse_final_line, verify_final_line


def _validate_non_negative_int(value: object, name: str) -> int:
    """Kiểm tra value là số nguyên không âm (từ chối bool)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} phải là số nguyên không âm (không phải bool)")
    return value


def _validate_positive_int(value: object, name: str) -> int:
    """Kiểm tra value là số nguyên dương >= 1 (từ chối bool)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} phải là số nguyên dương (không phải bool)")
    return value


def _validate_completions(completions: object) -> list[str]:
    """Kiểm tra cấu trúc completions hội thoại và trích xuất danh sách content.

    Mỗi phần tử trong completions phải là list chứa đúng 1 message dict
    có trường 'content' kiểu str ('role' có thể vắng).
    """
    if not isinstance(completions, list):
        raise ValueError("completions phải là một list")

    contents: list[str] = []
    for comp in completions:
        if not isinstance(comp, list) or len(comp) != 1:
            raise ValueError("Mỗi phần tử trong completions phải là list gồm đúng 1 message")

        message = comp[0]
        if not isinstance(message, dict) or "content" not in message:
            raise ValueError("Message trong completion phải là dict có khóa 'content'")

        content = message["content"]
        if not isinstance(content, str):
            raise ValueError("Trường 'content' của message phải là str")

        # Nếu trường 'role' có mặt thì cũng phải là str hợp lệ
        if "role" in message and not isinstance(message["role"], str):
            raise ValueError("Trường 'role' (nếu có) phải là str")

        contents.append(content)

    return contents


def _validate_batch_token_ids(completion_ids: object) -> list[list[int]]:
    """Kiểm tra completion_ids là list các list token ID nguyên không âm."""
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là một list")

    for seq in completion_ids:
        if not isinstance(seq, list):
            raise ValueError("Mỗi phần tử trong completion_ids phải là một list token ID")
        for token_id in seq:
            _validate_non_negative_int(token_id, "token_id")

    return completion_ids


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
    # 1. Kiểm tra cấu trúc đầu vào của cả 3 thành phần trong batch
    contents = _validate_completions(completions)
    if not isinstance(answer, list):
        raise ValueError("answer phải là một list")
    validated_ids = _validate_batch_token_ids(completion_ids)

    # Ba danh sách bắt buộc phải có cùng kích thước batch
    if len(contents) != len(answer) or len(contents) != len(validated_ids):
        raise ValueError("completions, answer và completion_ids phải có cùng độ dài")

    # 2. Kiểm tra và trích xuất các tham số tùy chọn trong kwargs (bỏ qua kwargs dư)
    max_len = _validate_positive_int(kwargs.get("max_len", 128), "max_len")

    eos_set: set[int] = set()
    eos_token_id = kwargs.get("eos_token_id", None)
    if eos_token_id is not None:
        eos_set.add(_validate_non_negative_int(eos_token_id, "eos_token_id"))

    eos_token_ids = kwargs.get("eos_token_ids", None)
    if eos_token_ids is not None:
        if not isinstance(eos_token_ids, list):
            raise ValueError("eos_token_ids phải là list các token ID hoặc None")
        for tid in eos_token_ids:
            eos_set.add(_validate_non_negative_int(tid, "eos_token_ids item"))

    # 3. Chấm điểm từng mẫu theo đúng thứ tự batch
    rewards: list[float] = []
    for text, ans, ids in zip(contents, answer, validated_ids):
        # Nếu eos_set rỗng (không cấu hình EOS nào), has_eos luôn là False
        has_eos = any(tid in eos_set for tid in ids)
        # Bị coi là cắt ngang (truncated) khi độ dài chạm/vượt max_len mà chưa gặp EOS
        truncated = (len(ids) >= max_len) and (not has_eos)
        rewards.append(verify_final_line(text, ans, truncated=truncated))

    return rewards


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    # 1. Kiểm tra cấu trúc completions (bỏ qua toàn bộ kwargs truyền vào)
    contents = _validate_completions(completions)

    # 2. Thưởng 0.1 nếu dòng cuối tuân thủ đúng định dạng C1, ngược lại 0.0
    return [0.1 if parse_final_line(content) is not None else 0.0 for content in contents]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    # 1. Kiểm tra miền token ID và ràng buộc 1 <= cache <= max_len (từ chối bool)
    validated_ids = _validate_batch_token_ids(completion_ids)
    _validate_positive_int(max_len, "max_len")
    _validate_positive_int(cache, "cache")
    if cache > max_len:
        raise ValueError("Yêu cầu 1 <= cache <= max_len")

    # Ngưỡng bắt đầu áp dụng vùng đệm phạt mềm (soft overlong punishment)
    start = max_len - cache
    penalties: list[float] = []

    # 2. Tính mức phạt cho từng chuỗi token theo độ dài thô L (tính cả EOS nếu có)
    for ids in validated_ids:
        length = len(ids)
        if length <= start:
            penalties.append(0.0)
        elif length >= max_len:
            penalties.append(-1.0)
        else:
            # Nội suy tuyến tính từ 0.0 (tại start) xuống -1.0 (tại max_len)
            penalties.append(-float(length - start) / float(cache))

    return penalties