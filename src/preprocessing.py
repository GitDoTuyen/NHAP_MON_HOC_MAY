"""
Tiền xử lý văn bản tiếng Việt cho bài toán phát hiện tin giả.
- Gộp title + text thành content
- Chuẩn hóa: lowercase, xóa URL/email/ký tự đặc biệt/số (tùy chọn)
- Tách từ tiếng Việt (ưu tiên underthesea, fallback pyvi)
- Loại bỏ stopwords tiếng Việt

Hàm chính:
- preprocess_text(text: str) -> List[str]: trả về danh sách token đã làm sạch
- get_vn_tokenizer(): trả về callable tokenizer tiếng Việt
- get_vn_stopwords(): trả về tập stopwords tiếng Việt
"""

from __future__ import annotations

import re
from typing import Callable, List, Set

# Cố gắng dùng underthesea, fallback sang PyVi nếu không có
try:
    from underthesea import word_tokenize as uts_word_tokenize
    HAS_UNDERTHESEA = True
except Exception:  # pragma: no cover
    HAS_UNDERTHESEA = False
    uts_word_tokenize = None  # type: ignore

try:
    from pyvi import ViTokenizer
    HAS_PYVI = True
except Exception:  # pragma: no cover
    HAS_PYVI = False
    ViTokenizer = None  # type: ignore

# Danh sách stopwords tiếng Việt cơ bản. Có thể mở rộng khi cần.
BASIC_VI_STOPWORDS = {
    "và", "là", "của", "có", "cho", "với", "một", "những", "các", "được",
    "trong", "khi", "đã", "đang", "tại", "từ", "như", "này", "kia", "rằng",
    "thì", "lại", "đến", "về", "ở", "đó", "nên", "hay", "hoặc", "nếu", "thể",
    "ta", "tôi", "bạn", "anh", "chị", "chúng", "chúng_tôi", "của_mình", "của_bạn",
    "vẫn", "đều", "cũng", "nhiều", "ít", "rất", "hơn", "nhất", "vừa", "mới",
}

# Regex tiền xử lý
URL_REGEX = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
EMAIL_REGEX = re.compile(r"\b[\w\.-]+@[\w\.-]+\.[a-zA-Z]{2,}\b")
NON_ALNUM_VI = re.compile(r"[^0-9a-zA-Z_áàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵđ\s]")
MULTISPACE = re.compile(r"\s+")
DIGIT_REGEX = re.compile(r"\d+")


def get_vn_stopwords(extra_stopwords: Set[str] | None = None) -> Set[str]:
    """Trả về tập stopwords tiếng Việt."""
    stops = set(BASIC_VI_STOPWORDS)
    if extra_stopwords:
        stops |= set(extra_stopwords)
    return stops


def get_vn_tokenizer() -> Callable[[str], List[str]]:
    """Chọn tokenizer: ưu tiên underthesea, fallback sang PyVi.
    Trả về hàm nhận vào chuỗi và trả về list token.
    """
    if HAS_UNDERTHESEA:
        def tokenize(text: str) -> List[str]:
            return uts_word_tokenize(text, format="text").split()
        return tokenize
    if HAS_PYVI and ViTokenizer is not None:
        def tokenize(text: str) -> List[str]:
            return ViTokenizer.tokenize(text).split()
        return tokenize

    # Fallback đơn giản: tách theo khoảng trắng nếu không có thư viện
    def whitespace_tokenize(text: str) -> List[str]:  # pragma: no cover
        return text.split()
    return whitespace_tokenize


def normalize_text(text: str, remove_numbers: bool = True) -> str:
    """Chuẩn hoá văn bản: lowercase, xoá URL/email/ký tự đặc biệt/số (tuỳ chọn)."""
    text = text or ""
    text = text.lower()
    text = URL_REGEX.sub(" ", text)
    text = EMAIL_REGEX.sub(" ", text)
    if remove_numbers:
        text = DIGIT_REGEX.sub(" ", text)
    text = NON_ALNUM_VI.sub(" ", text)
    text = MULTISPACE.sub(" ", text).strip()
    return text


def preprocess_text(text: str, stopwords: Set[str] | None = None) -> List[str]:
    """Tiền xử lý văn bản tiếng Việt và trả về danh sách token đã làm sạch."""
    text_norm = normalize_text(text)
    tokenizer = get_vn_tokenizer()
    tokens = tokenizer(text_norm)
    stops = stopwords if stopwords is not None else get_vn_stopwords()
    tokens = [tok for tok in tokens if tok and tok not in stops]
    return tokens


def preprocess_to_string(text: str, stopwords: Set[str] | None = None) -> str:
    """Tiền xử lý rồi ghép token thành chuỗi để lưu CSV."""
    return " ".join(preprocess_text(text, stopwords=stopwords))
