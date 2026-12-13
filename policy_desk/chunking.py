"""Build page-local passages with the pinned MiniLM WordPiece tokenizer."""
from functools import lru_cache
from pathlib import Path

from tokenizers import Tokenizer

TARGET_TOKENS = 224
MAX_TOKENS = 240
OVERLAP_TOKENS = 40


@lru_cache(maxsize=1)
def chunk_tokenizer() -> Tokenizer:
    asset = Path(__file__).resolve().parent / "assets" / "minilm-tokenizer.json"
    tok = Tokenizer.from_file(str(asset))
    tok.no_truncation()
    tok.no_padding()
    return tok


def chunk_page(text: str) -> list[str]:
    """Keep normalized source spans; prefer whitespace at window boundaries."""
    clean = " ".join(text.split())
    if not clean:
        return []
    tokenizer = chunk_tokenizer()
    offsets = tokenizer.encode(clean, add_special_tokens=False).offsets
    if not offsets:
        return []
    # The start of each window must also stay at a character offset, not a decoded token string.
    def boundary(i: int) -> bool:
        return 0 < i < len(offsets) and offsets[i - 1][1] < offsets[i][0]

    chunks = []
    start = 0
    while start < len(offsets):
        end = min(len(offsets), start + TARGET_TOKENS)
        if end < len(offsets):
            end = next((i for i in range(end, max(start + 1, end - 24), -1)
                        if boundary(i)), end)
        while True:
            a = 0 if start == 0 else offsets[start][0]
            b = len(clean) if end == len(offsets) else offsets[end - 1][1]
            span = clean[a:b].strip()
            if len(tokenizer.encode(span, add_special_tokens=False).ids) <= MAX_TOKENS:
                break
            end -= 1
            if end <= start:
                raise ValueError("Could not split the document into bounded text passages.")
        if span:
            chunks.append(span)
        if end == len(offsets):
            break
        ideal = max(start + 1, end - OVERLAP_TOKENS)
        start = next((i for i in range(ideal, max(start, ideal - 15), -1)
                      if boundary(i)), ideal)
    return chunks
