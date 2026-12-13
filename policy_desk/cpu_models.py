"""Real, no-key CPU inference using public, quantized Hugging Face model exports."""

from functools import lru_cache
import os
from pathlib import Path
import re

import numpy as np


def _root() -> Path:
    return Path(os.environ.get("POLICY_DESK_MODELS") or Path(__file__).resolve().parent.parent / "models").resolve()


def _session(path: Path):
    # Quantization keeps weights smaller; two CPU threads avoid saturating laptops.
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


@lru_cache(maxsize=1)
def _mini():
    from tokenizers import Tokenizer

    path = _root() / "mini"
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    tok.enable_truncation(max_length=256)
    tok.enable_padding(pad_id=0, pad_token="[PAD]")
    return tok, _session(path / "model_quantized.onnx")


def embed(texts: list[str]) -> np.ndarray:
    """Mean-pool the token vectors, excluding padding, then normalize for cosine."""
    if not texts:
        return np.empty((0, 384), dtype=np.float32)
    tok, model = _mini()
    vectors = []
    for start in range(0, len(texts), 4):
        batch = tok.encode_batch(texts[start : start + 4])
        ids = np.asarray([x.ids for x in batch], dtype=np.int64)
        mask = np.asarray([x.attention_mask for x in batch], dtype=np.int64)
        types = np.asarray([x.type_ids for x in batch], dtype=np.int64)
        hidden = model.run(["last_hidden_state"], {
            "input_ids": ids, "attention_mask": mask, "token_type_ids": types,
        })[0]
        weights = mask[..., None]
        pooled = (hidden * weights).sum(axis=1) / np.maximum(weights.sum(axis=1), 1)
        normalized = pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
        vectors.append(np.asarray(normalized, dtype=np.float32))
    return np.ascontiguousarray(np.concatenate(vectors))


FLAN_INPUT_LIMIT = 512

@lru_cache(maxsize=1)
def _flan_tokenizer():
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(_root() / "flan" / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    return tok


def _fair_quotas(lengths: list[int], budget: int) -> list[int]:
    """Allocate one token per source before giving a second to any source."""
    if budget < len(lengths):
        raise ValueError("Question leaves too little room for the requested passages")
    quotas = [0] * len(lengths)
    while budget:
        for i, length in enumerate(lengths):
            if budget and quotas[i] < length:
                quotas[i] += 1
                budget -= 1
        if quotas == lengths:
            break
    return quotas


def _excerpt(text: str, offsets: list[tuple[int, int]], quota: int) -> str:
    if quota >= len(offsets):
        return text
    end = max(end for _, end in offsets[:quota])
    excerpt = text[:end].rstrip()
    # Prefer a complete prefix sentence if it uses most of the allocation.
    ends = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", excerpt)
            if m.end() == len(text) or text[m.end()].isspace()]
    if ends and ends[-1] >= .65 * end:
        return excerpt[:ends[-1]]
    return excerpt


def pack_generation_prompt(question: str, passage_texts: list[str]) -> str:
    """Fit ranked excerpts in the FLAN encoder limit, including EOS."""
    tok = _flan_tokenizer()
    texts = [p.strip() for p in passage_texts]
    offsets = [tok.encode(p, add_special_tokens=False).offsets for p in texts]
    if not texts or any(not seq for seq in offsets):
        raise ValueError("At least one nonempty passage is required")

    def build(excerpts):
        context = "\n".join(excerpts)
        return f"question: {question.strip()} context: {context}"

    whole = build(texts)
    if len(tok.encode(whole).ids) <= FLAN_INPUT_LIMIT:
        return whole

    lengths = [len(seq) for seq in offsets]
    budget = min(sum(lengths), FLAN_INPUT_LIMIT - len(tok.encode(build([""] * len(texts))).ids))
    while budget >= len(texts):
        quotas = _fair_quotas(lengths, budget)
        excerpts = [_excerpt(p, seq, n) for p, seq, n in zip(texts, offsets, quotas)]
        prompt = build(excerpts)
        overflow = len(tok.encode(prompt).ids) - FLAN_INPUT_LIMIT
        if overflow <= 0 and all(excerpts):
            return prompt
        budget -= max(1, overflow)
    raise ValueError("Question leaves too little room for the requested passages")


@lru_cache(maxsize=1)
def _flan():
    path = _root() / "flan"
    return _session(path / "encoder_model_quantized.onnx"), _session(path / "decoder_model_quantized.onnx")


def _encoded(prompt: str):
    # Recheck the concrete encoding rather than accepting silent truncation.
    enc = _flan_tokenizer().encode(prompt)
    if len(enc.ids) > FLAN_INPUT_LIMIT:
        raise ValueError("FLAN input exceeds its configured token budget")
    encoder, decoder = _flan()
    ids = np.asarray([enc.ids], dtype=np.int64)
    mask = np.asarray([enc.attention_mask], dtype=np.int64)
    hidden = encoder.run(["last_hidden_state"], {"input_ids": ids, "attention_mask": mask})[0]
    return decoder, mask, hidden


def _logits(decoder, mask, hidden, input_ids: list[int]) -> np.ndarray:
    return decoder.run(["logits"], {
        "input_ids": np.asarray([input_ids], dtype=np.int64),
        "encoder_attention_mask": mask,
        "encoder_hidden_states": hidden,
    })[0][0]


def generate(prompt: str, max_new_tokens: int = 48) -> str:
    """Greedy FLAN-T5 decoding on CPU; deterministic and no remote inference."""
    tok = _flan_tokenizer()
    decoder, mask, hidden = _encoded(prompt)
    tokens = [0]  # T5 decoder starts with its padding token.
    for _ in range(max_new_tokens):
        next_id = int(_logits(decoder, mask, hidden, tokens)[-1].argmax())
        if next_id == 1:  # EOS
            break
        tokens.append(next_id)
    return tok.decode(tokens[1:], skip_special_tokens=True).strip()


def reference_perplexity(prompt: str, reference: str) -> float:
    """Conditional perplexity of reference tokens, including EOS (lower is better)."""
    tok = _flan_tokenizer()
    decoder, mask, hidden = _encoded(prompt)
    targets = tok.encode(reference).ids
    if not targets:
        raise ValueError("A reference is required")
    if targets[-1] != 1:
        targets.append(1)
    logits = _logits(decoder, mask, hidden, [0, *targets[:-1]]).astype(np.float64)
    peak = logits.max(axis=-1)
    log_sums = peak + np.log(np.exp(logits - peak[:, None]).sum(axis=-1))
    gold = logits[np.arange(len(targets)), targets]
    return float(np.exp(np.mean(log_sums - gold)))
