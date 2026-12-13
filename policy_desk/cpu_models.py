"""Real, no-key CPU inference using public, quantized Hugging Face model exports."""

from functools import lru_cache
import os
from pathlib import Path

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


@lru_cache(maxsize=1)
def _flan():
    from tokenizers import Tokenizer

    path = _root() / "flan"
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    limit = Tokenizer.from_file(str(path / "tokenizer.json"))
    limit.enable_truncation(max_length=512)
    return tok, limit, _session(path / "encoder_model_quantized.onnx"), _session(path / "decoder_model_quantized.onnx")


def _encoded(prompt: str):
    _, limit, encoder, decoder = _flan()
    enc = limit.encode(prompt)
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
    tok, _, _, _ = _flan()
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
    tok, _, _, _ = _flan()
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
