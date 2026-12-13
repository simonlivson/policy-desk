"""Download pinned demo weights, checking SHA-256 before making them available."""

from hashlib import sha256
import os
from pathlib import Path
import shutil
from urllib.request import urlopen

FILES = [
    ("mini", "Xenova/all-MiniLM-L6-v2", "751bff37182d3f1213fa05d7196b954e230abad9", "onnx/model_quantized.onnx", "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1"),
    ("mini", "Xenova/all-MiniLM-L6-v2", "751bff37182d3f1213fa05d7196b954e230abad9", "tokenizer.json", "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0"),
    ("flan", "Xenova/flan-t5-small", "311454e83bc784267fd7eef5940ee854144abbec", "onnx/encoder_model_quantized.onnx", "968ce399b8dcdfd4c36833db51e9f78f327f7272ee9e2777fc2b3c8693208e90"),
    ("flan", "Xenova/flan-t5-small", "311454e83bc784267fd7eef5940ee854144abbec", "onnx/decoder_model_quantized.onnx", "7f090cbd1281a9c896a070b424ceb18df45da6e78d16895a14c72387708db216"),
    ("flan", "Xenova/flan-t5-small", "311454e83bc784267fd7eef5940ee854144abbec", "tokenizer.json", "d7af4599a1914d04aaf44839418757f40ccca4c78033edeba369484978378335"),
]


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    root = Path(os.environ.get("POLICY_DESK_MODELS") or Path(__file__).resolve().parent.parent / "models")
    for folder, repo, revision, remote, checksum in FILES:
        target = root / folder / Path(remote).name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and digest(target) == checksum:
            print(f"Verified {target}")
            continue
        part = target.with_suffix(target.suffix + ".part")
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{remote}"
        print(f"Downloading {repo}/{remote}", flush=True)
        try:
            with urlopen(url, timeout=90) as response, part.open("wb") as out:
                shutil.copyfileobj(response, out, 1 << 20)
            if digest(part) != checksum:
                raise RuntimeError(f"Checksum mismatch for {remote}")
            part.replace(target)
        finally:
            part.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
