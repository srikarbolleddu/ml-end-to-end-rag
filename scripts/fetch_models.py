"""Download the three ONNX models at pinned revisions and check every file's sha256.
Standard library only, so the Lambda image build can run it.

- bge-small: BAAI/bge-small-en-v1.5 (MIT), the default embedder.
- minilm: sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0), the second embedder to compare.
- reranker: cross-encoder/ms-marco-MiniLM-L6-v2 (Apache-2.0), for two-stage retrieval and CRAG.

    python scripts/fetch_models.py [MODELS_DIR]   # skips files that are already correct
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "app" / "model_artifacts"
MODELS = {
    "bge-small": (
        "BAAI/bge-small-en-v1.5",
        "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        {
            "onnx/model.onnx": "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
            "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        },
    ),
    "minilm": (
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        {
            "onnx/model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
            "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
        },
    ),
    "reranker": (
        "cross-encoder/ms-marco-MiniLM-L6-v2",
        "233902d25c440f23af6f7d6e94d2946bac0bee0a",
        {
            "onnx/model.onnx": "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a",
            "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        },
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR
    for name, (repo, revision, files) in MODELS.items():
        target_dir = base / name
        target_dir.mkdir(parents=True, exist_ok=True)
        for path, expected in files.items():
            target = target_dir / Path(path).name
            if target.exists() and sha256(target) == expected:
                continue
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{path}"
            print(f"downloading {url}")
            partial = target.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=300) as response, partial.open("wb") as out:  # noqa: S310 # nosec B310 - fixed https URL
                while chunk := response.read(1 << 20):
                    out.write(chunk)
            if sha256(partial) != expected:
                partial.unlink()
                print(f"checksum mismatch for {name}/{path}: refusing it", file=sys.stderr)
                return 1
            partial.replace(target)
    print(f"models ready in {base}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
