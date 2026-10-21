"""Load BLIP on CPU and caption one image three times, outside Streamlit.

A quick sanity check that the model downloads, runs on CPU, and how long one
caption takes on this machine (the first run includes warm-up).

Usage:  python scripts/smoke_test_model.py sample_data/single/photo_000.jpg
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from huggingface_hub import constants  # noqa: E402  (HF_HUB_CACHE honours the HF_HOME variable)

from captioner.images import load_image  # noqa: E402
from captioner.model import MODEL_ID, Captioner  # noqa: E402


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    path = Path(sys.argv[1])

    print(f"torch {torch.__version__} · CUDA available: {torch.cuda.is_available()} · CPU threads: {torch.get_num_threads()}")
    print(f"Loading {MODEL_ID} (first run downloads ~1 GB into {constants.HF_HUB_CACHE}) …")
    start = time.perf_counter()
    captioner = Captioner()
    print(f"Model loaded in {time.perf_counter() - start:.1f} s")

    image = load_image(path.read_bytes(), mode="single")
    for run in range(1, 4):
        caption = captioner.caption([image], mode="single")[0]
        print(f"run {run}: {caption.inference_seconds:.2f} s  confidence={caption.confidence:.2f}  “{caption.text}”")


if __name__ == "__main__":
    main()
