"""BLIP image-captioning model on CPU, with model-level metrics."""

from __future__ import annotations

import os
import platform
import threading
import time
from dataclasses import dataclass

import torch
import transformers
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

from captioner import metrics

APP_VERSION = "1.0.0"
MODEL_ID = os.getenv("CAPTION_MODEL_ID", "Salesforce/blip-image-captioning-base")
MAX_NEW_TOKENS = 30


@dataclass(frozen=True)
class Caption:
    text: str
    confidence: float  # mean probability of the generated tokens, 0-1
    inference_seconds: float  # this image's share of its batch's generate() time


class Captioner:
    """Loads BLIP once and runs inference one batch at a time.

    A single generate() call already spreads across every CPU core, so letting
    two Streamlit sessions run at once would oversubscribe the CPU rather than
    speed anything up. The lock queues them instead, and the time spent queued
    is exported as captioner_model_lock_wait_seconds.
    """

    def __init__(self, model_id: str = MODEL_ID) -> None:
        if threads := os.getenv("CAPTION_TORCH_THREADS"):
            torch.set_num_threads(int(threads))
        self.model_id = model_id
        self._lock = threading.Lock()

        metrics.MODEL_STATE.state("loading")
        start = time.perf_counter()
        try:
            self.processor = BlipProcessor.from_pretrained(model_id)
            self.model = BlipForConditionalGeneration.from_pretrained(model_id).eval()
        except Exception:
            metrics.MODEL_STATE.state("failed")
            raise
        metrics.MODEL_LOAD_SECONDS.labels(model_id).set(time.perf_counter() - start)

        tensors = [*self.model.parameters(), *self.model.buffers()]
        dtype = str(tensors[0].dtype).removeprefix("torch.")
        metrics.MODEL_PARAMETERS_BYTES.labels(model_id, dtype).set(
            sum(t.numel() * t.element_size() for t in tensors)
        )
        metrics.BUILD_INFO.info(
            {
                "app_version": APP_VERSION,
                "model": model_id,
                "device": "cpu",
                "python": platform.python_version(),
                "torch": str(torch.__version__),
                "transformers": str(transformers.__version__),
                "torch_threads": str(torch.get_num_threads()),
            }
        )
        metrics.MODEL_STATE.state("ready")

    def caption(self, images: list[Image.Image], mode: str) -> list[Caption]:
        """Caption a batch of images with one generate() call."""
        wait_start = time.perf_counter()
        with self._lock:
            metrics.MODEL_LOCK_WAIT_SECONDS.labels(mode).observe(time.perf_counter() - wait_start)
            start = time.perf_counter()
            inputs = self.processor(images=images, return_tensors="pt")
            with torch.inference_mode():
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    num_beams=1,
                    do_sample=False,
                    return_dict_in_generate=True,
                    output_logits=True,
                )
            elapsed = time.perf_counter() - start
        metrics.BATCH_INFERENCE_SECONDS.labels(str(len(images))).observe(elapsed)

        texts = self.processor.batch_decode(out.sequences, skip_special_tokens=True)
        per_image = elapsed / len(images)
        return [
            Caption(text.strip(), confidence, per_image)
            for text, confidence in zip(texts, self._confidence(out))
        ]

    def _confidence(self, out) -> list[float]:
        """Mean probability the model assigned to each token it chose, ignoring padding."""
        steps = out.logits or out.scores  # one (batch, vocab) tensor per generated token
        tokens = out.sequences[:, -len(steps):]
        log_probs = torch.stack(steps, dim=1).float().log_softmax(dim=-1)
        chosen = log_probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1).exp()
        mask = tokens != self.model.config.text_config.pad_token_id
        return ((chosen * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)).tolist()
