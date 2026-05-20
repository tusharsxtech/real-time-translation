"""
scripts/download_models.py

Pre-downloads all required models so the service starts instantly in production.
Run this once before deploying:

    python scripts/download_models.py [--langs en-hi en-fr en-de]

By default downloads Silero VAD and the 12 most common translation pairs.
Pass --langs to customise.
"""

import argparse
import logging
import sys
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DEFAULT_PAIRS = [
    ("en", "hi"), ("en", "fr"), ("en", "de"), ("en", "es"),
    ("en", "ar"), ("en", "zh"), ("en", "ru"), ("en", "ja"),
    ("hi", "en"), ("fr", "en"), ("de", "en"), ("es", "en"),
]


def download_silero_vad() -> None:
    logger.info("Downloading Silero VAD...")
    t0 = time.perf_counter()
    import torch
    model, _ = torch.hub.load(
        "snakers4/silero-vad", "silero_vad", force_reload=False,
        onnx=False, verbose=False
    )
    del model
    logger.info(f"Silero VAD downloaded in {time.perf_counter()-t0:.1f}s")


def download_translation_model(src: str, tgt: str) -> None:
    sys.path.insert(0, ".")
    from app.utils.lang_map import get_model_name
    model_name = get_model_name(src, tgt)
    if not model_name:
        logger.warning(f"No model for {src}→{tgt}. Skipping.")
        return
    logger.info(f"Downloading translation model: {model_name}")
    t0 = time.perf_counter()
    from transformers import MarianMTModel, MarianTokenizer
    MarianTokenizer.from_pretrained(model_name)
    MarianMTModel.from_pretrained(model_name)
    logger.info(f"{model_name} downloaded in {time.perf_counter()-t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-download all service models")
    parser.add_argument("--langs", nargs="*", default=None,
                        metavar="SRC-TGT",
                        help="Language pairs to download, e.g. en-hi en-fr. "
                             "Default: 12 common pairs.")
    parser.add_argument("--skip-vad", action="store_true")
    parser.add_argument("--skip-translation", action="store_true")
    args = parser.parse_args()

    logger.info("=== Model pre-download starting ===")
    total_start = time.perf_counter()

    if not args.skip_vad:
        download_silero_vad()

    if not args.skip_translation:
        pairs = DEFAULT_PAIRS
        if args.langs:
            pairs = []
            for pair_str in args.langs:
                parts = pair_str.split("-")
                if len(parts) != 2:
                    logger.warning(f"Invalid pair format '{pair_str}'. Use SRC-TGT e.g. en-hi")
                    continue
                pairs.append((parts[0], parts[1]))

        for src, tgt in pairs:
            download_translation_model(src, tgt)

    logger.info(
        f"=== All models downloaded in {time.perf_counter()-total_start:.1f}s ==="
    )


if __name__ == "__main__":
    main()