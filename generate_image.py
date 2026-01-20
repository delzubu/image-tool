#!/usr/bin/env python3
"""Generate images from a text prompt using FLUX models."""

from __future__ import annotations

import argparse
import importlib.util
import math
from pathlib import Path
from typing import Iterable, Tuple


DEFAULT_MODEL = "black-forest-labs/FLUX.2-klein-base-4B"
SUPPORTED_MODELS = (
    "black-forest-labs/FLUX.2-klein-base-4B",
    "black-forest-labs/FLUX.2-klein-base-9B",
    "black-forest-labs/FLUX.2-dev",
)


def require_dependencies():
    missing = []
    for module in ("diffusers", "torch", "PIL"):
        if importlib.util.find_spec(module) is None:
            missing.append(module)
    if missing:
        raise SystemExit(
            "Missing dependencies: "
            f"{', '.join(missing)}. Install with: "
            "pip install diffusers torch pillow"
        )

    import torch  # noqa: WPS433
    from diffusers import FluxPipeline  # noqa: WPS433
    from PIL import Image  # noqa: WPS433

    return torch, FluxPipeline, Image


def parse_aspect_ratio(text: str) -> Tuple[int, int]:
    parts = text.lower().split(":")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Aspect ratio must look like '16:9'.")
    try:
        width_ratio = int(parts[0])
        height_ratio = int(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Aspect ratio must be two integers.") from exc
    if width_ratio <= 0 or height_ratio <= 0:
        raise argparse.ArgumentTypeError("Aspect ratio values must be positive.")
    return width_ratio, height_ratio


def compute_dimensions(megapixels: float, aspect_ratio: Tuple[int, int]) -> Tuple[int, int]:
    if megapixels <= 0:
        raise SystemExit("--megapixels must be greater than 0.")
    width_ratio, height_ratio = aspect_ratio
    ratio = width_ratio / height_ratio
    total_pixels = megapixels * 1_000_000
    height = math.sqrt(total_pixels / ratio)
    width = height * ratio

    width_int = round(width / 64) * 64
    height_int = round(height / 64) * 64
    return max(width_int, 64), max(height_int, 64)


def load_prompt(args: argparse.Namespace) -> str:
    if args.prompt and args.prompt_file:
        raise SystemExit("Use either --prompt or --prompt-file, not both.")
    if not args.prompt and not args.prompt_file:
        raise SystemExit("Provide --prompt or --prompt-file.")

    if args.prompt_file:
        prompt_path = Path(args.prompt_file)
        return prompt_path.read_text(encoding="utf-8")
    return args.prompt


def append_context_files(prompt: str, file_paths: Iterable[str]) -> str:
    files = list(file_paths)
    if not files:
        return prompt
    if len(files) > 4:
        raise SystemExit("You can provide up to 4 additional files.")

    context_blocks = []
    for index, file_path in enumerate(files, start=1):
        label = f"file{index}"
        content = Path(file_path).read_text(encoding="utf-8")
        context_blocks.append(f"[{label}]\n{content}")

    context_text = "\n\n".join(context_blocks)
    return f"{prompt}\n\nAdditional context:\n{context_text}"


def build_output_paths(output: str, num_images: int) -> list[Path]:
    output_path = Path(output)
    if num_images == 1:
        return [output_path]

    stem = output_path.stem or "output"
    suffix = output_path.suffix or ".png"
    return [output_path.with_name(f"{stem}_{index}{suffix}") for index in range(1, num_images + 1)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate images with FLUX models.")
    parser.add_argument("--prompt", help="Prompt text to render.")
    parser.add_argument("--prompt-file", help="Path to a file containing the prompt.")
    parser.add_argument(
        "--context-file",
        action="append",
        default=[],
        help="Additional files to append as file1..file4 context (max 4).",
    )
    parser.add_argument(
        "--megapixels",
        type=float,
        default=6.0,
        help="Total megapixels for the generated image (default: 6).",
    )
    parser.add_argument(
        "--aspect",
        type=parse_aspect_ratio,
        default=(16, 9),
        help="Aspect ratio as W:H (default: 16:9).",
    )
    parser.add_argument("--width", type=int, help="Output width in pixels.")
    parser.add_argument("--height", type=int, help="Output height in pixels.")
    parser.add_argument(
        "--num-images",
        type=int,
        default=1,
        help="Number of images to generate (1-4).",
    )
    parser.add_argument(
        "--output",
        default="output.png",
        help="Output filename. If multiple images, appends _1.._4.",
    )
    parser.add_argument(
        "--model",
        choices=SUPPORTED_MODELS,
        default=DEFAULT_MODEL,
        help="Model ID to load.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="Device to use (default: auto).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not 1 <= args.num_images <= 4:
        raise SystemExit("--num-images must be between 1 and 4.")

    width = args.width
    height = args.height
    if (width is None) ^ (height is None):
        raise SystemExit("Provide both --width and --height, or neither.")
    if width is None and height is None:
        width, height = compute_dimensions(args.megapixels, args.aspect)

    prompt = load_prompt(args)
    prompt = append_context_files(prompt, args.context_file)

    torch, FluxPipeline, _ = require_dependencies()

    device = args.device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    dtype = torch.float16 if device in {"cuda", "mps"} else torch.float32

    pipe = FluxPipeline.from_pretrained(args.model, torch_dtype=dtype)
    pipe.to(device)

    output_paths = build_output_paths(args.output, args.num_images)
    for path in output_paths:
        result = pipe(prompt, height=height, width=width, num_images_per_prompt=1)
        image = result.images[0]
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
