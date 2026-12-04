"""
Inference script for RnV: runs one-step makeup transfer (transfer) or makeup removal (demakeup).
"""

import argparse
from pathlib import Path
from PIL import Image
import torch

from pipeline_qwen_image_rnv import QwenImage21Pipeline_RnV


ROOT = Path(__file__).resolve().parent
PROMPT_FILES: dict[str, Path] = {
    "transfer": ROOT / "configs/transfer_prompt.txt",
    "demakeup": ROOT / "configs/demakeup_prompt.txt",
}
DEFAULT_LORAS: dict[str, Path] = {
    "vivid": ROOT / "checkpoints/transfer/transfer_tau0p7.safetensors",
    "balanced": ROOT / "checkpoints/transfer/transfer_tau0p8.safetensors",
    "faithful": ROOT / "checkpoints/transfer/transfer_tau0p9.safetensors",
    "demakeup": ROOT / "checkpoints/demakeup/demakeup.safetensors",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RnV one-step inference script.")
    parser.add_argument("--task", type=str, required=True, choices=["transfer", "demakeup"])
    parser.add_argument("--mode", type=str.lower, default="vivid", choices=["vivid", "balanced", "faithful"], help="Transfer mode.")
    parser.add_argument("--input", type=str, required=True, help="Input face image path.")
    parser.add_argument("--ref", type=str, default=None, help="Reference makeup image (for transfer).")
    parser.add_argument("--model_path", type=str, default="Qwen/Qwen-Image-2.1")
    parser.add_argument("--lora_path", type=str, default=None, help="Custom LoRA path (overrides default).")
    parser.add_argument("--resolution", type=int, default=1024, help="Target resolution (recommended: 512-2048).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output_dir", type=str, default="outputs/infer")
    parser.add_argument("--save_concat", action="store_true", help="Save side-by-side comparison strip.")

    args = parser.parse_args(argv)
    if args.task == "transfer" and args.ref is None:
        parser.error("--task transfer requires --ref.")

    if args.lora_path is None:
        lora_file = DEFAULT_LORAS[args.mode if args.task == "transfer" else "demakeup"]
        if not lora_file.is_file():
            raise SystemExit(
                f"[Error] LoRA checkpoint not found at '{lora_file}'.\n"
                "Please download weights from https://huggingface.co/csbowei/RnV into ./checkpoints/."
            )
        args.lora_path = str(lora_file)

    return args


def load_image(path: str, res: int) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if img.width != img.height:
        print(
            f"[Warning] '{path}' ({img.width}x{img.height}) is not 1:1. "
            f"RnV is trained on aligned 1:1 face crops; input will be resized to {res}x{res}."
        )
    return img.resize((res, res), Image.LANCZOS)


def main():
    args = parse_args()
    res = max(32, round(args.resolution / 32) * 32)
    if res != args.resolution or not (512 <= args.resolution <= 2048):
        print(f"[Warning] RnV is trained on 512-2048 resolutions; inputs will be resized to {res}x{res}.")

    prompt = PROMPT_FILES[args.task].read_text(encoding="utf-8").strip()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load model and LoRA weights
    print(f"Loading model from {args.model_path} ...")
    pipeline = QwenImage21Pipeline_RnV.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
    ).to(args.device)

    print(f"Loading LoRA from {args.lora_path} ...")
    pipeline.load_rnv_lora(args.lora_path)
    pipeline.set_progress_bar_config(disable=True)

    # Prepare inputs
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    input_image = load_image(args.input, res)
    ref_image = load_image(args.ref, res) if args.task == "transfer" else None

    # Run one-step inference
    gen_image = pipeline(
        image=input_image,
        cond=ref_image,
        prompt=prompt,
        generator=generator,
    )

    # Save results
    input_stem = Path(args.input).stem
    ref_stem = f"_{Path(args.ref).stem}" if ref_image else ""
    mode_stem = f"_{args.mode}" if args.task == "transfer" else ""
    out_path = out_dir / f"{input_stem}{ref_stem}{mode_stem}.png"
    gen_image.save(out_path)
    print(f"Saved: {out_path}")

    if args.save_concat:
        images = [input_image] + ([ref_image] if ref_image else []) + [gen_image]
        w, h = images[0].size
        canvas = Image.new("RGB", (w * len(images), h))
        for i, img in enumerate(images):
            canvas.paste(img, (i * w, 0))

        concat_path = out_dir / f"{input_stem}{ref_stem}{mode_stem}_concat.png"
        canvas.save(concat_path)
        print(f"Saved concat: {concat_path}")


if __name__ == "__main__":
    main()
