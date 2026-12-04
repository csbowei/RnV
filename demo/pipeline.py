"""Model backends for the RnV interactive Gradio demo.

`RnVPipeline` builds directly on `QwenImage21Pipeline_RnV`, loading `Qwen-Image-2.1`
once in bf16 and mounting the mixed-resolution RnV LoRA checkpoints (up to three
transfer modes — `makeup` (Vivid), `balanced`, `identity` (Faithful) — plus
`demakeup`) as named PEFT adapters on the shared DiT backbone (<1 ms switching),
with an LRU condition-feature cache for fast mode/seed switching on the same pair.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import logging
import os
from pathlib import Path
import threading
from typing import Dict, Optional

import cv2
import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = ROOT / "configs"
CHECKPOINTS_DIR = ROOT / "checkpoints"
WEIGHTS_DIR = ROOT / "weights"

TRANSFER_MODES = ("makeup", "balanced", "identity")
MAX_COND_CACHE = int(os.environ.get("RNV_COND_CACHE_SIZE", "4"))


def _ensure_grid32(img: Image.Image) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    gw = max(256, min(2048, int(round(w / 32.0)) * 32))
    gh = max(256, min(2048, int(round(h / 32.0)) * 32))
    return img if (w, h) == (gw, gh) else img.resize((gw, gh), Image.LANCZOS)


def _cond_cache_key(prompt: str, images: list[Image.Image], dtype_str: str) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(dtype_str.encode("utf-8"))
    h.update(b"\x00")
    h.update(prompt.encode("utf-8"))
    for im in images:
        h.update(b"\x00")
        h.update(f"{im.size[0]}x{im.size[1]}".encode("ascii"))
        h.update(im.tobytes())
    return h.hexdigest()


def _resolve_base_model(explicit: Optional[str] = None) -> str:
    cand = (explicit or os.environ.get("RNV_BASE_MODEL", "")).strip()
    if cand:
        return cand
    for base_dir in (CHECKPOINTS_DIR, WEIGHTS_DIR):
        local = base_dir / "Qwen-Image-2.1"
        if local.is_dir():
            return str(local)
    return "Qwen/Qwen-Image-2.1"


def _resolve_weight_file(path_str: str) -> str:
    p = Path(path_str).expanduser()
    if p.is_dir():
        cand = p / "pytorch_lora_weights.safetensors"
        if cand.is_file():
            return os.path.abspath(str(cand))
    if p.exists():
        return os.path.abspath(str(p))
    return path_str


def _resolve_lora_path(
    explicit: Optional[str],
    env_keys: tuple[str, ...],
    filenames: tuple[str, ...],
    subdirs: tuple[str, ...],
    required: bool = True,
) -> Optional[str]:
    if explicit and explicit.strip():
        return _resolve_weight_file(explicit.strip())
    for key in env_keys:
        val = os.environ.get(key, "").strip()
        if val:
            return _resolve_weight_file(val)

    for root in (CHECKPOINTS_DIR, WEIGHTS_DIR):
        for fn in filenames:
            cand = root / fn
            if cand.is_file():
                return os.path.abspath(str(cand))
        for sub in subdirs:
            for cand in (
                root / sub / "pytorch_lora_weights.safetensors",
                root / f"{sub}.safetensors",
                root / f"{sub}_lora.safetensors",
            ):
                if cand.is_file():
                    return os.path.abspath(str(cand))

    repo = os.environ.get("RNV_LORA_REPO", "").strip() or os.environ.get("RNV_WEIGHTS_REPO", "").strip()
    if repo:
        from huggingface_hub import hf_hub_download

        for fn in filenames:
            try:
                return hf_hub_download(repo_id=repo, filename=fn)
            except Exception:
                continue
        for sub in subdirs:
            try:
                return hf_hub_download(repo_id=repo, filename=f"{sub}/pytorch_lora_weights.safetensors")
            except Exception:
                continue

    if not required:
        return None

    raise FileNotFoundError(
        f"Could not locate RnV LoRA weights ({filenames[0]}). Pass explicit CLI arguments "
        f"(e.g. --transfer_lora / --demakeup_lora), place weights under ./checkpoints/, "
        f"or set {env_keys[0]} / RNV_LORA_REPO."
    )


class BasePipeline:
    name = "base"

    def sync_device(self) -> None:
        """Synchronize accelerator stream for accurate inference timing."""

    def transfer(
        self,
        source: Image.Image,
        reference: Image.Image,
        seed: int,
        mode: str = "makeup",
    ) -> Image.Image:
        raise NotImplementedError

    def remove(self, image: Image.Image, seed: int) -> Image.Image:
        raise NotImplementedError


class RnVPipeline(BasePipeline):
    """One-step RnV UI backend sharing a single Qwen-Image-2.1 backbone across LoRA adapters."""

    name = "rnv"

    def __init__(
        self,
        base_model: Optional[str] = None,
        transfer_lora: Optional[str] = None,
        transfer_balanced_lora: Optional[str] = None,
        transfer_identity_lora: Optional[str] = None,
        demakeup_lora: Optional[str] = None,
        device: Optional[str] = None,
        dtype_name: Optional[str] = None,
    ) -> None:
        import torch
        from pipeline_qwen_image_rnv import QwenImage21Pipeline_RnV

        self._torch = torch
        self.device = device or os.environ.get("RNV_DEVICE", "cuda")
        dtype_key = (dtype_name or os.environ.get("RNV_DTYPE", "bf16")).lower()
        dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
        if dtype_key not in dtype_map:
            raise ValueError(f"Unsupported RNV_DTYPE={dtype_key!r}; choose bf16, fp16, or fp32.")
        self.dtype = dtype_map[dtype_key]
        self._dtype_key = dtype_key
        self._cond_cache_lock = threading.Lock()
        self._cond_cache: OrderedDict[str, tuple] = OrderedDict()

        model_src = _resolve_base_model(base_model)
        tr_makeup = _resolve_lora_path(
            transfer_lora,
            ("RNV_TRANSFER_LORA_MAKEUP", "RNV_TRANSFER_LORA"),
            ("transfer/transfer_tau0p7.safetensors", "rnv_transfer_lora.safetensors", "rnv_transfer_vivid_lora.safetensors"),
            ("transfer_makeup", "transfer"),
            required=False,
        )
        tr_balanced = _resolve_lora_path(
            transfer_balanced_lora,
            ("RNV_TRANSFER_LORA_BALANCED",),
            ("transfer/transfer_tau0p8.safetensors", "rnv_transfer_balanced_lora.safetensors"),
            ("transfer_balanced",),
            required=False,
        )
        tr_identity = _resolve_lora_path(
            transfer_identity_lora,
            ("RNV_TRANSFER_LORA_FAITHFUL", "RNV_TRANSFER_LORA_IDENTITY", "RNV_TRANSFER_LORA_SUBTLE"),
            ("transfer/transfer_tau0p9.safetensors", "rnv_transfer_subtle_lora.safetensors", "rnv_transfer_identity_lora.safetensors"),
            ("transfer_subtle", "transfer_identity"),
            required=False,
        )
        dm_src = _resolve_lora_path(
            demakeup_lora,
            ("RNV_DEMAKEUP_LORA",),
            ("demakeup/demakeup.safetensors", "rnv_demakeup_lora.safetensors"),
            ("demakeup",),
            required=False,
        )

        any_transfer = tr_makeup or tr_balanced or tr_identity
        if not any_transfer and not dm_src:
            raise FileNotFoundError(
                "No RnV LoRA checkpoints found under ./checkpoints/. Download at least one weight file "
                "(e.g. checkpoints/transfer/transfer_tau0p7.safetensors or checkpoints/demakeup/demakeup.safetensors) "
                "or pass explicit CLI flags (--transfer_lora / --demakeup_lora)."
            )

        self.transfer_prompt = (CONFIGS_DIR / "transfer_prompt.txt").read_text(encoding="utf-8").strip()
        self.demakeup_prompt = (CONFIGS_DIR / "demakeup_prompt.txt").read_text(encoding="utf-8").strip()

        log.info("Loading Qwen-Image-2.1 from %s (%s on %s)...", model_src, dtype_key, self.device)
        self.pipe = QwenImage21Pipeline_RnV.from_pretrained(model_src, torch_dtype=self.dtype).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)

        mounted_by_path: Dict[str, str] = {}
        self.transfer_adapters: Dict[str, str] = {}
        if any_transfer:
            for mode_key, lora_file in (
                ("makeup", tr_makeup),
                ("balanced", tr_balanced),
                ("identity", tr_identity),
            ):
                resolved = lora_file or any_transfer
                if lora_file is None:
                    log.warning("Transfer mode %r LoRA not found; falling back to %s.", mode_key, Path(resolved).name)
                if resolved not in mounted_by_path:
                    adapter_name = f"transfer_{mode_key}"
                    self.pipe.load_rnv_lora(resolved, adapter_name=adapter_name)
                    mounted_by_path[resolved] = adapter_name
                self.transfer_adapters[mode_key] = mounted_by_path[resolved]

        self._has_demakeup = dm_src is not None
        if dm_src is not None:
            self.pipe.load_rnv_lora(dm_src, adapter_name="demakeup")

    def sync_device(self) -> None:
        if self._torch.cuda.is_available():
            self._torch.cuda.synchronize()

    def _get_cond_state(self, images: list[Image.Image], prompt: str) -> tuple | None:
        if MAX_COND_CACHE <= 0:
            return None
        key = _cond_cache_key(prompt, images, self._dtype_key)
        with self._cond_cache_lock:
            cached = self._cond_cache.get(key)
            if cached is not None:
                self._cond_cache.move_to_end(key)
                return cached

        pe, mask, packed, cond_shapes, cond_shape0 = self.pipe.encode_conditions(images, prompt)
        entry = (pe.detach().cpu(), mask.detach().cpu(), packed.detach().cpu(), cond_shapes, cond_shape0)
        del pe, mask, packed
        with self._cond_cache_lock:
            self._cond_cache[key] = entry
            self._cond_cache.move_to_end(key)
            while len(self._cond_cache) > MAX_COND_CACHE:
                self._cond_cache.popitem(last=False)
        return entry

    def transfer(
        self,
        source: Image.Image,
        reference: Image.Image,
        seed: int,
        mode: str = "makeup",
    ) -> Image.Image:
        if not self.transfer_adapters:
            raise FileNotFoundError("No makeup transfer LoRA is loaded. Place a transfer checkpoint under ./checkpoints/transfer/.")
        src_g = _ensure_grid32(source)
        ref_g = _ensure_grid32(reference)
        cond_state = self._get_cond_state([src_g, ref_g], self.transfer_prompt)
        adapter_name = self.transfer_adapters.get(mode, self.transfer_adapters["makeup"])
        self.pipe.set_rnv_adapter(adapter_name)
        dev = next(self.pipe.transformer.parameters()).device
        gen = self._torch.Generator(device=dev).manual_seed(int(seed))
        return self.pipe(
            image=src_g,
            cond=ref_g,
            prompt=self.transfer_prompt,
            generator=gen,
            cond_state=cond_state,
        )

    def remove(self, image: Image.Image, seed: int) -> Image.Image:
        if not self._has_demakeup:
            raise FileNotFoundError("Makeup removal LoRA is not loaded. Place demakeup.safetensors under ./checkpoints/demakeup/.")
        img_g = _ensure_grid32(image)
        cond_state = self._get_cond_state([img_g], self.demakeup_prompt)
        self.pipe.set_rnv_adapter("demakeup")
        dev = next(self.pipe.transformer.parameters()).device
        gen = self._torch.Generator(device=dev).manual_seed(int(seed))
        return self.pipe(
            image=img_g,
            cond=None,
            prompt=self.demakeup_prompt,
            generator=gen,
            cond_state=cond_state,
        )


class PreviewPipeline(BasePipeline):
    """CPU stand-in for UI preview when weights/GPU are unavailable."""

    name = "preview"

    @staticmethod
    def _lab(img: Image.Image) -> np.ndarray:
        return cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2LAB).astype(np.float32)

    @staticmethod
    def _rgb(lab: np.ndarray) -> Image.Image:
        return Image.fromarray(cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB))

    @staticmethod
    def _center_mask(width: int, height: int) -> np.ndarray:
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        xx /= max(width, 1)
        yy /= max(height, 1)
        m = np.exp(-(((xx - 0.5) / 0.22) ** 2 + ((yy - 0.58) / 0.28) ** 2))
        return m[..., None]

    def transfer(
        self,
        source: Image.Image,
        reference: Image.Image,
        seed: int,
        mode: str = "makeup",
    ) -> Image.Image:
        if reference.size != source.size:
            reference = reference.resize(source.size, Image.LANCZOS)
        src, ref = self._lab(source), self._lab(reference)
        m = self._center_mask(*source.size)
        strength = {"makeup": 0.65, "balanced": 0.50, "identity": 0.35}.get(mode, 0.65)
        mu_s, sd_s = src.reshape(-1, 3).mean(0), src.reshape(-1, 3).std(0) + 1e-6
        mu_r, sd_r = ref.reshape(-1, 3).mean(0), ref.reshape(-1, 3).std(0) + 1e-6
        moved = (src - mu_s) / sd_s * sd_r + mu_r
        moved[..., 0] = src[..., 0]
        return self._rgb(src * (1 - strength * m) + moved * strength * m)

    def remove(self, image: Image.Image, seed: int) -> Image.Image:
        rgb = np.asarray(image.convert("RGB"))
        smooth = cv2.bilateralFilter(rgb, 9, 40, 9)
        lab = self._lab(Image.fromarray(smooth))
        m = self._center_mask(*image.size)
        lab[..., 1:] = 128 + (lab[..., 1:] - 128) * (1 - 0.5 * m)
        return self._rgb(lab)


def load_pipeline(
    backend: Optional[str] = None,
    base_model: Optional[str] = None,
    transfer_lora: Optional[str] = None,
    transfer_balanced_lora: Optional[str] = None,
    transfer_identity_lora: Optional[str] = None,
    demakeup_lora: Optional[str] = None,
    device: Optional[str] = None,
) -> BasePipeline:
    mode = (backend or os.environ.get("RNV_BACKEND", "auto")).strip().lower()
    if mode == "preview":
        return PreviewPipeline()
    kwargs = dict(
        base_model=base_model,
        transfer_lora=transfer_lora,
        transfer_balanced_lora=transfer_balanced_lora,
        transfer_identity_lora=transfer_identity_lora,
        demakeup_lora=demakeup_lora,
        device=device,
    )
    if mode == "rnv":
        return RnVPipeline(**kwargs)
    try:
        import torch

        if torch.cuda.is_available() or bool(os.environ.get("SPACES_ZERO_GPU")):
            return RnVPipeline(**kwargs)
    except Exception:
        log.exception("Falling back to PreviewPipeline")
    log.warning("CUDA or weights unavailable under RNV_BACKEND=auto; running PreviewPipeline stand-in.")
    return PreviewPipeline()
