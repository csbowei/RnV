"""RnV interactive Gradio studio: one-step makeup transfer and makeup removal."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import numpy as np
from PIL import Image, ImageOps

from demo.align import (
    AUTO_MIN_RES,
    MIN_RES,
    FaceAligner,
    center_square,
    load_default_detector,
    snap_resolution,
)
from demo.pipeline import TRANSFER_MODES, load_pipeline

try:  # ZeroGPU on Hugging Face Spaces; no-op locally
    import spaces

    GPU = spaces.GPU(duration=90)
except ImportError:
    def GPU(fn):
        return fn

ROOT = Path(__file__).parent
LINKS = {  # leave empty to hide (or list in COMING_SOON to show as "Soon")
    "Paper": os.environ.get("RNV_PAPER_URL", ""),
    "Project": os.environ.get("RNV_PROJECT_URL", "https://csbowei.github.io/RnV/"),
    "Code": os.environ.get("RNV_CODE_URL", "https://github.com/csbowei/RnV"),
    "Models": os.environ.get("RNV_MODELS_URL", "https://huggingface.co/csbowei/RnV"),
    "Space": os.environ.get("RNV_SPACE_URL", "https://huggingface.co/spaces/csbowei/RnV-Makeup-Transfer"),
}
COMING_SOON = {"Paper"}
MAX_SIDE = 4096
DEFAULT_SEED = 42
MAX_SEED = 2**31 - 1

BALANCE_STOPS = ["Vivid", "Balanced", "Faithful"]

PIPE = None
ALIGNER = None


def _ensure_runtime() -> tuple:
    global PIPE, ALIGNER
    if PIPE is None:
        PIPE = load_pipeline()
    if ALIGNER is None:
        ALIGNER = FaceAligner(detector=load_default_detector())
    return PIPE, ALIGNER


# ---------------------------------------------------------------------------
# inference (timing strictly covers model forward/decode, excluding face align)
# ---------------------------------------------------------------------------
@GPU
def _run_transfer(
    source: Image.Image,
    reference: Image.Image,
    seed: int,
    mode: str,
) -> tuple[Image.Image, float]:
    pipe, _ = _ensure_runtime()
    pipe.sync_device()
    t0 = time.perf_counter()
    out = pipe.transfer(source, reference, seed, mode=mode)
    pipe.sync_device()
    return out, time.perf_counter() - t0


@GPU
def _run_remove(image: Image.Image, seed: int) -> tuple[Image.Image, float]:
    pipe, _ = _ensure_runtime()
    pipe.sync_device()
    t0 = time.perf_counter()
    out = pipe.remove(image, seed)
    pipe.sync_device()
    return out, time.perf_counter() - t0


def _load(img: Image.Image) -> Image.Image:
    img = ImageOps.exif_transpose(img).convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    return img


def _resolve_mode(balance_idx) -> str:
    try:
        idx = max(0, min(len(TRANSFER_MODES) - 1, int(round(float(balance_idx)))))
    except (TypeError, ValueError):
        idx = 0
    return TRANSFER_MODES[idx]


def _resolve_res(auto_res: bool, res_px, auto_px: float) -> int:
    """Snap Auto (from Source face/image size) or manual slider value into [256, 2048] (32-px step)."""
    if auto_res:
        return snap_resolution(auto_px, min_res=AUTO_MIN_RES)
    try:
        px = float(res_px if res_px is not None else 1024)
    except (TypeError, ValueError):
        px = 1024.0
    return snap_resolution(px, min_res=MIN_RES)


def _seed(seed, randomize: bool) -> int:
    if randomize:
        return random.randint(0, MAX_SEED)
    return DEFAULT_SEED if seed is None else int(seed)


def _format_stats(res: int, elapsed_s: float, has_crop: bool = False, run_uid: str = "") -> str:
    crop_html = ""
    if has_crop:
        crop_html = (
            '<span class="rnv-stat-sep"></span>'
            '<div class="rnv-view-seg" role="group" aria-label="Result view mode">'
            '<button type="button" class="rnv-view-btn is-active" data-role="view-mode-btn" data-view="full" '
            'aria-pressed="true" title="View full portrait with seamless paste-back">'
            '<svg viewBox="0 0 14 14" aria-hidden="true"><path d="M2 5V2h3M9 2h3v3M12 9v3H9M5 12H2V9"/></svg>'
            "<span>Full</span>"
            "</button>"
            '<button type="button" class="rnv-view-btn" data-role="view-mode-btn" data-view="crop" '
            'aria-pressed="false" title="View aligned square face crop (direct model output)">'
            '<svg viewBox="0 0 14 14" aria-hidden="true"><path d="M3.5 1.5v9h9M10.5 12.5v-9h-9"/></svg>'
            "<span>Aligned</span>"
            "</button>"
            "</div>"
        )
    uid_attr = f' data-run-uid="{run_uid}"' if run_uid else ""
    return (
        f'<div class="rnv-stats-pill"{uid_attr}>'
        f'<span class="rnv-stat-item"><span class="k">Resolution</span><span class="v">{res} &times; {res}</span></span>'
        f'<span class="rnv-stat-sep"></span>'
        f'<span class="rnv-stat-item"><span class="k">Inference</span><span class="v">{elapsed_s:.2f}s</span></span>'
        f"{crop_html}"
        f"</div>"
    )


def _no_face_error(role: str) -> gr.Error:
    return gr.Error(
        f"No face detected in the {role} image (even after padded retry). "
        "The face may occupy too much of the frame or be heavily occluded — "
        "try turning off 'Align face' to run directly."
    )


NO_CHANGE_4 = (gr.skip(), gr.skip(), gr.skip(), gr.skip())
SLIDER_CACHE_DIR = Path(tempfile.gettempdir()) / "rnv_slider_cache"
_LOSSLESS_LOCK = threading.Lock()
_LOSSLESS_MEM: OrderedDict[str, tuple[Image.Image, Image.Image, Image.Image | None, Image.Image | None]] = OrderedDict()
MAX_LOSSLESS_MEM = 64


def _stash_lossless_run(
    full_pair: tuple[Image.Image, Image.Image],
    crop_pair: tuple[Image.Image, Image.Image] | None = None,
) -> str:
    """Keep raw PIL outputs in a bounded RAM ring buffer (0 ms during inference; PNG encoded only on Download)."""
    uid = uuid.uuid4().hex[:12]
    cb, ca = (crop_pair[0], crop_pair[1]) if crop_pair is not None else (None, None)
    with _LOSSLESS_LOCK:
        _LOSSLESS_MEM[uid] = (full_pair[0], full_pair[1], cb, ca)
        while len(_LOSSLESS_MEM) > MAX_LOSSLESS_MEM:
            _LOSSLESS_MEM.popitem(last=False)
    return uid


def export_lossless_png(req_json: str):
    """On-demand lossless 24-bit PNG export triggered only when user clicks Download."""
    try:
        req = json.loads(req_json or "{}")
    except Exception:
        return gr.skip()
    uid = str(req.get("uid", ""))
    use_crop = bool(req.get("crop", False))
    try:
        mix_pct = float(req.get("mix", 100.0))
    except (TypeError, ValueError):
        mix_pct = 100.0
    safe_name = Path(str(req.get("name", "rnv_result.png"))).name
    if not safe_name.lower().endswith(".png"):
        safe_name += ".png"

    with _LOSSLESS_LOCK:
        entry = _LOSSLESS_MEM.get(uid)
    if entry is None:
        raise gr.Error("Lossless cache for this earlier run has expired; please re-run once to export lossless PNG.")

    full_b, full_a, crop_b, crop_a = entry
    before_im = crop_b if (use_crop and crop_b is not None and crop_a is not None) else full_b
    after_im = crop_a if (use_crop and crop_b is not None and crop_a is not None) else full_a

    if mix_pct < 99.5:
        alpha = max(0.0, min(1.0, mix_pct / 100.0))
        b_np = np.asarray(before_im, dtype=np.float32)
        a_np = np.asarray(after_im, dtype=np.float32)
        if b_np.shape != a_np.shape:
            before_im = before_im.resize(after_im.size, Image.LANCZOS)
            b_np = np.asarray(before_im, dtype=np.float32)
        out_im = Image.fromarray(np.clip(b_np * (1.0 - alpha) + a_np * alpha + 0.5, 0.0, 255.0).astype(np.uint8))
    else:
        out_im = after_im

    exp_root = SLIDER_CACHE_DIR / "lossless_exports"
    out_dir = exp_root / uuid.uuid4().hex[:10]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / safe_name
    out_im.save(out_path, format="PNG", compress_level=1)

    dirs = sorted([d for d in exp_root.iterdir() if d.is_dir()], key=lambda p: p.stat().st_mtime)
    for old_d in dirs[:-30]:
        shutil.rmtree(old_d, ignore_errors=True)
    return str(out_path)


def _source_digest(img: Image.Image) -> str:
    arr = np.asarray(img)
    return hashlib.blake2b(np.ascontiguousarray(arr[::4, ::4]).tobytes(), digest_size=12).hexdigest()


def _prune_slider_cache() -> None:
    for pat in ("b_*.jpg", "out_*.jpg"):
        files = sorted(SLIDER_CACHE_DIR.glob(pat), key=lambda p: p.stat().st_mtime)
        for old in files[:-160]:
            try:
                old.unlink()
            except OSError:
                pass


def _fast_slider_pair(pair: tuple[Image.Image, Image.Image]) -> tuple[str, str]:
    """Save 4:4:4 high-fidelity JPEGs (`subsampling=0`) for ~7x smaller/faster browser slider display."""
    SLIDER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    before, after = pair
    b_hash = _source_digest(before)
    src_cache = SLIDER_CACHE_DIR / f"src_{before.size[0]}x{before.size[1]}_{b_hash}.jpg"
    if not src_cache.is_file():
        before.save(src_cache, format="JPEG", quality=93, subsampling=0)

    uid = uuid.uuid4().hex[:12]
    before_path = SLIDER_CACHE_DIR / f"b_{uid}.jpg"
    try:
        os.link(src_cache, before_path)
    except OSError:
        shutil.copy2(src_cache, before_path)

    after_path = SLIDER_CACHE_DIR / f"out_{uid}.jpg"
    after.save(after_path, format="JPEG", quality=93, subsampling=0)
    _prune_slider_cache()
    return str(before_path), str(after_path)


def transfer(source, reference, balance, align, auto_res, res_px, seed, randomize):
    if source is None or reference is None:
        gr.Warning("Upload a source face and a reference makeup photo, or pick them from the examples below.")
        return NO_CHANGE_4
    _, aligner = _ensure_runtime()
    seed = _seed(seed, randomize)
    mode_key = _resolve_mode(balance)
    src_img = _load(source)
    ref_img = _load(reference)

    if align:
        if not aligner.available:
            raise gr.Error("Face detector weights are unavailable. Please turn off 'Align face' to run directly.")
        src_geom = aligner.detect_geometry(src_img)
        if src_geom is None:
            raise _no_face_error("Source")
        ref_geom = aligner.detect_geometry(ref_img)
        if ref_geom is None:
            raise _no_face_error("Reference")

        target_res = _resolve_res(bool(auto_res), res_px, src_geom.crop_side)
        src_rec = aligner.warp_from_geometry(src_img, src_geom, target_res)
        ref_rec = aligner.warp_from_geometry(ref_img, ref_geom, target_res)
        out, elapsed_s = _run_transfer(src_rec.face, ref_rec.face, seed, mode_key)
        pair = aligner.paste_back_pair(src_rec, out, max_side=MAX_SIDE)
        crop_pair = (src_rec.face, out)
        run_uid = _stash_lossless_run(pair, crop_pair)
        return (
            _fast_slider_pair(pair),
            _fast_slider_pair(crop_pair),
            seed,
            _format_stats(target_res, elapsed_s, has_crop=True, run_uid=run_uid),
        )

    target_res = _resolve_res(bool(auto_res), res_px, min(src_img.size))
    src_in = center_square(src_img, target_res)
    ref_in = center_square(ref_img, target_res)
    out, elapsed_s = _run_transfer(src_in, ref_in, seed, mode_key)
    pair = (src_in, out)
    run_uid = _stash_lossless_run(pair, None)
    return (
        _fast_slider_pair(pair),
        None,
        seed,
        _format_stats(target_res, elapsed_s, has_crop=False, run_uid=run_uid),
    )


def remove(image, align, auto_res, res_px, seed, randomize):
    if image is None:
        gr.Warning("Upload a portrait with makeup, or pick one from the examples below.")
        return NO_CHANGE_4
    _, aligner = _ensure_runtime()
    seed = _seed(seed, randomize)
    img = _load(image)

    if align:
        if not aligner.available:
            raise gr.Error("Face detector weights are unavailable. Please turn off 'Align face' to run directly.")
        geom = aligner.detect_geometry(img)
        if geom is None:
            raise _no_face_error("Portrait")

        target_res = _resolve_res(bool(auto_res), res_px, geom.crop_side)
        rec = aligner.warp_from_geometry(img, geom, target_res)
        out, elapsed_s = _run_remove(rec.face, seed)
        pair = aligner.paste_back_pair(rec, out, max_side=MAX_SIDE)
        crop_pair = (rec.face, out)
        run_uid = _stash_lossless_run(pair, crop_pair)
        return (
            _fast_slider_pair(pair),
            _fast_slider_pair(crop_pair),
            seed,
            _format_stats(target_res, elapsed_s, has_crop=True, run_uid=run_uid),
        )

    target_res = _resolve_res(bool(auto_res), res_px, min(img.size))
    img_in = center_square(img, target_res)
    out, elapsed_s = _run_remove(img_in, seed)
    pair = (img_in, out)
    run_uid = _stash_lossless_run(pair, None)
    return (
        _fast_slider_pair(pair),
        None,
        seed,
        _format_stats(target_res, elapsed_s, has_crop=False, run_uid=run_uid),
    )


# ---------------------------------------------------------------------------
# examples (lightweight @2x preview thumbnails for gallery; full-res on click)
# ---------------------------------------------------------------------------
GALLERY_CACHE_DIR = Path(tempfile.gettempdir()) / "rnv_gallery_thumbs"


def _files(sub: str):
    return sorted(str(p) for p in (ROOT / "examples" / sub).glob("*.jpg"))


def _gallery_thumbs(paths: list[str], max_side: int = 320) -> list[str]:
    GALLERY_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    thumbs: list[str] = []
    for p_str in paths:
        p = Path(p_str)
        st = p.stat()
        key = hashlib.blake2b(f"{p.name}:{st.st_size}:{st.st_mtime_ns}:{max_side}".encode(), digest_size=8).hexdigest()
        out = GALLERY_CACHE_DIR / f"th_{key}_{p.stem}.jpg"
        if not out.is_file():
            with Image.open(p) as raw:
                im = ImageOps.exif_transpose(raw).convert("RGB")
            if max(im.size) > max_side:
                im.thumbnail((max_side, max_side), Image.LANCZOS)
            im.save(out, format="JPEG", quality=82, optimize=True)
        thumbs.append(str(out))
    return thumbs


def _res_tier_label(px: int) -> str:
    if px <= 608:
        return "512"
    if px <= 896:
        return "768"
    if px <= 1152:
        return "1K"
    if px <= 1472:
        return "1.3K"
    if px <= 1760:
        return "1.5K"
    return "2K"


def _compute_source_badges(paths: list[str], aligner: FaceAligner | None = None) -> list[list]:
    GALLERY_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    sig_str = "|".join(f"{Path(p).name}:{Path(p).stat().st_size}:{Path(p).stat().st_mtime_ns}" for p in paths)
    sig = hashlib.blake2b(sig_str.encode(), digest_size=10).hexdigest()
    cache_fp = GALLERY_CACHE_DIR / f"src_badges_{sig}.json"
    if cache_fp.is_file():
        try:
            return json.loads(cache_fp.read_text(encoding="utf-8"))
        except Exception:
            pass

    if aligner is None:
        aligner = FaceAligner(detector=load_default_detector())
    badges: list[list] = []
    has_det = aligner.available
    for p_str in paths:
        with Image.open(p_str) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
        if has_det:
            geom = aligner.detect_geometry(im)
            raw_px = geom.crop_side if geom is not None else float(min(im.size))
        else:
            raw_px = float(min(im.size))
        snapped = snap_resolution(raw_px, min_res=AUTO_MIN_RES)
        badges.append([_res_tier_label(snapped), int(snapped)])

    if has_det:
        try:
            cache_fp.write_text(json.dumps(badges), encoding="utf-8")
        except OSError:
            pass
    return badges


SOURCES = _files("source")
REFERENCES = _files("reference")
MAKEUP = _files("makeup") or REFERENCES


def pick(paths):
    def _pick(evt: gr.SelectData):
        return paths[evt.index]
    return _pick


def gallery(items, label: str, extra_classes: list[str]):
    return gr.Gallery(
        value=_gallery_thumbs(items),
        label=label,
        height="auto",
        allow_preview=False,
        interactive=False,
        object_fit="cover",
        elem_classes=["rnv-gallery", *extra_classes],
    )


# ---------------------------------------------------------------------------
# UI (Obsidian & Rosé editorial studio)
# ---------------------------------------------------------------------------
TIPS = {
    "align": "Detects, aligns, and crops faces, then pastes the result back.",
    "mode": (
        '<div class="rnv-tip-lead">Switches makeup transfer strength:</div>'
        '<ul class="rnv-tip-list">'
        "<li><b>Vivid</b>: Reproduces the full makeup look, including foundation and base coverage.</li>"
        "<li><b>Balanced</b>: Balances rich makeup reproduction with natural skin-tone blending.</li>"
        "<li><b>Faithful</b>: Preserves original skin tone and natural complexion, focusing on eye, lip, and cheek makeup.</li>"
        "</ul>"
    ),
    "opacity": "Post-inference layer opacity: linearly blends the generated result over the original photo without re-running the model.",
    "res": "Inference resolution (256–2048 px); Auto matches the aligned Source face crop size.",
    "src_examples": "Corner badge shows the aligned face-crop size tier, which determines the Auto inference resolution.",
}


def _fader_html(role: str, pct: float, aria: str, dots: list[float] | None = None) -> str:
    dots_html = "".join(f'<span class="rnv-fader-dot" style="left:{d:.4f}%"></span>' for d in (dots or []))
    return (
        f'<div class="rnv-fader" data-role="{role}" tabindex="0" role="slider" aria-label="{aria}">'
        f'<div class="rnv-fader-rail">'
        f'<div class="rnv-fader-fill" style="width:{pct:.4f}%"></div>'
        f"{dots_html}"
        f'<div class="rnv-fader-thumb" style="left:{pct:.4f}%"><span class="rnv-thumb-halo"></span></div>'
        f"</div>"
        f"</div>"
    )


def _resolution_row_html() -> str:
    # Exact percentages on [256, 2048] (span = 1792): 512 -> 14.2857%, 1024 -> 42.8571%, 2048 -> 100%
    return f"""
  <div class="rnv-p-row rnv-p-res">
    <div class="rnv-p-head">
      <span class="rnv-head-l"><span class="rnv-k">Resolution</span><span class="rnv-help" tabindex="0" data-tip="res">?</span></span>
      <span class="rnv-v" data-role="res-badge">Auto</span>
    </div>
    <div class="rnv-res-dual">
      <button type="button" class="rnv-auto-pill is-active" data-role="res-auto-btn">
        <span class="rnv-auto-dot"></span>
        <span class="rnv-auto-main">Auto</span>
        <span class="rnv-auto-sub">Recommended</span>
      </button>
      <div class="rnv-res-custom is-dim" data-role="res-custom-wrap">
        {_fader_html("res-fader", 42.8571, "Custom inference resolution", [0.0, 14.2857, 42.8571, 100.0])}
        <div class="rnv-res-ticks">
          <button type="button" class="rnv-tick is-key" style="left:14.2857%" data-val="512">512</button>
          <button type="button" class="rnv-tick is-key is-selected" style="left:42.8571%" data-val="1024">1024</button>
          <button type="button" class="rnv-tick is-key is-end" style="left:100%" data-val="2048">2048</button>
        </div>
      </div>
    </div>
  </div>"""


def _footer_row_html() -> str:
    return """
  <div class="rnv-p-row rnv-p-foot">
    <div class="rnv-foot-left">
      <button type="button" class="rnv-chk is-on" data-role="align-btn" role="checkbox" aria-checked="true">
        <span class="rnv-chk-box"><svg viewBox="0 0 12 12"><polyline points="2.2 6.2 5.0 9.0 9.8 3.4"/></svg></span>
        <span class="rnv-chk-txt">Align face</span>
      </button>
      <span class="rnv-help" tabindex="0" data-tip="align">?</span>
    </div>
    <div class="rnv-foot-right">
      <span class="rnv-k">Seed</span>
      <input type="number" class="rnv-seed-inp" value="42" min="0" max="2147483647" step="1" data-role="seed-inp" aria-label="Seed">
      <button type="button" class="rnv-rand-pill" data-role="rand-btn" aria-pressed="false">Random</button>
    </div>
  </div>"""


def _transfer_panel_html() -> str:
    return f"""
<div class="rnv-ctrl-panel" id="rnv-panel-transfer" data-prefix="t">
  <div class="rnv-p-row rnv-p-grid2">
    <div class="rnv-p-cell rnv-p-cell-mode">
      <div class="rnv-p-head">
        <span class="rnv-head-l"><span class="rnv-k rnv-k-mode">Transfer Mode</span><span class="rnv-help" tabindex="0" data-tip="mode">?</span></span>
        <span class="rnv-v" data-role="bal-badge">Vivid</span>
      </div>
      {_fader_html("bal-fader", 0.0, "Transfer mode (Vivid, Balanced, Faithful)", [0.0, 50.0, 100.0])}
      <div class="rnv-stops-row">
        <button type="button" class="rnv-stop is-active" data-stop="0">Vivid</button>
        <button type="button" class="rnv-stop" data-stop="1">Balanced</button>
        <button type="button" class="rnv-stop" data-stop="2">Faithful</button>
      </div>
    </div>
    <div class="rnv-p-cell">
      <div class="rnv-p-head">
        <span class="rnv-head-l"><span class="rnv-k">Blend Opacity</span><span class="rnv-help" tabindex="0" data-tip="opacity">?</span></span>
        <span class="rnv-v" data-role="mix-badge">100%</span>
      </div>
      {_fader_html("mix-fader", 100.0, "Frontend blend opacity", [0.0, 50.0, 100.0])}
      <div class="rnv-stops-row">
        <button type="button" class="rnv-stop" data-mix="0">0%</button>
        <button type="button" class="rnv-stop" data-mix="50">50%</button>
        <button type="button" class="rnv-stop is-active" data-mix="100">100%</button>
      </div>
    </div>
  </div>
  {_resolution_row_html()}
  {_footer_row_html()}
</div>"""


def _removal_panel_html() -> str:
    return f"""
<div class="rnv-ctrl-panel" id="rnv-panel-removal" data-prefix="r">
  {_resolution_row_html()}
  {_footer_row_html()}
</div>"""


def _history_bar_html(prefix: str) -> str:
    return f"""
<div class="rnv-hist-card" id="rnv-hist-{prefix}" data-prefix="{prefix}">
  <div class="rnv-hist-meta">
    <span class="rnv-hist-title">History</span>
    <span class="rnv-hist-count" data-role="hist-count">0 / 0</span>
  </div>
  <button type="button" class="rnv-hist-nav" data-role="hist-prev" aria-label="Previous result" title="Previous" disabled>&lsaquo;</button>
  <div class="rnv-hist-track" data-role="hist-track" tabindex="0" aria-label="Generation history"></div>
  <button type="button" class="rnv-hist-nav" data-role="hist-next" aria-label="Next result" title="Next" disabled>&rsaquo;</button>
  <button type="button" class="rnv-hist-clear" data-role="hist-clear" aria-label="Clear history" title="Clear history">&times;</button>
</div>"""


def _build_head(src_badges: list[list]) -> str:
    return f"""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Cormorant:ital,wght@0,300;0,400;0,500;1,300;1,400&family=Manrope:wght@300;400;500;600&display=swap" rel="stylesheet">
<script>
(function () {{
  var TIPS = {TIPS!r};
  var BAL_LABELS = {BALANCE_STOPS!r};
  var SRC_BADGES = {src_badges!r};
  var tipEl = null;
  var currentMixPct = 100;
  var customBlobUrl = null;

  function ensureTipEl() {{
    if (tipEl || !document.body) return tipEl;
    tipEl = document.createElement("div");
    tipEl.className = "rnv-floating-tip";
    tipEl.setAttribute("role", "tooltip");
    document.body.appendChild(tipEl);
    return tipEl;
  }}

  function plainTipText(html) {{
    return String(html || "").replace(/<[^>]+>/g, " ").replace(/\\s+/g, " ").trim();
  }}

  function showTip(anchor) {{
    var el = ensureTipEl();
    if (!el) return;
    var key = anchor.getAttribute("data-tip") || "align";
    el.innerHTML = TIPS[key] || TIPS.align;
    var r = anchor.getBoundingClientRect();
    var left = Math.min(Math.max(r.left + r.width / 2, 188), window.innerWidth - 188);
    var below = r.top < 175;
    el.classList.toggle("is-below", below);
    el.style.left = left + "px";
    el.style.top = (below ? (r.bottom + 10) : (r.top - 10)) + "px";
    el.classList.add("on");
  }}

  function hideTip() {{
    if (tipEl) tipEl.classList.remove("on");
  }}

  function setGradioNum(id, val) {{
    var inp = document.querySelector("#" + id + ' input[type="number"]');
    if (!inp) return;
    var str = String(val);
    if (inp.value !== str) {{
      var setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value").set;
      setter.call(inp, str);
      inp.dispatchEvent(new Event("input", {{ bubbles: true }}));
    }}
  }}

  function setGradioBool(id, want) {{
    var inp = document.querySelector("#" + id + ' input[type="checkbox"]');
    if (!inp) return;
    if (inp.checked !== !!want) {{
      inp.click();
    }}
  }}

  // Pure 120fps GPU-composited Makeup Mix via CSS custom property on `#t_out_stage`
  // (immune to Svelte rewriting inline `clip-path` style when dragging the comparison slider)
  function applyFrontendMix(pct) {{
    currentMixPct = Math.max(0, Math.min(100, pct));
    var stage = document.getElementById("t_out_stage");
    if (!stage) return;
    stage.style.setProperty("--rnv-mix-alpha", (currentMixPct / 100).toFixed(4));
  }}

  function setGradioText(id, val) {{
    var el = document.querySelector("#" + id + " textarea, #" + id + " input");
    if (!el) return false;
    var proto = el.tagName === "TEXTAREA" ? window.HTMLTextAreaElement.prototype : window.HTMLInputElement.prototype;
    var setter = Object.getOwnPropertyDescriptor(proto, "value").set;
    setter.call(el, String(val));
    el.dispatchEvent(new Event("input", {{ bubbles: true }}));
    return true;
  }}

  function bindStageDownload(stage, pfx) {{
    if (!stage || stage.dataset.dlBound === "1") return;
    stage.dataset.dlBound = "1";
    stage.addEventListener("click", function (e) {{
      var dl = e.target && e.target.closest && e.target.closest('a[download], a[data-testid="download-link"]');
      if (!dl) return;
      var st = histStore[pfx];
      var item = st ? ((st.idx >= 0 && st.idx < st.items.length) ? st.items[st.idx] : st.currentItem) : null;
      if (!item || !item.runUid) return;
      e.preventDefault();
      e.stopPropagation();
      var useCrop = !!(st.cropView && item.hasCrop);
      var mixVal = pfx === "t" ? currentMixPct : 100;
      var dlName = (pfx === "t" && mixVal < 99.5)
        ? ("rnv_mix_" + Math.round(mixVal) + "pct" + (useCrop ? "_aligned" : "") + ".png")
        : (useCrop ? item.cropDownloadName : item.downloadName);
      var reqStr = JSON.stringify({{
        uid: item.runUid,
        crop: useCrop,
        mix: mixVal,
        name: dlName,
        ts: Date.now(),
      }});
      if (setGradioText("rnv_dl_req", reqStr)) {{
        var trig = document.getElementById("rnv_dl_trigger");
        if (trig) trig.click();
      }}
    }}, true);
  }}

  window.__rnvOnLosslessReady = function (fileObj) {{
    var url = "";
    var name = "rnv_result.png";
    if (fileObj) {{
      url = typeof fileObj === "string" ? fileObj : (fileObj.url || "");
      if (fileObj.orig_name) name = fileObj.orig_name;
    }}
    if (!url) {{
      var sink = document.getElementById("rnv_dl_out");
      var a = sink ? sink.querySelector("a[href]") : null;
      if (a && a.href) {{
        url = a.href;
        if (a.download) name = a.download;
      }}
    }}
    if (!url) return;
    var tmp = document.createElement("a");
    tmp.href = toAbsUrl(url);
    tmp.download = name;
    document.body.appendChild(tmp);
    tmp.click();
    document.body.removeChild(tmp);
  }};

  // Smooth spring/drag pointer controller for `.rnv-fader`
  function mountFader(el, opts) {{
    var rail = el.querySelector(".rnv-fader-rail");
    var fill = el.querySelector(".rnv-fader-fill");
    var thumb = el.querySelector(".rnv-fader-thumb");
    var dragging = false;

    function setVisualPct(pct, animate) {{
      pct = Math.max(0, Math.min(100, pct));
      el.classList.toggle("is-dragging", !animate);
      fill.style.width = pct.toFixed(4) + "%";
      thumb.style.left = pct.toFixed(4) + "%";
    }}

    function pctFromEvent(e) {{
      var r = rail.getBoundingClientRect();
      if (r.width <= 0) return 0;
      return Math.max(0, Math.min(100, ((e.clientX - r.left) / r.width) * 100));
    }}

    el.addEventListener("pointerdown", function (e) {{
      if (e.button !== 0 && e.pointerType === "mouse") return;
      e.preventDefault();
      dragging = true;
      el.setPointerCapture(e.pointerId);
      opts.onStart && opts.onStart();
      var rawPct = pctFromEvent(e);
      // Smooth glide on initial click, instant follow on subsequent pointermove
      opts.onMove(rawPct, true);
    }});

    el.addEventListener("pointermove", function (e) {{
      if (!dragging) return;
      var rawPct = pctFromEvent(e);
      opts.onMove(rawPct, false);
    }});

    function finishDrag(e) {{
      if (!dragging) return;
      dragging = false;
      try {{ el.releasePointerCapture(e.pointerId); }} catch (_) {{}}
      var rawPct = pctFromEvent(e);
      opts.onEnd(rawPct);
    }}

    el.addEventListener("pointerup", finishDrag);
    el.addEventListener("pointercancel", finishDrag);
    return {{ setVisualPct: setVisualPct }};
  }}

  function bindPanel(panel) {{
    if (!panel || panel.dataset.bound === "1") return;
    panel.dataset.bound = "1";
    var pfx = panel.dataset.prefix;

    // 1) Tooltips on all (?) triggers inside panel
    var helps = panel.querySelectorAll(".rnv-help[data-tip]");
    for (var hi = 0; hi < helps.length; hi++) {{
      (function (h) {{
        var k = h.getAttribute("data-tip") || "align";
        h.setAttribute("aria-label", plainTipText(TIPS[k] || TIPS.align));
        h.addEventListener("mouseenter", function (e) {{ showTip(e.currentTarget); }});
        h.addEventListener("mouseleave", hideTip);
        h.addEventListener("focus", function (e) {{ showTip(e.currentTarget); }});
        h.addEventListener("blur", hideTip);
      }})(helps[hi]);
    }}

    // 2) Fidelity 3-stop smooth spring fader (Transfer only)
    var balEl = panel.querySelector('[data-role="bal-fader"]');
    var balBadge = panel.querySelector('[data-role="bal-badge"]');
    var balStops = panel.querySelectorAll("[data-stop]");
    if (balEl) {{
      var balCtrl = mountFader(balEl, {{
        onMove: function (rawPct, isClick) {{
          if (isClick) {{
            var snapIdx = Math.round((rawPct / 100) * 2);
            commitBal(snapIdx, true);
          }} else {{
            balCtrl.setVisualPct(rawPct, false);
            var nearIdx = Math.round((rawPct / 100) * 2);
            balBadge.textContent = BAL_LABELS[nearIdx];
            for (var i = 0; i < balStops.length; i++) balStops[i].classList.toggle("is-active", i === nearIdx);
          }}
        }},
        onEnd: function (rawPct) {{
          commitBal(Math.round((rawPct / 100) * 2), true);
        }},
      }});

      function commitBal(idx, animate) {{
        idx = Math.max(0, Math.min(2, idx));
        balCtrl.setVisualPct(idx * 50, animate);
        balBadge.textContent = BAL_LABELS[idx];
        for (var i = 0; i < balStops.length; i++) {{
          balStops[i].classList.toggle("is-active", i === idx);
        }}
        setGradioNum(pfx + "_state_balance", idx);
      }}

      for (var bi = 0; bi < balStops.length; bi++) {{
        (function (btn) {{
          btn.addEventListener("click", function () {{
            commitBal(parseInt(btn.dataset.stop, 10) || 0, true);
          }});
        }})(balStops[bi]);
      }}
    }}

    // 3) Pure frontend 120fps Makeup Mix fader (Transfer only)
    var mixEl = panel.querySelector('[data-role="mix-fader"]');
    var mixBadge = panel.querySelector('[data-role="mix-badge"]');
    var mixBtns = panel.querySelectorAll("[data-mix]");
    if (mixEl) {{
      var mixCtrl = mountFader(mixEl, {{
        onMove: function (rawPct, isClick) {{
          setMix(rawPct, isClick);
        }},
        onEnd: function (rawPct) {{
          setMix(rawPct, true);
        }},
      }});

      function setMix(pct, animate) {{
        var rounded = Math.max(0, Math.min(100, Math.round(pct)));
        mixCtrl.setVisualPct(animate ? rounded : pct, animate);
        mixBadge.textContent = rounded + "%";
        for (var i = 0; i < mixBtns.length; i++) {{
          mixBtns[i].classList.toggle("is-active", parseInt(mixBtns[i].dataset.mix, 10) === rounded);
        }}
        applyFrontendMix(animate ? rounded : pct);
      }}

      for (var mi = 0; mi < mixBtns.length; mi++) {{
        (function (btn) {{
          btn.addEventListener("click", function () {{
            setMix(parseInt(btn.dataset.mix, 10) || 0, true);
          }});
        }})(mixBtns[mi]);
      }}
    }}

    // 4) Dual-mode Resolution: Auto (Recommended) vs 256..2048 (step=32) smooth fader
    var autoBtn = panel.querySelector('[data-role="res-auto-btn"]');
    var customWrap = panel.querySelector('[data-role="res-custom-wrap"]');
    var resEl = panel.querySelector('[data-role="res-fader"]');
    var resBadge = panel.querySelector('[data-role="res-badge"]');
    var resTicks = panel.querySelectorAll(".rnv-tick");
    var isAuto = true;
    var curPx = 1024;

    function pxToPct(px) {{
      return ((px - 256) / (2048 - 256)) * 100;
    }}
    function pctToSteppedPx(pct) {{
      var raw = 256 + (pct / 100) * (2048 - 256);
      return Math.max(256, Math.min(2048, Math.round(raw / 32) * 32));
    }}

    var resCtrl = mountFader(resEl, {{
      onStart: function () {{
        if (isAuto) updateResMode(false, curPx, false);
      }},
      onMove: function (rawPct, isClick) {{
        var snapped = pctToSteppedPx(rawPct);
        if (isClick) {{
          updateResMode(false, snapped, true);
        }} else {{
          resCtrl.setVisualPct(rawPct, false);
          curPx = snapped;
          resBadge.innerHTML = snapped + " &times; " + snapped + " px";
          syncTickHighlight(snapped);
          setGradioNum(pfx + "_state_res_px", snapped);
        }}
      }},
      onEnd: function (rawPct) {{
        updateResMode(false, pctToSteppedPx(rawPct), true);
      }},
    }});

    function syncTickHighlight(px) {{
      for (var i = 0; i < resTicks.length; i++) {{
        var tv = parseInt(resTicks[i].dataset.val, 10);
        resTicks[i].classList.toggle("is-selected", tv === px);
      }}
    }}

    function updateResMode(autoMode, pxVal, animate) {{
      isAuto = !!autoMode;
      if (pxVal !== undefined) {{
        curPx = Math.max(256, Math.min(2048, Math.round(pxVal / 32) * 32));
      }}
      resCtrl.setVisualPct(pxToPct(curPx), animate !== false);
      syncTickHighlight(curPx);

      autoBtn.classList.toggle("is-active", isAuto);
      autoBtn.classList.toggle("is-dim", !isAuto);
      customWrap.classList.toggle("is-active", !isAuto);
      customWrap.classList.toggle("is-dim", isAuto);

      resBadge.innerHTML = isAuto ? "Auto" : (curPx + " &times; " + curPx + " px");
      setGradioBool(pfx + "_state_auto_res", isAuto);
      setGradioNum(pfx + "_state_res_px", curPx);
    }}

    autoBtn.addEventListener("click", function () {{ updateResMode(true, curPx, true); }});
    customWrap.addEventListener("click", function (e) {{
      if (e.target.closest(".rnv-tick") || e.target.closest(".rnv-fader")) return;
      if (isAuto) updateResMode(false, curPx, true);
    }});
    for (var ti = 0; ti < resTicks.length; ti++) {{
      (function (tBtn) {{
        tBtn.addEventListener("click", function (e) {{
          e.stopPropagation();
          updateResMode(false, parseInt(tBtn.dataset.val, 10) || 1024, true);
        }});
      }})(resTicks[ti]);
    }}

    // 5) Align face checkbox & Seed + Random
    var alignBtn = panel.querySelector('[data-role="align-btn"]');
    var alignOn = true;
    alignBtn.addEventListener("click", function () {{
      alignOn = !alignOn;
      alignBtn.classList.toggle("is-on", alignOn);
      alignBtn.setAttribute("aria-checked", String(alignOn));
      setGradioBool(pfx + "_state_align", alignOn);
    }});

    var seedInp = panel.querySelector('[data-role="seed-inp"]');
    var randBtn = panel.querySelector('[data-role="rand-btn"]');
    var randOn = false;
    seedInp.addEventListener("input", function () {{
      var v = Math.max(0, Math.min(2147483647, parseInt(seedInp.value, 10) || 0));
      setGradioNum(pfx + "_state_seed", v);
    }});
    randBtn.addEventListener("click", function () {{
      randOn = !randOn;
      randBtn.classList.toggle("is-on", randOn);
      randBtn.setAttribute("aria-pressed", String(randOn));
      seedInp.classList.toggle("is-dim", randOn);
      setGradioBool(pfx + "_state_rand", randOn);
    }});
  }}

  function trimBlockLabels() {{
    var tags = document.querySelectorAll('.rnv-card [data-testid="block-label"], .rnv-gallery [data-testid="block-label"]');
    for (var i = 0; i < tags.length; i++) {{
      for (var n = tags[i].firstChild; n; n = n.nextSibling) {{
        if (n.nodeType === 3 && n.nodeValue && n.nodeValue.charAt(0) === " ") {{
          n.nodeValue = n.nodeValue.replace(/^\\s+/, "");
        }}
      }}
    }}
  }}

  // ---------------- Zero-drift cursor-anchored Pan & Zoom on Result Stage ----------------
  var zoomControllers = {{}};

  function bindStageZoom(stage) {{
    if (!stage || stage.dataset.zoomBound === "1") return;
    stage.dataset.zoomBound = "1";
    var state = {{ z: 1, tx: 0, ty: 0, panning: false, sx: 0, sy: 0, stx: 0, sty: 0 }};

    function getWrap() {{
      var img = stage.querySelector('[data-testid="imageslider-image"]');
      return (img && img.closest(".wrap")) || stage.querySelector(".slider-wrap");
    }}

    function syncClip() {{
      if (state.z <= 1.0005) return;
      var wrap = getWrap();
      var slider = stage.querySelector('[data-testid="slider"]');
      if (!wrap || !slider) return;
      var wr = wrap.getBoundingClientRect();
      if (wr.width <= 0) return;
      var sr = slider.getBoundingClientRect();
      var xDiv = (sr.left + sr.width * 0.5) - wr.left;
      var pct = Math.max(0, Math.min(100, ((xDiv - state.tx) / (wr.width * state.z)) * 100));
      stage.style.setProperty("--rnv-clip-left", pct.toFixed(4) + "%");
    }}

    function ensureSliderObs() {{
      var slider = stage.querySelector('[data-testid="slider"]');
      if (slider && slider.dataset.zoomObs !== "1") {{
        slider.dataset.zoomObs = "1";
        new MutationObserver(syncClip).observe(slider, {{ attributes: true, attributeFilter: ["style"] }});
      }}
    }}

    function apply() {{
      var zoomed = state.z > 1.0005;
      stage.classList.toggle("is-zoomed", zoomed);
      stage.style.setProperty("--rnv-zx", state.tx.toFixed(2) + "px");
      stage.style.setProperty("--rnv-zy", state.ty.toFixed(2) + "px");
      stage.style.setProperty("--rnv-zs", state.z.toFixed(5));
      if (zoomed) {{
        ensureSliderObs();
        syncClip();
      }}
    }}

    function reset() {{
      if (state.z === 1 && state.tx === 0 && state.ty === 0) return;
      state.z = 1;
      state.tx = 0;
      state.ty = 0;
      state.panning = false;
      stage.classList.remove("is-panning");
      apply();
    }}

    function isInteractiveChild(target) {{
      return !!(target && target.closest && target.closest('[data-testid="slider"], .icon-button-wrapper, .icon-buttons, button, a, [data-role="view-mode-btn"]'));
    }}

    // Capture wheel before Gradio's internal ImageSlider handler to prevent zoom drift
    stage.addEventListener("wheel", function (e) {{
      var wrap = getWrap();
      if (!wrap) return;
      var r = wrap.getBoundingClientRect();
      if (r.width <= 0 || r.height <= 0) return;
      if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) return;
      e.preventDefault();
      e.stopPropagation();

      var cx = e.clientX - r.left;
      var cy = e.clientY - r.top;
      var factor = e.deltaMode === 1
        ? Math.pow(1.12, -Math.sign(e.deltaY))
        : Math.max(0.82, Math.min(1.22, Math.exp(-e.deltaY * 0.002)));
      var nextZ = Math.max(1, Math.min(12, state.z * factor));
      if (nextZ < 1.01) nextZ = 1;
      if (nextZ === state.z) return;

      var nextX = cx - (nextZ / state.z) * (cx - state.tx);
      var nextY = cy - (nextZ / state.z) * (cy - state.ty);
      var minX = r.width * (1 - nextZ);
      var minY = r.height * (1 - nextZ);
      state.tx = nextZ === 1 ? 0 : Math.max(minX, Math.min(0, nextX));
      state.ty = nextZ === 1 ? 0 : Math.max(minY, Math.min(0, nextY));
      state.z = nextZ;
      apply();
    }}, {{ capture: true, passive: false }});

    // Block Gradio's internal mousedown/touchstart pan handler on image body
    stage.addEventListener("mousedown", function (e) {{
      if (isInteractiveChild(e.target)) return;
      e.stopPropagation();
    }}, true);
    stage.addEventListener("touchstart", function (e) {{
      if (isInteractiveChild(e.target)) return;
      e.stopPropagation();
    }}, {{ capture: true, passive: true }});

    // Smooth pointer-captured pan when zoomed in
    stage.addEventListener("pointerdown", function (e) {{
      if (state.z <= 1.0005) return;
      if (e.button !== 0 && e.pointerType === "mouse") return;
      if (isInteractiveChild(e.target)) return;
      var wrap = getWrap();
      if (!wrap) return;
      e.preventDefault();
      state.panning = true;
      state.sx = e.clientX;
      state.sy = e.clientY;
      state.stx = state.tx;
      state.sty = state.ty;
      stage.classList.add("is-panning");
      try {{ stage.setPointerCapture(e.pointerId); }} catch (_) {{}}
    }});

    stage.addEventListener("pointermove", function (e) {{
      if (!state.panning) return;
      var wrap = getWrap();
      if (!wrap) return;
      var r = wrap.getBoundingClientRect();
      var minX = r.width * (1 - state.z);
      var minY = r.height * (1 - state.z);
      state.tx = Math.max(minX, Math.min(0, state.stx + (e.clientX - state.sx)));
      state.ty = Math.max(minY, Math.min(0, state.sty + (e.clientY - state.sy)));
      apply();
    }});

    function endPan(e) {{
      if (!state.panning) return;
      state.panning = false;
      stage.classList.remove("is-panning");
      try {{ stage.releasePointerCapture(e.pointerId); }} catch (_) {{}}
    }}
    stage.addEventListener("pointerup", endPan);
    stage.addEventListener("pointercancel", endPan);

    stage.addEventListener("dblclick", function (e) {{
      if (isInteractiveChild(e.target)) return;
      reset();
    }});

    zoomControllers[stage.id] = {{ reset: reset, syncClip: syncClip }};
  }}

  function resetStageZoom(pfx) {{
    var ctrl = zoomControllers[pfx + "_out_stage"];
    if (ctrl) ctrl.reset();
  }}

  function stampSourceBadges() {{
    var gal = document.querySelector(".rnv-g-srcs");
    if (gal) {{
      var lbl = gal.querySelector('[data-testid="block-label"]');
      var helpBtn = gal.querySelector(".rnv-g-help");
      if (!helpBtn && lbl) {{
        helpBtn = document.createElement("button");
        helpBtn.type = "button";
        helpBtn.className = "rnv-help rnv-g-help";
        helpBtn.setAttribute("data-tip", "src_examples");
        helpBtn.setAttribute("aria-label", plainTipText(TIPS.src_examples));
        helpBtn.textContent = "?";
        helpBtn.addEventListener("mouseenter", function (e) {{ showTip(e.currentTarget); }});
        helpBtn.addEventListener("mouseleave", hideTip);
        helpBtn.addEventListener("focus", function (e) {{ showTip(e.currentTarget); }});
        helpBtn.addEventListener("blur", hideTip);
        gal.appendChild(helpBtn);
      }}
      if (helpBtn && lbl && lbl.offsetWidth > 0) {{
        helpBtn.style.left = (lbl.offsetLeft + lbl.offsetWidth + 7) + "px";
        helpBtn.style.top = Math.round(lbl.offsetTop + (lbl.offsetHeight - 17) * 0.5) + "px";
      }}
    }}
    var tiles = document.querySelectorAll(".rnv-g-srcs .thumbnail-item");
    for (var i = 0; i < tiles.length && i < SRC_BADGES.length; i++) {{
      var b = SRC_BADGES[i];
      if (!b || !b[0]) continue;
      if (tiles[i].getAttribute("data-res") !== b[0]) {{
        tiles[i].setAttribute("data-res", b[0]);
        tiles[i].title = "Auto resolution: " + b[1] + " \u00d7 " + b[1] + " px";
      }}
    }}
  }}

  var rafScheduled = false;
  function syncUI() {{
    rafScheduled = false;
    if (!document.body) return;
    var wantDark = document.documentElement.dataset.theme !== "light";
    if (document.body.classList.contains("dark") !== wantDark) {{
      document.body.classList.toggle("dark", wantDark);
    }}
    trimBlockLabels();
    stampSourceBadges();
    bindPanel(document.getElementById("rnv-panel-transfer"));
    bindPanel(document.getElementById("rnv-panel-removal"));
    bindStageDownload(document.getElementById("t_out_stage"), "t");
    bindStageDownload(document.getElementById("r_out_stage"), "r");
    bindStageZoom(document.getElementById("t_out_stage"));
    bindStageZoom(document.getElementById("r_out_stage"));
    bindHistoryBar(document.getElementById("rnv-hist-t"));
    bindHistoryBar(document.getElementById("rnv-hist-r"));
  }}

  // ---------------- Session History Filmstrip & Aligned Crop View (0ms switch) ----------------
  var histStore = {{
    t: {{ items: [], idx: -1, lastAfter: "", lastCropAfter: "", seq: 0, cropView: false, currentItem: null }},
    r: {{ items: [], idx: -1, lastAfter: "", lastCropAfter: "", seq: 0, cropView: false, currentItem: null }},
  }};

  function toAbsUrl(u) {{
    if (!u) return "";
    try {{ return new URL(u, window.location.href).href; }} catch (_) {{ return String(u); }}
  }}

  function extractCropUrls(pfx, cropPair) {{
    if (Array.isArray(cropPair) && cropPair.length >= 2 && cropPair[0] && cropPair[1]) {{
      var u0 = typeof cropPair[0] === "string" ? cropPair[0] : cropPair[0].url;
      var u1 = typeof cropPair[1] === "string" ? cropPair[1] : cropPair[1].url;
      if (u0 && u1) return [toAbsUrl(u0), toAbsUrl(u1)];
    }}
    var sink = document.getElementById(pfx + "_state_crop_pair");
    if (sink) {{
      var cImgs = sink.querySelectorAll('[data-testid="imageslider-image"]');
      if (cImgs.length >= 2 && cImgs[0].src && cImgs[1].src) {{
        return [cImgs[0].src, cImgs[1].src];
      }}
    }}
    return null;
  }}

  function syncStageView(pfx) {{
    var st = histStore[pfx];
    if (!st) return;
    var item = (st.idx >= 0 && st.idx < st.items.length) ? st.items[st.idx] : st.currentItem;
    if (!item) return;
    var useCrop = !!(st.cropView && item.hasCrop);
    var bUrl = useCrop ? item.cropBeforeUrl : item.beforeUrl;
    var aUrl = useCrop ? item.cropAfterUrl : item.afterUrl;
    var dlName = useCrop ? item.cropDownloadName : item.downloadName;

    var stage = document.getElementById(pfx + "_out_stage");
    if (!stage) return;
    var imgs = stage.querySelectorAll('[data-testid="imageslider-image"]');
    if (imgs.length >= 2 && bUrl && aUrl) {{
      var changed = (imgs[0].src !== bUrl) || (imgs[1].src !== aUrl);
      if (imgs[0].src !== bUrl) imgs[0].src = bUrl;
      if (imgs[1].src !== aUrl) imgs[1].src = aUrl;
      if (changed) {{
        resetStageZoom(pfx);
        var notifyLoad = function () {{
          if (imgs[0] && imgs[0].complete) imgs[0].dispatchEvent(new Event("load"));
          if (imgs[1] && imgs[1].complete) imgs[1].dispatchEvent(new Event("load"));
          window.dispatchEvent(new Event("resize"));
        }};
        if (imgs[0].complete && imgs[1].complete) {{
          window.requestAnimationFrame(notifyLoad);
        }} else {{
          imgs[0].addEventListener("load", function onL() {{
            imgs[0].removeEventListener("load", onL);
            window.requestAnimationFrame(notifyLoad);
          }});
        }}
      }}
    }}
    var dl = stage.querySelector('a[download], a[data-testid="download-link"]');
    if (dl && aUrl) {{
      dl.href = aUrl;
      dl.download = dlName;
    }}
    var colRight = stage.closest(".rnv-col-right");
    if (colRight) {{
      var btns = colRight.querySelectorAll('[data-role="view-mode-btn"]');
      for (var i = 0; i < btns.length; i++) {{
        var v = btns[i].getAttribute("data-view");
        var active = useCrop ? (v === "crop") : (v === "full");
        btns[i].classList.toggle("is-active", active);
        btns[i].setAttribute("aria-pressed", String(active));
      }}
    }}
  }}

  function selectHistory(pfx, targetIdx) {{
    var st = histStore[pfx];
    if (!st || targetIdx < 0 || targetIdx >= st.items.length) return;
    st.idx = targetIdx;
    var item = st.items[targetIdx];
    st.currentItem = item;
    var stage = document.getElementById(pfx + "_out_stage");
    if (stage) {{
      var colRight = stage.closest(".rnv-col-right");
      if (colRight) {{
        var hud = colRight.querySelector(".rnv-stats-hud");
        if (hud && item.statsHtml) {{
          var inner = hud.querySelector(".prose") || hud.querySelector(".html-container") || hud;
          inner.innerHTML = item.statsHtml;
        }}
      }}
    }}
    syncStageView(pfx);
    renderHistoryUI(pfx, true);
  }}

  function renderHistoryUI(pfx, scrollActive) {{
    var bar = document.getElementById("rnv-hist-" + pfx);
    if (!bar) return;
    var st = histStore[pfx];
    var colRight = bar.closest(".rnv-col-right");
    var hasAny = st.items.length > 0;
    if (colRight) colRight.classList.toggle("has-history", hasAny);

    var cnt = bar.querySelector('[data-role="hist-count"]');
    if (cnt) cnt.textContent = hasAny ? ((st.idx + 1) + " / " + st.items.length) : "0 / 0";

    var prevBtn = bar.querySelector('[data-role="hist-prev"]');
    var nextBtn = bar.querySelector('[data-role="hist-next"]');
    if (prevBtn) prevBtn.disabled = st.idx <= 0;
    if (nextBtn) nextBtn.disabled = st.idx < 0 || st.idx >= st.items.length - 1;

    var track = bar.querySelector('[data-role="hist-track"]');
    if (!track) return;
    var nodes = track.querySelectorAll(".rnv-hist-item");
    for (var i = 0; i < nodes.length; i++) {{
      var active = i === st.idx;
      nodes[i].classList.toggle("is-active", active);
      nodes[i].setAttribute("aria-selected", String(active));
      if (active && scrollActive) {{
        try {{
          nodes[i].scrollIntoView({{ behavior: "smooth", inline: "center", block: "nearest" }});
        }} catch (_) {{}}
      }}
    }}
  }}

  function bindHistoryBar(bar) {{
    if (!bar || bar.dataset.bound === "1") return;
    bar.dataset.bound = "1";
    var pfx = bar.dataset.prefix;
    var track = bar.querySelector('[data-role="hist-track"]');
    var prevBtn = bar.querySelector('[data-role="hist-prev"]');
    var nextBtn = bar.querySelector('[data-role="hist-next"]');
    var clearBtn = bar.querySelector('[data-role="hist-clear"]');

    prevBtn.addEventListener("click", function () {{
      selectHistory(pfx, histStore[pfx].idx - 1);
    }});
    nextBtn.addEventListener("click", function () {{
      selectHistory(pfx, histStore[pfx].idx + 1);
    }});
    clearBtn.addEventListener("click", function () {{
      histStore[pfx].items = [];
      histStore[pfx].idx = -1;
      track.innerHTML = "";
      renderHistoryUI(pfx, false);
    }});

    track.addEventListener("keydown", function (e) {{
      if (e.key === "ArrowLeft") {{
        e.preventDefault();
        selectHistory(pfx, histStore[pfx].idx - 1);
      }} else if (e.key === "ArrowRight") {{
        e.preventDefault();
        selectHistory(pfx, histStore[pfx].idx + 1);
      }}
    }});

    track.addEventListener("wheel", function (e) {{
      if (Math.abs(e.deltaY) > Math.abs(e.deltaX)) {{
        e.preventDefault();
        track.scrollLeft += e.deltaY;
      }}
    }}, {{ passive: false }});

    // Click-and-drag horizontal filmstrip scrolling
    var isDown = false;
    var didDrag = false;
    var startX = 0;
    var startScroll = 0;
    track.addEventListener("pointerdown", function (e) {{
      if (e.button !== 0 && e.pointerType === "mouse") return;
      isDown = true;
      didDrag = false;
      startX = e.clientX;
      startScroll = track.scrollLeft;
      track.classList.add("is-grabbing");
    }});
    window.addEventListener("pointermove", function (e) {{
      if (!isDown) return;
      var dx = e.clientX - startX;
      if (Math.abs(dx) > 5) didDrag = true;
      if (didDrag) track.scrollLeft = startScroll - dx;
    }});
    window.addEventListener("pointerup", function () {{
      if (!isDown) return;
      isDown = false;
      track.classList.remove("is-grabbing");
    }});

    track.addEventListener("click", function (e) {{
      if (didDrag) {{
        didDrag = false;
        e.preventDefault();
        e.stopPropagation();
        return;
      }}
      var card = e.target && e.target.closest && e.target.closest(".rnv-hist-item");
      if (!card) return;
      var idx = parseInt(card.dataset.idx, 10);
      if (!isNaN(idx)) selectHistory(pfx, idx);
    }});
  }}

  window.__rnvOnGen = function (pfx, seedVal, balVal, statsHtml, cropPair) {{
    var panelId = pfx === "t" ? "rnv-panel-transfer" : "rnv-panel-removal";
    var seedEl = document.querySelector("#" + panelId + ' [data-role="seed-inp"]');
    if (seedEl && seedVal != null) seedEl.value = String(seedVal);

    var st = histStore[pfx];
    var expectCrop = !!(statsHtml && statsHtml.indexOf('data-view="crop"') !== -1);
    var uidMatch = statsHtml ? statsHtml.match(/data-run-uid="([^"]+)"/) : null;
    var runUid = uidMatch ? uidMatch[1] : "";
    var tries = 0;
    function pollStage() {{
      tries++;
      var stage = document.getElementById(pfx + "_out_stage");
      var imgs = stage ? stage.querySelectorAll('[data-testid="imageslider-image"]') : [];
      var cUrls = expectCrop ? extractCropUrls(pfx, cropPair) : null;
      var cropReady = !expectCrop || !!(cUrls && cUrls[1] && cUrls[1] !== st.lastCropAfter);
      if (imgs.length >= 2 && imgs[0].src && imgs[1].src && imgs[1].src !== st.lastAfter && (cropReady || tries >= 45)) {{
        var beforeUrl = imgs[0].src;
        var afterUrl = imgs[1].src;
        st.lastAfter = afterUrl;
        var hasCrop = !!(expectCrop && cUrls && cUrls[0] && cUrls[1]);
        if (hasCrop) st.lastCropAfter = cUrls[1];
        st.seq += 1;
        var mIdx = Math.max(0, Math.min(2, Math.round(Number(balVal) || 0)));
        var tagTxt = pfx === "t" ? BAL_LABELS[mIdx] : ("#" + st.seq);
        var baseDl = "rnv_" + (pfx === "t" ? tagTxt.toLowerCase() : "demakeup") + "_" + st.seq;
        var item = {{
          num: st.seq,
          runUid: runUid,
          beforeUrl: beforeUrl,
          afterUrl: afterUrl,
          cropBeforeUrl: hasCrop ? cUrls[0] : "",
          cropAfterUrl: hasCrop ? cUrls[1] : "",
          hasCrop: hasCrop,
          tag: tagTxt,
          seed: seedVal,
          statsHtml: statsHtml || "",
          downloadName: baseDl + ".png",
          cropDownloadName: baseDl + "_aligned.png",
        }};
        st.items.push(item);
        st.idx = st.items.length - 1;
        st.currentItem = item;
        st.cropView = false;
        resetStageZoom(pfx);

        var bar = document.getElementById("rnv-hist-" + pfx);
        var track = bar ? bar.querySelector('[data-role="hist-track"]') : null;
        if (track) {{
          var btn = document.createElement("button");
          btn.type = "button";
          btn.className = "rnv-hist-item is-active";
          btn.dataset.idx = String(st.idx);
          btn.title = "#" + item.num + " · " + tagTxt + " (Seed " + seedVal + ")";
          btn.innerHTML =
            '<img src="' + afterUrl + '" alt="" draggable="false">' +
            '<span class="rnv-hist-idx">' + item.num + '</span>' +
            (pfx === "t" ? '<span class="rnv-hist-tag">' + tagTxt + '</span>' : '');
          track.appendChild(btn);
        }}
        var colRight = stage.closest(".rnv-col-right");
        if (colRight && statsHtml) {{
          var hud = colRight.querySelector(".rnv-stats-hud");
          if (hud) {{
            var inner = hud.querySelector(".prose") || hud.querySelector(".html-container") || hud;
            inner.innerHTML = statsHtml;
          }}
        }}
        syncStageView(pfx);
        renderHistoryUI(pfx, true);
        return;
      }}
      if (tries < 60) window.requestAnimationFrame(pollStage);
    }}
    window.requestAnimationFrame(pollStage);
  }};

  function scheduleSync() {{
    if (rafScheduled) return;
    rafScheduled = true;
    window.requestAnimationFrame(syncUI);
  }}

  document.addEventListener("DOMContentLoaded", syncUI);
  window.addEventListener("scroll", hideTip, {{ passive: true }});
  new MutationObserver(scheduleSync).observe(document.documentElement, {{ childList: true, subtree: true }});

  document.addEventListener("click", function (e) {{
    var vBtn = e.target && e.target.closest && e.target.closest('[data-role="view-mode-btn"]');
    if (vBtn) {{
      var colRight = vBtn.closest(".rnv-col-right");
      if (!colRight) return;
      var stage = colRight.querySelector(".rnv-out");
      if (!stage) return;
      var pfx = stage.id === "r_out_stage" ? "r" : "t";
      var st = histStore[pfx];
      var want = vBtn.getAttribute("data-view");
      if (want === "crop") {{
        st.cropView = !st.cropView;
      }} else {{
        st.cropView = false;
      }}
      syncStageView(pfx);
      return;
    }}
    var btn = e.target && e.target.closest && e.target.closest("#rnvThemeToggle");
    if (!btn) return;
    var toLight = document.documentElement.dataset.theme !== "light";
    if (toLight) {{
      document.documentElement.dataset.theme = "light";
      btn.dataset.mode = "light";
    }} else {{
      delete document.documentElement.dataset.theme;
      delete btn.dataset.mode;
    }}
    var tip = toLight ? "Switch to dark theme" : "Switch to light theme";
    btn.setAttribute("aria-label", tip);
    btn.title = tip;
    syncUI();
  }});
}})();
</script>
"""


LINK_ICONS = {
    "Paper": '<svg class="rnv-dock-ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 1.8h5.4L13 5.4v8.8a.8.8 0 0 1-.8.8H4a.8.8 0 0 1-.8-.8V2.6a.8.8 0 0 1 .8-.8z"/><path d="M9.2 1.8v3.8H13M5.6 8.5h4.8M5.6 11h3.4"/></svg>',
    "Project": '<svg class="rnv-dock-ic" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6"/><path d="M2 8h12M8 2c1.9 1.8 2.9 3.8 2.9 6S9.9 12.2 8 14c-1.9-1.8-2.9-3.8-2.9-6S6.1 3.8 8 2z"/></svg>',
    "Code": '<svg class="rnv-dock-ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M6 12.6c-3 .9-3-1.5-4.2-1.8M10 14v-2.2c0-.7.2-1.1.6-1.4 2-.2 4-1 4-4.4 0-.9-.3-1.7-.9-2.3.1-.3.4-1.2-.1-2.3 0 0-.8-.2-2.4.9a8.2 8.2 0 0 0-4.4 0C5.2 1.2 4.4 1.4 4.4 1.4c-.5 1.1-.2 2-.1 2.3-.6.6-.9 1.4-.9 2.3 0 3.4 2 4.2 4 4.4.4.3.6.7.6 1.4V14"/></svg>',
    "Models": '<svg class="rnv-dock-ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 1.8l5.5 3.1v6.2L8 14.2l-5.5-3.1V4.9L8 1.8z"/><path d="M2.5 4.9L8 8l5.5-3.1M8 8v6.2"/></svg>',
    "Space": '<svg class="rnv-dock-ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M7.6 1.8c.4 3.2 1.5 4.3 4.7 4.7-3.2.4-4.3 1.5-4.7 4.7-.4-3.2-1.5-4.3-4.7-4.7 3.2-.4 4.3-1.5 4.7-4.7z"/><path d="M12.4 10.4c.2 1.2.6 1.6 1.8 1.8-1.2.2-1.6.6-1.8 1.8-.2-1.2-.6-1.6-1.8-1.8 1.2-.2 1.6-.6 1.8-1.8z"/></svg>',
}
EXT_ARROW_SVG = '<svg class="rnv-dock-ext" viewBox="0 0 10 10" aria-hidden="true"><path d="M2.5 7.5l5-5M3.6 2.5h3.9v3.9"/></svg>'


def _header() -> str:
    entries = []
    for k, u in LINKS.items():
        if u:
            entries.append(
                f'<a class="rnv-dock-item" href="{u}" target="_blank" rel="noopener">'
                f'{LINK_ICONS.get(k, "")}<span>{k}</span>{EXT_ARROW_SVG}</a>'
            )
        elif k in COMING_SOON:
            entries.append(
                f'<span class="rnv-dock-item is-soon" title="arXiv paper coming soon">'
                f'{LINK_ICONS.get(k, "")}<span>{k}</span><em class="rnv-dock-soon">Soon</em></span>'
            )
    dock_html = ""
    if entries:
        sep = '<span class="rnv-dock-sep" aria-hidden="true"></span>'
        dock_html = f'<nav class="rnv-resource-dock" aria-label="Project resources">{sep.join(entries)}</nav>'
    return f"""
<header class="rnv-hero-wrap">
  <div class="rnv-float-actions">
    <button class="rnv-theme-pill" id="rnvThemeToggle" type="button" aria-label="Switch to light theme" title="Switch to light theme">
      <svg class="ic-sun" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4.2"/><path d="M12 2.5v2.2M12 19.3v2.2M4.9 4.9l1.6 1.6M17.5 17.5l1.6 1.6M2.5 12h2.2M19.3 12h2.2M4.9 19.1l1.6-1.6M17.5 6.5l1.6-1.6"/></svg>
      <svg class="ic-moon" viewBox="0 0 24 24"><path d="M20.4 14.8A8.5 8.5 0 0 1 9.2 3.6a8.5 8.5 0 1 0 11.2 11.2z"/></svg>
      <span class="lbl-to-light">Light</span>
      <span class="lbl-to-dark">Dark</span>
    </button>
  </div>
  <div class="rnv-hero">
    <div class="rnv-eyebrow">
      <span class="rnv-eyebrow-line"></span>
      <span class="rnv-eyebrow-txt"><b>R<i>n</i>V</b><span class="rnv-eyebrow-dot">&middot;</span>Interactive Studio</span>
      <span class="rnv-eyebrow-line is-r"></span>
    </div>
    <h1><span class="ini">R</span>econstruct a<span class="ini">n</span>d <span class="ini">V</span>erify</h1>
    <p>One-Step Diffusion for High-Fidelity <span class="u">Makeup Transfer</span></p>
    {dock_html}
  </div>
</header>"""


THEME = gr.themes.Base(
    neutral_hue=gr.themes.colors.stone,
    font=[gr.themes.Font("Manrope"), gr.themes.Font("system-ui"), gr.themes.Font("sans-serif")],
    radius_size=gr.themes.sizes.radius_md,
).set(
    body_background_fill="#0a0a0c",
    body_background_fill_dark="#0a0a0c",
    body_text_color="#eeeae4",
    body_text_color_dark="#eeeae4",
    body_text_color_subdued="#9a948c",
    body_text_color_subdued_dark="#9a948c",
    background_fill_primary="#111114",
    background_fill_primary_dark="#111114",
    background_fill_secondary="#16161a",
    background_fill_secondary_dark="#16161a",
    block_background_fill="#111114",
    block_background_fill_dark="#111114",
    border_color_primary="rgba(238, 234, 228, 0.16)",
    border_color_primary_dark="rgba(238, 234, 228, 0.16)",
    color_accent="#d6a4a1",
)
CSS = (ROOT / "demo" / "style.css").read_text(encoding="utf-8")

def _raw_html(value: str = "", **kwargs) -> gr.HTML:
    try:
        return gr.HTML(value, apply_default_css=False, **kwargs)
    except TypeError:
        return gr.HTML(value, **kwargs)


with gr.Blocks(title="RnV · Reconstruct and Verify") as demo:
    _raw_html(_header(), elem_classes="rnv-header-block")

    with gr.Tabs(elem_classes="rnv-tabs"):
        # ------------------------------------------------------------- transfer
        with gr.Tab("Makeup Transfer", id="transfer"):
            with gr.Row(equal_height=False, elem_classes="rnv-studio-row"):
                with gr.Column(scale=1, elem_classes="rnv-col-left"):
                    with gr.Row(elem_classes="rnv-pair-row"):
                        t_src = gr.Image(
                            type="pil",
                            label="Source",
                            sources=["upload", "webcam", "clipboard"],
                            height=272,
                            elem_classes=["rnv-card", "rnv-src"],
                        )
                        t_ref = gr.Image(
                            type="pil",
                            label="Reference",
                            sources=["upload", "clipboard"],
                            height=272,
                            elem_classes=["rnv-card", "rnv-ref"],
                        )
                    _raw_html(_transfer_panel_html(), elem_classes="rnv-panel-wrap")
                    t_btn = gr.Button("Transfer makeup", variant="primary", size="lg", elem_classes="rnv-cta")
                with gr.Column(scale=1, elem_classes="rnv-col-right"):
                    t_out = gr.ImageSlider(
                        type="pil",
                        format="jpeg",
                        label="Source ↔ RnV",
                        buttons=["download", "fullscreen"],
                        elem_id="t_out_stage",
                        elem_classes=["rnv-card", "rnv-out"],
                    )
                    t_stats = _raw_html("", elem_classes="rnv-stats-hud")
                    _raw_html(_history_bar_html("t"), elem_classes="rnv-hist-wrap")

            with gr.Row(elem_classes="rnv-examples-row"):
                with gr.Column(scale=1):
                    t_srcs = gallery(SOURCES, "Source examples", ["rnv-g-half", "rnv-g-srcs"])
                with gr.Column(scale=1):
                    t_refs = gallery(REFERENCES, "Reference examples", ["rnv-g-half", "rnv-g-refs"])

            with gr.Row(elem_classes="rnv-state-sink"):
                t_balance = gr.Number(value=0, precision=0, elem_id="t_state_balance")
                t_align = gr.Checkbox(value=True, elem_id="t_state_align")
                t_auto_res = gr.Checkbox(value=True, elem_id="t_state_auto_res")
                t_res_px = gr.Number(value=1024, precision=0, elem_id="t_state_res_px")
                t_seed = gr.Number(value=DEFAULT_SEED, precision=0, elem_id="t_state_seed")
                t_rand = gr.Checkbox(value=False, elem_id="t_state_rand")
                t_crop_out = gr.ImageSlider(type="pil", format="jpeg", elem_id="t_state_crop_pair")

            t_srcs.select(pick(SOURCES), None, t_src)
            t_refs.select(pick(REFERENCES), None, t_ref)
            t_btn.click(
                transfer,
                [t_src, t_ref, t_balance, t_align, t_auto_res, t_res_px, t_seed, t_rand],
                [t_out, t_crop_out, t_seed, t_stats],
                api_name="transfer",
            ).then(
                None,
                [t_seed, t_balance, t_stats, t_crop_out],
                None,
                js="(seed, bal, stats, cropPair) => { window.__rnvOnGen && window.__rnvOnGen('t', seed, bal, stats, cropPair); }",
                api_visibility="private",
            )

        # ------------------------------------------------------------- removal
        with gr.Tab("Makeup Removal", id="removal"):
            with gr.Row(equal_height=False, elem_classes="rnv-studio-row"):
                with gr.Column(scale=1, elem_classes="rnv-col-left"):
                    r_in = gr.Image(
                        type="pil",
                        label="Portrait",
                        sources=["upload", "webcam", "clipboard"],
                        height=272,
                        elem_classes=["rnv-card", "rnv-ref"],
                    )
                    _raw_html(_removal_panel_html(), elem_classes="rnv-panel-wrap")
                    r_btn = gr.Button("Remove makeup", variant="primary", size="lg", elem_classes="rnv-cta")
                with gr.Column(scale=1, elem_classes="rnv-col-right"):
                    r_out = gr.ImageSlider(
                        type="pil",
                        format="jpeg",
                        label="Input ↔ Bare face",
                        buttons=["download", "fullscreen"],
                        elem_id="r_out_stage",
                        elem_classes=["rnv-card", "rnv-out"],
                    )
                    r_stats = _raw_html("", elem_classes="rnv-stats-hud")
                    _raw_html(_history_bar_html("r"), elem_classes="rnv-hist-wrap")

            with gr.Row(elem_classes="rnv-examples-row"):
                r_pool = gallery(MAKEUP, "Portrait examples", ["rnv-g-full", "rnv-g-refs"])
            r_pool.select(pick(MAKEUP), None, r_in)

            with gr.Row(elem_classes="rnv-state-sink"):
                r_align = gr.Checkbox(value=True, elem_id="r_state_align")
                r_auto_res = gr.Checkbox(value=True, elem_id="r_state_auto_res")
                r_res_px = gr.Number(value=1024, precision=0, elem_id="r_state_res_px")
                r_seed = gr.Number(value=DEFAULT_SEED, precision=0, elem_id="r_state_seed")
                r_rand = gr.Checkbox(value=False, elem_id="r_state_rand")
                r_crop_out = gr.ImageSlider(type="pil", format="jpeg", elem_id="r_state_crop_pair")

            r_btn.click(
                remove,
                [r_in, r_align, r_auto_res, r_res_px, r_seed, r_rand],
                [r_out, r_crop_out, r_seed, r_stats],
                api_name="remove",
            ).then(
                None,
                [r_seed, r_stats, r_crop_out],
                None,
                js="(seed, stats, cropPair) => { window.__rnvOnGen && window.__rnvOnGen('r', seed, 0, stats, cropPair); }",
                api_visibility="private",
            )

    with gr.Row(elem_classes="rnv-state-sink"):
        dl_req_box = gr.Textbox(value="", elem_id="rnv_dl_req")
        dl_trigger_btn = gr.Button("dl", elem_id="rnv_dl_trigger")
        dl_out_file = gr.File(elem_id="rnv_dl_out")

    dl_trigger_btn.click(
        export_lossless_png,
        [dl_req_box],
        [dl_out_file],
        api_visibility="private",
    ).then(
        None,
        [dl_out_file],
        None,
        js="(f) => { window.__rnvOnLosslessReady && window.__rnvOnLosslessReady(f); }",
        api_visibility="private",
    )

def _parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the RnV interactive Gradio studio.")
    parser.add_argument("--model_path", type=str, default=None, help="Qwen-Image-2.1 path or HF repo ID.")
    parser.add_argument("--transfer_lora", type=str, default=None, help="Vivid transfer LoRA (.safetensors, tau=0.7).")
    parser.add_argument("--transfer_balanced_lora", type=str, default=None, help="Optional Balanced transfer LoRA.")
    parser.add_argument("--transfer_faithful_lora", "--transfer_subtle_lora", dest="transfer_faithful_lora", type=str, default=None, help="Optional Faithful transfer LoRA.")
    parser.add_argument("--demakeup_lora", type=str, default=None, help="Makeup removal LoRA (.safetensors).")
    parser.add_argument("--det_onnx", type=str, default=None, help="Optional path to det_10g.onnx.")
    parser.add_argument("--lmk_onnx", type=str, default=None, help="Optional path to 2d106det.onnx.")
    parser.add_argument("--device", type=str, default=None, help="Torch device (e.g. cuda:0).")
    parser.add_argument("--host", type=str, default=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    parser.add_argument("--preview", action="store_true", help="Run lightweight CPU UI stand-in without loading GPU weights.")
    return parser.parse_args()


if __name__ == "__main__":
    cli = _parse_cli_args()
    PIPE = load_pipeline(
        backend="preview" if cli.preview else os.environ.get("RNV_BACKEND", "rnv"),
        base_model=cli.model_path,
        transfer_lora=cli.transfer_lora,
        transfer_balanced_lora=cli.transfer_balanced_lora,
        transfer_identity_lora=cli.transfer_faithful_lora,
        demakeup_lora=cli.demakeup_lora,
        device=cli.device,
    )
    ALIGNER = FaceAligner(
        detector=None if cli.preview else load_default_detector(det_onnx=cli.det_onnx, lmk_onnx=cli.lmk_onnx)
    )
    head_html = _build_head(_compute_source_badges(SOURCES, ALIGNER))
    demo.queue(max_size=20).launch(
        server_name=cli.host,
        server_port=cli.port,
        share=cli.share,
        theme=THEME,
        css=CSS,
        head=f"{head_html}\n<style>{CSS}</style>",
        footer_links=[],
    )
