"""106-point dense landmark face alignment and seamless paste-back for RnV.

With "Align face" enabled, the demo:
    1. Detects the primary face with SCRFD-10G (`det_10g.onnx`) and extracts
       106 dense landmarks (`2d106det.onnx`). If the first pass finds no face
       (common on tight close-ups where the face fills most of the frame),
       it retries once with 50% border padding before reporting no face.
    2. Computes the in-plane roll angle from dense eye/midline landmarks and
       derives the upright square head box (`TOP_EXTRA=0.48`,
       `BOTTOM_EXTRA=0.12`, `MARGIN=0.0`, black-padded out of frame).
    3. Warps the head crop to `(target_size, target_size)` via a single
       similarity transform, runs one-step RnV inference, and feather-blends
       the result back into the full-resolution original photo.
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS_DIR = ROOT / "checkpoints"
WEIGHTS_DIR = ROOT / "weights"

# Upright square head-crop geometry (slightly expanded upward from 0.40 -> 0.48 to preserve upper forehead/hairline)
TOP_EXTRA = 0.48
BOTTOM_EXTRA = 0.12
MARGIN = 0.0
RETRY_PAD_RATIO = 0.50

MIN_RES = 256
AUTO_MIN_RES = 256
MAX_RES = 2048
RES_GRID = 32

SCRFD_OUT_NAMES = ("448", "471", "494", "451", "474", "497", "454", "477", "500")
SCRFD_STRIDES = (8, 16, 32)

LandmarkDetector106 = Callable[[np.ndarray], Optional[np.ndarray]]


def snap_resolution(px: float, min_res: int = MIN_RES, max_res: int = MAX_RES) -> int:
    """Clamp pixel side to [min_res, max_res] and snap to the 32 px Qwen-Image-2.1 grid."""
    snapped = int(round(float(px) / RES_GRID)) * RES_GRID
    return max(min_res, min(max_res, snapped))


def center_square(image: Image.Image, size: int) -> Image.Image:
    """Center-crop to a 1:1 square and resize to `(size, size)`."""
    w, h = image.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return image.crop((left, top, left + s, top + s)).resize((size, size), Image.LANCZOS)


class _ONNXRunner:
    """Runs an ONNX graph via onnxruntime when installed, falling back to OpenCV DNN."""

    def __init__(self, onnx_path: str | Path, output_names: Optional[Sequence[str]] = None) -> None:
        self.path = str(onnx_path)
        self.output_names = list(output_names) if output_names else None
        self._ort_session = None
        self._ort_input = None
        self._cv_net = None

        try:
            import onnxruntime as ort

            if hasattr(ort, "set_default_logger_severity"):
                ort.set_default_logger_severity(3)
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = min(8, os.cpu_count() or 1)
            want_cuda = os.environ.get("RNV_ORT_CUDA", "").strip().lower() in ("1", "true", "yes")
            avail = set(ort.get_available_providers())
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if (want_cuda and "CUDAExecutionProvider" in avail)
                else ["CPUExecutionProvider"]
            )
            self._ort_session = ort.InferenceSession(self.path, sess_options=sess_opts, providers=providers)
            self._ort_input = self._ort_session.get_inputs()[0].name
            if self.output_names is None:
                self.output_names = [o.name for o in self._ort_session.get_outputs()]
        except ImportError:
            self._cv_net = cv2.dnn.readNetFromONNX(self.path)
            if self.output_names is None:
                self.output_names = list(self._cv_net.getUnconnectedOutLayersNames())

    def run(self, blob: np.ndarray) -> List[np.ndarray]:
        if self._ort_session is not None:
            return self._ort_session.run(self.output_names, {self._ort_input: blob})
        self._cv_net.setInput(blob)
        outs = self._cv_net.forward(self.output_names)
        return [np.asarray(o) for o in outs]


def _nms(dets: np.ndarray, thresh: float = 0.4) -> List[int]:
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1.0) * (y2 - y1 + 1.0)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[np.where(iou <= thresh)[0] + 1]
    return keep


class SCRFD106Detector:
    """SCRFD-10G face detector + 2d106det dense landmark extractor with padded retry."""

    def __init__(
        self,
        det_onnx: str | Path,
        lmk_onnx: str | Path,
        det_size: int = 640,
        det_thresh: float = 0.5,
        nms_thresh: float = 0.4,
        retry_pad: float = RETRY_PAD_RATIO,
    ) -> None:
        self.det_net = _ONNXRunner(det_onnx, SCRFD_OUT_NAMES)
        self.lmk_net = _ONNXRunner(lmk_onnx, ("fc1",))
        self.det_size = det_size
        self.det_thresh = det_thresh
        self.nms_thresh = nms_thresh
        self.retry_pad = retry_pad
        self._anchor_cache: Dict[Tuple[int, int, int], np.ndarray] = {}

    def _anchors(self, height: int, width: int, stride: int) -> np.ndarray:
        key = (height, width, stride)
        if key not in self._anchor_cache:
            centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
            centers = (centers * stride).reshape(-1, 2)
            centers = np.stack([centers, centers], axis=1).reshape(-1, 2)
            self._anchor_cache[key] = centers
        return self._anchor_cache[key]

    def _detect_boxes(self, bgr: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray, float]]:
        h, w = bgr.shape[:2]
        im_ratio = float(h) / float(w)
        if im_ratio > 1.0:
            new_h = self.det_size
            new_w = max(1, int(self.det_size / im_ratio))
        else:
            new_w = self.det_size
            new_h = max(1, int(self.det_size * im_ratio))
        det_scale = float(new_h) / float(h)

        resized = cv2.resize(bgr, (new_w, new_h))
        canvas = np.zeros((self.det_size, self.det_size, 3), dtype=np.uint8)
        canvas[:new_h, :new_w] = resized

        blob = cv2.dnn.blobFromImage(
            canvas, 1.0 / 128.0, (self.det_size, self.det_size), (127.5, 127.5, 127.5), swapRB=True
        )
        outs = self.det_net.run(blob)

        scores_all, bboxes_all, kpss_all = [], [], []
        for idx, stride in enumerate(SCRFD_STRIDES):
            scores = outs[idx].reshape(-1)
            bbox_preds = outs[idx + 3].reshape(-1, 4) * stride
            kps_preds = outs[idx + 6].reshape(-1, 10) * stride
            gh, gw = self.det_size // stride, self.det_size // stride
            anchors = self._anchors(gh, gw, stride)

            pos = np.where(scores >= self.det_thresh)[0]
            if pos.size == 0:
                continue
            anc = anchors[pos]
            bp = bbox_preds[pos]
            bboxes = np.stack(
                [anc[:, 0] - bp[:, 0], anc[:, 1] - bp[:, 1], anc[:, 0] + bp[:, 2], anc[:, 1] + bp[:, 3]],
                axis=-1,
            )
            kp = kps_preds[pos].reshape(-1, 5, 2) + anc[:, None, :]

            scores_all.append(scores[pos])
            bboxes_all.append(bboxes / det_scale)
            kpss_all.append(kp / det_scale)

        if not scores_all:
            return []

        scores_cat = np.concatenate(scores_all, axis=0)
        bboxes_cat = np.concatenate(bboxes_all, axis=0)
        kpss_cat = np.concatenate(kpss_all, axis=0)

        order = scores_cat.argsort()[::-1]
        pre_det = np.hstack([bboxes_cat, scores_cat[:, None]])[order]
        kpss_cat = kpss_cat[order]
        keep = _nms(pre_det, self.nms_thresh)
        return [(pre_det[i, :4], kpss_cat[i], float(pre_det[i, 4])) for i in keep]

    def _extract_106(self, bgr: np.ndarray, bbox: np.ndarray, kps: np.ndarray) -> np.ndarray:
        bw, bh = float(bbox[2] - bbox[0]), float(bbox[3] - bbox[1])
        cx, cy = float(bbox[0] + bbox[2]) * 0.5, float(bbox[1] + bbox[3]) * 0.5
        scale = 192.0 / (max(bw, bh) * 1.5)

        # Pre-level heavily tilted faces (>10 deg) so 2d106det stays accurate at large roll angles.
        down = 0.5 * (kps[3] + kps[4]) - 0.5 * (kps[0] + kps[1])
        rot = float(np.arctan2(-down[0], down[1])) if np.hypot(down[0], down[1]) > 1e-3 else 0.0
        if abs(rot) < np.deg2rad(10.0):
            rot = 0.0

        c, s = float(np.cos(rot)), float(np.sin(rot))
        m_lmk = np.array(
            [
                [scale * c, scale * s, 96.0 - scale * (cx * c + cy * s)],
                [-scale * s, scale * c, 96.0 - scale * (-cx * s + cy * c)],
            ],
            dtype=np.float32,
        )
        patch = cv2.warpAffine(bgr, m_lmk, (192, 192), flags=cv2.INTER_LINEAR, borderValue=0.0)
        blob = cv2.dnn.blobFromImage(patch, 1.0, (192, 192), (0.0, 0.0, 0.0), swapRB=True)
        pred = self.lmk_net.run(blob)[0].reshape(-1, 2)[-106:].astype(np.float32)
        pred = (pred + 1.0) * 96.0
        inv_m = cv2.invertAffineTransform(m_lmk)
        return pred @ inv_m[:, :2].T + inv_m[:, 2]

    @staticmethod
    def _pick_primary(
        candidates: Sequence[Tuple[np.ndarray, np.ndarray, float]],
        orig_w: int,
        orig_h: int,
        offset_x: float = 0.0,
        offset_y: float = 0.0,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        best = None
        best_area = 0.0
        for bbox, kps, _ in candidates:
            b = bbox - np.array([offset_x, offset_y, offset_x, offset_y], dtype=np.float32)
            ix1, iy1 = max(0.0, float(b[0])), max(0.0, float(b[1]))
            ix2, iy2 = min(float(orig_w), float(b[2])), min(float(orig_h), float(b[3]))
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            area = float(b[2] - b[0]) * float(b[3] - b[1])
            if area > best_area:
                best_area = area
                best = (bbox, kps)
        return best

    def __call__(self, rgb: np.ndarray) -> Optional[np.ndarray]:
        h, w = rgb.shape[:2]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        # Pass 1: direct detection on original frame
        hit = self._pick_primary(self._detect_boxes(bgr), w, h)
        if hit is not None:
            return self._extract_106(bgr, hit[0], hit[1])

        # Pass 2: retry once with black border padding (handles large close-up faces)
        if self.retry_pad > 0:
            ox, oy = int(round(w * self.retry_pad)), int(round(h * self.retry_pad))
            padded = cv2.copyMakeBorder(bgr, oy, oy, ox, ox, cv2.BORDER_CONSTANT, value=0)
            hit = self._pick_primary(self._detect_boxes(padded), w, h, ox, oy)
            if hit is not None:
                pts = self._extract_106(padded, hit[0], hit[1])
                return pts - np.array([ox, oy], dtype=np.float32)

        return None


@dataclass
class FaceBoxGeometry:
    center: np.ndarray      # (cx, cy) in original image coordinates
    crop_side: float        # native square side length in original image pixels
    roll_rad: float         # clockwise head tilt in radians (rotated by -roll_rad to align upright)
    landmarks: np.ndarray   # (106, 2) landmarks in original image coordinates


@dataclass
class AlignResult:
    face: Image.Image           # aligned square crop fed to the model (target_size x target_size)
    matrix: np.ndarray          # 2x3 similarity transform: original -> aligned crop
    original: Image.Image       # full-resolution RGB input image
    target_size: int            # aligned crop side length (multiple of 32 in [512, 2048])
    crop_side: float            # native head box side length in original pixels
    detected: bool              # True when a face was detected


def compute_head_geometry(pts: np.ndarray) -> FaceBoxGeometry:
    """Compute roll angle and RnV training-matched upright square head box from 106 landmarks."""
    pts = np.asarray(pts, dtype=np.float32).reshape(106, 2)

    eye_l = pts[33:43].mean(axis=0)
    eye_r = pts[87:97].mean(axis=0)
    brow_indices = list(range(43, 52)) + list(range(97, 106))
    brow_mid = 0.5 * (pts[43:52].mean(axis=0) + pts[97:106].mean(axis=0))
    chin = pts[0]

    down = chin - brow_mid
    face_len = max(float(np.hypot(down[0], down[1])), 1e-3)
    eye_vec = eye_r - eye_l
    eye_dist = float(np.hypot(eye_vec[0], eye_vec[1]))

    theta_eye = float(np.arctan2(eye_vec[1], eye_vec[0]))
    theta_mid = float(np.arctan2(-down[0], down[1]))
    # Smoothly blend toward midline roll on extreme profile views where inter-eye span foreshortens.
    w_eye = float(np.clip((eye_dist / face_len - 0.22) / 0.18, 0.0, 1.0))
    cos_t = w_eye * np.cos(theta_eye) + (1.0 - w_eye) * np.cos(theta_mid)
    sin_t = w_eye * np.sin(theta_eye) + (1.0 - w_eye) * np.sin(theta_mid)
    roll = float(np.arctan2(sin_t, cos_t))

    rot_mat = np.array([[np.cos(roll), np.sin(roll)], [-np.sin(roll), np.cos(roll)]], dtype=np.float32)
    pts_u = (pts - brow_mid) @ rot_mat.T

    chin_y = float(pts_u[0, 1])
    brow_y = float(pts_u[brow_indices, 1].min())
    jaw_u = pts_u[0:33]
    left_x = min(float(pts_u[1, 0]), float(jaw_u[:, 0].min()))
    right_x = max(float(pts_u[17, 0]), float(jaw_u[:, 0].max()))

    face_h = max(chin_y - brow_y, 8.0)
    top = brow_y - face_h * TOP_EXTRA
    bottom = chin_y + face_h * BOTTOM_EXTRA
    left = left_x - face_h * MARGIN
    right = right_x + face_h * MARGIN

    crop_side = max(right - left, bottom - top, 16.0)
    center_u = np.array([(left + right) * 0.5, (top + bottom) * 0.5], dtype=np.float32)
    center = brow_mid + center_u @ rot_mat
    return FaceBoxGeometry(center=center, crop_side=float(crop_side), roll_rad=roll, landmarks=pts)


class FaceAligner:
    def __init__(
        self,
        detector: Optional[LandmarkDetector106] = None,
        feather: float = 0.07,
        cache_size: int = 32,
    ) -> None:
        self.detector = detector
        self.feather = feather
        self._cache_size = max(0, int(cache_size))
        self._geom_cache: "OrderedDict[tuple[int, int, str], Optional[FaceBoxGeometry]]" = OrderedDict()
        self._cache_lock = threading.Lock()

    @property
    def available(self) -> bool:
        return self.detector is not None

    @staticmethod
    def _fingerprint_rgb(rgb: np.ndarray) -> tuple[int, int, str]:
        h, w = rgb.shape[:2]
        sample = np.ascontiguousarray(rgb[::4, ::4])
        digest = hashlib.blake2b(sample.tobytes(), digest_size=16).hexdigest()
        return (w, h, digest)

    def detect_geometry(self, image: Image.Image) -> Optional[FaceBoxGeometry]:
        if self.detector is None:
            return None
        rgb = np.asarray(image.convert("RGB"))
        key = self._fingerprint_rgb(rgb)
        if self._cache_size > 0:
            with self._cache_lock:
                if key in self._geom_cache:
                    self._geom_cache.move_to_end(key)
                    return self._geom_cache[key]
        try:
            pts = self.detector(rgb)
        except Exception:
            log.exception("Face detector failed")
            return None
        geom = compute_head_geometry(pts) if pts is not None else None
        if self._cache_size > 0:
            with self._cache_lock:
                self._geom_cache[key] = geom
                self._geom_cache.move_to_end(key)
                while len(self._geom_cache) > self._cache_size:
                    self._geom_cache.popitem(last=False)
        return geom

    @staticmethod
    def build_matrix(geom: FaceBoxGeometry, target_size: int) -> np.ndarray:
        scale = float(target_size) / geom.crop_side
        c, s = float(np.cos(geom.roll_rad)), float(np.sin(geom.roll_rad))
        cx, cy = float(geom.center[0]), float(geom.center[1])
        half = float(target_size) * 0.5
        return np.array(
            [
                [scale * c, scale * s, half - scale * (cx * c + cy * s)],
                [-scale * s, scale * c, half - scale * (-cx * s + cy * c)],
            ],
            dtype=np.float32,
        )

    def warp_from_geometry(
        self,
        image: Image.Image,
        geom: FaceBoxGeometry,
        target_size: int,
    ) -> AlignResult:
        image = image.convert("RGB")
        rgb = np.asarray(image)
        if target_size < geom.crop_side * 0.95:
            # Zero-phase anti-aliasing prefilter before Lanczos warp (avoids OpenCV warpAffine INTER_AREA->INTER_LINEAR fallback)
            sigma = 0.45 * max(geom.crop_side / float(target_size) - 1.0, 0.0)
            if sigma > 0.2:
                rgb = cv2.GaussianBlur(rgb, (0, 0), sigmaX=sigma)
        matrix = self.build_matrix(geom, target_size)
        face = cv2.warpAffine(
            rgb,
            matrix,
            (target_size, target_size),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        return AlignResult(
            face=Image.fromarray(face),
            matrix=matrix,
            original=image,
            target_size=target_size,
            crop_side=geom.crop_side,
            detected=True,
        )

    def align(self, image: Image.Image, resolution: str | int = "Auto") -> Optional[AlignResult]:
        geom = self.detect_geometry(image)
        if geom is None:
            return None
        target_size = (
            snap_resolution(geom.crop_side, min_res=AUTO_MIN_RES)
            if str(resolution).lower() == "auto"
            else snap_resolution(int(resolution), min_res=MIN_RES)
        )
        return self.warp_from_geometry(image, geom, target_size)

    @staticmethod
    def _outside_frame_mask(size: int, inv_matrix: np.ndarray, orig_w: int, orig_h: int) -> np.ndarray:
        c = np.arange(size, dtype=np.float32)
        ox = inv_matrix[0, 0] * c[None, :] + inv_matrix[0, 1] * c[:, None] + inv_matrix[0, 2]
        oy = inv_matrix[1, 0] * c[None, :] + inv_matrix[1, 1] * c[:, None] + inv_matrix[1, 2]
        return (ox < 0.0) | (ox > orig_w - 1.0) | (oy < 0.0) | (oy > orig_h - 1.0)

    def _make_blend_mask(self, size: int, inv_matrix: np.ndarray, orig_w: int, orig_h: int) -> np.ndarray:
        k = max(4, int(round(size * self.feather)))
        raw = np.zeros((size, size), np.float32)
        raw[k:-k, k:-k] = 1.0

        out_of_frame = self._outside_frame_mask(size, inv_matrix, orig_w, orig_h)
        raw[out_of_frame] = 1.0

        sigma = k * 0.5
        if sigma > 8.0 and size >= 512:
            ds = max(128, size // 4)
            small = cv2.resize(raw, (ds, ds), interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(small, (0, 0), sigmaX=sigma * (ds / float(size)))
            mask = cv2.resize(small, (size, size), interpolation=cv2.INTER_LINEAR)
        else:
            mask = cv2.GaussianBlur(raw, (0, 0), sigmaX=sigma)

        mask[0, ~out_of_frame[0, :]] = 0.0
        mask[-1, ~out_of_frame[-1, :]] = 0.0
        mask[~out_of_frame[:, 0], 0] = 0.0
        mask[~out_of_frame[:, -1], -1] = 0.0
        return np.clip(mask, 0.0, 1.0)

    @classmethod
    def _pad_out_of_frame_for_resample(
        cls, out: np.ndarray, inv_matrix: np.ndarray, orig_w: int, orig_h: int
    ) -> np.ndarray:
        """Clamp black out-of-frame crop border to nearest inside-frame pixels prior to inverse resampling."""
        size = out.shape[0]
        outside = cls._outside_frame_mask(size, inv_matrix, orig_w, orig_h)
        if not np.any(outside) or np.all(outside):
            return out
        _, labels = cv2.distanceTransformWithLabels(
            outside.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        inside_flat = np.flatnonzero(~outside)
        seed_map = np.zeros(int(labels.max()) + 1, dtype=np.int32)
        seed_map[labels.ravel()[inside_flat]] = inside_flat
        filled = out.copy()
        filled.reshape(-1, 3)[outside.ravel()] = out.reshape(-1, 3)[seed_map[labels[outside]]]
        return filled

    def paste_back_pair(
        self,
        result: AlignResult,
        face_out: Image.Image,
        max_side: int = 4096,
    ) -> Tuple[Image.Image, Image.Image]:
        """Return `(before, after)` in full original framing without downscaling high-res model outputs."""
        orig_pil = result.original.convert("RGB")
        w, h = orig_pil.size
        s = result.target_size
        if face_out.size != (s, s):
            face_out = face_out.convert("RGB").resize((s, s), Image.LANCZOS)
        else:
            face_out = face_out.convert("RGB")
        out = np.asarray(face_out, dtype=np.float32)

        inv = cv2.invertAffineTransform(result.matrix)

        # If inference ran at higher resolution than the source face (e.g. small upload or 1024/2048 preset),
        # Lanczos-upscale the original photo proportionally so generated details are not crushed on paste-back.
        up = min(float(s) / max(result.crop_side, 1.0), float(max_side) / max(w, h, 1))
        if up > 1.02:
            out_w = max(1, int(round(w * up)))
            out_h = max(1, int(round(h * up)))
            sx, sy = float(out_w) / float(w), float(out_h) / float(h)
            before_pil = orig_pil.resize((out_w, out_h), Image.LANCZOS)
            inv_out = np.array(
                [
                    [sx * inv[0, 0], sx * inv[0, 1], sx * inv[0, 2] + 0.5 * (sx - 1.0)],
                    [sy * inv[1, 0], sy * inv[1, 1], sy * inv[1, 2] + 0.5 * (sy - 1.0)],
                ],
                dtype=np.float32,
            )
        else:
            out_w, out_h = w, h
            before_pil = orig_pil
            inv_out = inv

        orig_arr = np.asarray(before_pil, dtype=np.float32)
        out = self._pad_out_of_frame_for_resample(out, inv_out, out_w, out_h)
        scale_back = float(np.hypot(inv_out[0, 0], inv_out[0, 1]))
        if scale_back < 0.95:
            sigma = 0.45 * max(1.0 / max(scale_back, 1e-3) - 1.0, 0.0)
            if sigma > 0.2:
                out = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma)

        warped = cv2.warpAffine(out, inv_out, (out_w, out_h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
        crop_mask = self._make_blend_mask(s, inv_out, out_w, out_h)
        mask = cv2.warpAffine(
            crop_mask, inv_out, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )[..., None]
        blended = warped * mask + orig_arr * (1.0 - mask)
        after_pil = Image.fromarray(np.clip(blended + 0.5, 0.0, 255.0).astype(np.uint8))
        return before_pil, after_pil

    def paste_back(self, result: AlignResult, face_out: Image.Image) -> Image.Image:
        """Inverse-warp the edited crop and seamlessly feather-blend into the original photo size."""
        orig = np.asarray(result.original, dtype=np.float32)
        h, w = orig.shape[:2]
        s = result.target_size
        if face_out.size != (s, s):
            face_out = face_out.convert("RGB").resize((s, s), Image.LANCZOS)
        else:
            face_out = face_out.convert("RGB")
        out = np.asarray(face_out, dtype=np.float32)

        inv = cv2.invertAffineTransform(result.matrix)
        out = self._pad_out_of_frame_for_resample(out, inv, w, h)
        scale_back = float(np.hypot(inv[0, 0], inv[0, 1]))
        if scale_back < 0.95:
            sigma = 0.45 * max(1.0 / max(scale_back, 1e-3) - 1.0, 0.0)
            if sigma > 0.2:
                out = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma)
        warped = cv2.warpAffine(out, inv, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
        crop_mask = self._make_blend_mask(s, inv, w, h)
        mask = cv2.warpAffine(crop_mask, inv, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[..., None]
        blended = warped * mask + orig * (1.0 - mask)
        return Image.fromarray(np.clip(blended + 0.5, 0.0, 255.0).astype(np.uint8))


def _resolve_onnx(explicit: Optional[str], env_key: str, filename: str) -> Optional[Path]:
    for cand_str in (explicit or "", os.environ.get(env_key, "")):
        cand_str = cand_str.strip()
        if cand_str:
            p = Path(cand_str).expanduser()
            if p.is_file():
                return p
    for base_dir in (CHECKPOINTS_DIR, WEIGHTS_DIR):
        for p in (base_dir / "align" / filename, base_dir / filename):
            if p.is_file():
                return p
    repo = os.environ.get("RNV_LORA_REPO", "").strip() or os.environ.get("RNV_WEIGHTS_REPO", "").strip()
    if repo:
        from huggingface_hub import hf_hub_download

        for rel in (f"align/{filename}", filename, f"weights/align/{filename}", f"weights/{filename}"):
            try:
                return Path(hf_hub_download(repo_id=repo, filename=rel))
            except Exception:
                continue
    return None


def load_default_detector(
    det_onnx: Optional[str] = None,
    lmk_onnx: Optional[str] = None,
) -> Optional[LandmarkDetector106]:
    det_path = _resolve_onnx(det_onnx, "RNV_DET_ONNX", "det_10g.onnx")
    lmk_path = _resolve_onnx(lmk_onnx, "RNV_LMK106_ONNX", "2d106det.onnx")
    if det_path is None or lmk_path is None:
        log.warning(
            "106-landmark detector ONNX weights not found (place det_10g.onnx and 2d106det.onnx in ./checkpoints/align/)."
        )
        return None
    return SCRFD106Detector(det_path, lmk_path)
