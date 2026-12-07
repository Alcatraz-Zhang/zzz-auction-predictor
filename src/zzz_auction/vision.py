from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from .models import (
    AggregateClues,
    BoardItem,
    CATEGORY_NAMES,
    LABEL_TO_QUALITY,
    MatchState,
    NAME_TO_CATEGORY,
    StatRow,
)

# Canonical 1280x720 12x10 board grid coordinates (16:9 normalized)
REF_W = 1280
REF_H = 720
GRID_XS = np.linspace(177.5, 718.5, 13)
GRID_YS = np.linspace(157.5, 609.5, 11)

DEFAULT_TEMPLATE_DIR = Path(__file__).resolve().parents[2] / "data" / "templates"
DEFAULT_SPRITES_DIR = Path(__file__).resolve().parents[2] / "data" / "sprites"
DEFAULT_SPRITES_INDEX = Path(__file__).resolve().parents[2] / "data" / "sprites_index.json"

TEMPLATE_FILES: Dict[int, str] = {
    1: "cat_1_tactical.png",
    2: "cat_2_industrial.png",
    3: "cat_3_jewelry.png",
    4: "cat_4_media.png",
    5: "cat_5_collectible.png",
    6: "cat_6_apparel.png",
}


def _imread_unicode(path: Path, flags: int) -> Optional[np.ndarray]:
    """cv2.imread 在 Windows 上不支持含中文/日文的路径，这里改用 imdecode 绕开。

    直接 imread 会静默返回 None，导致模板/图鉴全部加载失败，
    表现为「识别不出任何品类、精确匹配永远失效」。
    """
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except (OSError, ValueError):
        return None
    if buf.size == 0:
        return None
    try:
        return cv2.imdecode(buf, flags)
    except cv2.error:
        return None


def _to_720p(frame_bgr: np.ndarray) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    if w == REF_W and h == REF_H:
        return frame_bgr
    interp = cv2.INTER_AREA if w > REF_W else cv2.INTER_LINEAR
    return cv2.resize(frame_bgr, (REF_W, REF_H), interpolation=interp)


def _crop_scaled(frame_bgr: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    sx = w / REF_W
    sy = h / REF_H
    rx0, ry0 = max(0, int(round(x0 * sx))), max(0, int(round(y0 * sy)))
    rx1, ry1 = min(w, int(round(x1 * sx))), min(h, int(round(y1 * sy)))
    return frame_bgr[ry0:ry1, rx0:rx1]


def _parse_int(s: str) -> Optional[int]:
    digits = re.sub(r"[^\d]", "", s)
    if not digits:
        return None
    try:
        return int(digits)
    except ValueError:
        return None


def _parse_value(s: str) -> Optional[int]:
    """Parse currency amounts supporting K (x1,000), M (x1,000,000), 万 (x10,000), and commas."""
    txt = s.strip().replace(",", "").replace(" ", "")
    m = re.search(r"(\d+(?:\.\d+)?)\s*([kKmM万])?", txt)
    if not m:
        return None
    try:
        num = float(m.group(1))
    except ValueError:
        return None
    unit = (m.group(2) or "").upper()
    if unit == "K":
        num *= 1_000.0
    elif unit == "M":
        num *= 1_000_000.0
    elif unit == "万":
        num *= 10_000.0
    return int(round(num))


def _display_tolerance(text: str, default: float) -> float:
    """Allow one last displayed unit for either rounding or truncation."""
    match = re.search(r"(\d+)(?:\.(\d+))?\s*([kKmM万])", text.replace(",", ""))
    if not match:
        return default
    scale = {"K": 1000, "M": 1000000, "万": 10000}[match[3].upper()]
    return scale / 10 ** len(match[2] or "")


class BoardVisionParser:
    def __init__(
        self,
        template_dir: Path = DEFAULT_TEMPLATE_DIR,
        sprites_dir: Path = DEFAULT_SPRITES_DIR,
        sprites_index: Path = DEFAULT_SPRITES_INDEX,
    ) -> None:
        # Limit ONNXRuntime CPU threads so OCR never hogs all cores or hurts game FPS
        self.ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
        self.templates: Dict[int, np.ndarray] = {}
        for cid, fname in TEMPLATE_FILES.items():
            p = template_dir / fname
            if p.exists():
                tpl = _imread_unicode(p, cv2.IMREAD_GRAYSCALE)
                if tpl is not None:
                    self.templates[cid] = tpl
        # Load extracted item sprite templates (from encyclopedia video) if available
        self.sprites: List[dict] = []
        self._load_sprites(sprites_dir, sprites_index)
        # Lightweight pixel cache for ref-estimate ROI so unchanged ref numbers skip OCR
        self._last_ref_patch: Optional[np.ndarray] = None
        self._last_ref_vals: Tuple[Optional[int], Optional[int]] = (None, None)

    def _load_sprites(self, sprites_dir: Path, sprites_index: Path) -> None:
        if not sprites_index.exists():
            return
        try:
            records = json.loads(sprites_index.read_text(encoding="utf-8"))
        except Exception:
            return
        for rec in records:
            p = sprites_dir / rec["file"]
            if not p.exists():
                continue
            img = _imread_unicode(p, cv2.IMREAD_COLOR)
            if img is None:
                continue
            # Precompute 32x32 BGR and grayscale structure vectors excluding bottom-right 10x10 quality badge
            s32 = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
            g32 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            g32 = cv2.resize(g32, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
            mask = np.ones((32, 32), dtype=bool)
            mask[21:, 21:] = False
            vec = s32[mask].reshape(-1)
            vec = vec - vec.mean()
            norm = float(np.linalg.norm(vec))
            gvec = g32[mask].reshape(-1)
            gvec = gvec - gvec.mean()
            gnorm = float(np.linalg.norm(gvec))
            if norm > 1e-6 and gnorm > 1e-6:
                vec /= norm
                gvec /= gnorm
                rec_copy = dict(rec)
                rec_copy["vec"] = vec
                rec_copy["gvec"] = gvec
                self.sprites.append(rec_copy)

    def _match_full_sprite(
        self, f720: np.ndarray, r0: int, c0: int, r1: int, c1: int, quality: Optional[int]
    ) -> Optional[dict]:
        """Match a full-info item sprite on the board against the encyclopedia sprite library."""
        if not self.sprites:
            return None
        rows, cols = r1 - r0 + 1, c1 - c0 + 1
        x0, x1 = int(round(GRID_XS[c0])) + 4, int(round(GRID_XS[c1 + 1])) - 4
        y0, y1 = int(round(GRID_YS[r0])) + 4, int(round(GRID_YS[r1 + 1])) - 4
        crop = f720[y0:y1, x0:x1]
        if crop.size == 0:
            return None
        # Check that crop has actual textured sprite (not a blank solid-color rectangle)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if float(gray.std()) < 22.0:
            return None
        # Center-crop to square if rectangular (sprites are centered inside multi-cell boxes)
        ch, cw = crop.shape[:2]
        side = min(ch, cw)
        cy, cx = ch // 2, cw // 2
        sq = crop[cy - side // 2 : cy - side // 2 + side, cx - side // 2 : cx - side // 2 + side]
        if sq.size == 0:
            return None
        s32 = cv2.resize(sq, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        g32 = cv2.resize(cv2.cvtColor(sq, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        mask = np.ones((32, 32), dtype=bool)
        mask[21:, 21:] = False
        vec = s32[mask].reshape(-1)
        vec = vec - vec.mean()
        norm = float(np.linalg.norm(vec))
        gvec = g32[mask].reshape(-1)
        gvec = gvec - gvec.mean()
        gnorm = float(np.linalg.norm(gvec))
        if norm < 1e-6 or gnorm < 1e-6:
            return None
        vec /= norm
        gvec /= gnorm

        best_rec = None
        best_bgr = -1.0
        best_gray = -1.0
        second_bgr = -1.0
        for rec in self.sprites:
            if rec["rows"] != rows or rec["cols"] != cols:
                continue
            if quality is not None and rec["quality"] != quality:
                continue
            sc_bgr = float(np.dot(vec, rec["vec"]))
            sc_gray = float(np.dot(gvec, rec["gvec"]))
            if sc_bgr > best_bgr:
                second_bgr = best_bgr
                best_bgr = sc_bgr
                best_gray = sc_gray
                best_rec = rec
            elif sc_bgr > second_bgr:
                second_bgr = sc_bgr

        # Require strong color + grayscale structure match AND clear margin over runner-up
        # (prevents false matches caused purely by sharing the same red/gold quality background)
        if best_rec is None:
            return None
        if best_bgr < 0.76 or best_gray < 0.72:
            return None
        if second_bgr > 0 and (best_bgr - second_bgr) < 0.06:
            return None
        return best_rec

    def _classify_cell_color(self, hsv_720: np.ndarray, r: int, c: int) -> Tuple[str, Optional[int]]:
        """Classify cell (r, c) into ('empty'|'grey'|'q', quality_or_None)."""
        x0, x1 = int(GRID_XS[c]) + 5, int(GRID_XS[c + 1]) - 5
        y0, y1 = int(GRID_YS[r]) + 5, int(GRID_YS[r + 1]) - 5
        patch = hsv_720[y0:y1, x0:x1]
        # Sample the 4 corners (6x6 each) to avoid the center icon
        corners = np.concatenate(
            [
                patch[:6, :6].reshape(-1, 3),
                patch[:6, -6:].reshape(-1, 3),
                patch[-6:, :6].reshape(-1, 3),
                patch[-6:, -6:].reshape(-1, 3),
            ],
            axis=0,
        )
        h, s, v = np.median(corners, axis=0)
        if v < 42:
            return "empty", None
        if s < 35:
            return "grey", None
        if (h <= 14 or h >= 165) and s >= 110:
            return "q", 5  # Z (red)
        if 15 <= h <= 36 and s >= 120:
            return "q", 4  # S (gold)
        if 52 <= h <= 92 and s >= 65:
            return "q", 1  # C (green)
        if 95 <= h <= 124 and s >= 100:
            return "q", 2  # B (blue)
        if 125 <= h <= 158 and s >= 95:
            return "q", 3  # A (purple)
        return "grey", None

    def _is_dashed_single_cell(self, hsv_720: np.ndarray, r: int, c: int) -> bool:
        """Check if a 1x1 cell has a dashed border (partial reveal, no outline)."""
        x0, x1 = int(round(GRID_XS[c])), int(round(GRID_XS[c + 1]))
        y0, y1 = int(round(GRID_YS[r])), int(round(GRID_YS[r + 1]))
        # Sample 1-2px along the outer colored border of the cell
        top_v = hsv_720[y0 + 1 : y0 + 4, x0 + 6 : x1 - 6, 2].max(axis=0).astype(np.float32)
        bot_v = hsv_720[y1 - 3 : y1, x0 + 6 : x1 - 6, 2].max(axis=0).astype(np.float32)
        left_v = hsv_720[y0 + 6 : y1 - 6, x0 + 1 : x0 + 4, 2].max(axis=1).astype(np.float32)
        right_v = hsv_720[y0 + 6 : y1 - 6, x1 - 3 : x1, 2].max(axis=1).astype(np.float32)
        # Solid borders have uniform brightness along the edge (low std <= 13);
        # dashed borders oscillate between dash and gap (C-tier green ~22-28, others ~35-42).
        stds = [float(arr.std()) for arr in (top_v, bot_v, left_v, right_v) if arr.size > 4]
        if not stds:
            return False
        return float(np.median(stds)) > 18.5

    def _has_separating_trench(
        self, hsv_720: np.ndarray, r1: int, c1: int, r2: int, c2: int, same_color: bool = True
    ) -> bool:
        """Return True iff there is a continuous dark grid trench separating two adjacent cells."""
        if r1 == r2:
            sx = int(round(GRID_XS[max(c1, c2)]))
            y0, y1 = int(round(GRID_YS[r1])) + 4, int(round(GRID_YS[r1 + 1])) - 4
            band = hsv_720[y0:y1, sx - 2 : sx + 3, 2]
            if band.size == 0:
                return True
            trench_profile = band.min(axis=1)
        else:
            sy = int(round(GRID_YS[max(r1, r2)]))
            x0, x1 = int(round(GRID_XS[c1])) + 4, int(round(GRID_XS[c1 + 1])) - 4
            band = hsv_720[sy - 2 : sy + 3, x0:x1, 2]
            if band.size == 0:
                return True
            trench_profile = band.min(axis=0)
        # Same-color adjacent cells only split when a nearly continuous black trench runs edge-to-edge (>=78%);
        # different-color adjacent cells split more eagerly (>=50%) so touching distinct items never merge.
        thresh = 0.78 if same_color else 0.50
        dark_frac = float((trench_profile < 40).mean())
        return dark_frac >= thresh

    def _match_category_icon(
        self, gray_720: np.ndarray, r0: int, c0: int, r1: int, c1: int
    ) -> Optional[int]:
        cx = int(round((GRID_XS[c0] + GRID_XS[c1 + 1]) / 2))
        cy = int(round((GRID_YS[r0] + GRID_YS[r1 + 1]) / 2))
        patch_raw = gray_720[cy - 16 : cy + 16, cx - 16 : cx + 16]
        if patch_raw.shape != (32, 32):
            return None
        if float(patch_raw.std()) < 12.0:
            return None
        patch_norm = cv2.normalize(patch_raw, None, 0, 255, cv2.NORM_MINMAX)
        best_cid = None
        best_score = 0.0
        for cid, tpl in self.templates.items():
            res = cv2.matchTemplate(patch_norm, tpl, cv2.TM_CCOEFF_NORMED)
            sc = float(res.max())
            if sc > best_score:
                best_score = sc
                best_cid = cid
        return best_cid if best_score > 0.65 else None

    def _classify_item_border_quality(
        self,
        hsv_720: np.ndarray,
        r0: int,
        c0: int,
        r1: int,
        c1: int,
        cell_kind: List[List[Tuple[str, Optional[int]]]],
    ) -> Optional[int]:
        """Classify quality of a (possibly multi-cell) item using its outer colored border."""
        x0, x1 = int(round(GRID_XS[c0])), int(round(GRID_XS[c1 + 1]))
        y0, y1 = int(round(GRID_YS[r0])), int(round(GRID_YS[r1 + 1]))
        # Sample 3px inside the 4 outer edges of the bounding box (border is always the item's true quality color)
        strips = [
            hsv_720[y0 + 1 : y0 + 5, x0 + 4 : x1 - 4].reshape(-1, 3),
            hsv_720[y1 - 5 : y1 - 1, x0 + 4 : x1 - 4].reshape(-1, 3),
            hsv_720[y0 + 4 : y1 - 4, x0 + 1 : x0 + 5].reshape(-1, 3),
            hsv_720[y0 + 4 : y1 - 4, x1 - 5 : x1 - 1].reshape(-1, 3),
        ]
        border = np.concatenate(strips, axis=0)
        sat_mask = (border[:, 1] >= 75) & (border[:, 2] >= 60)
        if float(sat_mask.mean()) < 0.15:
            # Grey border -> unknown quality
            return None
        h = float(np.median(border[sat_mask, 0]))
        if h <= 14 or h >= 165:
            return 5  # Z (red)
        if 15 <= h <= 36:
            return 4  # S (gold)
        if 52 <= h <= 92:
            return 1  # C (green)
        if 95 <= h <= 124:
            return 2  # B (blue)
        if 125 <= h <= 158:
            return 3  # A (purple)
        return cell_kind[r0][c0][1]

    def is_board_complete(self, frame_bgr: np.ndarray) -> bool:
        """Check that the 12x10 board is fully visible and NOT occluded by drawers/banners."""
        f720 = _to_720p(frame_bgr)
        v = cv2.cvtColor(f720, cv2.COLOR_BGR2HSV)[:, :, 2]
        # 1. Outer black borders of the 12x10 grid must be dark
        left_edge = float(np.median(v[165:600, 175:179]))
        right_edge = float(np.median(v[165:600, 717:721]))
        top_edge = float(np.median(v[155:159, 185:710]))
        bot_edge = float(np.median(v[608:612, 185:710]))
        if left_edge > 38 or right_edge > 38 or top_edge > 38 or bot_edge > 38:
            return False
        # 2. The silver-grey right bezel of the board frame (x=723..730) must be visible;
        # when the '已有线索' drawer slides out, it covers this bezel with dark/occluded UI!
        bezel = float(np.median(v[165:600, 723:730]))
        if bezel < 35 or (bezel - right_edge) < 22:
            return False
        return True

    def parse_board(self, frame_bgr: np.ndarray) -> List[BoardItem]:
        f720 = _to_720p(frame_bgr)
        hsv = cv2.cvtColor(f720, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(f720, cv2.COLOR_BGR2GRAY)

        # 1. Classify all 10x12 cells
        cell_kind = [[("empty", None) for _ in range(12)] for _ in range(10)]
        cell_v = np.zeros((10, 12), dtype=np.float32)
        for r in range(10):
            for c in range(12):
                kind, q = self._classify_cell_color(hsv, r, c)
                cell_kind[r][c] = (kind, q)
                x0, x1 = int(GRID_XS[c]) + 6, int(GRID_XS[c + 1]) - 6
                y0, y1 = int(GRID_YS[r]) + 6, int(GRID_YS[r + 1]) - 6
                cell_v[r, c] = float(np.median(hsv[y0:y1, x0:x1, 2]))

        # 2. Union-Find on revealed cells sharing an open seam
        parent: Dict[Tuple[int, int], Tuple[int, int]] = {}

        def find(x: Tuple[int, int]) -> Tuple[int, int]:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: Tuple[int, int], b: Tuple[int, int]) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for r in range(10):
            for c in range(12):
                if cell_kind[r][c][0] != "empty":
                    parent[(r, c)] = (r, c)

        for r in range(10):
            for c in range(12):
                if cell_kind[r][c][0] == "empty":
                    continue
                for dr, dc in ((0, 1), (1, 0)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < 10 and 0 <= nc < 12:
                        if cell_kind[nr][nc][0] == "empty":
                            continue
                        same_col = cell_kind[nr][nc] == cell_kind[r][c]
                        if not self._has_separating_trench(hsv, r, c, nr, nc, same_color=same_col):
                            union((r, c), (nr, nc))

        # 3. Group components into BoardItem objects
        groups: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for cell in parent:
            groups.setdefault(find(cell), []).append(cell)

        items: List[BoardItem] = []
        for cells in groups.values():
            r0 = min(r for r, _ in cells)
            r1 = max(r for r, _ in cells)
            c0 = min(c for _, c in cells)
            c1 = max(c for _, c in cells)
            rows, cols = r1 - r0 + 1, c1 - c0 + 1

            # Determine item quality from its OUTER border strip (robust even when full-info sprite covers center!)
            q = self._classify_item_border_quality(hsv, r0, c0, r1, c1, cell_kind)

            # Check if 1x1 cell is a dashed partial reveal
            has_outline = True
            if rows == 1 and cols == 1:
                if self._is_dashed_single_cell(hsv, r0, c0):
                    has_outline = False

            cat_id = self._match_category_icon(gray, r0, c0, r1, c1)
            is_full = False
            exact_id = None
            if cat_id is None and has_outline:
                matched = self._match_full_sprite(f720, r0, c0, r1, c1, q)
                if matched is not None:
                    is_full = True
                    exact_id = int(matched["item_id"])
                    cat_id = int(matched["category_id"])
                    q = int(matched["quality"])
            items.append(
                BoardItem(
                    r0=r0,
                    c0=c0,
                    r1=r1,
                    c1=c1,
                    has_outline=has_outline,
                    quality=q,
                    category_id=cat_id,
                    is_full_info=is_full,
                    exact_item_id=exact_id,
                )
            )

        items.sort(key=lambda it: (it.r0, it.c0))
        return items

    def _ocr_roi(self, frame_bgr: np.ndarray, x0: int, y0: int, x1: int, y1: int):
        # Run OCR on 720p normalized crop (2.25x fewer pixels than 1080p, ~2x faster with 0.98+ accuracy)
        f720 = _to_720p(frame_bgr)
        crop = f720[max(0, y0) : min(REF_H, y1), max(0, x0) : min(REF_W, x1)]
        res, _ = self.ocr(crop)
        if not res:
            return []
        out = []
        for box, txt, score in res:
            if score < 0.55:
                continue
            bx = x0 + (min(p[0] for p in box) + max(p[0] for p in box)) * 0.5
            by = y0 + (min(p[1] for p in box) + max(p[1] for p in box)) * 0.5
            out.append((bx, by, txt.strip(), float(score)))
        return out

    def _looks_like_auction_ui(self, frame_bgr: np.ndarray) -> bool:
        """Ultra-fast (<0.5ms) pixel pre-check before running any OCR.

        Returns False immediately when on desktop/lobby/combat so idle CPU stays ~1%.
        """
        f720 = _to_720p(frame_bgr)
        v = cv2.cvtColor(f720, cv2.COLOR_BGR2HSV)[:, :, 2]
        # In auction (board, clue_table, clue_log), the reference-estimate dark pill (x=310..580, y=82..142)
        # AND the left outer black edge of the 12x10 board (x=175..179, y=165..600) are BOTH dark.
        ref_pill_dark = float(np.median(v[82:142, 310:580])) < 62.0
        left_edge_dark = float(np.median(v[165:600, 175:179])) < 45.0
        top_bar_dark = float(np.median(v[22:58, 480:790])) < 65.0
        return (ref_pill_dark and left_edge_dark) or (ref_pill_dark and top_bar_dark)

    def detect_screen_and_header(
        self, frame_bgr: np.ndarray, check_debrief: bool = False
    ) -> Tuple[str, int, str, Optional[int], Optional[int]]:
        """Return (screen_type, round_num, phase, ref_min, ref_max)."""
        if not self._looks_like_auction_ui(frame_bgr):
            if check_debrief:
                mid_items = self._ocr_roi(frame_bgr, 240, 210, 640, 420)
                mid_text = " ".join(t for _, _, t, _ in mid_items)
                if "盲盒价值" in mid_text:
                    return "debrief", 0, "结算", None, None
            return "idle", 0, "", None, None

        top_items = self._ocr_roi(frame_bgr, 430, 15, 1000, 70)
        top_text = " ".join(t for _, _, t, _ in top_items)

        # Check if debrief/settlement screen
        if "盲盒价值" in top_text or "DEBRIEF" in top_text:
            return "debrief", 0, "结算", None, None

        round_num = 0
        m_round = re.search(r"第(\d)回合", top_text)
        if m_round:
            round_num = int(m_round.group(1))
        elif "最终拍卖" in top_text:
            round_num = 5

        phase = ""
        for p in ("线索购买", "公共线索", "线索拍卖", "抢拍阶段", "出价阶段"):
            if p in top_text:
                phase = p
                break

        # Check if clue modal is open (记录 / 表格 at top right)
        is_clue_modal = ("记录" in top_text and "表格" in top_text)

        # Read reference estimate (with pixel-diff cache so unchanged numbers skip OCR!)
        f720 = _to_720p(frame_bgr)
        ref_patch = f720[108:144, 300:600]
        if (
            self._last_ref_patch is not None
            and self._last_ref_vals[0] is not None
            and float(np.abs(ref_patch.astype(np.float32) - self._last_ref_patch).mean()) < 1.5
        ):
            ref_min, ref_max = self._last_ref_vals
        else:
            ref_items = self._ocr_roi(f720, 250, 70, 650, 160)
            ref_text = " ".join(t for _, _, t, _ in ref_items)
            ref_min = None
            ref_max = None
            if "参考估值" in ref_text or "~" in ref_text or "～" in ref_text:
                val_tokens = sorted(
                    [
                        (bx, t)
                        for bx, by, t, _ in ref_items
                        if by > 108 and len(re.sub(r"[^\d]", "", t)) >= 3
                    ],
                    key=lambda x: x[0],
                )
                if len(val_tokens) == 1:
                    m_ref = re.search(r"([\d,]+)\s*[~～\-—]\s*([\d,]+)", val_tokens[0][1])
                    if m_ref:
                        ref_min = _parse_int(m_ref.group(1))
                        ref_max = _parse_int(m_ref.group(2))
                elif len(val_tokens) >= 2:
                    left_part = re.split(r"[~～\-—]", val_tokens[0][1])[0]
                    right_part = re.split(r"[~～\-—]", val_tokens[-1][1])[-1]
                    ref_min = _parse_int(left_part)
                    ref_max = _parse_int(right_part)
                    if ref_min is not None and ref_max is not None and ref_min > ref_max:
                        ref_min = None
            if ref_min is not None:
                self._last_ref_patch = ref_patch.astype(np.float32)
                self._last_ref_vals = (ref_min, ref_max)

        if ref_min is None and round_num == 0 and not phase:
            if check_debrief:
                mid_items = self._ocr_roi(frame_bgr, 240, 210, 640, 420)
                mid_text = " ".join(t for _, _, t, _ in mid_items)
                if "盲盒价值" in mid_text:
                    return "debrief", 0, "结算", None, None
            return "idle", 0, "", None, None

        if is_clue_modal:
            # Check if Table tab or Log tab is active
            tab_items = self._ocr_roi(frame_bgr, 700, 105, 1210, 165)
            tab_text = " ".join(t for _, _, t, _ in tab_items)
            if "总件数" in tab_text or "总占格数" in tab_text:
                return "clue_table", round_num, phase, ref_min, ref_max
            return "clue_log", round_num, phase, ref_min, ref_max

        return "board", round_num, phase, ref_min, ref_max

    @staticmethod
    def _count_size_icon_cells(gray_720: np.ndarray, row_y: float) -> Optional[int]:
        """Count bright white mini-cells in the '占格数' row icon (1, 2, 4, 6, 9, or 12)."""
        iy = int(round(row_y))
        crop = gray_720[max(0, iy - 20) : min(REF_H, iy + 20), 708:750]
        if crop.size == 0:
            return None
        # Bright white squares in the 4x3 mini-grid have gray > 175
        mask = (crop > 175).astype(np.uint8)
        n_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        # Each mini-cell at 720p is roughly 4x4 to 7x7 px (area 6..60)
        dot_count = 0
        for i in range(1, n_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if 5 <= area <= 65:
                dot_count += 1
        if dot_count in (1, 2, 4, 6, 9, 12):
            return dot_count
        # Snap to nearest valid cell size if 2 adjacent white dots merged slightly
        if dot_count > 0:
            valid = (1, 2, 4, 6, 9, 12)
            return min(valid, key=lambda v: abs(v - dot_count))
        return None

    def _ocr_tight_int(
        self, f720: np.ndarray, gray: np.ndarray, row_y: float, x0: int, x1: int
    ) -> Optional[int]:
        """Fallback recognition-only OCR for narrow single/double digits (e.g. '1', '0') missed by full-panel det."""
        iy = int(round(row_y))
        y0, y1 = max(0, iy - 14), min(REF_H, iy + 14)
        sub = gray[y0:y1, x0:x1]
        if sub.size == 0:
            return None
        ys, xs = np.where(sub > 110)
        if len(xs) < 6:
            return None
        pad = 5
        bx0 = max(0, int(xs.min()) - pad)
        bx1 = min(sub.shape[1], int(xs.max()) + pad + 1)
        by0 = max(0, int(ys.min()) - pad)
        by1 = min(sub.shape[0], int(ys.max()) + pad + 1)
        # Skip wide '???' glyphs (~50+ px wide) without invoking OCR
        if (bx1 - bx0) >= 42:
            return None
        tight = f720[y0 + by0 : y0 + by1, x0 + bx0 : x0 + bx1]
        if tight.size == 0:
            return None
        tight = cv2.resize(tight, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        res, _ = self.ocr(tight, use_det=False, use_cls=False, use_rec=True)
        if not res:
            return None
        txt, score = str(res[0][0]).strip(), float(res[0][1])
        if score >= 0.85 and txt.isdigit():
            val = int(txt)
            if 0 <= val <= 120:
                return val
        return None

    def parse_clue_table(self, frame_bgr: np.ndarray, clues: AggregateClues) -> None:
        """Parse the '已有线索 -> 表格' panel and merge into clues."""
        f720 = _to_720p(frame_bgr)
        gray = cv2.cvtColor(f720, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(f720, cv2.COLOR_BGR2HSV)

        entries = self._ocr_roi(frame_bgr, 700, 155, 1210, 650)
        if not entries:
            return

        # Find section Y headers: 稀有度, 类型, 占格数
        rarity_y = None
        type_y = None
        size_y = None
        for bx, by, txt, _ in entries:
            if "稀有度" in txt:
                rarity_y = by
            elif "类型" in txt:
                type_y = by
            elif "占格" in txt and "总" not in txt:
                size_y = by

        # Group OCR tokens into horizontal rows (within 18px in Y)
        rows_list: List[List[Tuple[float, float, str, float]]] = []
        for tok in sorted(entries, key=lambda e: e[1]):
            if any(h in tok[2] for h in ("稀有度", "类型", "占格")):
                continue
            placed = False
            for row in rows_list:
                if abs(row[0][1] - tok[1]) < 18:
                    row.append(tok)
                    placed = True
                    break
            if not placed:
                rows_list.append([tok])

        for row in rows_list:
            row_y = float(np.mean([t[1] for t in row]))
            # Parse column values by X coordinate
            stat = StatRow()
            label_tok = None
            has_count_tok = False
            has_cells_tok = False
            for bx, by, txt, _ in row:
                if bx < 760:
                    label_tok = txt
                elif 760 <= bx < 860:
                    has_count_tok = True
                    val = _parse_int(txt)
                    if val is not None and "?" not in txt and "？" not in txt:
                        stat.count = val
                elif 860 <= bx < 975:
                    val = _parse_value(txt)
                    if val is not None and (val == 0 or val >= 300) and "?" not in txt and "？" not in txt:
                        stat.total_value = val
                        stat.total_value_tolerance = _display_tolerance(txt, 0)
                elif 975 <= bx < 1095:
                    val = _parse_value(txt)
                    if val is not None and (val == 0 or val >= 300) and "?" not in txt and "？" not in txt:
                        stat.avg_value = float(val)
                        stat.avg_value_tolerance = _display_tolerance(txt, 1)
                elif bx >= 1095:
                    has_cells_tok = True
                    val = _parse_int(txt)
                    if val is not None and "?" not in txt and "？" not in txt:
                        stat.total_cells = val

            # Recover narrow single digits (e.g. '1', '0') skipped by RapidOCR's full-panel text detector
            if stat.count is None and not has_count_tok:
                stat.count = self._ocr_tight_int(f720, gray, row_y, 765, 835)
            if stat.total_cells is None and not has_cells_tok:
                stat.total_cells = self._ocr_tight_int(f720, gray, row_y, 1115, 1185)

            if stat.total_value == 0 or stat.avg_value == 0:
                if stat.count is None:
                    stat.count = 0
                if stat.total_cells is None:
                    stat.total_cells = 0

            if stat.count is None and stat.total_value is None and stat.avg_value is None and stat.total_cells is None:
                continue

            # Determine which section this row belongs to (ALL / 稀有度 / 类型 / 占格数)
            sections = [
                (y, name)
                for y, name in ((rarity_y, "rarity"), (type_y, "type"), (size_y, "size"))
                if y is not None and row_y > y
            ]
            is_all_row = (label_tok is not None and "ALL" in label_tok.upper()) or (not sections and row_y >= 170)
            if is_all_row:
                if stat.count is not None and 1 <= stat.count <= 120:
                    clues.total_items = stat.count
                continue
            if not sections:
                continue
            section = max(sections, key=lambda x: x[0])[1]
            in_rarity = section == "rarity"
            in_type = section == "type"
            in_size = section == "size"

            if in_rarity:
                q_id: Optional[int] = None
                if label_tok:
                    for ch in label_tok.upper():
                        if ch in LABEL_TO_QUALITY:
                            q_id = LABEL_TO_QUALITY[ch]
                            break
                if q_id is None:
                    # Fallback: sample HSV color of badge at x=730, y=row_y
                    # Note: C-tier badge in clue table is silver-grey (bright ring, low saturation), not green!
                    iy = int(round(row_y))
                    patch = hsv[max(0, iy - 10) : min(REF_H, iy + 10), 715:745]
                    if patch.size > 0:
                        bright_mask = patch[:, :, 2] > 105
                        sat_mask = (patch[:, :, 1] > 80) & (patch[:, :, 2] > 70)
                        if bright_mask.mean() > 0.08 and float(np.percentile(patch[:, :, 1][bright_mask], 90)) < 55:
                            q_id = 1
                        elif sat_mask.mean() > 0.05:
                            h_med = float(np.median(patch[:, :, 0][sat_mask]))
                            if h_med <= 14 or h_med >= 165:
                                q_id = 5
                            elif 15 <= h_med <= 36:
                                q_id = 4
                            elif 52 <= h_med <= 92:
                                q_id = 1
                            elif 95 <= h_med <= 124:
                                q_id = 2
                            elif 125 <= h_med <= 164:
                                q_id = 3
                if q_id is not None:
                    cur = clues.by_quality.setdefault(q_id, StatRow())
                    self._merge_stat(cur, stat)

            elif in_type:
                # Match category icon at x=728, y=row_y (table icons are ~38px wide, larger than 28px board templates)
                iy = int(round(row_y))
                crop = gray[max(0, iy - 22) : min(REF_H, iy + 22), 704:752]
                if crop.shape[0] >= 36 and crop.shape[1] >= 40:
                    crop_norm = cv2.normalize(crop, None, 0, 255, cv2.NORM_MINMAX)
                    best_cid, best_sc = None, 0.0
                    for cid, tpl in self.templates.items():
                        for scale in (0.85, 1.0, 1.15, 1.3):
                            th = max(12, int(round(tpl.shape[0] * scale)))
                            tw = max(12, int(round(tpl.shape[1] * scale)))
                            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
                            t_rs = cv2.resize(tpl, (tw, th), interpolation=interp)
                            if t_rs.shape[0] <= crop_norm.shape[0] and t_rs.shape[1] <= crop_norm.shape[1]:
                                sc = float(cv2.matchTemplate(crop_norm, t_rs, cv2.TM_CCOEFF_NORMED).max())
                                if sc > best_sc:
                                    best_sc = sc
                                    best_cid = cid
                    if best_cid is not None and best_sc > 0.62:
                        cur = clues.by_category.setdefault(best_cid, StatRow())
                        self._merge_stat(cur, stat)

            elif in_size:
                sz = self._count_size_icon_cells(gray, row_y)
                if sz is not None:
                    cur = clues.by_cell_size.setdefault(sz, StatRow())
                    self._merge_stat(cur, stat)

    def parse_clue_texts(self, frame_bgr: np.ndarray, clues: AggregateClues, roi: Tuple[int, int, int, int]) -> None:
        """Parse natural-language clue sentences from right panel or clue log."""
        entries = self._ocr_roi(frame_bgr, *roi)
        if not entries:
            return
        # Combine nearby lines into paragraphs
        lines = [t for _, _, t, _ in sorted(entries, key=lambda e: (e[1], e[0]))]
        full_text = "".join(lines).replace(" ", "")

        # 1. 所有[CBASZ]级藏品的总占格数为N格
        for m in re.finditer(r"所有([CBASZ])级藏品的总占格数为(\d+)格", full_text):
            q = LABEL_TO_QUALITY[m.group(1)]
            cur = clues.by_quality.setdefault(q, StatRow())
            cur.total_cells = int(m.group(2))
            self._add_raw(clues, m.group(0))

        # 2. 所有[CBASZ]级藏品的总件数/总数量为N件
        for m in re.finditer(r"所有([CBASZ])级藏品的总(?:件数|数量)为(\d+)件", full_text):
            q = LABEL_TO_QUALITY[m.group(1)]
            cur = clues.by_quality.setdefault(q, StatRow())
            cur.count = int(m.group(2))
            self._add_raw(clues, m.group(0))

        # 3. 所有[CBASZ]级藏品的总价值为X
        for m in re.finditer(r"所有([CBASZ])级藏品的总价值为([\d,]+)", full_text):
            q = LABEL_TO_QUALITY[m.group(1)]
            val = _parse_int(m.group(2))
            if val is not None:
                cur = clues.by_quality.setdefault(q, StatRow())
                cur.total_value = val
                cur.total_value_tolerance = 0
                self._add_raw(clues, m.group(0))

        # 4. 所有[CBASZ]级藏品的平均单价/平均单件价值为X
        for m in re.finditer(r"所有([CBASZ])级藏品的平均单[价件价值]*为([\d,]+)", full_text):
            q = LABEL_TO_QUALITY[m.group(1)]
            val = _parse_int(m.group(2))
            if val is not None:
                cur = clues.by_quality.setdefault(q, StatRow())
                cur.avg_value = float(val)
                cur.avg_value_tolerance = 1
                self._add_raw(clues, m.group(0))

        # 5. Category clues: XX类藏品...
        cat_pat = "|".join(NAME_TO_CATEGORY.keys())
        for m in re.finditer(rf"({cat_pat})类藏品的平均单[价件价值]*为([\d,\.]+)", full_text):
            cid = NAME_TO_CATEGORY[m.group(1)]
            val = _parse_int(m.group(2).split(".")[0])
            if val is not None and val >= 300:
                cur = clues.by_category.setdefault(cid, StatRow())
                cur.avg_value = float(val)
                cur.avg_value_tolerance = 1
                self._add_raw(clues, m.group(0))

        for m in re.finditer(rf"({cat_pat})类藏品的总件数为(\d+)", full_text):
            cid = NAME_TO_CATEGORY[m.group(1)]
            cur = clues.by_category.setdefault(cid, StatRow())
            cur.count = int(m.group(2))
            self._add_raw(clues, m.group(0))

        for m in re.finditer(rf"({cat_pat})类藏品的总占格数为(\d+)", full_text):
            cid = NAME_TO_CATEGORY[m.group(1)]
            cur = clues.by_category.setdefault(cid, StatRow())
            cur.total_cells = int(m.group(2))
            self._add_raw(clues, m.group(0))

        for m in re.finditer(rf"({cat_pat})类藏品的总价值为([\d,]+)", full_text):
            cid = NAME_TO_CATEGORY[m.group(1)]
            val = _parse_int(m.group(2))
            if val is not None:
                cur = clues.by_category.setdefault(cid, StatRow())
                cur.total_value = val
                cur.total_value_tolerance = 0
                self._add_raw(clues, m.group(0))

        # 6. 所有占格恰好为N格的藏品，其平均单价为X
        for m in re.finditer(r"占格恰好为(\d+)格的藏品.*?平均单[价件价值]*为([\d,]+)", full_text):
            sz = int(m.group(1))
            val = _parse_int(m.group(2))
            if val is not None:
                cur = clues.by_cell_size.setdefault(sz, StatRow())
                cur.avg_value = float(val)
                cur.avg_value_tolerance = 1
                self._add_raw(clues, m.group(0))

        # 7. Total items in box
        for m in re.finditer(r"(?:盲盒内|所有)藏品的总件数为(\d+)", full_text):
            clues.total_items = int(m.group(1))
            self._add_raw(clues, m.group(0))

        # 8. Highest quality cap / zero-tier clues
        for m in re.finditer(r"(?:最高品质|最高稀有度)(?:藏品)?(?:为|是)([CBASZ])级?", full_text):
            q = LABEL_TO_QUALITY[m.group(1)]
            clues.highest_quality = min(clues.highest_quality, q) if clues.highest_quality else q
            self._add_raw(clues, m.group(0))

        for m in re.finditer(r"(?:不含|没有|不存在)([CBASZ])级", full_text):
            q = LABEL_TO_QUALITY[m.group(1)]
            cur = clues.by_quality.setdefault(q, StatRow())
            cur.count = 0
            cur.total_cells = 0
            self._add_raw(clues, m.group(0))

        # 9. "All items of quality Q / category C already revealed" -> prune from unknown region!
        for m in re.finditer(r"(?:已揭示|显示)(?:所有|全部)([CBASZ])级藏品", full_text):
            q = LABEL_TO_QUALITY[m.group(1)]
            if q not in clues.exhausted_qualities:
                clues.exhausted_qualities.append(q)
            self._add_raw(clues, m.group(0))

        for m in re.finditer(rf"(?:已揭示|显示)(?:所有|全部)?({cat_pat})(?:品类下|类)?(?:所有|全部)藏品", full_text):
            cid = NAME_TO_CATEGORY[m.group(1)]
            if cid not in clues.exhausted_categories:
                clues.exhausted_categories.append(cid)
            self._add_raw(clues, m.group(0))

    @staticmethod
    def _merge_stat(target: StatRow, src: StatRow) -> None:
        if src.count is not None:
            target.count = src.count
        if src.total_value is not None:
            target.total_value = src.total_value
            target.total_value_tolerance = src.total_value_tolerance
        if src.avg_value is not None:
            target.avg_value = src.avg_value
            target.avg_value_tolerance = src.avg_value_tolerance
        if src.total_cells is not None:
            target.total_cells = src.total_cells

    @staticmethod
    def _add_raw(clues: AggregateClues, text: str) -> None:
        if text not in clues.raw_texts:
            clues.raw_texts.append(text)


class MatchStateTracker:
    """Maintains incremental state across continuous low-FPS captures."""

    def __init__(self, parser: BoardVisionParser) -> None:
        self.parser = parser
        self.state = MatchState()
        self._last_revealed_count = 0
        self._last_thumb: Optional[np.ndarray] = None
        self.last_changed: bool = True

    def reset(self) -> None:
        self.state = MatchState()
        self._last_revealed_count = 0
        self._last_thumb = None
        self.last_changed = True
        self.parser._last_ref_patch = None
        self.parser._last_ref_vals = (None, None)

    def _frame_changed(self, frame_bgr: np.ndarray) -> bool:
        # Compare downscaled ROI covering board + right panel (excluding top countdown timer y<75)
        f720 = _to_720p(frame_bgr)
        roi = f720[75:640, 170:1220]
        thumb = cv2.resize(roi, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
        if self._last_thumb is None:
            self._last_thumb = thumb
            return True
        diff = float(np.abs(thumb - self._last_thumb).mean())
        if diff < 1.2:
            return False
        self._last_thumb = thumb
        return True

    def update(self, frame_bgr: np.ndarray) -> MatchState:
        now = time.time()
        changed = self._frame_changed(frame_bgr)
        # Skip heavy OCR/parsing if already in auction and screen hasn't changed
        if self.state.in_auction and not changed:
            self.last_changed = False
            self.state.last_updated = now
            return self.state

        self.last_changed = True
        screen_type, round_num, phase, ref_min, ref_max = self.parser.detect_screen_and_header(
            frame_bgr, check_debrief=self.state.in_auction
        )

        if screen_type == "idle":
            self.state.screen_type = "idle"
            self.state.in_auction = False
            self.state.last_updated = now
            return self.state

        if screen_type == "debrief":
            self.state.screen_type = "debrief"
            self.state.in_auction = False
            # 结算页会把全部藏品揭示出来，这里主动解析一次，
            # 供「反哺训练样本采集」判断是否已完整显示（不参与预测）。
            # 注意：结算页盘面在右侧（DEBRIEF 左边），坐标和竞拍页不同，
            # 必须先用 DEBRIEF 锚点归一化，否则解析出来的形状全是错的。
            try:
                from .settlement_capture import normalize_settlement_frame

                normalized = normalize_settlement_frame(frame_bgr)
                if normalized is not None:
                    items = self.parser.parse_board(normalized)
                    if items:
                        self.state.board_items = items
            except Exception:
                pass
            self.state.last_updated = now
            return self.state

        # Auto-reset when transitioning from debrief/idle to Round 1, or when ref_min drops sharply
        if (
            self.state.screen_type == "debrief"
            or (round_num == 1 and self.state.round_num >= 2)
            or (
                ref_min is not None
                and self.state.clues.ref_min is not None
                and ref_min < self.state.clues.ref_min * 0.5
                and round_num == 1
            )
        ):
            self.reset()

        self.state.in_auction = True
        self.state.screen_type = screen_type
        if round_num > 0:
            self.state.round_num = round_num
        if phase:
            self.state.phase = phase
        if ref_min is not None:
            self.state.clues.ref_min = ref_min
        if ref_max is not None:
            self.state.clues.ref_max = ref_max

        # Only parse board when on main board screen AND the 12x10 board is completely unoccluded!
        # When '已有线索' (clue_table / clue_log) is open, skip board parsing and only read clues.
        if screen_type == "board" and self.parser.is_board_complete(frame_bgr):
            board_items = self.parser.parse_board(frame_bgr)
            if len(board_items) >= max(0, self._last_revealed_count - 2):
                self.state.board_items = board_items
                self._last_revealed_count = len(board_items)

        # Parse clues depending on screen type
        if screen_type == "clue_table":
            self.parser.parse_clue_table(frame_bgr, self.state.clues)
        elif screen_type == "clue_log":
            self.parser.parse_clue_texts(frame_bgr, self.state.clues, (710, 100, 1210, 620))
        elif screen_type == "board" and phase in ("公共线索", "抢拍阶段"):
            self.parser.parse_clue_texts(frame_bgr, self.state.clues, (870, 150, 1180, 320))

        self.state.last_updated = now
        return self.state
