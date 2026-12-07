"""结算截图采集：把每局结算页的完整盘面存成样本，用于反哺先验校准。

设计要点
--------
1. **只在「全部揭示」时保存**：结算页所有藏品都是实线框且品质已知才算有效样本，
   否则（虚线/灰框/被抽屉遮挡）说明信息不全，存下来没有校准价值。
2. **文件名自带场次**：``{venue}_{时间}_{结算值}.png``，一眼能看出是富豪场还是新贵场。
3. **同时写索引**：``index.json`` 记录结算值、盘面格数、当时的预测值和线索，
   以后可以直接算误差、拟合先验，不用再翻图。
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from .models import BoardItem
from .vision import GRID_XS, GRID_YS, REF_H, REF_W, _to_720p

# 样本目录：跟着仓库走，方便一起提交
SAMPLES_DIR = Path(__file__).resolve().parents[2] / "data" / "settlement_samples"
INDEX_NAME = "index.json"

# 盘面有效占格的合理区间（游戏实测 85~120，通常 100~108）
MIN_CELLS = 85
MAX_CELLS = 120


def locate_settlement_grid(frame_bgr: np.ndarray) -> Optional[tuple]:
    """用右侧黄色 DEBRIEF 竖条定位结算页的 12x10 盘面。

    结算页布局和竞拍页完全不同：竞拍页盘面在左侧（x≈177~718），
    结算页盘面在右侧（DEBRIEF 标签左边），直接套竞拍页坐标会解析错位。

    几何比例来自上游 PNG_PRIOR_GUIDE.md 的实测值。
    返回 (x0, y0, x1, y1)（720p 坐标），定位失败返回 None。
    """
    f720 = _to_720p(frame_bgr)
    hsv = cv2.cvtColor(f720, cv2.COLOR_BGR2HSV)
    h, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # 只在右侧区域找（x 72%~99%，y 10%~55%）
    mask = np.zeros((REF_H, REF_W), dtype=np.uint8)
    x_lo, x_hi = int(0.72 * REF_W), int(0.99 * REF_W)
    y_lo, y_hi = int(0.10 * REF_H), int(0.55 * REF_H)
    region = (
        (h >= 22) & (h <= 42) & (s_ch >= 150) & (v_ch >= 145)
    )
    mask[y_lo:y_hi, x_lo:x_hi] = region[y_lo:y_hi, x_lo:x_hi].astype(np.uint8)

    n, _labels, stats, _cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best = None
    for i in range(1, n):
        x, y, w, hh, _area = (int(stats[i, k]) for k in range(5))
        if hh > max(30, 2 * w):          # 竖长条才算 DEBRIEF 标签
            if best is None or hh > best[3]:
                best = (x, y, w, hh)
    if best is None:
        return None

    tx, ty, _tw, th = best
    gx0 = tx - 6.170 * th
    gx1 = tx - 0.530 * th
    gy0 = ty + 0.068 * th
    cell = (gx1 - gx0) / 12.0
    gy1 = gy0 + cell * 10.0

    # 越界或比例离谱就放弃，避免拿错误区域当盘面
    if not (0 <= gx0 < gx1 <= REF_W and 0 <= gy0 < gy1 <= REF_H):
        return None
    if (gx1 - gx0) < 200 or (gy1 - gy0) < 160:
        return None
    return int(round(gx0)), int(round(gy0)), int(round(gx1)), int(round(gy1))


def normalize_settlement_frame(frame_bgr: np.ndarray) -> Optional[np.ndarray]:
    """把结算页盘面裁出来、缩放并贴回标准 720p 坐标，供 parse_board 复用。

    这样不用给 parse_board 做参数化改造，风险最小。
    """
    bounds = locate_settlement_grid(frame_bgr)
    if bounds is None:
        return None
    gx0, gy0, gx1, gy1 = bounds
    f720 = _to_720p(frame_bgr)
    crop = f720[gy0:gy1, gx0:gx1]
    if crop.size == 0:
        return None

    tx0, tx1 = int(GRID_XS[0]), int(GRID_XS[-1])
    ty0, ty1 = int(GRID_YS[0]), int(GRID_YS[-1])
    resized = cv2.resize(crop, (tx1 - tx0, ty1 - ty0), interpolation=cv2.INTER_AREA)

    canvas = np.full((REF_H, REF_W, 3), 20, dtype=np.uint8)
    canvas[ty0:ty1, tx0:tx1] = resized
    return canvas


def board_fully_revealed(items: Sequence[BoardItem]) -> bool:
    """结算页是否已把全部藏品揭示完（每件都有轮廓 + 品质已知）。"""
    if not items:
        return False
    for it in items:
        if not it.has_outline:
            return False        # 虚线：只知道品质，不知道轮廓
        if it.quality is None:
            return False        # 灰框：只知道轮廓，不知道品质
    total = sum(it.cells if it.has_outline else 1 for it in items)
    return MIN_CELLS <= total <= MAX_CELLS


# 未知品质格子的容忍比例：结算页部分格子被物品图案盖住，看不到背景色，
# 这类格子物理上判不出来，只要占比不高就不影响先验统计。
MAX_UNKNOWN_RATIO = 0.15


def analyze_settlement_board(parser, frame_bgr: np.ndarray) -> Optional[Dict]:
    """逐格统计结算页盘面，不依赖物品切分。

    结算页物品之间没有暗线，靠背景色块拼接，同色相邻时几乎无法切分
    （上游是用 MILP 解 2D 装箱反推的）。但校准先验真正需要的只是
    「每格品质 + 总占格数」，这两个逐格就能拿到，且比切分更稳。

    返回 {cells, unknown, qualities:{q:格数}, ok, reason}
    """
    norm = normalize_settlement_frame(frame_bgr)
    if norm is None:
        return {"ok": False, "reason": "没找到 DEBRIEF 标签，无法定位结算盘面"}

    hsv = cv2.cvtColor(norm, cv2.COLOR_BGR2HSV)
    cells = 0
    unknown = 0
    qualities: Dict[int, int] = {}

    for r in range(10):
        for c in range(12):
            try:
                kind, q = parser._classify_cell_color(hsv, r, c)
            except Exception:
                kind, q = "empty", None
            if kind == "empty":
                continue
            cells += 1
            if kind == "q" and q:
                qualities[q] = qualities.get(q, 0) + 1
            else:
                unknown += 1

    if cells == 0:
        return {"ok": False, "reason": "盘面区域全空，定位可能偏移"}

    unknown_ratio = unknown / cells
    if not (MIN_CELLS <= cells <= MAX_CELLS):
        return {
            "ok": False,
            "cells": cells, "unknown": unknown, "qualities": qualities,
            "reason": "占用 %d 格，超出实测范围 %d~%d" % (cells, MIN_CELLS, MAX_CELLS),
        }
    if unknown_ratio > MAX_UNKNOWN_RATIO:
        return {
            "ok": False,
            "cells": cells, "unknown": unknown, "qualities": qualities,
            "reason": "有 %d/%d 格判不出品质（%.0f%%），超过 %.0f%% 上限"
                      % (unknown, cells, unknown_ratio * 100, MAX_UNKNOWN_RATIO * 100),
        }

    return {
        "ok": True,
        "cells": cells,
        "unknown": unknown,
        "qualities": qualities,
        "reason": "",
    }


def board_cell_count(items: Sequence[BoardItem]) -> int:
    return sum(it.cells if it.has_outline else 1 for it in items)


def _pick_amount(text: str) -> Optional[int]:
    """从一段 OCR 文本里取一个可信的金额（去掉千分位，排除过小的数）。"""
    for m in re.finditer(r"([\d][\d,]{3,})", text):
        digits = re.sub(r"[^\d]", "", m.group(1))
        if not digits:
            continue
        val = int(digits)
        if val >= 10_000:          # 盲盒价值不可能小于 1 万
            return val
    return None


def extract_settlement_value(parser, frame_bgr: np.ndarray) -> Optional[int]:
    """从结算页 OCR 出「盲盒价值」的数值。

    结算页两列金额挨得很近（盲盒价值 x≈345、获拍者花费 x≈490），
    直接整块 OCR 会把两串数字粘成一个（实测拿到 66412507220000）。
    所以先定位「盲盒价值」标签，再只读它正下方的一小块区域。
    """
    label = None
    try:
        entries = parser._ocr_roi(frame_bgr, 200, 150, 820, 520)
    except Exception:
        entries = []

    for bx, by, txt, _score in entries:
        if "盲盒价值" in txt or "盲盒总价值" in txt:
            label = (bx, by, txt)
            break

    if label is not None:
        bx, by, txt = label
        # 标签同一 token 里就带了数字
        inline = _pick_amount(txt)
        if inline is not None:
            return inline
        # 只在标签正下方取一小块，宽度不足以覆盖右侧「获拍者花费」那一列
        try:
            sub = parser._ocr_roi(
                frame_bgr, int(bx - 100), int(by - 6), int(bx + 120), int(by + 56)
            )
        except Exception:
            sub = []
        cands = []
        for sx, _sy, stxt, _ssc in sub:
            val = _pick_amount(stxt)
            if val is not None:
                cands.append((abs(sx - bx), val))
        if cands:
            cands.sort()
            return cands[0][1]

    # 兜底：整块扫描，但要求候选值彼此不粘连（优先取第一个合理的）
    text = " ".join(t for _, _, t, _ in entries)
    flat = text.replace(" ", "")
    for pattern in (
        r"盲盒价值[^\d]{0,6}([\d,]{4,})",
        r"盲盒总价值[^\d]{0,6}([\d,]{4,})",
    ):
        m = re.search(pattern, flat)
        if m:
            digits = re.sub(r"[^\d]", "", m.group(1))
            # 粘连的长串（超过 9 位）几乎肯定是两列合并，截取前 8 位没有意义，
            # 直接放弃，交给手动补存
            if digits and len(digits) <= 9:
                return int(digits)
    return None


def _sample_filename(venue: str, value: Optional[int]) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    tail = str(value) if value else "unknown"
    return f"{venue}_{stamp}_{tail}.png"


def _load_index() -> Dict:
    path = SAMPLES_DIR / INDEX_NAME
    if not path.exists():
        return {"samples": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("samples"), list):
            return data
    except Exception:
        pass
    return {"samples": []}


def _save_index(index: Dict) -> None:
    (SAMPLES_DIR / INDEX_NAME).write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def save_sample(
    frame_bgr: np.ndarray,
    venue: str,
    venue_name: str,
    stats: Dict,
    settlement_value: Optional[int],
    extra: Optional[Dict] = None,
) -> Dict:
    """保存一张结算样本并更新索引，返回写入的记录。

    ``stats`` 来自 :func:`analyze_settlement_board`，记录的是逐格统计结果
    （总占格 / 未知格 / 品质分布），不依赖物品切分。
    """
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    name = _sample_filename(venue, settlement_value)
    path = SAMPLES_DIR / name

    # 用 imencode 写盘，避开 cv2.imwrite 对非 ASCII 路径的静默失败
    ok, buf = cv2.imencode(".png", frame_bgr)
    if not ok:
        raise RuntimeError("PNG 编码失败")
    path.write_bytes(buf.tobytes())

    qualities = stats.get("qualities") or {}
    record = {
        "file": name,
        "venue": venue,
        "venue_name": venue_name,
        "captured_at": datetime.now().isoformat(timespec="seconds"),
        "settlement_value": settlement_value,
        "board_cells": int(stats.get("cells") or 0),
        "unknown_cells": int(stats.get("unknown") or 0),
        "qualities": {str(k): int(v) for k, v in sorted(qualities.items())},
    }
    if extra:
        record.update(extra)

    index = _load_index()
    index["samples"].append(record)
    _save_index(index)
    return record


def _quality_histogram(items: Sequence[BoardItem]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for it in items:
        key = str(it.quality) if it.quality is not None else "unknown"
        out[key] = out.get(key, 0) + 1
    return out


def _size_histogram(items: Sequence[BoardItem]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for it in items:
        key = str(it.cells if it.has_outline else 1)
        out[key] = out.get(key, 0) + 1
    return out


def list_samples() -> List[Dict]:
    return _load_index()["samples"]
