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

# 样本目录：跟着仓库走，方便一起提交
SAMPLES_DIR = Path(__file__).resolve().parents[2] / "data" / "settlement_samples"
INDEX_NAME = "index.json"

# 盘面有效占格的合理区间（游戏实测 85~120，通常 100~108）
MIN_CELLS = 85
MAX_CELLS = 120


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


def board_cell_count(items: Sequence[BoardItem]) -> int:
    return sum(it.cells if it.has_outline else 1 for it in items)


def extract_settlement_value(parser, frame_bgr: np.ndarray) -> Optional[int]:
    """从结算页 OCR 出「盲盒价值」的数值。识别不到返回 None。"""
    # 先在中段找，再放宽到整块面板
    for roi in ((240, 180, 700, 470), (200, 120, 900, 620)):
        try:
            entries = parser._ocr_roi(frame_bgr, *roi)
        except Exception:
            continue
        text = " ".join(t for _, _, t, _ in entries)
        flat = text.replace(" ", "")
        for pattern in (
            r"盲盒价值[^\d]{0,6}([\d,]{4,})",
            r"盲盒总价值[^\d]{0,6}([\d,]{4,})",
            r"总价值[^\d]{0,6}([\d,]{4,})",
        ):
            m = re.search(pattern, flat)
            if m:
                digits = re.sub(r"[^\d]", "", m.group(1))
                if digits:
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
    items: Sequence[BoardItem],
    settlement_value: Optional[int],
    extra: Optional[Dict] = None,
) -> Dict:
    """保存一张结算样本并更新索引，返回写入的记录。"""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    name = _sample_filename(venue, settlement_value)
    path = SAMPLES_DIR / name

    # 用 imencode 写盘，避开 cv2.imwrite 对非 ASCII 路径的静默失败
    ok, buf = cv2.imencode(".png", frame_bgr)
    if not ok:
        raise RuntimeError("PNG 编码失败")
    path.write_bytes(buf.tobytes())

    record = {
        "file": name,
        "venue": venue,
        "venue_name": venue_name,
        "captured_at": datetime.now().isoformat(timespec="seconds"),
        "settlement_value": settlement_value,
        "board_cells": board_cell_count(items),
        "item_count": len(items),
        "qualities": _quality_histogram(items),
        "size_histogram": _size_histogram(items),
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
