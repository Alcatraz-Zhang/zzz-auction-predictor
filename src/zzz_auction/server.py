from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Optional

import cv2
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .capture import ScreenCaptureWorker, list_monitors
from .catalog import CollectibleCatalog, VENUE_PROFILES
from .config import hotkey_items, load_config, save_config
from .hero_skills import effective_clues_with_hero_skill, list_hero_skills
from . import settlement_capture as samples
from .models import (
    CATEGORY_NAMES,
    LABEL_TO_QUALITY,
    MatchState,
    PredictionResult,
    QUALITY_LABELS,
    StatRow,
)
from .predictor import AuctionPredictor
from .vision import BoardVisionParser, MatchStateTracker

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="ZZZ 拍卖大亨预测器")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AppEngine:
    def __init__(self) -> None:
        self.catalog = CollectibleCatalog()
        self.parser = BoardVisionParser()
        self.tracker = MatchStateTracker(self.parser)
        self.predictor = AuctionPredictor(self.catalog)
        self._compute_lock = threading.Lock()
        self._snapshot_lock = threading.Lock()
        self.last_prediction: Optional[PredictionResult] = None
        self.last_predict_ms: float = 0.0
        self._state_snapshot: dict = self.tracker.state.model_dump()
        self._pred_snapshot: Optional[dict] = None
        self.worker = ScreenCaptureWorker(on_frame=self._on_frame, monitor_index=1, interval_sec=1.0)
        # 当前竞拍角色技能（None = 未选，不做技能约束推导）
        self.hero_skill_id: Optional[str] = None
        # 反哺训练：本局是否已保存结算样本 / 最近一帧（供手动补存）
        self._sample_saved = False
        self.last_frame = None
        self.last_sample_error: Optional[str] = None

    def _state_with_hero(self) -> MatchState:
        """把技能隐含约束叠加到线索上，返回一份新 state（不改动原始状态）。"""
        state = self.tracker.state
        if not self.hero_skill_id:
            return state
        effective = effective_clues_with_hero_skill(
            state.clues, self.hero_skill_id, state.round_num, state.board_items
        )
        return state.model_copy(update={"clues": effective})

    def _publish_snapshot(self, state: MatchState, pred: Optional[PredictionResult]) -> None:
        st_dict = state.model_dump()
        pr_dict = pred.model_dump() if pred else None
        with self._snapshot_lock:
            self._state_snapshot = st_dict
            self._pred_snapshot = pr_dict
            self.last_prediction = pred

    def _on_frame(self, frame_bgr) -> None:
        with self._compute_lock:
            self.last_frame = frame_bgr
            state = self.tracker.update(frame_bgr)
            if state.in_auction:
                self._sample_saved = False   # 新一局开始，允许再次采集
            elif state.screen_type == "debrief" and not self._sample_saved:
                self._capture_settlement_sample(frame_bgr, state)
            pred = self.last_prediction
            if state.in_auction and (self.tracker.last_changed or pred is None):
                t0 = time.perf_counter()
                pred = self.predictor.predict(self._state_with_hero(), n_sim=1500)
                self.last_predict_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self._publish_snapshot(state, pred)

    def _capture_settlement_sample(self, frame_bgr, state) -> None:
        """结算页触发：只有在「全部揭示 + 拿到结算值」时才落盘。"""
        try:
            stats = samples.analyze_settlement_board(self.parser, frame_bgr)
            if not stats.get("ok"):
                self.last_sample_error = stats.get("reason") or "结算盘面解析失败"
                return
            amounts = samples.extract_settlement_amounts(self.parser, frame_bgr)
            if amounts.get("value") is None:
                self.last_sample_error = (
                    "盘面已完整，但没读到「盲盒价值」数字：%s"
                    % (amounts.get("reason") or "原因未知")
                )
                return
            value = amounts["value"]
            pred = self.last_prediction
            extra = {
                "winner_paid": amounts.get("paid"),
                "predicted_total": round(pred.expected_total) if pred else None,
                "predicted_p25": round(pred.p25) if pred else None,
                "predicted_p75": round(pred.p75) if pred else None,
                "hero_skill_id": self.hero_skill_id,
                "clues": state.clues.model_dump(),
            }
            name = self.catalog.venue
            label = {"fuhao": "富豪场", "xingui": "新贵场", "dazhong": "大众场"}.get(name, name)
            samples.save_sample(frame_bgr, name, label, stats, value, extra)
            self._sample_saved = True
            self.last_sample_error = None
        except Exception as exc:   # 采集失败绝不影响主流程
            self.last_sample_error = str(exc)

    def recompute(self) -> Optional[PredictionResult]:
        with self._compute_lock:
            t0 = time.perf_counter()
            pred = self.predictor.predict(self._state_with_hero(), n_sim=1500)
            self.last_predict_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            self._publish_snapshot(self.tracker.state, pred)
            return pred

    def reset(self) -> None:
        with self._compute_lock:
            self.tracker.reset()
            self._sample_saved = False
            self._publish_snapshot(self.tracker.state, None)


engine = AppEngine()


class StartCaptureReq(BaseModel):
    monitor_index: int = 1
    interval_sec: float = 0.9


class VenueReq(BaseModel):
    venue: str


@app.post("/api/venue")
def set_venue(req: VenueReq):
    if req.venue not in VENUE_PROFILES:
        raise HTTPException(status_code=400, detail="无效场次")
    with engine._compute_lock:
        engine.catalog.set_venue(req.venue)
    if engine.tracker.state.in_auction:
        engine.recompute()
    return get_state()


class ManualClueReq(BaseModel):
    kind: str  # "quality" | "category" | "cell_size" | "total_items"
    key: Optional[str] = None  # "C"/"B"/"A"/"S"/"Z" or category_id "1".."6" or cell_size "1".."12"
    count: Optional[int] = None
    total_cells: Optional[int] = None
    total_value: Optional[int] = None
    avg_value: Optional[float] = None


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/hud")
def hud():
    """悬浮 HUD 专用的精简页面（也可直接在浏览器里打开）。"""
    return FileResponse(str(STATIC_DIR / "hud.html"))


class HudConfigReq(BaseModel):
    hotkeys: Optional[dict] = None
    opacity: Optional[int] = None


@app.get("/api/hud/config")
def get_hud_config():
    from .overlay import get_active_controller

    cfg = load_config()
    ctrl = get_active_controller()
    return {
        "config": cfg,
        "hotkeys": hotkey_items(cfg),
        "status": ctrl.hotkey_status() if ctrl else {},
        "active": ctrl is not None,
    }


@app.post("/api/hud/config")
def update_hud_config(req: HudConfigReq):
    from .overlay import get_active_controller
    from .winutil import format_hotkey, parse_hotkey

    cfg = load_config()
    if req.opacity is not None:
        cfg["opacity"] = max(15, min(100, int(req.opacity)))
    if req.hotkeys:
        merged = dict(cfg.get("hotkeys", {}))
        for name, spec in req.hotkeys.items():
            if name not in merged:
                continue
            if spec in (None, ""):
                # 留空会导致「穿透」开启后无法用热键关掉，直接拒绝
                raise HTTPException(status_code=400, detail=f"「{name}」不能为空")
            if parse_hotkey(spec) is None:
                raise HTTPException(status_code=400, detail=f"热键格式无效: {spec}")
            merged[name] = spec
        # 同一组合键不能绑两个动作，否则后注册的那个必然失败
        seen = {}
        for name, spec in merged.items():
            key = parse_hotkey(spec)
            if key is None:
                continue
            if key in seen:
                raise HTTPException(
                    status_code=400,
                    detail=f"{format_hotkey(*key)} 被重复绑定到「{seen[key]}」和「{name}」",
                )
            seen[key] = name
        cfg["hotkeys"] = merged

    cfg = save_config(cfg)
    ctrl = get_active_controller()
    status = ctrl.reload_hotkeys(cfg) if ctrl else {}
    return {"config": cfg, "hotkeys": hotkey_items(cfg), "status": status, "active": ctrl is not None}


@app.post("/api/hud/probe")
def probe_hud_hotkey(req: HudConfigReq):
    """保存前先探一下组合键有没有被别的程序占用。"""
    from .winutil import parse_hotkey, probe_hotkey

    result = {}
    for name, spec in (req.hotkeys or {}).items():
        parsed = parse_hotkey(spec)
        result[name] = None if parsed is None else probe_hotkey(*parsed)
    return {"available": result}


class HeroReq(BaseModel):
    skill_id: Optional[str] = None


@app.post("/api/hero")
def set_hero(req: HeroReq):
    """设置当前竞拍角色技能；传 null 表示清除。"""
    if req.skill_id is not None and not any(
        h["id"] == req.skill_id for h in list_hero_skills()
    ):
        raise HTTPException(status_code=400, detail="未知的角色技能")
    with engine._compute_lock:
        engine.hero_skill_id = req.skill_id
    if engine.tracker.state.in_auction:
        engine.recompute()
    return get_state()


@app.get("/api/samples")
def get_samples():
    items = samples.list_samples()
    return {
        "dir": str(samples.SAMPLES_DIR),
        "count": len(items),
        "samples": items[-30:],
        "last_error": engine.last_sample_error,
    }


@app.post("/api/samples/capture")
def capture_sample_now():
    """手动补存：用最近一帧结算画面保存样本（自动采集失败时兜底）。"""
    with engine._compute_lock:
        frame = engine.last_frame
        state = engine.tracker.state
    if frame is None:
        raise HTTPException(status_code=400, detail="还没有截到任何画面")
    stats = samples.analyze_settlement_board(engine.parser, frame)
    if not stats.get("ok"):
        raise HTTPException(status_code=400, detail=stats.get("reason") or "结算盘面解析失败")
    amounts = samples.extract_settlement_amounts(engine.parser, frame)
    value = amounts.get("value")
    pred = engine.last_prediction
    extra = {
        "winner_paid": amounts.get("paid"),
        "predicted_total": round(pred.expected_total) if pred else None,
        "predicted_p25": round(pred.p25) if pred else None,
        "predicted_p75": round(pred.p75) if pred else None,
        "hero_skill_id": engine.hero_skill_id,
        "clues": state.clues.model_dump(),
        "manual": True,
    }
    venue = engine.catalog.venue
    label = {"fuhao": "富豪场", "xingui": "新贵场", "dazhong": "大众场"}.get(venue, venue)
    rec = samples.save_sample(frame, venue, label, stats, value, extra)
    with engine._compute_lock:
        engine._sample_saved = True
    return {"ok": True, "record": rec}


@app.get("/api/monitors")
def get_monitors():
    return {"monitors": list_monitors()}


@app.post("/api/capture/start")
def start_capture(req: StartCaptureReq):
    engine.worker.start(monitor_index=req.monitor_index, interval_sec=req.interval_sec)
    return {"ok": True, "running": engine.worker.running}


@app.post("/api/capture/stop")
def stop_capture():
    engine.worker.stop()
    return {"ok": True, "running": engine.worker.running}


@app.post("/api/capture/once")
def capture_once(req: StartCaptureReq):
    engine.worker.monitor_index = req.monitor_index
    frame = engine.worker.capture_once()
    if frame is None:
        raise HTTPException(status_code=500, detail="截屏失败")
    engine._on_frame(frame)
    return get_state()


@app.post("/api/reset")
def reset_match():
    engine.reset()
    return {"ok": True}


@app.post("/api/clue")
def add_manual_clue(req: ManualClueReq):
    with engine._compute_lock:
        clues = engine.tracker.state.clues
        if req.kind == "total_items" and req.count is not None:
            clues.total_items = req.count
        elif req.kind == "highest_quality":
            if req.key is None or req.key == "":
                clues.highest_quality = None
            else:
                q = LABEL_TO_QUALITY.get(req.key.upper())
                if q is None:
                    raise HTTPException(status_code=400, detail="无效品质")
                clues.highest_quality = q
        elif req.kind == "quality" and req.key:
            q = LABEL_TO_QUALITY.get(req.key.upper())
            if q is None:
                raise HTTPException(status_code=400, detail="无效品质")
            st = clues.by_quality.setdefault(q, StatRow())
            if req.count is not None:
                st.count = req.count
            if req.total_cells is not None:
                st.total_cells = req.total_cells
            if req.total_value is not None:
                st.total_value = req.total_value
                st.total_value_tolerance = 0
            if req.avg_value is not None:
                st.avg_value = req.avg_value
                st.avg_value_tolerance = 1
        elif req.kind == "category" and req.key:
            cid = int(req.key)
            st = clues.by_category.setdefault(cid, StatRow())
            if req.count is not None:
                st.count = req.count
            if req.total_cells is not None:
                st.total_cells = req.total_cells
            if req.total_value is not None:
                st.total_value = req.total_value
                st.total_value_tolerance = 0
            if req.avg_value is not None:
                st.avg_value = req.avg_value
                st.avg_value_tolerance = 1
        elif req.kind == "cell_size" and req.key:
            sz = int(req.key)
            st = clues.by_cell_size.setdefault(sz, StatRow())
            if req.avg_value is not None:
                st.avg_value = req.avg_value
                st.avg_value_tolerance = 1
            if req.count is not None:
                st.count = req.count
            # 占格数分组也带总格数/总价值，手动补充时一并落库
            if req.total_cells is not None:
                st.total_cells = req.total_cells
            if req.total_value is not None:
                st.total_value = req.total_value
                st.total_value_tolerance = 0
        engine.tracker.state.in_auction = True
    engine.recompute()
    return get_state()


@app.get("/api/state")
def get_state():
    with engine._snapshot_lock:
        st_dict = engine._state_snapshot
        pr_dict = engine._pred_snapshot
    return {
        "capture": {
            "running": engine.worker.running,
            "monitor_index": engine.worker.monitor_index,
            "interval_sec": engine.worker.interval_sec,
            "frame_count": engine.worker.frame_count,
            "last_capture_ms": engine.worker.last_capture_ms,
            "last_predict_ms": engine.last_predict_ms,
            "last_error": engine.worker.last_error,
        },
        "state": st_dict,
        "prediction": pr_dict,
        "meta": {
            "quality_labels": QUALITY_LABELS,
            "category_names": CATEGORY_NAMES,
            "sprites_loaded": len(engine.parser.sprites),
            "venue": engine.catalog.venue,
            "hero_skill_id": engine.hero_skill_id,
            "hero_skills": list_hero_skills(),
            "samples_count": len(samples.list_samples()),
            "venues": [{"id": k, "name": v["name"]} for k, v in VENUE_PROFILES.items()],
        },
    }
