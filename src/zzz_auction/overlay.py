"""悬浮 HUD 模式：把 Web 控制台变成一个始终置顶、半透明、可鼠标穿透的小窗。

技术路线和 akasha-navigator 一致 —— WebView2 内核 + 原生窗口属性：
  1. frameless + 置顶          -> 盖在游戏上面
  2. SetLayeredWindowAttributes -> 整体半透明（能看见下面的游戏）
  3. WS_EX_TRANSPARENT          -> 鼠标穿透（点击落到游戏里）
  4. SetWindowDisplayAffinity   -> 对截屏不可见（不污染自己的盘面识别）
"""

from __future__ import annotations

import threading
import time
from typing import Optional

from . import winutil

HUD_TITLE = "ZZZ-AUCTION-HUD"
OPACITY_STEPS = (100, 88, 76, 64, 52, 40)


class HudController:
    """管理 HUD 窗口的原生属性，并把它暴露给页面 JS 调用。"""

    def __init__(self, opacity: int = 92, pos: Optional[tuple] = None) -> None:
        self.hwnd: Optional[int] = None
        self.opacity_index = self._nearest_step(opacity)
        self.click_through = True
        self._visible = True
        self._hotkeys: Optional[winutil.HotkeyListener] = None
        self._window = None
        self._pos = pos
        self._width = 380
        self._fitted_height = 0

    # ---------- 内部 ----------
    @staticmethod
    def _nearest_step(pct: int) -> int:
        best = 0
        for i, v in enumerate(OPACITY_STEPS):
            if abs(v - pct) < abs(OPACITY_STEPS[best] - pct):
                best = i
        return best

    @property
    def opacity(self) -> int:
        return OPACITY_STEPS[self.opacity_index]

    def _apply_all(self) -> None:
        if not self.hwnd:
            return
        winutil.set_topmost(self.hwnd, True)
        winutil.set_tool_window(self.hwnd, True)
        winutil.set_opacity(self.hwnd, self.opacity)
        winutil.set_click_through(self.hwnd, self.click_through)
        winutil.set_capture_excluded(self.hwnd)

    # ---------- 生命周期 ----------
    def attach(self, window) -> None:
        self._window = window
        hwnd = winutil.hwnd_from_window(window)
        if hwnd is None:
            hwnd = winutil.find_window_by_title(HUD_TITLE)
        self.hwnd = hwnd
        self._place()
        self._apply_all()
        self._start_hotkeys()

    def _place(self) -> None:
        """把窗口挪到右上角。

        注意：pywebview 创建窗口时按 DIP 缩放坐标，而 GetWindowRect/SetWindowPos
        用的是真实像素。所以位置统一在拿到 HWND 之后自己算，避免两套坐标系打架。
        """
        if not self.hwnd:
            return
        if self._pos is not None:
            winutil.move_window(self.hwnd, self._pos[0], self._pos[1])
            return
        rect = winutil.get_window_rect(self.hwnd)
        if rect is None:
            return
        left, top, right, bottom = rect
        w, h = right - left, bottom - top
        ax, ay, aw, ah = winutil.primary_work_area()
        margin = 24
        winutil.move_window(self.hwnd, ax + aw - w - margin, ay + margin)

    def _start_hotkeys(self) -> None:
        hk = winutil.HotkeyListener()
        # Ctrl+Alt+O 鼠标穿透 / Ctrl+Alt+H 显示隐藏 / Ctrl+Alt+↑↓ 透明度
        hk.register(winutil.MOD_CONTROL | winutil.MOD_ALT, ord("O"), self.toggle_click_through)
        hk.register(winutil.MOD_CONTROL | winutil.MOD_ALT, ord("H"), self.toggle_visible)
        hk.register(winutil.MOD_CONTROL | winutil.MOD_ALT, 0x26, self.opacity_up)     # VK_UP
        hk.register(winutil.MOD_CONTROL | winutil.MOD_ALT, 0x28, self.opacity_down)   # VK_DOWN
        hk.start()
        self._hotkeys = hk

    def shutdown(self) -> None:
        if self._hotkeys:
            self._hotkeys.stop()

    # ---------- 给 JS 调的 API ----------
    def begin_drag(self) -> bool:
        if self.hwnd:
            winutil.begin_drag(self.hwnd)
            return True
        return False

    def fit_height(self, css_height: int, dpr: float = 1.0) -> int:
        """由页面按自身内容高度回调。

        页面报的是 CSS 像素，而 SetWindowPos 吃真实像素，所以要乘 devicePixelRatio。
        只有这样在 125% / 150% / 175% 各种缩放下窗口才不会被裁掉底部。
        """
        h = max(180, min(900, int(css_height)))
        if self.hwnd is None:
            return h
        if abs(h - self._fitted_height) <= 2 and self._fitted_height:
            return self._fitted_height
        self._fitted_height = h
        try:
            scale = float(dpr) if dpr and float(dpr) > 0.5 else 1.0
            phys_w = int(round(self._width * scale))
            phys_h = int(round(h * scale))
            winutil.resize_window(self.hwnd, phys_w, phys_h)
            self._apply_all()
            self._place()
        except Exception:
            pass
        return h

    def toggle_click_through(self) -> bool:
        self.click_through = not self.click_through
        if self.hwnd:
            winutil.set_click_through(self.hwnd, self.click_through)
        return self.click_through

    def cycle_opacity(self) -> int:
        self.opacity_index = (self.opacity_index + 1) % len(OPACITY_STEPS)
        if self.hwnd:
            winutil.set_opacity(self.hwnd, self.opacity)
        return self.opacity

    def opacity_up(self) -> int:
        self.opacity_index = max(0, self.opacity_index - 1)
        if self.hwnd:
            winutil.set_opacity(self.hwnd, self.opacity)
        return self.opacity

    def opacity_down(self) -> int:
        self.opacity_index = min(len(OPACITY_STEPS) - 1, self.opacity_index + 1)
        if self.hwnd:
            winutil.set_opacity(self.hwnd, self.opacity)
        return self.opacity

    def hide_hud(self) -> None:
        self._set_visible(False)

    def toggle_visible(self) -> bool:
        self._set_visible(not self._visible)
        return self._visible

    def _set_visible(self, visible: bool) -> None:
        self._visible = visible
        if self._window is None:
            return
        try:
            if visible:
                self._window.show()
                if self.hwnd:
                    winutil.set_topmost(self.hwnd, True)
                    winutil.set_capture_excluded(self.hwnd)
            else:
                self._window.hide()
        except Exception:
            pass


def run_overlay(
    url: str,
    width: int = 380,
    height: int = 330,
    opacity: int = 92,
    pos: Optional[tuple] = None,
) -> None:
    """阻塞运行悬浮窗（必须在主线程调用）。"""
    import webview  # 延迟导入，非 overlay 模式不需要

    hud_url = url.rstrip("/") + "/hud"
    controller = HudController(opacity=opacity, pos=pos)
    controller._width = width

    window = webview.create_window(
        HUD_TITLE,
        url=hud_url,
        width=width,
        height=height,
        frameless=True,
        easy_drag=False,      # 用自绘拖拽条，避免抢占按钮点击
        on_top=True,
        resizable=True,
        js_api=controller,
        background_color="#0b0e14",
    )

    def _on_shown(win=window):
        # 等 WebView 真正出画面再改窗口样式，否则 Handle 可能还没建好
        for _ in range(50):
            time.sleep(0.05)
            hwnd = winutil.hwnd_from_window(win) or winutil.find_window_by_title(HUD_TITLE)
            if hwnd:
                controller.attach(win)
                break

    def _bootstrap(*_ignored):
        threading.Thread(target=_on_shown, daemon=True).start()

    try:
        webview.start(_bootstrap, window, debug=False)
    finally:
        controller.shutdown()
