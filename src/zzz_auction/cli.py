from __future__ import annotations

import argparse
import socket
import threading
import time
import webbrowser


def _wait_port(host: str, port: int, timeout: float = 20.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.4):
                return True
        except OSError:
            time.sleep(0.15)
    return False


def _run_server(host: str, port: int) -> None:
    import uvicorn

    uvicorn.run("zzz_auction.server:app", host=host, port=port, log_level="warning")


def main() -> None:
    parser = argparse.ArgumentParser(description="ZZZ 拍卖大亨实时预测器")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址 (默认 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="端口 (默认 8765)")
    parser.add_argument("--no-browser", action="store_true", help="启动时不自动打开浏览器")
    parser.add_argument("--overlay", action="store_true", help="悬浮 HUD 模式（置顶/半透明/鼠标穿透）")
    parser.add_argument("--console", action="store_true", help="悬浮模式下同时打开完整网页控制台")
    parser.add_argument("--overlay-size", default="380x330", help="悬浮窗尺寸，如 380x302")
    parser.add_argument("--overlay-opacity", type=int, default=92, help="悬浮窗初始不透明度 15~100")
    parser.add_argument("--overlay-pos", default="", help="悬浮窗左上角坐标，如 2100,120")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"

    # ---------- 悬浮 HUD 模式：服务跑在后台线程，主线程留给 WebView ----------
    if args.overlay:
        from .config import load_config
        from .overlay import run_overlay

        cfg = load_config()
        try:
            cfg["width"], cfg["height"] = (int(v) for v in args.overlay_size.lower().split("x"))
        except Exception:
            pass
        if args.overlay_opacity:
            cfg["opacity"] = args.overlay_opacity
        if args.overlay_pos:
            try:
                cfg["pos"] = [int(v) for v in args.overlay_pos.split(",")]
            except Exception:
                pass

        threading.Thread(target=_run_server, args=(args.host, args.port), daemon=True).start()
        if not _wait_port(args.host, args.port):
            print("后端启动超时，请检查端口是否被占用。")
            return

        if args.console:
            threading.Thread(
                target=lambda: (time.sleep(0.8), webbrowser.open(url)), daemon=True
            ).start()

        hk = cfg.get("hotkeys", {})
        print(f"悬浮 HUD 已启动，后端: {url}")
        print("热键: %s 穿透 | %s 显示/隐藏 | %s / %s 透明度"
              % (hk.get("click_through", "-"), hk.get("toggle_visible", "-"),
                 hk.get("opacity_up", "-"), hk.get("opacity_down", "-")))
        print("热键想改：控制台「悬浮窗设置」里改，或直接编辑 hud_config.json")
        print("关闭悬浮窗即退出。")
        try:
            run_overlay(url, cfg)
        except ImportError:
            print("未安装 pywebview，退回浏览器版 HUD（请手动置顶浏览器窗口）。")
            print(f"请访问: {url}/hud")
            webbrowser.open(url + "/hud")
            try:
                while True:
                    time.sleep(3600)
            except KeyboardInterrupt:
                pass
        return

    # ---------- 普通模式：浏览器控制台 ----------
    if not args.no_browser:

        def _open() -> None:
            time.sleep(1.2)
            webbrowser.open(url)

        threading.Thread(target=_open, daemon=True).start()

    print(f"ZZZ 拍卖大亨预测器已启动: {url}")
    _run_server(args.host, args.port)


if __name__ == "__main__":
    main()
