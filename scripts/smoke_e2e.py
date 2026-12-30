"""Live server + Playwright UI smoke verification and screenshot capture for FloodAtlas."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> None:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    for proxy_var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env.pop(proxy_var, None)
    env["NO_PROXY"] = "127.0.0.1,localhost"

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "source.floodatlas.api:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    client = httpx.Client(trust_env=False, timeout=30.0)
    try:
        ready = False
        last_err = ""
        for _ in range(40):
            try:
                r = client.get(f"{base_url}/api/health", timeout=2.0)
                if r.status_code == 200 and r.json().get("model_bundle_ready"):
                    ready = True
                    break
                last_err = f"status={r.status_code}"
            except Exception as exc:
                last_err = repr(exc)
            time.sleep(0.5)
        if not ready:
            proc.terminate()
            out, _ = proc.communicate(timeout=5)
            raise RuntimeError(f"FloodAtlas API failed to start: {last_err}\n{out}")

        from playwright.sync_api import sync_playwright

        chrome_exe = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
        launch_kwargs: dict = {"headless": True, "args": ["--no-proxy-server", "--disable-gpu"]}
        if chrome_exe.exists():
            launch_kwargs["executable_path"] = str(chrome_exe)

        errors: list[str] = []
        with sync_playwright() as p:
            browser = p.chromium.launch(**launch_kwargs)
            page = browser.new_page(viewport={"width": 1440, "height": 1100})
            page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
            page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
            page.goto(base_url, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_selector("#bench-body tr", timeout=15000)
            page.wait_for_function("document.getElementById('kpi-iou').textContent !== '—'", timeout=15000)
            # Toggle uncertainty overlay on for richer visual inspection
            page.click("#chk-unc")
            page.wait_for_timeout(800)
            iou_txt = page.inner_text("#kpi-iou")
            area_txt = page.inner_text("#kpi-area")
            bench_rows = page.locator("#bench-body tr").count()
            screenshot_path = ROOT / "reports" / "ui_dashboard.png"
            page.screenshot(path=str(screenshot_path), full_page=True)
            browser.close()

        if errors:
            raise RuntimeError(f"Browser console/page errors: {errors}")
        print(f"UI verified: bench_rows={bench_rows}, iou={iou_txt!r}, area={area_txt!r}")
    finally:
        client.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
