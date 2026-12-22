"""
Desktop starter for ATXLineFinder (used to build the Mac .app and the Windows .exe).

Starts the Streamlit app (App/app.py) on this computer and opens it in the web browser.
  * Windows: a console window shows that the app is running; closing it stops the app.
  * Mac: a small window ("ATXLineFinder is running") with Open and Quit buttons;
    closing it stops the app.
Results and the Data folder live in Documents/ATXLineFinder.

Hidden options (for testing a build):
  --server PORT       run only the Streamlit server on PORT
  --selftest TIF      run the detection on TIF and print the confidence rating
"""
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

APP_NAME = "ATXLineFinder"


def base_dir():
    """Where App/ and Bin/ are: inside the built app, or next to this file."""
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))


def user_folder():
    docs = Path.home() / "Documents"
    root = (docs if docs.is_dir() else Path.home()) / APP_NAME
    for sub in ("Data/Individual_Color_Channels", "Results", "Reports", "composites_and_debug", "AtlasBrowserInputs"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def setup_env():
    os.environ["BSALINE_PROJECT"] = str(user_folder())
    os.environ["BSALINE_BIN"] = str(base_dir() / "Bin")


def free_port(preferred=8501):
    for port in (preferred, 0):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise RuntimeError("No free network port")


def server_up(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def wait_up(port, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if server_up(port):
            return True
        time.sleep(0.5)
    return False


def run_server(port, parent_pid=None):
    """Run Streamlit in this process (blocks)."""
    if parent_pid:  # stop when the window process goes away, so nothing is left running
        def watch():
            while True:
                time.sleep(2)
                if os.getppid() != parent_pid:
                    os._exit(0)
        threading.Thread(target=watch, daemon=True).start()
    from streamlit.web import cli as stcli
    sys.argv = [
        "streamlit", "run", str(base_dir() / "App" / "app.py"),
        "--global.developmentMode=false",
        f"--server.port={port}", "--server.address=127.0.0.1", "--server.headless=true",
        "--server.maxUploadSize=2000", "--server.maxMessageSize=2000",
        "--server.fileWatcherType=none", "--browser.gatherUsageStats=false",
        "--client.toolbarMode=minimal", "--theme.primaryColor=#1f6feb",
    ]
    sys.exit(stcli.main())


def selftest(tif):
    """Runs the detection on one TIF with the app's defaults (checks a build is complete)."""
    import tempfile
    sys.path.insert(0, os.environ["BSALINE_BIN"])
    import find_box as fb
    import tissue_positions as tp
    a = fb.build_parser().parse_args([]) if hasattr(fb, "build_parser") else None
    if a is None:
        import argparse

        class _P(Exception):
            pass
        orig = argparse.ArgumentParser.parse_args
        argparse.ArgumentParser.parse_args = lambda self, *x, **k: (_ for _ in ()).throw(_P(self))
        parser = None
        try:
            fb.main()
        except _P as p:
            parser = p.args[0]
        finally:
            argparse.ArgumentParser.parse_args = orig
        a = parser.parse_args([])
    a.composite, a.debug, a.red_width, a.green_width, a.no_channels = True, True, 40, 20, True
    out = Path(tempfile.mkdtemp())
    for d in ("R", "C", "P"):
        (out / d).mkdir()
    try:
        fb.process_image(a, Path(tif), out / "R", out / "C", out / "P", None)
    except Exception as e:
        print("process_image ended with:", e)
    rep = next((out / "P").glob("*_report.txt"), None)
    text = rep.read_text() if rep else ""
    rating = next((l for l in text.splitlines() if l.startswith("OVERALL")), "no report")
    print("SELFTEST", rating, "| files:", sorted(p.name for p in out.rglob("*") if p.is_file()),
          "| barcode lists:", len(tp.barcode_files()))


def run_windows_style(port):
    """Console window + browser. Closing the console stops the app."""
    url = f"http://localhost:{port}"
    print(f"{APP_NAME} is starting ...")
    print(f"It will open in your web browser at {url}")
    print(f"Saved files and the Data folder: {os.environ['BSALINE_PROJECT']}")
    print("Keep this window open while you use the app. Close it to quit.\n")

    def opener():
        if wait_up(port):
            webbrowser.open(url)
    threading.Thread(target=opener, daemon=True).start()
    run_server(port)


def run_mac_style(port):
    """Server in a child process, a small control window in this one."""
    import subprocess
    import webview  # pywebview

    url = f"http://localhost:{port}"
    cmd = ([sys.executable] if getattr(sys, "frozen", False) else [sys.executable, __file__])
    proc = subprocess.Popen(cmd + ["--server", str(port), "--parent", str(os.getpid())])

    class Api:
        def open_app(self):
            webbrowser.open(url)

        def open_folder(self):
            subprocess.Popen(["open", os.environ["BSALINE_PROJECT"]])

        def quit(self):
            for w in webview.windows:
                w.destroy()

    import base64
    logo = base64.b64encode((base_dir() / "App" / "icon.png").read_bytes()).decode()
    page = f"""<!doctype html><html><body style="font-family:-apple-system,Helvetica,sans-serif;
      margin:0;padding:22px;background:#f6f7f9;color:#222">
      <div style="font-size:20px;font-weight:600"><img src="data:image/png;base64,{logo}"
        style="height:24px;vertical-align:-4px"> {APP_NAME}</div>
      <div id=s style="margin:10px 0 18px;color:#555">Starting ... (this can take a moment)</div>
      <button onclick="pywebview.api.open_app()" style="font-size:15px;padding:8px 16px;border:0;
        border-radius:7px;background:#1f6feb;color:white;cursor:pointer">Open in browser</button>
      <button onclick="pywebview.api.open_folder()" style="font-size:15px;padding:8px 14px;
        border-radius:7px;border:1px solid #bbb;background:white;cursor:pointer">Show saved files</button>
      <button onclick="pywebview.api.quit()" style="font-size:15px;padding:8px 14px;border-radius:7px;
        border:1px solid #bbb;background:white;cursor:pointer">Quit</button>
      <div style="margin-top:16px;font-size:12px;color:#777">The app runs in your web browser.
        Closing this window quits it.</div></body></html>"""
    win = webview.create_window(APP_NAME, html=page, js_api=Api(), width=460, height=230,
                                resizable=False)

    def status(text):
        try:
            win.evaluate_js(f"document.getElementById('s').textContent={text!r}")
        except Exception:
            pass

    def ready():
        if wait_up(port):
            status("Running. It has opened in your web browser.")
            webbrowser.open(url)
        else:
            status("Could not start. Please quit and try again.")
    threading.Thread(target=ready, daemon=True).start()
    try:
        webview.start()
    finally:
        proc.terminate()
        try:
            proc.wait(5)
        except Exception:
            proc.kill()


def main():
    setup_env()
    args = sys.argv[1:]
    if "--server" in args:
        parent = int(args[args.index("--parent") + 1]) if "--parent" in args else None
        run_server(int(args[args.index("--server") + 1]), parent)
        return
    if "--selftest" in args:
        selftest(args[args.index("--selftest") + 1])
        return
    port = free_port()
    if sys.platform == "darwin":
        run_mac_style(port)
    else:
        run_windows_style(port)


def _bundle_hint():  # never called: lists what the App/ and Bin/ files import, so PyInstaller bundles it
    import argparse, contextlib, csv, hashlib, importlib, io, json, math, re, shutil, tempfile, traceback, zipfile  # noqa
    import cv2, numpy, tifffile, imagecodecs, PIL.Image  # noqa
    import scipy.ndimage, skimage.filters  # noqa
    import streamlit, streamlit.web.cli  # noqa


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
