# PyInstaller recipe for the ATXLineFinder desktop app (Mac .app and Windows .exe).
# Build with:  pyinstaller --noconfirm atxlinefinder.spec
import sys
from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

APP_NAME = "ATXLineFinder"
IS_MAC = sys.platform == "darwin"

datas = [("App/app.py", "App"), ("App/banner.png", "App"), ("App/icon.png", "App"),
         ("Bin/find_box.py", "Bin"), ("Bin/tissue_positions.py", "Bin"),
         ("Bin/barcode_files/*.txt", "Bin/barcode_files")]
datas += collect_data_files("streamlit")            # the web page itself (static files)
datas += copy_metadata("streamlit")
# scikit-image finds its parts through lazy-import stub files (.pyi). Newer versions (0.27+)
# also have an internal "_skimage2" package that works the same way: collect both, if present.
for pkg in ("skimage", "_skimage2"):
    try:
        datas += collect_data_files(pkg)
    except Exception:
        pass
for pkg in ("altair", "pandas", "pyarrow", "numpy", "tifffile", "imagecodecs", "click"):
    try:
        datas += copy_metadata(pkg)
    except Exception:
        pass

hiddenimports = (collect_submodules("streamlit.runtime") + collect_submodules("streamlit.web")
                 + collect_submodules("streamlit.components") + collect_submodules("skimage.filters")
                 + collect_submodules("imagecodecs") + ["scipy.ndimage", "tifffile", "PIL.TiffImagePlugin"])
try:  # modules that scikit-image 0.27+ loads lazily (invisible to PyInstaller's import scan)
    import importlib.util
    if importlib.util.find_spec("_skimage2") is not None:
        hiddenimports += collect_submodules("_skimage2")
except Exception:
    pass
if IS_MAC:
    hiddenimports += collect_submodules("webview")

a = Analysis(
    ["desktop_main.py"],
    pathex=["Bin"],
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["matplotlib", "IPython", "PyQt5", "PyQt6", "PySide2", "PySide6", "pytest"]
             + ([] if IS_MAC else ["tkinter"]),
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name=APP_NAME,
    console=not IS_MAC,          # Windows: a console window shows the app is running
    icon="icon.png" if IS_MAC else "icon.ico",
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name=APP_NAME, upx=False)

if IS_MAC:
    app = BUNDLE(
        coll,
        name=f"{APP_NAME}.app",
        icon="icon.png",
        bundle_identifier="edu.atxlinefinder.app",
        info_plist={
            "CFBundleShortVersionString": "1.1",
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "11.0",
        },
    )
