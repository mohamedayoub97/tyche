"""Regenerates the documentation assets from the real application code.

    python -m scripts.make_docs_assets favicon     # assets/favicon.{svg,ico}, PNG sizes
    python -m scripts.make_docs_assets gif         # assets/images/models.gif (the 3D coin flipping, the 3D die)
    python -m scripts.make_docs_assets screens     # assets/images/*.png (screenshots of the running application)

Screenshots use SYNTHETIC clips rendered by tyche.synth_video, never private footage. Requires Pillow (requirements-dev.txt)."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / "assets" / "images"


def favicon():
    from PIL import Image
    from PySide6.QtGui import QGuiApplication, QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QGuiApplication.instance() or QGuiApplication([])
    r = QSvgRenderer(str(ROOT / "assets" / "favicon.svg"))
    sizes = {16: "favicon-16.png", 32: "favicon-32.png", 48: "favicon-48.png", 180: "apple-touch-icon.png", 192: "icon-192.png", 512: "icon-512.png"}
    for s, name in sizes.items():
        img = QImage(s, s, QImage.Format_ARGB32); img.fill(0)
        p = QPainter(img); p.setRenderHint(QPainter.Antialiasing); r.render(p); p.end()
        img.save(str(ROOT / "assets" / name))
    base = Image.open(ROOT / "assets" / "icon-512.png").convert("RGBA")
    base.save(ROOT / "assets" / "favicon.ico", sizes=[(16, 16), (32, 32), (48, 48), (64, 64)])
    del app


def _widgets():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from tyche.gui.theme import QSS
    app.setStyleSheet(QSS)
    return app


def gif():
    import numpy as np
    from PIL import Image
    from PySide6.QtGui import QImage
    app = _widgets()
    from tyche.gui.widgets import SceneView
    from tyche.gui.analysis_page import rot_between
    from tyche.physics.rigid import DIE_FACES
    coin, die = SceneView(), SceneView()
    for v in (coin, die):
        v.resize(420, 420); v.timer.stop()
    track = np.c_[np.linspace(0, 0.3, 30), np.sin(np.linspace(0, 6, 30)) * 0.05, np.zeros(30)]
    frames = []
    n = 44
    for k in range(n):
        a = 2 * np.pi * k / n
        Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])        # the coin flips about its x axis
        coin.yaw, coin.pitch = 0.6 + 0.5 * np.sin(a), 0.75
        coin.set_scene("coin", track, np.zeros((0, 3)), Rx, track[-1], "gold coin, 100 millimes faces", 0)
        top = [0, 2, 4, 5][min(k * 4 // n, 3)]
        die.yaw, die.pitch = 0.5 + a * 0.5, 0.6
        die.set_scene("dice", track, np.zeros((0, 3)), rot_between(DIE_FACES[top], np.array([0, 0, 1.0])), track[-1], f"upper face {top + 1}", top)
        im = Image.new("RGB", (840, 420))
        for j, v in enumerate((coin, die)):
            qimg = v.grab().toImage().convertToFormat(QImage.Format_RGB888)
            im.paste(Image.frombytes("RGB", (qimg.width(), qimg.height()), bytes(qimg.constBits()), "raw", "RGB", qimg.bytesPerLine()), (420 * j, 0))
        frames.append(im.resize((630, 315), Image.LANCZOS).quantize(colors=96, method=Image.MEDIANCUT, dither=Image.NONE))
    frames[0].save(IMG / "models.gif", save_all=True, append_images=frames[1:], duration=70, loop=0, optimize=True)
    del app


def screens():
    home = Path(tempfile.mkdtemp(prefix="tyche_docs_"))
    shutil.copytree(ROOT / "assets", home / "assets"); shutil.copytree(ROOT / "models_store", home / "models_store")
    os.environ["TYCHE_HOME"] = str(home)
    sys.path.insert(0, str(ROOT))
    app = _widgets()
    from tyche.gui.context import Ctx
    from tyche.gui.main_window import MainWindow
    from tyche.synth_video import render_clip
    ctx = Ctx(); w = MainWindow(ctx); w.resize(1500, 900); w.show()
    page = w.stack.widget(0)

    def settle(sec=0.4):
        t_end = time.time() + sec
        while time.time() < t_end:
            app.processEvents(); time.sleep(0.02)

    def run_clip(kind, seed, cut, mode_idx, view, fps):
        ctx.settings.coin_view = view
        page.view_box.setCurrentIndex(0 if view == "above" else 1); page.mode_box.setCurrentIndex(mode_idx); settle(0.3)
        path = str(home / f"{kind}_{seed}.mp4")
        info = render_clip(kind, path, seed=seed, fps=fps, cut_frac=cut, bounce=None if kind == "coin" else True)
        page.result = None; page._start(path, realtime=False)
        t0 = time.time()
        while page.result is None and time.time() - t0 < 120:
            app.processEvents(); time.sleep(0.02)
        settle(0.5)
        return info

    # 1) dice clip (synthetic, top view)
    info = run_clip("die", 4, 1.0, 1, "above", 120)
    w.grab().save(str(IMG / "analysis_dice.png"))
    page.confirm(int(info["outcome"]))
    # 2) coin clip (synthetic, side view, cut at 60 % of the flight)
    info = run_clip("coin", 50, 0.6, 0, "side", 240)
    w.grab().save(str(IMG / "analysis_coin_side.png"))
    page.confirm(int(info["outcome"]))
    # 3) a few more confirmed trials so the data pages show real stored rows
    for seed, kind, mode_idx, view, fps, cut in ((6, "die", 1, "above", 120, 1.0), (51, "coin", 0, "side", 240, 0.6), (5, "die", 1, "above", 120, 1.0), (52, "coin", 0, "side", 240, 0.6)):
        info = run_clip(kind, seed, cut, mode_idx, view, fps); page.confirm(int(info["outcome"]))
    ctx.trialsChanged.emit()
    for i, name in ((1, "replay"), (2, "dataset"), (3, "training"), (4, "performance"), (5, "settings")):
        w.go(i); settle(0.3); w.grab().save(str(IMG / f"{name}.png"))
    shutil.rmtree(home, ignore_errors=True)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    IMG.mkdir(parents=True, exist_ok=True)
    {"favicon": favicon, "gif": gif, "screens": screens}[sys.argv[1]]()
