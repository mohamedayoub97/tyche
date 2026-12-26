import time

from PySide6.QtWidgets import QApplication

from tyche.synth_video import render_clip


def test_every_page_builds_and_a_clip_can_be_analysed_and_confirmed(tmp_path):
    app = QApplication.instance() or QApplication([])
    from tyche.gui.context import Ctx
    from tyche.gui.main_window import MainWindow
    from tyche.gui.theme import QSS
    app.setStyleSheet(QSS)
    ctx = Ctx(); w = MainWindow(ctx); w.resize(1400, 850); w.show()
    for i in range(6):
        w.go(i); app.processEvents()
    w.go(0)
    p = str(tmp_path / "g.mp4"); render_clip("coin", p, seed=50, fps=240, cut_frac=0.6, bounce=False)
    page = w.stack.widget(0); page._start(p, realtime=False)
    t0 = time.time()
    while page.result is None and time.time() - t0 < 120:
        app.processEvents(); time.sleep(0.02)
    assert page.result is not None
    page.slider.setValue(10); app.processEvents()
    page.confirm(0)
    assert ctx.store.counts()["coin"]["labeled"] == 1
    w.stack.widget(2).refresh(); w.stack.widget(4).refresh()
    assert page.worker is not None
    w.close()
