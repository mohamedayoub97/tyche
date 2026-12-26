"""Custom-painted widgets: video view with overlays, 3D scene, probability bars, timeline and metric plots."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, Qt, Signal, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF, QBrush, QLinearGradient, QRadialGradient
from PySide6.QtWidgets import QWidget, QSizePolicy

from ..physics.rigid import DIE_FACES
from . import theme as T

pg.setConfigOptions(antialias=True, background=T.PANEL, foreground=T.DIM)


def qc(hex_, a=255):
    c = QColor(hex_); c.setAlpha(a); return c


def bgr_to_qimage(frame: np.ndarray) -> QImage:
    h, w = frame.shape[:2]
    rgb = np.ascontiguousarray(frame[:, :, ::-1])
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


class VideoView(QWidget):
    """Shows frames scaled to fit; draws the tracking box, the trajectory and a user-selectable region of interest."""
    roiChanged = Signal(int, int, int, int)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(320, 220)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.img: QImage | None = None
        self.bbox = None
        self.trail: list[tuple[float, float]] = []
        self.caption = ""
        self.roi: tuple[int, int, int, int] | None = None
        self.select_mode = False
        self._drag = None
        self.message = "No video source"

    def set_frame(self, img: QImage | None, bbox=None, trail=None, caption=""):
        self.img, self.bbox, self.trail, self.caption = img, bbox, trail or [], caption
        self.update()

    def _rect(self) -> QRectF:
        if self.img is None:
            return QRectF(0, 0, self.width(), self.height())
        s = min(self.width() / self.img.width(), self.height() / self.img.height())
        w, h = self.img.width() * s, self.img.height() * s
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def _to_img(self, p: QPointF):
        r = self._rect(); s = self.img.width() / r.width()
        return (p.x() - r.x()) * s, (p.y() - r.y()) * s

    def mousePressEvent(self, e):
        if self.select_mode and self.img is not None:
            self._drag = (self._to_img(e.position()), self._to_img(e.position()))

    def mouseMoveEvent(self, e):
        if self._drag:
            self._drag = (self._drag[0], self._to_img(e.position())); self.update()

    def mouseReleaseEvent(self, e):
        if self._drag:
            (x0, y0), (x1, y1) = self._drag
            self._drag = None
            x, y, w, h = int(min(x0, x1)), int(min(y0, y1)), int(abs(x1 - x0)), int(abs(y1 - y0))
            if w > 8 and h > 8:
                self.roi = (max(x, 0), max(y, 0), w, h)
                self.roiChanged.emit(*self.roi)
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), qc(T.BG))
        r = self._rect()
        if self.img is None:
            p.setPen(qc(T.DIM)); p.drawText(self.rect(), Qt.AlignCenter, self.message)
        else:
            p.drawImage(r, self.img)
            s = r.width() / self.img.width()
            if self.trail:
                p.setPen(QPen(qc(T.ACCENT2, 200), 1.5))
                pts = [QPointF(r.x() + x * s, r.y() + y * s) for x, y in self.trail]
                for a, b in zip(pts[:-1], pts[1:]):
                    p.drawLine(a, b)
            if self.bbox and self.bbox[2] > 0:
                x, y, w, h = self.bbox
                p.setPen(QPen(qc(T.ACCENT), 1.5)); p.setBrush(Qt.NoBrush)
                p.drawRect(QRectF(r.x() + x * s - 3, r.y() + y * s - 3, w * s + 6, h * s + 6))
            roi = self._drag and (min(self._drag[0][0], self._drag[1][0]), min(self._drag[0][1], self._drag[1][1]),
                                  abs(self._drag[1][0] - self._drag[0][0]), abs(self._drag[1][1] - self._drag[0][1])) or self.roi
            if roi:
                x, y, w, h = roi
                p.setPen(QPen(qc(T.WARN), 1, Qt.DashLine)); p.drawRect(QRectF(r.x() + x * s, r.y() + y * s, w * s, h * s))
            if self.caption:
                p.setPen(qc(T.TEXT)); p.fillRect(QRectF(r.x(), r.bottom() - 20, r.width(), 20), qc(T.BG, 170))
                p.drawText(QRectF(r.x() + 8, r.bottom() - 20, r.width() - 16, 20), Qt.AlignVCenter, self.caption)
        p.setPen(QPen(qc(T.LINE), 1)); p.setBrush(Qt.NoBrush); p.drawRect(self.rect().adjusted(0, 0, -1, -1))


class ProbBars(QWidget):
    def __init__(self):
        super().__init__()
        self.labels: list[str] = []; self.vals: list[float] = []; self.uncertain = False
        self.setMinimumHeight(60)

    def set_values(self, labels, vals, uncertain=False):
        self.labels, self.vals, self.uncertain = list(labels), list(vals), uncertain
        self.setMinimumHeight(24 * max(len(labels), 2) + 8); self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        n = max(len(self.vals), 1); row = self.height() / n
        top = int(np.argmax(self.vals)) if self.vals else -1
        for i, (l, v) in enumerate(zip(self.labels, self.vals)):
            y = i * row
            p.setPen(qc(T.DIM)); p.drawText(QRectF(0, y, 52, row), Qt.AlignVCenter | Qt.AlignLeft, l)
            bar = QRectF(56, y + row * 0.25, self.width() - 56 - 56, row * 0.5)
            p.fillRect(bar, qc(T.PANEL2))
            col = T.WARN if self.uncertain and i == top else T.ACCENT if i == top else T.ACCENT2
            p.fillRect(QRectF(bar.x(), bar.y(), bar.width() * float(v), bar.height()), qc(col, 220 if i == top else 120))
            p.setPen(qc(T.TEXT)); p.drawText(QRectF(self.width() - 52, y, 52, row), Qt.AlignVCenter | Qt.AlignRight, f"{100 * v:5.1f}%")


class SceneView(QWidget):
    """Software-rendered 3D view (no OpenGL dependency): ground grid, coin or die at the estimated orientation,
    tracked trajectory (solid) and extrapolated trajectory (dashed)."""
    def __init__(self):
        super().__init__()
        self.setMinimumSize(300, 220)
        self.mode = "coin"
        self.tracked = np.zeros((0, 3)); self.predicted = np.zeros((0, 3))
        self.R = np.eye(3); self.pos = np.zeros(3); self.top_face = None
        self.status = "No estimate yet"; self.yaw = 0.6; self.pitch = 0.35
        self._press = None
        self.timer = QTimer(self); self.timer.timeout.connect(self._idle); self.timer.start(40)   # slow, restrained camera drift

    def _idle(self):
        if self._press is None and self.isVisible():
            self.yaw += 0.004
            self.update()

    def mousePressEvent(self, e):
        self._press = (e.position(), self.yaw, self.pitch)

    def mouseMoveEvent(self, e):
        if self._press:
            d = e.position() - self._press[0]
            self.yaw = self._press[1] + d.x() * 0.01
            self.pitch = float(np.clip(self._press[2] + d.y() * 0.01, 0.05, 1.35)); self.update()

    def mouseReleaseEvent(self, e):
        self._press = None

    def set_scene(self, mode, tracked, predicted, R, pos, status, top_face=None):
        self.mode, self.R, self.pos, self.status = mode, R, np.asarray(pos, float), status
        self.tracked, self.predicted = np.asarray(tracked, float).reshape(-1, 3), np.asarray(predicted, float).reshape(-1, 3)
        self.top_face = top_face
        self.update()

    def _proj(self, P: np.ndarray, scale: float, c: QPointF) -> list[QPointF]:
        cy, sy, cp, sp = np.cos(self.yaw), np.sin(self.yaw), np.cos(self.pitch), np.sin(self.pitch)
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]); Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        Q = (Rx @ Rz @ np.atleast_2d(P).T).T
        return [QPointF(c.x() + q[0] * scale, c.y() - q[2] * scale) for q in Q]

    def paintEvent(self, _):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), qc(T.BG))
        if self.mode == "dice":
            self._paint_dice(p)
        else:
            self._paint_coin(p)

    # ------------------------------------------------------------------ ivory die
    _PIP_XY = {1: [(0, 0)], 2: [(-1, -1), (1, 1)], 3: [(-1, -1), (0, 0), (1, 1)], 4: [(-1, -1), (-1, 1), (1, -1), (1, 1)],
               5: [(-1, -1), (-1, 1), (0, 0), (1, -1), (1, 1)], 6: [(-1, -1), (-1, 0), (-1, 1), (1, -1), (1, 0), (1, 1)]}

    def _view(self):
        cy, sy, cp, sp = np.cos(self.yaw), np.sin(self.yaw), np.cos(self.pitch), np.sin(self.pitch)
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]); Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        return Rx @ Rz

    def _paint_dice(self, p: QPainter):
        w, h = self.width(), self.height()
        M = self._view()
        e = 0.17 * min(w, h)                              # half edge in pixels
        c = QPointF(w / 2, h * 0.5)
        pr = lambda P: QPointF(c.x() + (M @ P)[0] * e, c.y() - (M @ P)[2] * e)
        Rb = self.R
        # soft contact shadow on the floor
        fl = -1.25
        sh = pr(Rb @ np.zeros(3) + np.array([0, 0, fl]))
        for k, a in ((1.9, 22), (1.45, 34), (1.1, 48)):
            g = QRadialGradient(sh, e * k * 1.5); g.setColorAt(0, qc("#000000", a * 2)); g.setColorAt(1, qc("#000000", 0))
            p.setBrush(QBrush(g)); p.setPen(Qt.NoPen); p.drawEllipse(sh, e * k * 1.5, e * k * 0.55 * max(np.cos(self.pitch), 0.25) + 3)
        # floor grid (hairlines, fading out)
        p.setPen(QPen(qc(T.LINE, 120), 1))
        for g_ in np.linspace(-3, 3, 9):
            a, b = pr(np.array([g_, -3, fl])), pr(np.array([g_, 3, fl])); p.drawLine(a, b)
            a, b = pr(np.array([-3, g_, fl])), pr(np.array([3, g_, fl])); p.drawLine(a, b)
        L = np.array([-0.45, -0.6, 0.75]); L = L / np.linalg.norm(L)
        base = np.array([238, 231, 204.0])
        faces = []
        for i in range(6):
            n = DIE_FACES[i]
            nv = M @ (Rb @ n)
            if nv[1] >= 0.02:
                continue
            faces.append((float((M @ (Rb @ n))[1]), i, nv))
        faces.sort(key=lambda f: -f[0])                    # far to near (painter's algorithm)
        for _, i, nv in faces:
            n = DIE_FACES[i]
            u = np.cross(n, [0, 0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0, 0]); u = u / np.linalg.norm(u); v = np.cross(n, u)
            shade = 0.64 + 0.36 * max(0.0, float(nv @ L))
            col = QColor(*(int(min(255, x)) for x in base * shade))
            # rounded-square outline, slightly shrunk so neighbouring faces leave a bevel
            r, ins = 0.26, 0.93
            pts = []
            for cx_, cy_ in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
                for t_ in np.linspace(0, np.pi / 2, 7):
                    ang = {(1, 1): 0.0, (-1, 1): np.pi / 2, (-1, -1): np.pi, (1, -1): 3 * np.pi / 2}[(cx_, cy_)] + t_
                    q = np.array([cx_ * (ins - r) + r * np.cos(ang), cy_ * (ins - r) + r * np.sin(ang)])
                    pts.append(pr(Rb @ (n * 1.0 + u * q[0] + v * q[1])))
            poly = QPolygonF(pts)
            grad = QLinearGradient(pr(Rb @ (n + u * 0.9 + v * 0.9)), pr(Rb @ (n - u * 0.9 - v * 0.9)))
            grad.setColorAt(0, col.lighter(108)); grad.setColorAt(1, col.darker(108))
            p.setBrush(QBrush(grad)); p.setPen(QPen(col.darker(150), 1.2)); p.drawPolygon(poly)
            # pips: ellipses in the face plane (projected circles)
            for (px, py) in self._PIP_XY[i + 1]:
                ctr = n + u * px * 0.5 + v * py * 0.5
                ring = [pr(Rb @ (ctr + (u * np.cos(a) + v * np.sin(a)) * 0.14)) for a in np.linspace(0, 2 * np.pi, 20, endpoint=False)]
                p.setBrush(qc("#101722", 235)); p.setPen(Qt.NoPen); p.drawPolygon(QPolygonF(ring))
        # faint turquoise rim on the predicted upper face
        if self.top_face is not None:
            n = DIE_FACES[self.top_face]; nv = M @ (Rb @ n)
            if nv[1] < 0.02:
                u = np.cross(n, [0, 0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0, 0]); u = u / np.linalg.norm(u); v = np.cross(n, u)
                quad = QPolygonF([pr(Rb @ (n + u * a + v * b)) for a, b in ((0.95, 0.95), (-0.95, 0.95), (-0.95, -0.95), (0.95, -0.95))])
                p.setBrush(Qt.NoBrush); p.setPen(QPen(qc(T.ACCENT, 190), 1.6)); p.drawPolygon(quad)
        # minimap of the tracked path (top view), lower-left
        if len(self.tracked) > 1:
            box = QRectF(12, h - 118, 104, 92)
            p.setBrush(qc(T.PANEL, 200)); p.setPen(QPen(qc(T.LINE), 1)); p.drawRect(box)
            xy = self.tracked[:, :2]; lo, hi = xy.min(0), xy.max(0); span = max(float((hi - lo).max()), 1e-6)
            P = [QPointF(box.x() + 8 + (q[0] - lo[0]) / span * (box.width() - 16), box.bottom() - 8 - (q[1] - lo[1]) / span * (box.height() - 16)) for q in xy]
            p.setPen(QPen(qc(T.ACCENT, 200), 1.4))
            for a, b in zip(P[:-1], P[1:]):
                p.drawLine(a, b)
            p.setBrush(qc(T.ACCENT)); p.setPen(Qt.NoPen); p.drawEllipse(P[-1], 3, 3)
            p.setPen(qc(T.DIM)); p.drawText(QRectF(box.x() + 4, box.y() + 2, 90, 12), Qt.AlignLeft, "path")
        p.setPen(qc(T.DIM)); p.drawText(QRectF(8, 6, w - 16, 18), Qt.AlignVCenter, "drag to orbit")
        p.drawText(QRectF(8, h - 22, w - 16, 18), Qt.AlignVCenter | Qt.AlignRight, self.status)
        p.setPen(QPen(qc(T.LINE), 1)); p.setBrush(Qt.NoBrush); p.drawRect(self.rect().adjusted(0, 0, -1, -1))

    # ------------------------------------------------------------------ gold coin
    def _stage(self, p: QPainter, M, e, c, fl):
        """Contact shadow, hairline floor grid and the orbit hint shared by the dice and coin scenes."""
        pr = lambda P: QPointF(c.x() + (M @ P)[0] * e, c.y() - (M @ P)[2] * e)
        sh = pr(np.array([0, 0, fl]))
        for k, a in ((1.9, 22), (1.45, 34), (1.1, 48)):
            g = QRadialGradient(sh, e * k * 1.5); g.setColorAt(0, qc("#000000", a * 2)); g.setColorAt(1, qc("#000000", 0))
            p.setBrush(QBrush(g)); p.setPen(Qt.NoPen); p.drawEllipse(sh, e * k * 1.5, e * k * 0.55 * max(np.cos(self.pitch), 0.25) + 3)
        p.setPen(QPen(qc(T.LINE, 120), 1))
        for g_ in np.linspace(-3, 3, 9):
            p.drawLine(pr(np.array([g_, -3, fl])), pr(np.array([g_, 3, fl])))
            p.drawLine(pr(np.array([-3, g_, fl])), pr(np.array([3, g_, fl])))

    _TEX: dict = {}

    @classmethod
    def _texture(cls, face: str):
        """Photographic face texture (RGBA, circular alpha) from assets/coin_textures, plus the average rim colour."""
        if face not in cls._TEX:
            from ..config import ROOT
            img = QImage(str(ROOT / "assets" / "coin_textures" / f"{face}.png"))
            if img.isNull():
                cls._TEX[face] = (None, (214, 178, 80))
            else:
                img = img.convertToFormat(QImage.Format_ARGB32)
                arr = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.width(), 4)
                yy, xx = np.mgrid[:img.height(), :img.width()]
                r = np.hypot(yy - img.height() / 2, xx - img.width() / 2) / (img.width() / 2)
                ring = (r > 0.88) & (r < 0.97) & (arr[..., 3] > 200)
                bgr = arr[ring][:, :3].mean(0) if ring.any() else np.array([80, 178, 214])
                cls._TEX[face] = (img.copy(), (int(bgr[2]), int(bgr[1]), int(bgr[0])))
        return cls._TEX[face]

    def _face_art(self, p: QPainter, heads: bool):
        """Draws the engraved face in the unit disc (radius 1; caller sets the affine face-plane transform).
        Uses the supplied photograph of the coin face as a texture; falls back to a stylised engraving without it."""
        img, rim = self._texture("heads" if heads else "tails")
        p.setPen(Qt.NoPen)
        if img is not None:
            p.save(); p.scale(1, -1)                                  # image rows run downward, face-plane y runs upward
            p.drawImage(QRectF(-1, -1, 2, 2), img)
            p.restore()
        else:
            g = QRadialGradient(QPointF(-0.25, -0.3), 1.35)
            g.setColorAt(0.0, QColor("#F8E6A0")); g.setColorAt(0.55, QColor("#E0B94F")); g.setColorAt(1.0, QColor("#B98B2C"))
            p.setBrush(QBrush(g)); p.drawEllipse(QPointF(0, 0), 1.0, 1.0)
        # richer metal: warm multiply tint + dome vignette + a glint that travels as the camera drifts
        p.save(); p.setCompositionMode(QPainter.CompositionMode_Multiply)
        p.setBrush(qc("#FFE7A8", 255)); p.drawEllipse(QPointF(0, 0), 1.0, 1.0); p.restore()
        vg = QRadialGradient(QPointF(0, 0), 1.0); vg.setColorAt(0.0, qc("#000000", 0)); vg.setColorAt(0.78, qc("#2A1A00", 0)); vg.setColorAt(1.0, qc("#2A1A00", 120))
        p.setBrush(QBrush(vg)); p.drawEllipse(QPointF(0, 0), 1.0, 1.0)
        off = 0.5 + 0.28 * np.sin(1.4 * self.yaw)
        gl = QLinearGradient(QPointF(-1, -1), QPointF(1, 1))
        gl.setColorAt(max(off - 0.16, 0.0), qc("#FFFFFF", 0)); gl.setColorAt(off, qc("#FFFFFF", 85)); gl.setColorAt(min(off + 0.16, 1.0), qc("#FFFFFF", 0))
        p.setBrush(QBrush(gl)); p.drawEllipse(QPointF(0, 0), 0.99, 0.99)
        p.setBrush(Qt.NoBrush); p.setPen(QPen(qc("#6B4C12", 200), 0.025)); p.drawEllipse(QPointF(0, 0), 0.985, 0.985)

    def _paint_coin(self, p: QPainter):
        from PySide6.QtGui import QTransform
        w, h = self.width(), self.height()
        M = self._view(); e = 0.27 * min(w, h); c = QPointF(w / 2, h * 0.5)
        pr = lambda P: QPointF(c.x() + (M @ P)[0] * e, c.y() - (M @ P)[2] * e)
        Rb = self.R; half = 0.075                                   # half thickness in radius units
        self._stage(p, M, e, c, -1.25)
        L = np.array([-0.45, -0.6, 0.75]); L = L / np.linalg.norm(L)
        n = Rb @ np.array([0, 0, 1.0]); nv = M @ n
        s_face = -1.0 if nv[1] > 0 else 1.0                        # +1: heads side faces the viewer, -1: tails side
        rim_rgb = self._texture("heads" if s_face > 0 else "tails")[1]
        # reeded-looking rim band: only segments whose outward normal faces the viewer
        N = 96
        for k in range(N):
            a0, a1 = 2 * np.pi * k / N, 2 * np.pi * (k + 1) / N; am = 0.5 * (a0 + a1)
            out = Rb @ np.array([np.cos(am), np.sin(am), 0.0]); ov = M @ out
            if ov[1] >= 0.0:
                continue
            quad = QPolygonF([pr(Rb @ np.array([np.cos(a0), np.sin(a0), half])), pr(Rb @ np.array([np.cos(a1), np.sin(a1), half])),
                              pr(Rb @ np.array([np.cos(a1), np.sin(a1), -half])), pr(Rb @ np.array([np.cos(a0), np.sin(a0), -half]))])
            sh = 0.42 + 0.58 * max(0.0, float(ov @ L)) + (0.05 if k % 2 else -0.03)
            rr, gg, bb = rim_rgb
            col = QColor(int(min(255, rr * 1.05 * sh)), int(min(255, gg * 1.0 * sh)), int(min(255, bb * 0.9 * sh)))
            p.setBrush(col); p.setPen(QPen(col, 0.6)); p.drawPolygon(quad)
        # front face with its engraving, mapped through the face plane's affine projection
        ctr = Rb @ np.array([0, 0, s_face * half])
        ux, vy = Rb @ np.array([1.0, 0, 0]), Rb @ np.array([0, 1.0, 0])
        if s_face < 0:
            ux = -ux                                                # reverse side seen from outside: right-handed frame (-x, y), not a mirror
        O, EX, EY = pr(ctr), pr(ctr + ux), pr(ctr + vy)
        tf = QTransform(EX.x() - O.x(), EX.y() - O.y(), EY.x() - O.x(), EY.y() - O.y(), O.x(), O.y())
        p.save(); p.setTransform(tf, True); self._face_art(p, heads=s_face > 0); p.restore()
        p.setBrush(Qt.NoBrush); p.setPen(QPen(qc("#6B4C12", 220), 1.2))
        p.drawPolygon(QPolygonF([pr(Rb @ np.array([np.cos(a), np.sin(a), s_face * half])) for a in np.linspace(0, 2 * np.pi, 72, endpoint=False)]))
        if self.top_face is not None and nv[1] < 0.02 and False:
            pass
        # minimap of the tracked path
        if len(self.tracked) > 1:
            box = QRectF(12, h - 118, 104, 92)
            p.setBrush(qc(T.PANEL, 200)); p.setPen(QPen(qc(T.LINE), 1)); p.drawRect(box)
            xy = self.tracked[:, :2]; lo, hi = xy.min(0), xy.max(0); span = max(float((hi - lo).max()), 1e-6)
            P = [QPointF(box.x() + 8 + (q[0] - lo[0]) / span * (box.width() - 16), box.bottom() - 8 - (q[1] - lo[1]) / span * (box.height() - 16)) for q in xy]
            p.setPen(QPen(qc(T.ACCENT, 200), 1.4))
            for a, b in zip(P[:-1], P[1:]):
                p.drawLine(a, b)
            p.setBrush(qc(T.ACCENT)); p.setPen(Qt.NoPen); p.drawEllipse(P[-1], 3, 3)
            p.setPen(qc(T.DIM)); p.drawText(QRectF(box.x() + 4, box.y() + 2, 90, 12), Qt.AlignLeft, "path")
        p.setPen(qc(T.DIM)); p.drawText(QRectF(8, 6, w - 16, 18), Qt.AlignVCenter, "drag to orbit")
        p.drawText(QRectF(8, h - 22, w - 16, 18), Qt.AlignVCenter | Qt.AlignRight, self.status)
        p.setPen(QPen(qc(T.LINE), 1)); p.setBrush(Qt.NoBrush); p.drawRect(self.rect().adjusted(0, 0, -1, -1))

class ConfusionView(QWidget):
    """Confusion matrix drawn directly: rows are the actual class, columns the predicted class."""
    def __init__(self):
        super().__init__()
        self.m = np.zeros((0, 0)); self.labels: list[str] = []
        self.setMinimumSize(220, 220)

    def set_matrix(self, m, labels):
        self.m, self.labels = np.asarray(m, float), list(labels); self.update()

    def paintEvent(self, _):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), qc(T.PANEL))
        k = len(self.labels)
        if not k:
            return
        left, top = 70, 46
        size = min(self.width() - left - 14, self.height() - top - 30)
        cell = size / k; vmax = max(float(self.m.max()), 1.0)
        p.setPen(qc(T.DIM)); p.drawText(QRectF(left, 6, size, 16), Qt.AlignCenter, "predicted")
        p.save(); p.translate(14, top + size / 2); p.rotate(-90); p.drawText(QRectF(-size / 2, -8, size, 16), Qt.AlignCenter, "actual"); p.restore()
        for i in range(k):
            p.setPen(qc(T.DIM))
            p.drawText(QRectF(left + i * cell, 24, cell, 16), Qt.AlignCenter, self.labels[i])
            p.drawText(QRectF(18, top + i * cell, left - 22, cell), Qt.AlignVCenter | Qt.AlignRight, self.labels[i])
            for j in range(k):
                t = float(self.m[i, j]) / vmax
                col = QColor(int(14 + 30 * t), int(27 + 169 * t), int(49 + 142 * t))
                r = QRectF(left + j * cell + 1, top + i * cell + 1, cell - 2, cell - 2)
                p.fillRect(r, col); p.setPen(qc("#06121F" if t > 0.55 else T.TEXT))
                p.drawText(r, Qt.AlignCenter, str(int(self.m[i, j])))
        p.setPen(QPen(qc(T.LINE), 1)); p.setBrush(Qt.NoBrush); p.drawRect(QRectF(left, top, size, size))


class Timeline(pg.GraphicsLayoutWidget):
    """Frame timeline: motion intensity, height, angular proxy, tracking confidence and prediction evolution."""
    cursorMoved = Signal(float)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(170)
        self.plots = {}
        titles = [("motion", "Motion intensity (sizes/s)"), ("height", "Height (px above launch)"), ("spin", "Silhouette aspect"),
                  ("quality", "Tracking confidence"), ("pred", "P(top class)")]
        for i, (k, t) in enumerate(titles):
            pl = self.addPlot(row=0, col=i, title=t)
            pl.showGrid(x=True, y=True, alpha=0.15); pl.setMenuEnabled(False)
            pl.getAxis("bottom").setStyle(tickLength=-4); pl.titleLabel.item.setFont(QFont("monospace", 8))
            self.plots[k] = pl
            if i:
                pl.setXLink(self.plots["motion"])
        self.cursors = {k: pg.InfiniteLine(angle=90, pen=pg.mkPen(T.WARN, width=1)) for k in self.plots}
        for k, pl in self.plots.items():
            pl.addItem(self.cursors[k])
        self.plots["quality"].setYRange(0, 1.05); self.plots["spin"].setYRange(0, 1.05); self.plots["pred"].setYRange(0, 1.05)

    def clear_data(self):
        for k, pl in self.plots.items():
            pl.clear(); pl.addItem(self.cursors[k])

    def set_data(self, raw, speed, evo=None, events=None, mode="coin"):
        self.clear_data()
        t = raw.t
        pen = pg.mkPen(T.ACCENT, width=1.5)
        self.plots["motion"].plot(t, np.clip(speed, 0, np.percentile(speed, 99) * 1.2 + 1e-6), pen=pen)
        self.plots["height"].plot(t, (raw.y[0] - raw.y) * 720, pen=pen)
        self.plots["spin"].plot(t, raw.aspect, pen=pen)
        self.plots["quality"].plot(t, raw.quality, pen=pg.mkPen(T.ACCENT2, width=1.5))
        if evo:
            tt = [e["t"] for e in evo]; top = [max(e["probs"]) for e in evo]
            self.plots["pred"].plot(tt, top, pen=pg.mkPen(T.ACCENT, width=1.5), symbol="o", symbolSize=5, symbolBrush=T.ACCENT)
            self.plots["pred"].addLine(y=0.5, pen=pg.mkPen(T.LINE, style=Qt.DashLine))
        for name, tv, col in (events or []):
            for k, pl in self.plots.items():
                pl.addItem(pg.InfiniteLine(pos=tv, angle=90, pen=pg.mkPen(col, style=Qt.DotLine), label=name if k == "motion" else None,
                                           labelOpts=dict(color=col, position=0.9)))

    def set_cursor(self, t: float):
        for c in self.cursors.values():
            c.setValue(t)
