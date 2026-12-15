"""Qt controls and visuals for GuardianLock."""
from collections import deque
from datetime import datetime
import math

from PySide6.QtCore import Qt, QPointF, QRectF, QSize, QTimer, QVariantAnimation, QEasingCurve
from PySide6.QtGui import (QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap,
                           QLinearGradient, QRadialGradient)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (QWidget, QFrame, QHBoxLayout, QLabel, QPushButton,
                               QVBoxLayout, QSizePolicy)

from .palette import BG, BG_PANEL, BG_INPUT, CANVAS, EDGE, HOVER, FG, FG_DIM, ACCENT, ACTIVE, NOTICE


STYLE = """
* { color: $FG; font-family: 'Segoe UI'; font-size: 14px; }
QMainWindow, QDialog, QWidget#base { background: $BG; }
QFrame#card, QFrame#rail { background: $PANEL; border: 1px solid $EDGE; border-radius: 18px; }
QFrame#rail { border-width: 0 1px 0 0; border-radius: 0; }
QFrame#line { background: $EDGE; max-height: 1px; min-height: 1px; }
QLabel { background: transparent; }
QLabel#brand { font-size: 18px; font-weight: 700; }
QLabel#title { font-size: 27px; font-weight: 700; }
QLabel#head { font-size: 17px; font-weight: 600; }
QLabel#value { font-size: 23px; font-weight: 600; }
QLabel#muted { color: $DIM; font-size: 13px; }
QLabel#section { color: $DIM; font-size: 11px; font-weight: 600; letter-spacing: 1.6px; }
QLabel#chip { color: $ACTIVE; background: $INPUT; border-radius: 10px; padding: 5px 11px; font-size: 12px; }
QLabel#notice { color: $NOTICE; background: $INPUT; border-radius: 10px; padding: 9px 14px; }
QPushButton, QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {
  background: $INPUT; border: 1px solid transparent; border-radius: 10px; padding: 8px 13px; }
QPushButton { font-weight: 500; min-height: 20px; }
QPushButton#nav { background: transparent; color: $DIM; text-align: left; padding: 11px 12px; }
QPushButton#nav:checked { background: #1b403b; color: $ACTIVE; font-weight: 600; }
QPushButton#nav:hover, QPushButton:hover { background: $EDGE; color: $FG; }
QPushButton:pressed { background: $HOVER; }
QPushButton:focus, QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border-color: $ACTIVE; }
QPushButton#primary { background: $ACCENT; color: $BG; font-weight: 600; }
QPushButton#primary:hover { background: $ACTIVE; }
QPushButton:disabled, QPushButton#primary:disabled { background: $INPUT; color: $DIM; }
QMenu, QAbstractItemView, QToolTip { background: $PANEL; border: 1px solid $EDGE; selection-background-color: $HOVER; }
QMenu::item { padding: 8px 16px; }
QMenu::item:selected { background: $HOVER; }
QLineEdit, QSpinBox, QDoubleSpinBox { selection-background-color: $HOVER; }
QListWidget { padding: 8px; border-radius: 12px; outline: 0; }
QListWidget::item { padding: 10px 6px; border-bottom: 1px solid $EDGE; }
QScrollArea, QWidget#fields { background: transparent; border: 0; }
QScrollBar:vertical { width: 8px; background: transparent; }
QScrollBar::handle:vertical { background: $HOVER; min-height: 22px; border-radius: 4px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QCheckBox { spacing: 10px; padding: 5px 0; }
QCheckBox::indicator { width: 17px; height: 17px; background: $INPUT; border: 1px solid $HOVER; border-radius: 5px; }
QCheckBox::indicator:checked { background: $ACCENT; border: 4px solid $INPUT; width: 11px; height: 11px; }
"""
for key, value in dict(PANEL=BG_PANEL, INPUT=BG_INPUT, BG=BG, EDGE=EDGE, HOVER=HOVER,
                       FG=FG, DIM=FG_DIM, ACCENT=ACCENT, ACTIVE=ACTIVE, NOTICE=NOTICE).items():
    STYLE = STYLE.replace("$" + key, value)

PATHS = {
    "monitor": "M3 4H21V17H3ZM8 21H16M12 17V21M6 11H9L11 7L14 14L16 11H18",
    "journal": "M5 3H19V21H5ZM9 8H15M9 12H15M9 16H13",
    "profile": "M16 8A4 4 0 1 1 8 8A4 4 0 1 1 16 8M4 21C4 12 20 12 20 21",
    "settings": "M3 6H8M12 6H21M3 12H14M18 12H21M3 18H6M10 18H21M8 4V8H12V4ZM14 10V14H18V10ZM6 16V20H10V16Z",
    "compact": "M3 4H21V20H3ZM11 11H18V17H11Z",
    "expand": "M3 9V4H9M15 4H21V9M21 15V20H15M9 20H3V15",
    "tray": "M3 14V20H21V14M12 3V15M7 10L12 15L17 10",
    "exit": "M12 2V11M6 5A9 9 0 1 0 18 5",
    "camera": "M3 6H7L9 3H15L17 6H21V20H3ZM16 13A4 4 0 1 1 8 13A4 4 0 1 1 16 13",
    "video": "M2 5H15V19H2ZM15 10L22 6V18L15 14",
    "stats": "M4 20V14M10 20V6M16 20V11M22 20V3",
    "time": "M21 12A9 9 0 1 1 3 12A9 9 0 1 1 21 12M12 6V12L16 14",
    "lock": "M5 10H19V21H5ZM8 10V7A4 4 0 0 1 16 7V10M12 14V17",
}


def icon(key):
    data = f'<svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path d="{PATHS[key]}" fill="none" stroke="{ACTIVE}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    pix = QPixmap(48, 48)
    pix.fill(Qt.transparent)
    painter = QPainter(pix)
    QSvgRenderer(data.encode()).render(painter)
    painter.end()
    return QIcon(pix)


def label(text="", name="", center=False):
    item = QLabel(text)
    item.setTextFormat(Qt.PlainText)
    item.setObjectName(name)
    if center:
        item.setAlignment(Qt.AlignCenter)
    return item


def button(text, action, name="", glyph=None):
    item = QPushButton(text)
    item.setCursor(Qt.PointingHandCursor)
    item.setObjectName(name)
    if glyph:
        item.setIcon(icon(glyph))
        item.setIconSize(QSize(19, 19))
    item.clicked.connect(action)
    return item


def layout(parent=None, horizontal=False, pad=0, gap=10):
    box = (QHBoxLayout if horizontal else QVBoxLayout)(parent)
    box.setContentsMargins(pad, pad, pad, pad)
    box.setSpacing(gap)
    return box


def card(pad=18, gap=10, name="card"):
    frame = QFrame()
    frame.setObjectName(name)
    return frame, layout(frame, pad=pad, gap=gap)


def line():
    item = QFrame()
    item.setObjectName("line")
    return item


class Preview(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(210, 135)
        self.image = None
        self.message = "Подключаем камеру…"

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(self.rect())
        clip = QPainterPath()
        clip.addRoundedRect(rect, 12, 12)
        p.setClipPath(clip)
        p.fillRect(rect, QColor(CANVAS))
        if self.image is None:
            p.setPen(QColor(FG_DIM))
            p.drawText(rect, Qt.AlignCenter, self.message)
        else:
            target = QRectF(self.image.rect())
            scale = min(rect.width()/target.width(), rect.height()/target.height())
            target.setSize(target.size()*scale)
            target.moveCenter(rect.center())
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.drawImage(target, self.image)
        p.setPen(QPen(QColor(84, 226, 203, 140), 2))
        for x, y, dx, dy in ((15,15,1,1), (self.width()-15,15,-1,1),
                             (15,self.height()-15,1,-1), (self.width()-15,self.height()-15,-1,-1)):
            p.drawLine(x, y, x + dx*16, y)
            p.drawLine(x, y, x, y + dy*16)


class Gauge(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(78)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.phase, self.target, self.value = "waiting", 0.0, 0.0
        self.motion = QVariantAnimation(self)
        self.motion.setDuration(240)
        self.motion.setEasingCurve(QEasingCurve.OutCubic)
        self.motion.valueChanged.connect(self._move)

    def _move(self, value):
        self.value = value
        self.update()

    def set_state(self, phase, fraction):
        target = min(1., max(0., float(fraction))) if fraction is not None else (1. if phase=="ok" else .23)
        if phase == self.phase and abs(target-self.target) < .001:
            return
        self.phase, self.target = phase, target
        self.motion.stop()
        self.motion.setStartValue(self.value)
        self.motion.setEndValue(target)
        self.motion.start()
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.translate(self.width()/2, self.height()/2)
        scale = min(205, self.height(), self.width())/200
        p.scale(scale, scale)
        glow = QRadialGradient(0, 0, 98)
        glow.setColorAt(0, QColor(84,226,203,65))
        glow.setColorAt(1, QColor(84,226,203,0))
        p.setPen(Qt.NoPen)
        p.setBrush(glow)
        p.drawEllipse(QPointF(), 98, 98)
        p.setBrush(Qt.NoBrush)
        for i in range(60):
            p.setPen(QPen(QColor(ACCENT if i < self.value*60 else HOVER), 1.5))
            p.drawLine(0, -94, 0, -86 if i%5 == 0 else -90)
            p.rotate(6)
        p.setPen(QPen(QColor(EDGE), 4))
        p.drawEllipse(QPointF(), 77, 77)
        p.setPen(QPen(QColor(ACCENT), 4, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(QRectF(-77,-77,154,154), 1440, -round(5760*self.value))
        shield = QPainterPath(QPointF(0,-42))
        shield.quadTo(18,-30,37,-28)
        shield.cubicTo(38,10,31,29,0,44)
        shield.cubicTo(-31,29,-38,10,-37,-28)
        shield.quadTo(-18,-30,0,-42)
        p.fillPath(shield, QColor(84,226,203,33))
        p.drawPath(shield)
        if self.phase == "ok":
            p.drawLine(-16,0,-5,11)
            p.drawLine(-5,11,17,-12)
        elif self.phase == "pause":
            for x in (-7,7):
                p.drawLine(x,-10,x,11)
        elif self.phase == "record":
            p.setBrush(QColor(ACCENT))
            p.drawEllipse(QPointF(), 9, 9)
        else:
            p.drawLine(0,-13,0,3)
            p.drawPoint(0,14)


class Activity(QWidget):
    """One real observation per second, with a hover readout."""
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(60)
        self.setMouseTracking(True)
        self.history = deque(maxlen=60)
        self.metric_index = 1
        self.hover = None

    def append(self, fps, scans, locks):
        self.history.append((datetime.now().strftime("%H:%M:%S"), fps, scans, locks))
        self.update()

    def mouseMoveEvent(self, event):
        self.hover = event.position().x()
        self.update()

    def leaveEvent(self, event):
        self.hover = None
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width()-10, self.height()-9
        for y in (5, h//2, h):
            p.setPen(QPen(QColor(EDGE), 1, Qt.DashLine))
            p.drawLine(5, y, w+5, y)
        if not self.history:
            return
        values = [row[self.metric_index] for row in self.history]
        maximum = max(1, max(values))
        pts = [QPointF(5+w*(60-len(values)+i)/59, h-(h-9)*v/maximum) for i,v in enumerate(values)]
        path = QPainterPath(pts[0])
        for a,b in zip(pts,pts[1:]):
            middle = (a.x()+b.x())/2
            path.cubicTo(middle,a.y(),middle,b.y(),b.x(),b.y())
        fill = QPainterPath(path)
        fill.lineTo(w+5,h)
        fill.lineTo(pts[0].x(),h)
        gradient = QLinearGradient(0,0,0,h)
        gradient.setColorAt(0,QColor(84,226,203,80))
        gradient.setColorAt(1,QColor(84,226,203,0))
        p.fillPath(fill,gradient)
        p.setPen(QPen(QColor(ACCENT),2))
        p.drawPath(path)
        i = -1 if self.hover is None else min(range(len(pts)), key=lambda k:abs(pts[k].x()-self.hover))
        pt = pts[i]
        p.setBrush(QColor(ACCENT))
        p.drawEllipse(pt,3,3)
        if self.hover is not None:
            text = f"{self.history[i][0]}   ·   {values[i]:g}"
            box = QRectF(max(0,min(w-128,pt.x()-64)),0,128,26)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(BG_INPUT))
            p.drawRoundedRect(box,7,7)
            p.setPen(QColor(FG))
            p.drawText(box,Qt.AlignCenter,text)
