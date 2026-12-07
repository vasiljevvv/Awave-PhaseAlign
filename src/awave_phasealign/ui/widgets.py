"""Custom visual widgets for the desktop interface."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Signal, Qt, QLineF
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QBrush, QFont
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from .presentation import EMITTERS


class SectionCard(QFrame):
    def __init__(self, title: str, subtitle: str | None = None, *, raised: bool = False):
        super().__init__()
        self.setObjectName("cardRaised" if raised else "card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(18, 16, 18, 18)
        self.body.setSpacing(12)
        heading = QVBoxLayout()
        heading.setSpacing(3)
        title_label = QLabel(title)
        title_label.setObjectName("cardTitle")
        heading.addWidget(title_label)
        if subtitle:
            hint = QLabel(subtitle)
            hint.setObjectName("muted")
            hint.setWordWrap(True)
            heading.addWidget(hint)
        self.body.addLayout(heading)


class MetricCard(QFrame):
    def __init__(self, title: str, value: str, detail: str, accent: str = "#42d7b6"):
        super().__init__()
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(6)
        top = QLabel(title.upper())
        top.setObjectName("muted")
        top.setStyleSheet("font-size:8pt;font-weight:700;letter-spacing:1px")
        main = QLabel(value)
        main.setObjectName("value")
        main.setStyleSheet(f"color:{accent}")
        foot = QLabel(detail)
        foot.setObjectName("muted")
        foot.setWordWrap(True)
        layout.addWidget(top)
        layout.addWidget(main)
        layout.addWidget(foot)


class VehicleMap(QWidget):
    """Selectable top-view cabin map for seven physical emitters."""
    emitterSelected = Signal(int)
    POINTS = {0:(.29,.22), 1:(.71,.22), 2:(.17,.43), 3:(.83,.43), 4:(.17,.67), 5:(.83,.67), 6:(.50,.84)}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(300, 410)
        self.setMouseTracking(True)
        self.selected = 1
        self.hovered = -1

    def _body(self) -> QRectF:
        return QRectF(self.width()*.20, self.height()*.045, self.width()*.60, self.height()*.91)

    def _point(self, index: int) -> QPointF:
        r = self._body(); x,y = self.POINTS[index]
        return QPointF(r.left()+r.width()*x, r.top()+r.height()*y)

    def paintEvent(self, _event):
        p=QPainter(self); p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r=self._body()
        p.setPen(QPen(QColor("#34475d"),2)); p.setBrush(QColor("#101a27"))
        body=QPainterPath(); body.moveTo(r.left()+r.width()*.28,r.top())
        body.cubicTo(r.left()+r.width()*.08,r.top(),r.left(),r.top()+r.height()*.1,r.left(),r.top()+r.height()*.25)
        body.lineTo(r.left(),r.bottom()-r.height()*.2)
        body.cubicTo(r.left(),r.bottom(),r.left()+r.width()*.18,r.bottom(),r.left()+r.width()*.28,r.bottom())
        body.lineTo(r.right()-r.width()*.28,r.bottom())
        body.cubicTo(r.right(),r.bottom(),r.right(),r.bottom()-r.height()*.2,r.right(),r.bottom()-r.height()*.2)
        body.lineTo(r.right(),r.top()+r.height()*.25)
        body.cubicTo(r.right(),r.top()+r.height()*.1,r.right()-r.width()*.08,r.top(),r.right()-r.width()*.28,r.top())
        body.closeSubpath(); p.drawPath(body)
        p.setPen(QPen(QColor("#31465c"),1.2)); p.setBrush(QColor("#17283a"))
        p.drawRoundedRect(QRectF(r.left()+r.width()*.16,r.top()+r.height()*.12,r.width()*.68,r.height()*.19),22,22)
        p.drawRoundedRect(QRectF(r.left()+r.width()*.16,r.top()+r.height()*.36,r.width()*.68,r.height()*.31),18,18)
        p.drawRoundedRect(QRectF(r.left()+r.width()*.16,r.top()+r.height()*.72,r.width()*.68,r.height()*.16),16,16)
        p.setPen(QPen(QColor("#34475d"),1,Qt.PenStyle.DashLine))
        p.drawLine(QPointF(r.center().x(),r.top()+r.height()*.14),QPointF(r.center().x(),r.bottom()-r.height()*.1))
        for i,(x,_y) in self.POINTS.items():
            pt=self._point(i); active=i==self.selected
            color=QColor("#48dfbd" if active else "#8ca1b8" if i==self.hovered else "#536a83")
            p.setPen(QPen(QColor("#0b111a"),3)); p.setBrush(QBrush(color)); p.drawEllipse(pt,10 if active else 8,10 if active else 8)
            if active:
                p.setPen(QPen(QColor(72,223,189,90),7)); p.setBrush(Qt.BrushStyle.NoBrush); p.drawEllipse(pt,15,15)
            label,channel=EMITTERS[i]; left=x<.5; anchor=pt.x()+(16 if left else -121)
            text_rect=QRectF(anchor,pt.y()-15,105,18); align=Qt.AlignmentFlag.AlignLeft if left else Qt.AlignmentFlag.AlignRight
            p.setPen(QColor("#e8eff7" if active else "#9aaabd")); font=QFont("Segoe UI",7 if not active else 8); font.setBold(active); p.setFont(font)
            p.drawText(text_rect,align,label.upper())
            p.setPen(QColor("#71849a")); p.setFont(QFont("Segoe UI",6)); p.drawText(QRectF(text_rect.left(),text_rect.bottom()-1,text_rect.width(),14),align,channel.upper())
        p.end()

    def mouseMoveEvent(self,event):
        pos=event.position(); nearest=min(self.POINTS,key=lambda i:QLineF(self._point(i),pos).length())
        self.hovered=nearest if QLineF(self._point(nearest),pos).length()<27 else -1
        self.setCursor(Qt.CursorShape.PointingHandCursor if self.hovered>=0 else Qt.CursorShape.ArrowCursor); self.update()

    def leaveEvent(self,_event):
        self.hovered=-1; self.update()

    def mousePressEvent(self,event):
        if event.button()!=Qt.MouseButton.LeftButton: return
        pos=event.position(); nearest=min(self.POINTS,key=lambda i:QLineF(self._point(i),pos).length())
        if QLineF(self._point(nearest),pos).length()<29:
            self.selected=nearest; self.emitterSelected.emit(nearest); self.update()
