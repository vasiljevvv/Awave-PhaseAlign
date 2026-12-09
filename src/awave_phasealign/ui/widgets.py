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



class ResponsePlot(QWidget):
    """Log-frequency FRF plot for a real, accepted measurement response."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(330)
        self.setObjectName("responsePlot")
        self._frequencies = None
        self._values = None
        self._mode = "magnitude"
        self._message = "Откройте проект с сохранёнными измерениями"

    def set_response(self, response, mode: str = "magnitude"):
        from .presentation import response_plot_data

        self._frequencies, self._values = response_plot_data(response, mode)
        self._mode = mode
        finite = self._values[self._valid_mask()]
        self._message = (
            "Нет достоверных частотных отсчётов для отображения"
            if finite.size < 2 else ""
        )
        self.update()

    def set_empty(self, message: str):
        self._frequencies = None
        self._values = None
        self._message = message
        self.update()

    def set_curve_data(self, frequencies_hz, values, *, mode: str = "magnitude"):
        """Display an externally imported curve without converting it into a measured FRF."""
        import numpy as np

        if mode not in {"magnitude", "phase"}:
            raise ValueError("mode must be magnitude or phase")
        frequencies = np.asarray(frequencies_hz, dtype=np.float64)
        curve = np.asarray(values, dtype=np.float64)
        if (frequencies.ndim != 1 or curve.shape != frequencies.shape
                or len(frequencies) < 2 or not np.all(np.isfinite(frequencies))
                or np.any(frequencies <= 0) or np.any(np.diff(frequencies) <= 0)):
            raise ValueError("external curve requires matching, increasing positive frequency bins")
        curve = curve.copy()
        curve[~np.isfinite(curve)] = np.nan
        if np.count_nonzero(np.isfinite(curve)) < 2:
            raise ValueError("external curve has fewer than two finite values")
        self._frequencies = frequencies.copy()
        self._values = curve
        self._mode = mode
        self._message = ""
        self.update()

    def _valid_mask(self):
        import numpy as np

        if self._frequencies is None or self._values is None:
            return np.zeros(0, dtype=bool)
        return (
            np.isfinite(self._frequencies) & (self._frequencies > 0)
            & np.isfinite(self._values)
        )

    def paintEvent(self, _event):
        import math
        import numpy as np

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#0d1723"))
        plot = QRectF(76, 20, max(10, self.width() - 102), max(10, self.height() - 72))
        painter.setFont(QFont("Segoe UI", 8))
        mask = self._valid_mask()
        if self._frequencies is None or int(np.count_nonzero(mask)) < 2:
            painter.setPen(QColor("#91a3b8"))
            painter.drawText(plot, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._message)
            painter.end()
            return

        fx = self._frequencies[mask]
        vy = self._values[mask]
        x_min = float(np.min(fx))
        x_max = float(np.max(fx))
        if x_max <= x_min:
            painter.setPen(QColor("#91a3b8"))
            painter.drawText(plot, Qt.AlignmentFlag.AlignCenter, "Недостаточный частотный диапазон")
            painter.end()
            return
        y_min, y_max = (float(v) for v in np.percentile(vy, [2, 98]))
        if y_max - y_min < 1e-6:
            y_min -= 1.0
            y_max += 1.0
        else:
            margin = max(2.0, (y_max - y_min) * 0.08)
            y_min -= margin
            y_max += margin

        log_min, log_max = math.log10(x_min), math.log10(x_max)
        def map_x(freq):
            return plot.left() + (math.log10(float(freq)) - log_min) / (log_max - log_min) * plot.width()
        def map_y(value):
            return plot.bottom() - (float(value) - y_min) / (y_max - y_min) * plot.height()

        painter.setPen(QPen(QColor("#27394d"), 1))
        for tick in range(5):
            value = y_min + (y_max - y_min) * tick / 4
            yy = map_y(value)
            painter.drawLine(QPointF(plot.left(), yy), QPointF(plot.right(), yy))
            painter.setPen(QColor("#8fa2b8"))
            painter.drawText(QRectF(2, yy - 9, 66, 18), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{value:.0f}")
            painter.setPen(QPen(QColor("#27394d"), 1))

        ticks = (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000)
        for freq in ticks:
            if x_min <= freq <= x_max:
                xx = map_x(freq)
                painter.drawLine(QPointF(xx, plot.top()), QPointF(xx, plot.bottom()))
                label = f"{freq // 1000}k" if freq >= 1000 else str(freq)
                painter.setPen(QColor("#8fa2b8"))
                painter.drawText(QRectF(xx - 22, plot.bottom() + 7, 44, 18), Qt.AlignmentFlag.AlignHCenter, label)
                painter.setPen(QPen(QColor("#27394d"), 1))

        path = QPainterPath()
        started = False
        for freq, value in zip(self._frequencies, self._values):
            if not (math.isfinite(float(freq)) and freq > 0 and math.isfinite(float(value))):
                started = False
                continue
            point = QPointF(map_x(freq), map_y(value))
            if started:
                path.lineTo(point)
            else:
                path.moveTo(point)
                started = True
        painter.setClipRect(plot)
        painter.setPen(QPen(QColor("#48dfbd"), 1.8))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
        painter.setClipping(False)
        painter.setPen(QColor("#e4edf7"))
        axis_label = "Уровень, dB" if self._mode == "magnitude" else "Фаза, °"
        painter.drawText(QRectF(2, 0, 70, 18), Qt.AlignmentFlag.AlignRight, axis_label)
        painter.drawText(QRectF(plot.left(), self.height() - 23, plot.width(), 18), Qt.AlignmentFlag.AlignHCenter, "Частота, Hz · логарифмическая шкала")
        painter.end()
