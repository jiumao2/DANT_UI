"""Qt image navigation and the original DANT plots, independent of review state."""

import matplotlib
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QGraphicsScene,
    QGraphicsView,
    QProgressBar,
    QSizePolicy,
    QWidget,
)

UNIT_COLORS = ("#d41154", "#7530c5")


class ReviewProgress(QProgressBar):
    """Show deferred groups separately from the actual completion value."""

    deferred = 0

    def set_counts(self, done, total, deferred):
        """Keep the standard progress value available to accessibility tools."""
        self.deferred = deferred
        self.setRange(0, max(total, 1))
        self.setValue(done)
        self.update()

    def paintEvent(self, event):
        """Paint three adjacent segments inside one rounded track."""
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.Antialiasing)
            clip = QPainterPath()
            clip.addRoundedRect(QRectF(self.rect()), 3, 3)
            painter.setClipPath(clip)
            painter.fillRect(self.rect(), QColor("#d7e2e9"))
            scale = self.width() / self.maximum()
            done = round(self.value() * scale)
            if self.deferred:
                done = min(done, self.width() - 1)
                later = max(1, round(self.deferred * scale))
                painter.fillRect(done, 0, later, self.height(), QColor("#dfa343"))
            painter.fillRect(0, 0, done, self.height(), QColor("#14738b"))


def draw_markers(painter, points, radius, bounds):
    """Draw device-independent selection outlines over the original data."""
    painter.setRenderHint(QPainter.Antialiasing)
    distance = np.hypot(points[1][0] - points[0][0], points[1][1] - points[0][1])
    if distance:
        radius = min(radius, max(2.5, distance / 2.5))
    for i, (x, y) in enumerate(points):
        if not bounds.contains(x, y):
            continue
        # Nest the square inside the circle if both sides show the same unit.
        r = radius if i == 0 else radius * (0.48 if points[0] == points[1] else 0.85)
        box = QRectF(x - r, y - r, 2 * r, 2 * r)
        for color, width in (("white", 3.6), (UNIT_COLORS[i], 2)):
            if r < 4:
                width *= 0.65
            painter.setPen(QPen(QColor(color), width))
            if i == 0:
                painter.drawEllipse(box)
            else:
                painter.drawRect(box)


class MatrixPanel(QWidget):
    """Fit the largest square possible with a short colorbar below or to the right."""

    def configure(self, view, title, bar, caption, low, high, strip=None):
        """Only the DANT matrix needs space for the selection strip."""
        self.view, self.title, self.strip = view, title, strip
        self.bar, self.caption, self.low, self.high = bar, caption, low, high
        self.horizontal = None
        self.ramp = None
        self._arrange()

    @property
    def header_height(self):
        """Leave two pixels between the title, optional strip and matrix."""
        title = self.title.sizeHint().height() + 2
        return title + (self.strip.height() + 2 if self.strip else 0)

    def resizeEvent(self, event):
        """Reflow the legend without rerendering the matrix."""
        super().resizeEvent(event)
        if hasattr(self, "view"):
            self._arrange()

    def _arrange(self):
        head = self.header_height
        width, height = self.width(), self.height() - head
        # Compare the space left by each orientation within this column alone.
        right, below = 76, 23
        horizontal = min(width, height - below) >= min(width - right, height)
        if horizontal:
            height -= below
        else:
            width -= right
        side = max(1, min(width, height))
        x, y = (width - side) // 2, head + (height - side) // 2
        self.view.setGeometry(x, y, side, side)
        self.title.setGeometry(x, y - head, side, self.title.sizeHint().height())
        if self.strip:
            self.strip.setGeometry(x, y - self.strip.height() - 2, side, self.strip.height())
            self.view.align_strip()

        if horizontal:
            self.bar.setFixedSize(100, 20)
            row = [(self.caption, 66), (self.low, 40), (self.bar, 100), (self.high, 40)]
            left = (width - sum(length for _, length in row)) // 2
            for widget, length in row:
                widget.setGeometry(left, y + side + 3, length, 20)
                left += length
        else:
            self.bar.setFixedSize(20, 100)
            left, bottom = x + side + 10, y + side
            self.bar.move(left, bottom - 100)
            self.caption.setGeometry(left - 6, bottom - 124, 70, 20)
            self.high.setGeometry(left + 20, bottom - 100, 43, 20)
            self.low.setGeometry(left + 20, bottom - 20, 43, 20)
        if self.horizontal != horizontal:
            self.horizontal = horizontal
            if self.ramp is not None:
                self._draw_scale()

    def _draw_scale(self):
        """Keep the high end at the right when rotating the vertical scale clockwise."""
        self.bar.set_image(np.rot90(self.ramp, -1) if self.horizontal else self.ramp)

    def set_values(self, values):
        """Use the original min/max viridis mapping, including the constant-matrix case."""
        valid = values[~np.isnan(values)]
        vmin, vmax = (valid.min(), valid.max()) if valid.size else (np.nan, np.nan)
        cmap = matplotlib.colormaps["viridis"]
        with np.errstate(invalid="ignore", divide="ignore"):
            if vmin == vmax:
                image = values / vmax
                ramp = np.ones(256)
            else:
                image = (values - vmin) / (vmax - vmin)
                ramp = (np.linspace(vmax, vmin, 256) - vmin) / (vmax - vmin)
        self.view.set_image((cmap(image)[:, :, :3] * 255).astype(np.uint8))
        bar = (cmap(ramp)[:, :3] * 255).astype(np.uint8)
        self.ramp = np.repeat(bar[:, None, :], 30, axis=1)
        self._draw_scale()
        self.low.setText(f"{vmin:.1f}")
        self.high.setText(f"{vmax:.1f}")


class ImageView(QGraphicsView):
    """Fit a pixmap once and distinguish a matrix click from panning."""

    cell = Signal(int, int)

    def __init__(self, parent, stretch=False):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setTransformationAnchor(QGraphicsView.NoAnchor)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.stretch = stretch
        self.peer = None
        self.strip = None
        self.start = None
        self.zoom = 1.0
        self.zoom_center = None
        self.marked = ()

    def paintEvent(self, event):
        """Track the selected diagonal cells through zoom and pan without changing pixels."""
        super().paintEvent(event)
        if self.marked:
            points = [self.mapFromScene(i + 0.5, i + 0.5).toTuple() for i in self.marked]
            with QPainter(self.viewport()) as painter:
                draw_markers(painter, points, 6, QRectF(self.viewport().rect()))

    def set_image(self, image):
        """Reset the view for a new set of units or a new detailed image."""
        if isinstance(image, np.ndarray):
            rgb = np.ascontiguousarray(image)
            h, w, _ = rgb.shape
            image = QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888))
        self.scene().clear()
        self.scene().addPixmap(image)
        self.setSceneRect(self.scene().itemsBoundingRect())
        self.fit()

    def fit(self, zoom=1.0, center=None):
        """Measure zoom relative to the current viewport, preserving a matrix focus point."""
        self.zoom = zoom
        self.zoom_center = center
        self.resetTransform()
        self.fitInView(
            self.sceneRect(), Qt.IgnoreAspectRatio if self.stretch else Qt.KeepAspectRatio
        )
        if center is not None:
            self.scale(zoom, zoom)
            self.centerOn(center)
        self.align_strip()

    def align_strip(self):
        """Keep each black/white selection pixel directly above its matrix column."""
        if self.strip is None or self.strip.sceneRect().isEmpty():
            return
        self.strip.resetTransform()
        self.strip.scale(self.transform().m11(), max(1, self.strip.viewport().height() - 4))
        self.strip.centerOn(self.mapToScene(self.viewport().rect().center()).x(), 0.5)

    def resizeEvent(self, event):
        """Keep both matrices at the same relative zoom when their available area changes."""
        super().resizeEvent(event)
        if self.peer is not None or self.zoom == 1.0:
            self.fit(self.zoom, self.zoom_center)

    def _sync(self):
        self.align_strip()
        if self.peer is None:
            return
        # Keep one scene point through a resize drag to avoid cumulative pixel rounding.
        self.zoom_center = self.mapToScene(self.viewport().rect().center())
        if self.peer.isVisible():
            self.peer.fit(self.zoom, self.zoom_center)

    def wheelEvent(self, event):
        """Keep the scene location under the pointer fixed while zooming."""
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if not delta or self.stretch:
            return
        pos = event.position().toPoint()
        target = self.mapToScene(pos)
        zoom = max(1.0, min(256.0, self.zoom * 1.25 ** (delta / 120)))
        if zoom == 1:
            self.fit()
        else:
            self.scale(zoom / self.zoom, zoom / self.zoom)
            self.zoom = zoom
            shift = self.mapFromScene(target) - pos
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() + shift.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() + shift.y())
        self._sync()
        event.accept()

    def mousePressEvent(self, event):
        """Delay the matrix selection until a click can be distinguished from a drag."""
        if event.button() == Qt.LeftButton:
            self.start = self.last = event.position().toPoint()
            self.drag = False

    def mouseMoveEvent(self, event):
        """Pan in viewport pixels after crossing the platform drag threshold."""
        if self.start is None:
            return
        pos = event.position().toPoint()
        if (
            not self.drag
            and (pos - self.start).manhattanLength() < QApplication.startDragDistance()
        ):
            return
        self.drag = True
        shift = self.last - pos
        self.last = pos
        self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() + shift.x())
        self.verticalScrollBar().setValue(self.verticalScrollBar().value() + shift.y())
        self._sync()

    def mouseReleaseEvent(self, event):
        """Send a column and row only for a stationary click inside the matrix."""
        if self.start is None or event.button() != Qt.LeftButton:
            return
        pos = event.position().toPoint()
        clicked = (
            not self.drag
            and (pos - self.start).manhattanLength() < QApplication.startDragDistance()
        )
        self.start = None
        point = self.mapToScene(pos)
        if clicked and self.sceneRect().contains(point):
            self.cell.emit(int(point.x()), int(point.y()))


def nearest_curve(ax, point):
    """Return the nearest finite line segment in display pixels, accounting for zoom."""
    curves = np.asarray([line.get_xydata() for line in ax.lines])
    if not curves.size:
        return None
    xy = ax.transData.transform(curves.reshape(-1, 2)).reshape(curves.shape)
    start = xy[:, :-1]
    vector = np.diff(xy, axis=1)
    relative = point - start
    lengths = np.einsum("ijk,ijk->ij", vector, vector)
    fraction = np.einsum("ijk,ijk->ij", relative, vector) / np.maximum(lengths, 1e-24)
    distance = relative - np.clip(fraction, 0, 1)[:, :, None] * vector
    squared = np.einsum("ijk,ijk->ij", distance, distance)
    if not np.isfinite(squared).any():
        return None
    return int(np.nanargmin(squared) // squared.shape[1])


class Plot(FigureCanvasQTAgg):
    """Pan and zoom using data coordinates without changing line or marker styles."""

    picked = Signal(int, bool)

    def __init__(self, parent):
        super().__init__(Figure())
        self.setParent(parent)
        self.ax = self.figure.add_subplot(111)
        self.press = None
        self.pick_curves = False
        self.marked = ()

    def location_points(self):
        """Use the scatter positions in canvas pixels, never the connecting segments."""
        return self.ax.transData.transform(self.ax.collections[0].get_offsets())

    def paintEvent(self, event):
        """Add the two Location markers without redrawing the underlying figure."""
        super().paintEvent(event)
        if self.marked:
            scale = self.devicePixelRatioF()
            xy = self.location_points()[list(self.marked)] / scale
            points = [(x, self.height() - y) for x, y in xy]
            with QPainter(self) as painter:
                x, y, width, height = np.asarray(self.ax.bbox.bounds) / scale
                bounds = QRectF(x, self.height() - y - height, width, height)
                draw_markers(painter, points, 8, bounds)

    def resizeEvent(self, event):
        """Recompute label margins when shrinking a populated panel, keeping view limits."""
        super().resizeEvent(event)
        if self.ax.axison and self.ax.has_data() and self.isVisible():
            self.figure.tight_layout()

    def _point(self, event):
        pos = event.position()
        return np.array([pos.x(), self.height() - pos.y()]) * self.devicePixelRatioF()

    def wheelEvent(self, event):
        """Scale both axes about the cursor in data coordinates."""
        p = self._point(event)
        if not self.ax.bbox.contains(*p):
            return
        delta = event.angleDelta().y() or event.pixelDelta().y()
        center = self.ax.transData.inverted().transform(p)
        factor = 1.25 ** (-delta / 120)
        limits = self.ax.viewLim.get_points()
        scaled = center + (limits - center) * factor
        self.ax.set_xlim(*scaled[:, 0])
        self.ax.set_ylim(*scaled[:, 1])
        self.draw_idle()
        event.accept()

    def mousePressEvent(self, event):
        """Capture the initial transform so drag updates do not accumulate rounding."""
        p = self._point(event)
        if not self.ax.bbox.contains(*p):
            return
        self.press = p
        self.drag = False
        self.inverse = self.ax.transData.inverted()
        self.limits = self.ax.viewLim.get_points().copy()

    def mouseMoveEvent(self, event):
        """Translate the original limits by the total displacement of a left drag."""
        if self.press is None:
            return
        p = self._point(event)
        if (
            np.abs(p - self.press).sum()
            < QApplication.startDragDistance() * self.devicePixelRatioF()
            and not self.drag
        ):
            return
        self.drag = True
        if event.buttons() & Qt.LeftButton:
            shift = self.inverse.transform(self.press) - self.inverse.transform(p)
            moved = self.limits + shift
            self.ax.set_xlim(*moved[:, 0])
            self.ax.set_ylim(*moved[:, 1])
            self.draw_idle()

    def mouseReleaseEvent(self, event):
        """Pick a nearby Location dot or the closest ACG/PETH curve on a click."""
        if self.press is None:
            return
        p = self._point(event)
        distance = np.abs(p - self.press).sum() / self.devicePixelRatioF()
        self.press = None
        if (
            not self.drag
            and self.ax.bbox.contains(*p)
            and distance < QApplication.startDragDistance()
            and event.button() in (Qt.LeftButton, Qt.RightButton)
        ):
            if self.marked:
                distances = np.linalg.norm(self.location_points() - p, axis=1)
                index = int(distances.argmin())
                if distances[index] > 8 * self.devicePixelRatioF():
                    return
            elif self.pick_curves:
                index = nearest_curve(self.ax, p)
            else:
                return
            if index is not None:
                self.picked.emit(index, event.button() == Qt.RightButton)


def _replace(ui, name, cls, **kwargs):
    """Use Designer's layout and size constraints for each interactive canvas."""
    old = getattr(ui, name)
    parent = old.parentWidget()
    view = cls(parent, **kwargs)
    view.setObjectName(name)
    view.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
    view.setMinimumSize(old.minimumSize())
    view.setMaximumSize(old.maximumSize())
    if parent.layout() is not None:
        parent.layout().replaceWidget(old, view)
    old.hide()
    old.deleteLater()
    setattr(ui, name, view)
    return view


class Panels:
    """Draw each shared panel once per membership change and recolor in place."""

    def __init__(self, ui):
        self.ui = ui
        for name in ("similarityMatrixView", "pethMatrixView", "PETH_Fig1", "PETH_Fig2"):
            _replace(ui, name, ImageView)
        for name in ("selectedUnitsView", "colorbarView", "pethColorbarView"):
            _replace(ui, name, ImageView, stretch=True)
        ui.similarityMatrixView.peer = ui.pethMatrixView
        ui.pethMatrixView.peer = ui.similarityMatrixView
        ui.similarityMatrixView.strip = ui.selectedUnitsView
        ui.dantPanel.configure(
            ui.similarityMatrixView,
            ui.label_20,
            ui.colorbarView,
            ui.label_13,
            ui.label_colorbar_min,
            ui.label_colorbar_max,
            ui.selectedUnitsView,
        )
        ui.pethPanel.configure(
            ui.pethMatrixView,
            ui.pethMatrixTitle,
            ui.pethColorbarView,
            ui.pethScaleTitle,
            ui.pethMin,
            ui.pethMax,
        )
        self.depth = _replace(ui, "depthView", Plot)
        self.wave = _replace(ui, "waveformView", Plot)
        self.acg = _replace(ui, "acgView", Plot)
        self.peth = [_replace(ui, "PETHView_" + str(i), Plot) for i in (1, 2, 3)]
        for plot in (self.acg, *self.peth):
            plot.pick_curves = True
        for i, label in enumerate((ui.label_17, ui.label_18)):
            label.setText(("●  Unit 1", "■  Unit 2")[i])
            label.setStyleSheet(f"color: {UNIT_COLORS[i]}; font-weight: 700;")
        self.details = [None, None]

    def size_left_column(self, split):
        """Give both grids equal height after accounting for the DANT selection strip."""
        ui = self.ui
        gap, top, bottom = 10, 39, 61
        if split:
            height = ui.plots.height()
            extra = ui.dantPanel.header_height - ui.pethPanel.header_height
            # Put any odd pixel in the gap so the two zoom scales match exactly.
            gap = 8 + (height - extra) % 2
            bottom = (height - gap - extra) // 2
            top = bottom + extra
        ui.leftColumn.setSpacing(gap)
        ui.leftColumn.setStretch(0, top)
        ui.leftColumn.setStretch(1, bottom)

    def show_units(self, data, pair):
        """Move the markers and reload only the detail images that actually changed."""
        marked = tuple(self.positions[row] for row in pair)
        for view in (self.ui.similarityMatrixView, self.ui.pethMatrixView):
            view.marked = marked
            view.viewport().update()
        self.depth.marked = marked
        self.depth.update()
        for i, row in enumerate(pair):
            if self.details[i] == row:
                continue
            self.details[i] = row
            label = (
                f"{data.animal} {data.dates[row]} Ch{data.channels[row]} Unit{data.numbers[row]}"
            )
            getattr(self.ui, f"Unit{i + 1}_label").setText(label)
            getattr(self.ui, f"unit{i + 1}Edit").setText(str(row))
            path = data.root / "PETH_Figs" / (data.names[row] + ".png")
            getattr(self.ui, f"PETH_Fig{i + 1}").set_image(QPixmap(str(path)))

    def selection(self, mask):
        """Show selected rows or main-cluster membership in the original strip."""
        strip = np.full((1, len(mask), 3), 255, dtype=np.uint8)
        strip[:, mask] = 0
        self.ui.selectedUnitsView.set_image(strip)
        self.ui.similarityMatrixView.align_strip()

    def recolor(self, mask):
        """Keep winter/copper indices tied to the complete plotted row order."""
        norm = Normalize(vmin=0, vmax=len(mask) - 1)
        index = norm(np.arange(len(mask)))
        colors = matplotlib.colormaps["winter"](index)
        colors[mask] = matplotlib.colormaps["copper"](index[mask])
        self.depth.ax.collections[0].set_facecolor(colors)
        self.depth.draw_idle()
        for plot in [self.wave, self.acg, *self.peth]:
            for line, color in zip(plot.ax.lines, colors, strict=True):
                line.set_color(color)
            plot.draw_idle()

    def render(self, data, units, split, mask, separated):
        """Preserve original plotting order, line defaults and shared PETH limits."""
        ui = self.ui
        self.positions = {row: i for i, row in enumerate(units)}
        ui.dantPanel.set_values(data.sim[np.ix_(units, units)])
        if split:
            ui.pethPanel.set_values(data.peth.scores(units, units))
        self.selection(mask)
        sessions = data.sessions[units]
        depths = data.locations[units, 1]
        ax = self.depth.ax
        ax.clear()
        if split:
            ax.plot(sessions, depths, "k-")
        else:
            ax.plot(sessions[mask], depths[mask], "k-")
            ax.plot(sessions[~mask], depths[~mask], "b-")
        ax.set_xlim(sessions.min() - 0.5, sessions.max() + 0.5)
        ax.set_ylim(depths.min() - 5, depths.max() + 5)
        ax.set_xlabel("Sessions", fontsize=7)
        ax.set_ylabel("Depth (μm)", fontsize=7)
        ax.scatter(sessions, depths)

        self.acg.ax.clear()
        self.acg.ax.plot(np.linspace(-300, 300, 601), data.acg[units].T)
        self.acg.ax.set_xlabel("Time (ms)", fontsize=7)

        t = np.linspace(-500, 500, 1000)
        peth = data.peth.values[units]
        for i, plot in enumerate(self.peth):
            plot.ax.clear()
            plot.ax.plot(t, peth[:, :, i].T)
        bounds = np.asarray([p.ax.get_ylim() for p in self.peth])
        for plot in self.peth:
            plot.ax.set_ylim(bounds[:, 0].min(), bounds[:, 1].max())

        for plot in [self.depth, self.acg, *self.peth]:
            plot.ax.tick_params(axis="both", labelsize=7)
            plot.figure.tight_layout()

        x, y, _, _ = data.waveform_traces(units)
        self.wave.ax.clear()
        self.wave.ax.plot(x, y.T)
        self.wave.ax.axis("off")
        self.recolor(mask if separated else np.zeros(len(units), dtype=bool))
