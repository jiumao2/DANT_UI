"""Interactive DANT cluster review. Run with python myapp.py."""

import os
import sys

os.environ["QT_API"] = "PySide6"

import numpy as np
from PySide6.QtCore import QEvent, QSettings, QSignalBlocker, Qt
from PySide6.QtGui import QColor, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QFileDialog,
    QHeaderView,
    QLineEdit,
    QMessageBox,
    QSizePolicy,
    QWidget,
)

from curation_data import Dataset
from panels import Panels
from review import Browse, Review
from ui_form import Ui_MyApp


class MyApp(QWidget):
    """Use one shared set of plots for Split, Merge and optional external review."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ui = u = Ui_MyApp()
        u.setupUi(self)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setWindowTitle("DANT curation")
        self.review = None
        self.queue_empty = False
        self.can_split = self.can_merge = False
        self.settings = QSettings("DANT", "DANT_UI")
        self.editing = None
        self.normal_mode = u.reviewMode.currentIndex()
        self.external_list = []
        self.external_completed = 0
        self.entries = []
        self.candidates = []
        self.position = 0
        self.plot_key = None
        self.last_external_edit = None
        self.ids = {
            u.clusterEdit: "split",
            u.clusterMergeEdit_1: "main",
            u.clusterMergeEdit_2: "other",
        }
        for edit in self.ids:
            edit.textEdited.connect(lambda _, field=edit: self._start_edit(field))
        self.panels = Panels(u)
        for matrix in (u.similarityMatrixView, u.pethMatrixView):
            matrix.cell.connect(self.pick_cell)
        for plot in (self.panels.depth, self.panels.acg, *self.panels.peth):
            plot.picked.connect(self.pick_curve)

        u.model = QStandardItemModel(0, 5, self)
        u.tableView.setModel(u.model)
        u.tableView.setEditTriggers(QAbstractItemView.NoEditTriggers)
        u.tableView.setSelectionBehavior(QAbstractItemView.SelectRows)
        u.tableView.setSelectionMode(QAbstractItemView.SingleSelection)
        header = u.tableView.horizontalHeader()
        header.setMinimumSectionSize(28)
        header.setSectionResizeMode(QHeaderView.Stretch)
        for column in (0, 1, 4):
            header.setSectionResizeMode(column, QHeaderView.ResizeToContents)
        u.tableView.verticalHeader().setMinimumSectionSize(18)
        u.tableView.verticalHeader().setDefaultSectionSize(20)
        u.tableView.verticalHeader().setToolTip("Candidate rank")
        u.tableView.selectionModel().currentRowChanged.connect(self.candidate_row_changed)
        u.tableView.clicked.connect(self.click_candidate)
        u.checkBox_PETH_sort.toggled.connect(self.sort_changed)
        u.reviewMode.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        u.reviewMode.currentIndexChanged.connect(self.change_mode)
        u.checkBox.toggled.connect(self.change_skip)
        u.checkBox_2.toggled.connect(self.change_skip)
        u.selectFolderButton.clicked.connect(self.select_folder)
        u.folderEdit.textChanged.connect(
            lambda text: u.LoadDataButton.setEnabled(bool(text.strip()))
        )
        u.LoadDataButton.clicked.connect(self.load_data)
        u.tabWidget.currentChanged.connect(self.change_tab)
        u.previousButton.clicked.connect(lambda: self.move_main(-1, manual=True))
        u.nextButton.clicked.connect(lambda: self.move_main(1, manual=True))
        u.previousButton.setToolTip("Browse without confirming")
        self.set_external_controls(False)
        u.saveButton.clicked.connect(self.save)
        u.undoButton.clicked.connect(self.undo)
        u.splitButton.clicked.connect(self.split_cluster)
        u.mergeButton.clicked.connect(self.merge_cluster)
        u.removeButton.clicked.connect(self.remove_cluster)
        u.removeClusterMergeButton.clicked.connect(self.remove_cluster)
        u.restoreButton.clicked.connect(lambda: self.remove_cluster(True))
        u.confirmButton.clicked.connect(self.confirm)
        u.unitsToSplitEdit.textChanged.connect(self.selection_changed)
        u.allUnitsButton.clicked.connect(lambda: self.set_colors(False))
        u.selectUnitsButton.clicked.connect(lambda: self.set_colors(True))
        for control in (u.metadata, u.reviewBar, u.plots, u.detailPanel):
            control.hide()
        u.reviewStatus.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        u.reviewStatus.setTextFormat(Qt.PlainText)
        for index in (1, 2):
            u.tabWidget.setTabEnabled(index, False)
        u.workspace.setMaximumWidth(850)
        u.tabWidget.setMaximumHeight(90)
        QApplication.instance().installEventFilter(self)

    @property
    def split(self):
        """Return whether the active page reviews one cluster internally."""
        return self.ui.tabWidget.currentIndex() == 1

    @property
    def pending(self):
        """Use the pending queue only for ordinary navigation."""
        return self.ui.reviewMode.currentIndex() == Browse.PENDING

    @property
    def skip(self):
        """Apply the active tab's checkbox independently of review status."""
        return (self.ui.checkBox if self.split else self.ui.checkBox_2).isChecked()

    def select_folder(self):
        """Remember successful directory choices across launches, keeping the field blank initially."""
        start = self.ui.folderEdit.text().strip() or self.settings.value("lastFolder", "")
        folder = QFileDialog.getExistingDirectory(self, "DANT folder", start)
        if folder:
            self.ui.folderEdit.setText(folder)
            self.settings.setValue("lastFolder", folder)

    def load_data(self):
        """Load one folder, map saved IDs and draw only the initial split view."""
        u = self.ui
        try:
            data = Dataset(u.folderEdit.text().strip())
            review = Review(data)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.critical(self, "Cannot load DANT data", str(exc))
            return
        self.data, self.review = data, review
        self.history = {True: [], False: []}
        self.last_external_edit = None
        self.external_list = []
        self.entries = []
        self.set_external_controls(False)
        with QSignalBlocker(u.reviewMode):
            u.reviewMode.setCurrentIndex(self.normal_mode)
            u.reviewMode.removeItem(Browse.EXTERNAL)
        external = data.path / "external.csv"
        if external.is_file():
            self.load_external(external, activate=False)
        # Explicit saved positions take precedence over the default navigation filters.
        if not (data.path / "curation_app.csv").exists():
            for split, field, skip in ((True, "split", u.checkBox), (False, "main", u.checkBox_2)):
                first = next(
                    (
                        cid
                        for cid, group in review.groups.members.items()
                        if review.included(group, split, skip.isChecked())
                    ),
                    1,
                )
                setattr(review, field, first)
        u.animalEdit.setText(data.animal)
        u.sessionNumEdit.setText(str(data.n_sessions))
        u.unitNumEdit.setText(f"{len(data.names):,}")
        u.workspace.setMaximumWidth(16777215)
        u.workspace.setMinimumWidth(760)
        u.content.setMinimumSize(1200, 680)
        for control in (u.metadata, u.reviewBar, u.plots, u.detailPanel):
            control.show()
        with QSignalBlocker(u.tabWidget):
            u.tabWidget.setTabEnabled(1, True)
            u.tabWidget.setTabEnabled(2, True)
            u.tabWidget.setCurrentIndex(1)
            u.tabWidget.setTabEnabled(0, False)
        if self.isVisible() and self.width() < u.content.minimumWidth():
            self.showMaximized()
        self.change_tab(1)

    def change_tab(self, index):
        """Preserve the positions of both tabs without moving or rebuilding their plots."""
        if not self.review or not index:
            return
        self.ui.lowerLeft.setCurrentIndex(index - 1)
        self.panels.size_left_column(self.split)
        if self.entries:
            hint = "Enter, → or D confirms this entry and advances to the next pending entry."
        elif self.split:
            hint = "Enter, → or D confirms this cluster and advances."
        else:
            hint = (
                "Enter confirms only this pair. Press → or D to finish reviewing the main cluster."
            )
        self.ui.confirmButton.setToolTip(hint)
        QApplication.sendPostedEvents(None, QEvent.LayoutRequest)
        if not self.entries:
            self.select_queue()
        self.refresh()

    def select_queue(self):
        """Keep an eligible saved position, otherwise seek the next matching group."""
        r = self.review
        mode = self.ui.reviewMode.currentIndex()
        cid = r.split if self.split else r.main
        if mode == Browse.BY_ID or r.eligible(cid, self.split, mode, self.skip):
            return
        target = r.find_main(self.split, 1, mode, self.skip)
        if target is not None:
            self.open_main(target)

    def change_mode(self):
        """Apply a newly selected review queue without confirming the current group."""
        if not self.review:
            return
        mode = self.ui.reviewMode.currentIndex()
        if mode == Browse.EXTERNAL:
            self.enter_external()
            return
        self.normal_mode = mode
        if self.entries:
            self.exit_external()
            return
        current = self.review.split
        self.select_queue()
        if not self.split or self.review.split != current:
            self.refresh()
        else:
            self.status()

    def change_skip(self):
        """Recheck membership filters on the deferred list without resetting selections."""
        if self.ui.reviewMode.currentIndex() == Browse.DEFERRED:
            self.change_mode()
        else:
            self.status()

    def _start_edit(self, field):
        self.editing = field

    def _sync_ids(self):
        for field, name in self.ids.items():
            value = getattr(self.review, name)
            field.setText(str(value) if value else "")
        self.editing = None

    def _submit_id(self):
        field = self.editing
        if field is None:
            return False
        name = self.ids[field]
        text = field.text().strip()
        target = int(text) if text.isdecimal() else 0
        r = self.review
        changed = target != getattr(r, name)
        self._sync_ids()
        self.setFocus()
        if not changed:
            return False
        if target not in r.groups.members or (name == "other" and target == r.main):
            return True
        if name == "other":
            self.show_candidate(target)
        else:
            self.open_main(target)
            self.refresh()
        return True

    def eventFilter(self, obj, event):
        """An outside click submits an edited ID before it can act on the new group."""
        kind = event.type()
        if kind == QEvent.Resize and obj is self.ui.plots and self.split:
            self.panels.size_left_column(True)
        if kind not in (QEvent.KeyPress, QEvent.MouseButtonPress):
            return False
        if not self.review or not isinstance(obj, QWidget) or obj.window() is not self:
            return False
        if kind == QEvent.MouseButtonPress:
            if self.editing is not None and obj is not self.editing:
                return self._submit_id()
            return False

        key = event.key()
        enter = key in (Qt.Key_Enter, Qt.Key_Return)
        if isinstance(obj, QLineEdit) and not obj.isReadOnly():
            # QLineEdit forwards unused arrow keys to the review window.
            if key in (Qt.Key_Up, Qt.Key_Down):
                return True
            if obj in self.ids:
                if enter or key in (Qt.Key_Tab, Qt.Key_Backtab):
                    if self.editing is None:
                        self._start_edit(obj)
                    self._submit_id()
                    return True
                if key == Qt.Key_Escape:
                    self._sync_ids()
                    self.setFocus()
                    return True
            if enter:
                self.setFocus()
                return True
            return False
        mods = event.modifiers() & ~Qt.KeypadModifier
        if mods == Qt.ControlModifier and key in (Qt.Key_Z, Qt.Key_S):
            if not event.isAutoRepeat():
                self.undo() if key == Qt.Key_Z else self.save()
        elif enter and mods in (Qt.NoModifier, Qt.ShiftModifier):
            if not event.isAutoRepeat():
                self.finish() if mods else self.confirm()
        elif mods == Qt.NoModifier and key in (Qt.Key_A, Qt.Key_Left):
            self.go_back()
        elif mods == Qt.NoModifier and key in (Qt.Key_D, Qt.Key_Right, Qt.Key_Space):
            if not event.isAutoRepeat():
                if self.entries:
                    if key != Qt.Key_Space:
                        self.confirm()
                elif key == Qt.Key_Space:
                    self.defer()
                elif self.split:
                    self.confirm()
                else:
                    self.finish()
        elif mods == Qt.NoModifier and key in (Qt.Key_W, Qt.Key_Up, Qt.Key_S, Qt.Key_Down):
            step = -1 if key in (Qt.Key_W, Qt.Key_Up) else 1
            if self.split:
                self.move_unit(step)
            else:
                self.move_candidate(step)
        else:
            return False
        return True

    def refresh(self):
        """Rebuild only the active tab's derived state after a navigation or edit."""
        r, u = self.review, self.ui
        u.clusterNumEdit.setText(f"{r.groups.count:,}")
        self._sync_ids()
        group = r.groups.members[r.split if self.split else r.main]
        removed = r.removed.issuperset(group)
        u.removeClusterMergeButton.setText("Cluster 1 removed" if removed else "Remove cluster 1")
        u.label_removed.setVisible(removed)
        if self.split:
            self.units = r.groups.rows(r.split)
            self.separated = False
            self.mask = np.zeros(len(self.units), bool)
            with QSignalBlocker(u.unitsToSplitEdit):
                u.unitsToSplitEdit.clear()
            self.can_split = False
            u.label_removed.setText("Removed" if removed else "")
            self.pair = [self.units[0], self.units[min(1, len(self.units) - 1)]]
            if self.entries:
                selected = self.entries[self.position].units
                self.pair[0] = selected[0]
                if len(selected) == 2:
                    self.pair[1] = selected[1]
                elif self.pair[0] == self.pair[1]:
                    self.pair[1] = self.units[0]
            self.draw()
        else:
            self.fill_table()
            # A saved ID may have fallen outside the current sort's top 20.
            index = self.row_number()
            if self.entries or (index >= 0 and self.eligible_candidate(self.candidates[index])):
                self.show_candidate(r.other)
            else:
                self.show_candidate(self.next_eligible())

    def draw(self):
        """Render the complete selected groups exactly once and show the requested pair."""
        key = (self.split, tuple(self.units), tuple(self.mask), self.separated)
        self.ui.allUnitsButton.setChecked(not self.separated)
        self.ui.selectUnitsButton.setChecked(self.separated)
        if key != self.plot_key:
            self.panels.render(self.data, self.units, self.split, self.mask, self.separated)
            self.plot_key = key
        self.panels.show_units(self.data, self.pair)
        self.status()

    def fill_table(self):
        """Keep the same ordered Candidate objects for keyboard and mouse input."""
        r, u = self.review, self.ui
        by_peth = u.checkBox_PETH_sort.isChecked()
        self.candidates = self.data.candidates(r.groups, r.main, by_peth)
        headers = ["Cluster ID", "Size", "Sim", "PETH", "Dist"]
        headers[3 if by_peth else 2] += " ↓"
        u.model.setHorizontalHeaderLabels(headers)
        u.model.setRowCount(0)
        for c in self.candidates:
            peth = f"{c.peth:.2f}" if np.isfinite(c.peth) else "—"
            values = [str(c.cid), str(c.size), f"{c.sim:.2f}", peth, f"{c.distance:.2f}"]
            items = [QStandardItem(value) for value in values]
            for item in items:
                item.setTextAlignment(Qt.AlignCenter)
                if c.conflict:
                    item.setBackground(QColor("#e8ebef"))
                    item.setForeground(QColor("#626e7b"))
                    item.setToolTip(f"Shares a session with cluster {r.main}. Cannot merge.")
            u.model.appendRow(items)
        u.model.setVerticalHeaderLabels([f"#{i + 1}" for i in range(len(self.candidates))])

    def sort_changed(self):
        """Reorder the same 20 slots while keeping an external lead selected."""
        if self.review and not self.split:
            self.fill_table()
            self.show_candidate(self.review.other if self.entries else self.next_eligible())

    def eligible_candidate(self, row):
        """Use the same eligibility rule for automatic advancement and resume."""
        r = self.review
        return not self.pending or (
            not row.conflict and r.pair_key(row.cid) not in r.progress.pairs
        )

    def next_eligible(self, start=0):
        """Pick a visible candidate, wrapping only in Pending first."""
        rows = self.candidates[start:]
        if self.pending:
            rows += self.candidates[: max(start - 1, 0)]
        return next((row.cid for row in rows if self.eligible_candidate(row)), None)

    def row_number(self):
        """Return the visible row or -1 for an explicitly opened off-list cluster."""
        return next((i for i, c in enumerate(self.candidates) if c.cid == self.review.other), -1)

    def show_candidate(self, cid, column=None):
        """Display the closest sessions or the exact pair behind a clicked score."""
        r, u = self.review, self.ui
        r.other = cid
        self._sync_ids()
        i = self.row_number()
        if i >= 0:
            u.tableView.selectRow(i)
            u.tableView.scrollTo(u.model.index(i, 0))
        else:
            u.tableView.setCurrentIndex(u.model.index(-1, -1))
            u.tableView.clearSelection()
        left = r.groups.rows(r.main)
        u.cluster1_size_label.setText(f"({len(left)})")
        blocked = cid is not None and (
            self.candidates[i].conflict
            if i >= 0
            else np.intersect1d(
                self.data.sessions[left], self.data.sessions[r.groups.rows(cid)]
            ).size
            > 0
        )
        self.can_merge = cid is not None and not blocked
        u.mergeButton.setToolTip("Clusters share a session." if blocked else "")
        # Clearing a local Qt style can leave the last highlight on the viewport.
        background, text = ("#cbd1d8", "#334155") if blocked else ("#cce7f3", "#103d53")
        style = f"QTableView {{selection-background-color: {background}; selection-color: {text};}}"
        if u.tableView.styleSheet() != style:
            u.tableView.setStyleSheet(style)
        if cid is None:
            self.units = left
            self.pair = [left[0], left[min(1, len(left) - 1)]]
            u.cluster2_size_label.clear()
        else:
            right = r.groups.rows(cid)
            self.units = np.concatenate((left, right))
            u.cluster2_size_label.setText(f"({len(right)})")
            if self.entries:
                self.pair = list(self.entries[self.position].units)
            else:
                self.pair = list(self.data.pair(left, right, column))
        self.mask = np.arange(len(self.units)) < len(left)
        self.separated = True
        self.draw()

    def candidate_row_changed(self, index, previous):
        """Keep the selected cluster in sync with row headers and keyboard navigation."""
        if index.isValid() and not self.entries:
            cid = self.candidates[index.row()].cid
            if cid != self.review.other:
                self.show_candidate(cid)

    def click_candidate(self, index):
        """Changing the example pair on the same row preserves plot modes and zoom."""
        if self.entries:
            return
        column = {2: "Sim", 3: "PETH"}.get(index.column())
        cid = self.candidates[index.row()].cid
        if cid != self.review.other:
            self.show_candidate(cid, column)
            return
        groups = self.review.groups
        self.pair = list(self.data.pair(groups.rows(self.review.main), groups.rows(cid), column))
        self.panels.show_units(self.data, self.pair)

    def move_unit(self, direction):
        """Step Unit1 in the displayed row order, keeping Unit2 and all plots intact."""
        index = int(np.searchsorted(self.units, self.pair[0])) + direction
        if 0 <= index < len(self.units):
            self.pick_curve(index, False)

    def move_candidate(self, direction):
        """Move by one visible row, including conflicts, without wrapping at either end."""
        if self.split or self.entries:
            return
        i = self.row_number()
        if i == -1:
            target = 0 if direction > 0 else len(self.candidates) - 1
        else:
            target = i + direction
        if 0 <= target < len(self.candidates):
            self.show_candidate(self.candidates[target].cid)

    def open_main(self, cid, *, remember=True):
        """Record the actual visit order by member set, independent of later ID changes."""
        r = self.review
        current = r.split if self.split else r.main
        if remember:
            self.history[self.split].append(r.groups.members[current])
        if self.split:
            r.split = cid
        else:
            r.main, r.other = cid, None
            r.merge_origin = None

    def go_back(self):
        """Return to the last intact group, even if it has since been confirmed."""
        if self.entries:
            self.move_external(-1)
            return
        r = self.review
        history = self.history[self.split]
        while history:
            group = history.pop()
            cid = int(r.groups.labels[group[0]])
            if r.groups.members[cid] != group or cid == (r.split if self.split else r.main):
                continue
            self.open_main(cid, remember=False)
            self.refresh()
            return

    def move_main(self, direction, *, manual=False):
        """Step by filtered ID on button clicks, or pick the next review target."""
        if self.entries:
            self.move_external(direction)
            return
        mode = self.ui.reviewMode.currentIndex()
        cid = self.review.find_main(self.split, direction, mode, self.skip, manual=manual)
        if cid is None:
            self.status()
            return
        self.open_main(cid)
        self.refresh()

    def defer(self):
        """Leave the active cluster unconfirmed for the second pass."""
        if self.queue_empty:
            return
        r = self.review
        group = r.groups.members[r.split if self.split else r.main]
        r.progress.defer(self.split, group)
        self.move_main(1)

    def status(self):
        """Show progress for the active tab or the independently confirmed external list."""
        r, u = self.review, self.ui
        if r is None:
            return
        p = r.progress
        group = r.groups.members[r.split if self.split else r.main]
        done_set, local, deferred = p.states(self.split)
        if self.entries:
            entry = self.entries[self.position]
            text = "Reviewed" if r.external_done(entry) else "Pending"
            text = f"Entry {self.position + 1} · {text}"
            if entry.reason:
                text += " · " + entry.reason
            button = "Confirm entry"
        else:
            if group in deferred:
                text = "Deferred"
            elif group in done_set:
                text = "Confirmed" if self.split else "Finished"
            else:
                text = "Recheck" if group in local else "Pending"
            button = "Confirm cluster" if self.split else "Confirm pair"
            if not self.split:
                if r.other is None:
                    text += " · No pair"
                elif r.pair_key(r.other) in p.pairs:
                    text += " · Pair done"
                else:
                    text += " · Pair open"
        later = 0
        if self.entries:
            done, total = self.external_completed, len(self.entries)
            scope = "external entries"
        else:
            done, total, later = r.counts(self.split, self.skip)
            scope = "clusters" if self.split else "main clusters"
        self.queue_empty = (
            not self.entries and u.reviewMode.currentIndex() == Browse.DEFERRED and not later
        )
        if self.queue_empty:
            text = "No deferred clusters"
        hint = f"{done:,} of {total:,} {scope} completed"
        if not self.entries:
            hint += f" · {later:,} deferred · Space to defer"
        u.reviewProgress.set_counts(done, total, later)
        u.reviewCount.setText(f"{done:,} / {total:,}" + (f" · {later:,} deferred" if later else ""))
        u.reviewProgress.setToolTip(hint)
        u.reviewCount.setToolTip(hint)
        u.reviewStatus.setToolTip(text)
        u.reviewStatus.setText(text)
        edit = r.undo_state
        if self.entries:
            can_undo = edit and self.last_external_edit == self.entries[self.position].key
        else:
            can_undo = edit and edit[0] == ("split" if self.split else "merge")
        active = not self.queue_empty
        can_remove = active and not r.removed.issuperset(group)
        u.removeButton.setEnabled(can_remove)
        u.removeClusterMergeButton.setEnabled(can_remove)
        u.restoreButton.setEnabled(active and not r.removed.isdisjoint(group))
        u.splitButton.setEnabled(active and self.split and self.can_split)
        u.mergeButton.setEnabled(active and not self.split and self.can_merge)
        u.undoButton.setEnabled(active and bool(can_undo))
        u.confirmButton.setText(button)
        u.confirmButton.setEnabled(
            active and (bool(self.entries) or self.split or r.other is not None)
        )

    def confirm(self):
        """Record one explicit decision and advance without executing an edit."""
        if not self.ui.confirmButton.isEnabled():
            return
        r = self.review
        if self.entries:
            r.confirm_external(self.entries[self.position])
            self.update_external_menu()
            self.move_external(1, confirming=True)
        elif self.split:
            r.confirm_split()
            self.move_main(1)
            return
        elif r.other is not None:
            r.confirm_pair()
            target = self.next_eligible(self.row_number() + 1)
            if target is not None:
                self.show_candidate(target)
        self.status()

    def finish(self):
        """Finish only the current main cluster, leaving unseen pairs untouched."""
        if self.split or self.entries or self.queue_empty:
            return
        self.review.finish(self.candidates)
        self.move_main(1)

    def pick_cell(self, x, y):
        """Matrix columns select Unit1, rows select Unit2. A Split diagonal toggles a row."""
        if max(x, y) >= len(self.units):
            return
        if x != y:
            self.pair = [self.units[x], self.units[y]]
            self.panels.show_units(self.data, self.pair)
        elif self.split:
            self.mask[x] = not self.mask[x]
            self.ui.unitsToSplitEdit.setText(", ".join(map(str, self.units[self.mask])))

    def pick_curve(self, index, right):
        """Assign a curve or Location dot to one side, preserving the other view."""
        self.pair[int(right)] = self.units[index]
        self.panels.show_units(self.data, self.pair)

    def selected_units(self):
        """Allow the original manual comma-separated row input as well as clicks."""
        parts = self.ui.unitsToSplitEdit.text().strip()
        return [int(part) for part in parts.split(",")] if parts else []

    def selection_changed(self):
        """Map typed original row numbers to the plotted order during a split."""
        if not self.split:
            return
        try:
            selected = self.selected_units()
        except ValueError:
            self.can_split = False
            self.ui.splitButton.setEnabled(False)
            return
        self.mask = np.isin(self.units, selected)
        self.can_split = bool(0 < self.mask.sum() == len(selected) < len(self.units))
        self.ui.splitButton.setEnabled(not self.queue_empty and self.can_split)
        self.panels.selection(self.mask)
        self.plot_key = None
        if self.separated:
            self.panels.recolor(self.mask)

    def set_colors(self, separated):
        """Switch between combined and separated colors without resetting the axes."""
        self.separated = separated
        self.plot_key = None
        self.panels.recolor(self.mask if separated else np.zeros(len(self.units), bool))

    def _edit(self, action):
        if self.queue_empty:
            return
        try:
            action()
        except ValueError as exc:
            QMessageBox.warning(self, "Curation", str(exc))
            return
        self.update_external_menu()
        if self.entries:
            self.last_external_edit = self.entries[self.position].key
            self.open_entry(self.position)
        else:
            self.last_external_edit = None
            self.refresh()

    def split_cluster(self):
        """Split the selected original rows and keep the remainder in view."""
        self._edit(lambda: self.review.split_units(self.selected_units()))

    def merge_cluster(self):
        """Apply a merge to both complete clusters, regardless of the displayed pair."""
        self._edit(self.review.merge)

    def undo(self):
        """Undo one grouping change in its own tab or on the same external lead."""
        kind = "split" if self.split else "merge"
        # An external split can automatically move the same entry into Merge.
        if self.entries and self.last_external_edit != self.entries[self.position].key:
            QMessageBox.information(self, "Curation", "No edit to undo for this entry.")
            return
        if self.entries and self.review.undo_state:
            kind = self.review.undo_state[0]
        self._edit(lambda: self.review.undo(kind))

    def remove_cluster(self, restore=False):
        """Keep row-index removal separate from cluster membership."""
        if self.queue_empty:
            return
        r = self.review
        group = r.groups.members[r.split if self.split else r.main]
        action = "Restore" if restore else "Remove"
        if restore and r.removed.isdisjoint(group):
            QMessageBox.information(self, action, "No removed units in this cluster.")
            return
        if (
            QMessageBox.question(
                self,
                action,
                f"{action} this cluster?",
                QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
            )
            != QMessageBox.Yes
        ):
            return
        if restore:
            r.removed.difference_update(group)
        else:
            r.removed.update(group)
        available = self.update_external_menu()
        if self.entries:
            self.entries = available
            if self.entries:
                self.open_entry(min(self.position, len(self.entries) - 1))
            else:
                self.exit_external()
        else:
            self.refresh()

    def available_entries(self):
        """Hide removed units without losing their entries if they are restored."""
        if not self.review.removed:
            return self.external_list
        return [e for e in self.external_list if self.review.removed.isdisjoint(e.units)]

    def update_external_menu(self):
        """Recount after edits and confirmations, avoiding a list scan on each page turn."""
        menu = self.ui.reviewMode
        rows = self.available_entries()
        self.external_completed = sum(self.review.external_done(e) for e in rows)
        if rows:
            label = f"External review ({self.external_completed}/{len(rows)})"
            if menu.count() == Browse.EXTERNAL:
                menu.addItem(label)
            elif menu.itemText(Browse.EXTERNAL) != label:
                menu.setItemText(Browse.EXTERNAL, label)
        elif menu.count() > Browse.EXTERNAL:
            # Removing the active row must not select a different review mode implicitly.
            with QSignalBlocker(menu):
                menu.removeItem(Browse.EXTERNAL)
        return rows

    def load_external(self, path, *, activate=True):
        """Discover a local list without switching modes, or open an explicit CSV now."""
        try:
            entries, skipped = self.review.import_entries(path, include_removed=True)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "External review", str(exc))
            return
        if skipped or not entries:
            details = "\n".join(skipped[:10]) or "The CSV contains no entries."
            QMessageBox.information(self, f"External review · {len(skipped)} skipped", details)
        if not entries:
            return
        if self.entries:
            self.exit_external()
        self.external_list = entries
        available = self.update_external_menu()
        if activate and available:
            self.ui.reviewMode.setCurrentIndex(Browse.EXTERNAL)
        elif activate:
            QMessageBox.information(self, "External review", "All entries involve removed units.")

    def enter_external(self):
        """Remember the ordinary browser positions by unit before opening the first pending row."""
        r = self.review
        self.return_split = self.split
        self.return_origin = r.merge_origin
        self.return_units = (
            r.groups.members[r.split][0],
            r.groups.members[r.main][0],
            r.groups.members[r.other][0] if r.other else None,
        )
        self.entries = self.available_entries()
        self.set_external_controls(True)
        start = next((i for i, entry in enumerate(self.entries) if not r.external_done(entry)), 0)
        self.open_entry(start)

    def set_external_controls(self, active):
        """Keep the CSV in control of the target while inspecting an external lead."""
        u = self.ui
        for widget in (*self.ids, u.tableView, u.checkBox, u.checkBox_2):
            widget.setEnabled(not active)
        u.tabWidget.tabBar().setEnabled(not active)
        u.reviewMode.setToolTip(
            "Right / D / Enter: confirm and advance · Left / A: back"
            if active
            else "Right / D: confirm and advance · Left / A: back · Space: defer"
        )
        u.nextButton.setToolTip(
            "Browse without confirming. Press →, D or Enter to confirm this entry."
            if active
            else "Browse without confirming. Press → or D to confirm the cluster and advance."
        )

    def _tab(self, split):
        index = 1 if split else 2
        with QSignalBlocker(self.ui.tabWidget):
            self.ui.tabWidget.setCurrentIndex(index)
        self.change_tab(index)

    def open_entry(self, position):
        """Re-resolve the specified rows after every edit, including split then merge."""
        self.position = position
        r = self.review
        units = self.entries[position].units
        ids = r.groups.labels[list(units)].tolist()
        same = ids[0] == ids[-1]
        if same:
            r.split = ids[0]
        else:
            r.main, r.other = ids
        self._tab(same)

    def move_external(self, direction, confirming=False):
        """Browse in file order or advance to the next unresolved lead on confirmation."""
        n = len(self.entries)
        if confirming:
            for offset in range(1, n):
                i = (self.position + offset) % n
                if not self.review.external_done(self.entries[i]):
                    self.open_entry(i)
                    break
        elif 0 <= self.position + direction < n:
            self.open_entry(self.position + direction)

    def ordinary_positions(self):
        """Resolve saved ordinary positions against the latest DANT numbering."""
        a, b, c = self.return_units
        labels = self.review.groups.labels
        split, main = map(int, labels[[a, b]])
        other = int(labels[c]) if c is not None else None
        return split, main, None if other == main else other

    def exit_external(self):
        """Return to normal browsing without entering an external confirmation."""
        with QSignalBlocker(self.ui.reviewMode):
            self.ui.reviewMode.setCurrentIndex(self.normal_mode)
        self.entries = []
        self.set_external_controls(False)
        r = self.review
        r.split, r.main, r.other = self.ordinary_positions()
        r.merge_origin = self.return_origin
        self._tab(self.return_split)

    def save(self):
        """Write curated labels, removal list, browser positions and review state."""
        try:
            positions = self.ordinary_positions() if self.entries else None
            self.review.save(positions=positions)
        except OSError as exc:
            QMessageBox.critical(self, "Could not save", str(exc))
            return False
        return True

    def closeEvent(self, event):
        """Keep the window open if saving fails or the reviewer cancels."""
        if self.review is None:
            event.accept()
            return
        reply = QMessageBox.question(
            self,
            "Save data",
            "Save changes before closing?",
            QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
            QMessageBox.Yes,
        )
        if reply == QMessageBox.No or (reply == QMessageBox.Yes and self.save()):
            event.accept()
        else:
            event.ignore()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    widget = MyApp()
    widget.resize(850, 125)
    widget.show()
    sys.exit(app.exec())
