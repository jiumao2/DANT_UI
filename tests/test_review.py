"""Regression cases for the curation formats, review state and Qt navigation."""

import csv
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, QSettings, Qt
from PySide6.QtGui import QKeyEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from convert_waveforms import convert
from curation_data import Dataset, Peth
from myapp import MyApp
from panels import nearest_curve
from review import Browse, Groups, Progress, Review


def fixture(root):
    """Build short, deterministic tracks, including a session collision and missing PETH."""
    path = root / "DANT_Curation"
    path.mkdir()
    rng = np.random.default_rng(7)
    n = 27
    (path / "Meta.csv").write_text("Animal,NumUnits,NumSessions\nTest,27,26\n", encoding="utf-8")
    sessions = np.arange(1, n + 1)
    sessions[4:] -= 1
    (path / "session_names.csv").write_text(
        "SessionNames\n" + "".join(f"S{s}\n" for s in sessions), encoding="utf-8"
    )
    peth = rng.normal(size=(n, 1000, 3))
    peth[1, :, :2] = np.nan
    sim = rng.normal(size=(n, n))
    sim = sim + sim.T
    np.fill_diagonal(sim, np.nan)
    labels = np.r_[np.ones(3), np.arange(2, n - 1)]
    inputs = {
        "session_index": sessions,
        "Channels": np.arange(n),
        "NumInChannels": np.ones(n),
        "locations": rng.normal(size=(n, 2)),
        "channel_locations": rng.normal(size=(16, 2)),
        "ACG": rng.normal(size=(n, 601)),
        "peth": peth,
        "SimilarityMatrix": sim,
        "sort_index": np.arange(1, n + 1),
        "IdxClustersRaw": labels[:, None],
    }
    for name, array in inputs.items():
        np.save(path / name, np.asfortranarray(array))
    wave = rng.normal(size=(n, 16, 64, 2))
    np.save(path / "legacy.npy", np.asfortranarray(wave))
    convert(path / "legacy.npy", path / "waveforms_corrected.npy")
    return Dataset(root)


class StateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = fixture(self.root)
        self.r = Review(self.data)

    def tearDown(self):
        del self.r, self.data

    def saved_files(self):
        """Read the small review outputs without copying any waveform or matrix data."""
        folder = self.data.path
        names = ("IdxClusters.npy", "RemovedUnits.npy", "curation_app.csv", "review_progress.json")
        return {name: (folder / name).read_bytes() for name in names if (folder / name).exists()}

    def test_converter_preserves_all_axes(self):
        d = self.data
        original = np.load(d.path / "legacy.npy")
        self.assertTrue(d.wave.flags.f_contiguous)
        self.assertEqual(d.wave.dtype, np.float32)
        np.testing.assert_array_equal(d.wave, np.moveaxis(original, 0, -1).astype("f4"))
        with self.assertRaises(FileExistsError):
            convert(d.path / "legacy.npy", d.path / "waveforms_corrected.npy")
        np.save(self.root / "single.npy", original[:, :, :, 0])
        convert(self.root / "single.npy", self.root / "out.npy")
        np.testing.assert_array_equal(np.load(self.root / "out.npy"), d.wave[:, :, 0, :])

    def test_scores_and_display_pair(self):
        d = self.data
        raw = d.peth.values
        rows = np.arange(len(raw))
        expected = np.corrcoef(raw.reshape(len(raw), -1))
        reward = np.corrcoef(raw[:, :, 2])
        expected[1] = reward[1]
        expected[:, 1] = reward[:, 1]
        with np.errstate(divide="ignore"):
            expected = np.minimum(np.arctanh(expected.astype("f4")), 6)
        np.testing.assert_allclose(d.peth.scores(rows, rows), expected, atol=1e-6)
        np.testing.assert_allclose(d.peth.scores(rows[:3]), expected[:3], atol=1e-6)
        groups = self.r.groups
        for by_peth in [False, True]:
            candidates = d.candidates(groups, 1, by_peth)
            self.assertEqual(len(candidates), 20)
            scores = expected if by_peth else d.sim
            top = np.argsort(np.nanmax(scores[:3, 3:], axis=0))[::-1][:20] + 2
            self.assertEqual([row.cid for row in candidates], top.tolist())
            for row in candidates:
                left, right = groups.rows(1), groups.rows(row.cid)
                a, b = d.pair(left, right, "PETH" if by_peth else "Sim")
                self.assertAlmostEqual(scores[a, b], row.peth if by_peth else row.sim, places=5)

    def test_rank_ties_and_old_resume(self):
        g = Groups(np.array([8, 2, 2, 8]), np.arange(4))
        self.assertEqual(g.members, {1: (0, 3), 2: (1, 2)})
        path = self.data.path
        np.save(path / "IdxClusters.npy", 26 - self.r.groups.labels)
        (path / "curation_app.csv").write_text(
            ",split_cluster_id,merge_cluster_id1,merge_cluster_id2\n0,25,24,23\n"
        )
        loaded = Review(Dataset(self.root))
        self.assertEqual((loaded.split, loaded.main, loaded.other), (1, 2, 3))
        self.assertFalse(loaded.progress.splits)

    def test_unit_order_mismatch_blocks_saved_grouping_and_removal(self):
        r = self.r
        r.split_units([0])
        r.removed.add(0)
        r.save()
        folder = self.data.path
        original = self.saved_files()
        channels = self.data.channels.copy()
        channels[[0, 10]] = channels[[10, 0]]
        np.save(folder / "Channels.npy", channels)
        with self.assertRaisesRegex(ValueError, "UnitName"):
            Review(Dataset(self.root))
        self.assertEqual(self.saved_files(), original)

    def test_failed_save_restores_all_files_and_removes_new_ones(self):
        r, folder = self.r, self.data.path
        original_replace = Path.replace

        def fail_on_progress(source, target):
            if target == folder / "review_progress.json":
                raise PermissionError("Progress locked")
            return original_replace(source, target)

        for existing in (False, True):
            with self.subTest(existing=existing):
                before = self.saved_files()
                r.removed.add(0 if existing else 3)
                r.split_units([0])
                with (
                    patch.object(Path, "replace", fail_on_progress),
                    self.assertRaisesRegex(PermissionError, "Progress locked"),
                ):
                    r.save()
                r.undo("split")
                self.assertEqual(self.saved_files(), before)
                self.assertFalse(list(folder.glob(".review-*")))
                r.save()
                self.assertEqual(Review(Dataset(self.root)).removed, r.removed)

    def test_staging_failure_preserves_saved_files(self):
        r, folder = self.r, self.data.path
        r.save()
        before = self.saved_files()
        r.split_units([1])
        r.removed.add(0)
        with (
            patch.object(Path, "write_text", side_effect=OSError("Disk full")),
            self.assertRaisesRegex(OSError, "Disk full"),
        ):
            r.save()
        self.assertEqual(self.saved_files(), before)
        self.assertFalse(list(folder.glob(".review-*")))

    def test_rollback_failure_keeps_recoverable_original(self):
        r, folder = self.r, self.data.path
        r.save()
        original = self.saved_files()["IdxClusters.npy"]
        r.split_units([1])
        replace = Path.replace

        def locked(source, target):
            if target.name == "review_progress.json" or (
                source.parent.name == "previous" and target.name == "IdxClusters.npy"
            ):
                raise PermissionError("Locked")
            return replace(source, target)

        with (
            patch.object(Path, "replace", locked),
            self.assertRaisesRegex(OSError, r"Could not restore IdxClusters.npy.*\.review-"),
        ):
            r.save()
        backup = next(folder.glob(".review-*/previous/IdxClusters.npy"))
        self.assertEqual(backup.read_bytes(), original)

    def test_invalid_peth_never_outranks_negative_correlations(self):
        d, groups = self.data, self.r.groups
        values = np.zeros_like(d.peth.values)
        x = np.linspace(-1, 1, values.shape[1])[:, None]
        values[0] = np.nan
        values[1] = x
        values[3] = -x
        values[4] = -x + x**2
        d.peth = Peth(values)
        a = groups.rows(1)
        scores = d.peth.scores(a)
        self.assertTrue(np.isnan(scores[[0, 2]]).all())
        self.assertEqual(scores[1, 3], -6)
        self.assertLess(scores[1, 4], 0)
        self.assertEqual(d.pair(a, groups.rows(3), "PETH"), (1, 4))
        ranked = d.candidates(groups, 1, True)
        self.assertEqual([c.cid for c in ranked], [3, 2])
        self.assertAlmostEqual(ranked[0].peth, scores[1, 4])
        self.assertEqual(len(d.candidates(groups, 1, False)), 20)

    def test_reload_after_direct_group_edit(self):
        r = self.r
        candidates = self.data.candidates(r.groups, r.main, False)
        r.confirm_split()
        r.split = r.other = candidates[0].cid
        r.confirm_split()
        r.confirm_pair()
        r.finish(candidates)
        r.save()

        # Change two candidates in the saved grouping without touching the raw export.
        path = self.data.path / "IdxClusters.npy"
        labels = np.load(path)
        labels[labels == r.other] = candidates[1].cid
        np.save(path, labels)
        restored = Review(Dataset(self.root))
        self.assertEqual(restored.groups.count, r.groups.count - 1)
        self.assertEqual(restored.progress.splits, {r.groups.members[1]})
        self.assertFalse(restored.progress.pairs)
        self.assertEqual(set(restored.progress.finished), {r.groups.members[1]})
        self.assertFalse(restored.progress.local_merge)

    def test_merge_keeps_unaffected_mains_and_pairs(self):
        r = self.r
        old = r.groups
        candidates = self.data.candidates(old, 1, False)
        r.finish(candidates)
        r.other = candidates[0].cid
        r.confirm_pair()
        r.other = candidates[1].cid
        r.confirm_pair()
        retained = r.pair_key(r.other)
        r.main = candidates[0].cid
        r.other = next(row.cid for row in candidates[2:] if row.cid > 3)
        r.finish(self.data.candidates(old, r.main, False))
        r.merge()
        self.assertEqual(set(r.progress.finished), {old.members[1]})
        self.assertEqual(r.progress.pairs, {retained})
        self.assertEqual(r.progress.local_merge, {r.groups.members[r.main]})
        r.save()
        self.assertEqual(Review(Dataset(self.root)).progress, r.progress)
        r.undo("merge")
        self.assertEqual(len(r.progress.finished), 2)
        self.assertEqual(len(r.progress.pairs), 2)

    def test_merge_continues_from_original_position_then_wraps(self):
        for main, other, expected in ((10, 22, 11), (20, 4, 21), (25, 4, 1)):
            with self.subTest(main=main, other=other):
                r = Review(self.data)
                old = r.groups
                r.main, r.other = main, other
                r.progress.local_merge.add(old.members[19])
                r.merge()
                self.assertNotEqual(r.main, main)
                r.finish(self.data.candidates(r.groups, r.main, False))
                target = r.find_main(False, 1, Browse.PENDING, True)
                self.assertEqual(r.groups.members[target], old.members[expected])

    def test_consecutive_merges_skip_ineligible_groups_even_after_undo(self):
        r = self.r
        old = r.groups
        r.main = 11
        r.finish(self.data.candidates(old, 11, False))
        r.progress.defer(False, old.members[12])
        r.removed.update(old.members[13])
        r.main, r.other = 10, 22
        r.merge()
        r.other = int(r.groups.labels[old.members[4][0]])
        r.merge()
        for undo in (False, True):
            if undo:
                r.undo("merge")
            target = r.find_main(False, 1, Browse.PENDING, True)
            self.assertEqual(r.groups.members[target], old.members[14])

    def test_split_merge_undo_and_resume(self):
        r = self.r
        r.split = 8
        r.confirm_split()
        r.split = 1
        r.confirm_split()
        r.split_units([0])
        self.assertEqual(r.split, 2)
        self.assertNotIn((0, 1, 2), r.progress.splits)
        r.confirm_split()
        r.main, r.other = 3, 1
        r.confirm_pair()
        r.finish(self.data.candidates(r.groups, r.main, False))
        self.assertEqual(len(r.progress.pairs), 1)
        r.merge()
        self.assertEqual(r.groups.members[r.main], (0, 3))
        self.assertIn((1, 2), r.progress.splits)
        self.assertFalse(r.progress.finished)
        with self.assertRaises(ValueError):
            r.undo("split")
        r.undo("merge")
        self.assertEqual(r.groups.members[1], (0,))
        self.assertEqual(len(r.progress.finished), 1)
        self.assertEqual(r.find_main(True, 1, Browse.PENDING, False), 1)
        r.removed.add(2)
        r.save()
        restored = Review(Dataset(self.root))
        self.assertEqual(restored.progress, r.progress)
        self.assertEqual(restored.removed, {2})
        self.assertEqual(restored.groups.members, r.groups.members)
        self.assertEqual((restored.split, restored.main, restored.other), (2, 3, 1))
        restored.main, restored.other = 3, 4
        with self.assertRaisesRegex(ValueError, "same session"):
            restored.merge()

    def test_deferral_survives_save_renumbering_and_undo(self):
        r = self.r
        progress = r.progress
        old = progress.to_dict()
        del old["deferred_split"], old["deferred_merge"]
        self.assertEqual(Progress.from_dict(old), progress)
        whole, other = r.groups.members[1], r.groups.members[7]
        r.confirm_split()
        progress.defer(True, whole)
        progress.defer(False, whole)
        progress.defer(True, other)
        self.assertEqual(r.counts(True, True), (0, 1, 1))
        self.assertEqual(r.counts(False, True), (0, 25, 1))
        r.save()
        self.assertEqual(Review(Dataset(self.root)).progress, progress)
        r.split_units([0])
        self.assertEqual(progress.deferred_split, {other})
        self.assertFalse(progress.deferred_merge)
        self.assertEqual(progress.local_split, {(0,), (1, 2)})
        target = r.find_main(True, 1, Browse.DEFERRED, False)
        self.assertEqual(r.groups.members[target], other)
        r.split = target
        r.confirm_split()
        progress.defer(False, other)
        r.undo("split")
        self.assertEqual(r.progress.deferred_split, {whole})
        self.assertEqual(r.progress.splits, {other})
        self.assertEqual(r.progress.deferred_merge, {whole, other})

    def test_external_pair_tracks_only_relation(self):
        path = self.root / "external.csv"
        names = self.data.names
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerows(
                [
                    ["UnitName1", "UnitName2"],
                    [names[0], names[1]],
                    [names[1], ""],
                    ["unknown", ""],
                    [names[4], ""],
                ]
            )
        r = self.r
        r.removed = {4}
        entries, skipped = r.import_entries(path)
        self.assertEqual(len(skipped), 2)
        pair, single = entries
        r.confirm_external(pair)
        r.split_units([0])
        self.assertFalse(r.external_done(pair))
        r.confirm_external(pair)
        r.confirm_external(single)
        r.main, r.other = 3, 1
        r.merge()
        self.assertTrue(r.external_done(pair))
        self.assertTrue(r.external_done(single))
        r.main, r.other = 1, 2
        r.merge()
        self.assertFalse(r.external_done(pair))
        self.assertFalse(r.external_done(single))


class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        fixture(Path(tmp.name))
        self.w = MyApp()
        self.w.resize(1600, 960)
        self.w.show()
        self.u = self.w.ui
        self.u.folderEdit.setText(tmp.name)
        self.w.load_data()
        self.app.processEvents()

    def tearDown(self):
        self.app.removeEventFilter(self.w)
        self.w.hide()
        self.w.deleteLater()
        self.app.sendPostedEvents(None, QEvent.DeferredDelete)
        del self.u, self.w

    def test_selector_starts_blank_and_keeps_last_folder_on_cancel(self):
        window = MyApp()
        self.addCleanup(window.deleteLater)
        self.addCleanup(self.app.removeEventFilter, window)
        ini = str(self.w.data.root / "settings.ini")
        window.settings = QSettings(ini, QSettings.IniFormat)
        self.assertEqual(window.ui.folderEdit.text(), "")
        self.assertFalse(window.ui.LoadDataButton.isEnabled())
        chosen = str(self.w.data.root)
        with patch("myapp.QFileDialog.getExistingDirectory", side_effect=[chosen, ""]) as dialog:
            window.select_folder()
            self.assertTrue(window.ui.LoadDataButton.isEnabled())
            window.ui.folderEdit.clear()
            window.settings.sync()
            window.settings = QSettings(ini, QSettings.IniFormat)
            window.select_folder()
            self.assertEqual(dialog.call_args.args[-1], chosen)
            self.assertEqual(window.ui.folderEdit.text(), "")
            self.assertEqual(window.settings.value("lastFolder"), chosen)

    def test_unit_navigation_is_local_and_never_confirms(self):
        w, u = self.w, self.u
        w.pick_cell(0, 2)
        w.pick_cell(1, 1)
        w.set_colors(True)
        u.clusterEdit.setFocus()
        for key in (Qt.Key_Down, Qt.Key_Up):
            QTest.keyClick(u.clusterEdit, key)
            self.assertEqual(w.pair, [0, 2])
        QTest.keyClick(u.clusterEdit, Qt.Key_Return)
        with patch.object(w.panels, "render") as render:
            for key, expected in (
                (Qt.Key_Up, 0),
                (Qt.Key_Down, 1),
                (Qt.Key_S, 2),
                (Qt.Key_Down, 2),
                (Qt.Key_W, 1),
            ):
                QTest.keyClick(w, key)
                self.assertEqual(w.pair, [expected, 2])
                self.assertEqual(u.unit1Edit.text(), str(expected))
            render.assert_not_called()
        self.assertEqual(u.unitsToSplitEdit.text(), "1")
        self.assertTrue(w.separated)
        self.assertFalse(w.review.progress.splits)

    def test_right_confirms_left_retraces_and_space_defers(self):
        w, u, r = self.w, self.u, self.w.review
        self.assertEqual(u.reviewMode.currentIndex(), Browse.PENDING)
        u.checkBox.setChecked(False)
        u.nextButton.click()
        self.assertFalse(r.progress.splits)
        QTest.keyClick(w, Qt.Key_Right)
        self.assertEqual(r.progress.splits, {r.groups.members[2]})
        for key in (Qt.Key_Right, Qt.Key_D, Qt.Key_Space):
            event = QKeyEvent(QEvent.KeyPress, key, Qt.NoModifier, "", True, 2)
            self.app.sendEvent(w, event)
        self.assertEqual(r.split, 3)
        QTest.keyClick(w, Qt.Key_Space)
        self.assertEqual(r.split, 4)
        self.assertEqual(u.reviewProgress.deferred, 1)
        self.assertEqual(u.reviewProgress.value(), 1)
        QTest.keyClick(w, Qt.Key_Left)
        self.assertEqual(r.split, 3)
        QTest.keyClick(w, Qt.Key_A)
        self.assertEqual(r.split, 2)
        QTest.keyClick(w, Qt.Key_D)
        self.assertEqual(r.split, 4)
        u.reviewMode.setCurrentIndex(Browse.DEFERRED)
        self.assertEqual(r.split, 3)
        QTest.keyClick(w, Qt.Key_Right)
        self.assertEqual(u.reviewCount.text(), "2 / 25")
        self.assertFalse(u.confirmButton.isEnabled())
        u.reviewMode.setCurrentIndex(Browse.BY_ID)
        QTest.keyClick(w, Qt.Key_Space)
        self.assertEqual(r.progress.deferred_split, {r.groups.members[3]})
        self.assertEqual(r.counts(True, False), (1, 25, 1))

    def test_browsing_past_rechecks_in_both_directions(self):
        w, u, r = self.w, self.u, self.w.review
        u.checkBox.setChecked(False)
        for tab, field in ((1, "split"), (2, "main")):
            u.tabWidget.setCurrentIndex(tab)
            done, local, deferred = r.progress.states(w.split)
            local.add(r.groups.members[4])
            deferred.add(r.groups.members[3])
            for button, sequence in (
                (u.nextButton, (2, 4, 5, 6)),
                (u.previousButton, (5, 4, 2, 1)),
            ):
                for target in sequence:
                    button.click()
                    self.assertEqual(getattr(r, field), target)
            self.assertFalse(done)
            self.assertEqual(local, {r.groups.members[4]})
            self.assertEqual(deferred, {r.groups.members[3]})
            QTest.keyClick(w, Qt.Key_Right)
            self.assertEqual(getattr(r, field), 4 if w.split else 2)
            self.assertEqual(u.reviewProgress.value(), 1)

    def test_merge_next_only_browses_and_right_confirms_without_a_candidate(self):
        w, u, r = self.w, self.u, self.w.review
        self.assertFalse(hasattr(u, "externalButton"))
        self.assertFalse(hasattr(u, "finishButton"))
        u.tabWidget.setCurrentIndex(2)
        u.nextButton.click()
        self.assertEqual(r.main, 2)
        self.assertEqual(r.progress, Progress())
        self.assertEqual(u.reviewProgress.value(), 0)
        w.show_candidate(None)
        self.assertFalse(u.confirmButton.isEnabled())
        QTest.keyClick(w, Qt.Key_Right)
        self.assertEqual(r.main, 3)
        self.assertEqual(u.reviewProgress.value(), 1)
        self.assertIn(r.groups.members[2], r.progress.finished)
        self.assertFalse(r.progress.pairs)
        u.reviewMode.setCurrentIndex(Browse.DEFERRED)
        QTest.keyClick(w, Qt.Key_Right)
        self.assertEqual(u.reviewProgress.value(), 1)

    def test_rank_click_page_down_and_merge_use_the_highlighted_cluster(self):
        w, u, r = self.w, self.u, self.w.review
        u.tabWidget.setCurrentIndex(2)
        self.app.processEvents()
        table = u.tableView
        header = table.verticalHeader()
        pos = QPoint(header.width() // 2, header.sectionViewportPosition(2) + 5)
        QTest.mouseClick(header.viewport(), Qt.LeftButton, pos=pos)
        self.assertEqual(table.currentIndex().row(), 2)
        self.assertEqual(r.other, w.candidates[2].cid)
        QTest.keyClick(table, Qt.Key_PageDown)
        row = table.selectionModel().selectedRows()[0].row()
        self.assertGreater(row, 2)
        target = w.candidates[row].cid
        self.assertEqual(r.other, target)
        self.assertEqual(u.clusterMergeEdit_2.text(), str(target))
        members = r.groups.members[r.main] + r.groups.members[target]
        self.assertEqual(set(w.units), set(members))
        u.mergeButton.click()
        self.assertEqual(set(r.groups.members[r.main]), set(members))

    def test_resume_uses_current_sort_and_skips_confirmed_candidates(self):
        w, u, r = self.w, self.u, self.w.review
        dant = w.data.candidates(r.groups, r.main, False)
        peth = w.data.candidates(r.groups, r.main, True)
        for candidate in peth:
            r.other = candidate.cid
            r.confirm_pair()
        r.other = next(c.cid for c in peth if c.cid not in {v.cid for v in dant})
        expected = next(c.cid for c in dant if r.pair_key(c.cid) not in r.progress.pairs)
        r.save()
        w.load_data()
        u.tabWidget.setCurrentIndex(2)
        self.assertEqual(w.review.other, expected)
        self.assertEqual(u.tableView.currentIndex().row(), w.row_number())
        self.assertGreaterEqual(w.row_number(), 0)

    def test_no_valid_peth_keeps_dant_candidates_available(self):
        w, u, r = self.w, self.u, self.w.review
        w.data.peth = Peth(np.zeros_like(w.data.peth.values))
        u.tabWidget.setCurrentIndex(2)
        self.assertEqual(u.model.item(0, 3).text(), "—")
        u.checkBox_PETH_sort.setChecked(True)
        self.assertEqual(u.model.rowCount(), 0)
        self.assertIsNone(r.other)
        self.assertFalse(u.mergeButton.isEnabled())
        self.assertFalse(u.confirmButton.isEnabled())
        u.checkBox_PETH_sort.setChecked(False)
        self.assertEqual(u.model.rowCount(), 20)
        self.assertEqual(w.row_number(), 0)
        self.assertTrue(u.mergeButton.isEnabled())

    def test_empty_deferred_queue_blocks_edits_and_shortcuts(self):
        w, u, r = self.w, self.u, self.w.review
        r.progress.defer(True, r.groups.members[1])
        r.progress.defer(False, r.groups.members[1])
        u.reviewMode.setCurrentIndex(Browse.DEFERRED)
        for tab in (1, 2):
            u.tabWidget.setCurrentIndex(tab)
            QTest.keyClick(w, Qt.Key_Right)
            self.assertTrue(w.queue_empty)
            if w.split:
                w.pick_cell(0, 0)
                buttons = (u.splitButton, u.removeButton, u.restoreButton)
            else:
                w.show_candidate(w.candidates[2].cid)
                buttons = (u.mergeButton, u.removeClusterMergeButton)
            for button in buttons:
                self.assertFalse(button.isEnabled())
            QTest.keyClick(w, Qt.Key_Space)
            self.assertTrue(w.queue_empty)
            self.assertEqual(r.counts(w.split, True)[0], 1)
            u.reviewMode.setCurrentIndex(Browse.BY_ID)
            self.assertTrue(buttons[0].isEnabled())
            self.assertTrue(buttons[1].isEnabled())
            u.reviewMode.setCurrentIndex(Browse.DEFERRED)

    def test_merge_resume_position_applies_only_to_first_automatic_step(self):
        w, u, r = self.w, self.u, self.w.review
        u.tabWidget.setCurrentIndex(2)
        old = r.groups
        w.open_main(20)
        w.refresh()
        w.show_candidate(4)
        u.mergeButton.click()
        self.assertEqual(set(r.groups.members[r.main]), set(old.members[20] + old.members[4]))
        for target in (21, 22):
            QTest.keyClick(w, Qt.Key_Right)
            self.assertEqual(r.groups.members[r.main], old.members[target])
        QTest.keyClick(w, Qt.Key_Z, Qt.ControlModifier)
        self.assertEqual(r.main, 20)
        self.assertEqual(set(r.progress.finished), {old.members[21]})
        u.mergeButton.click()
        merged_id = r.main
        u.nextButton.click()
        self.assertEqual(r.main, merged_id + 1)
        self.assertEqual(set(r.progress.finished), {old.members[21]})

    def test_merge_arrow_finishes_only_the_main_and_keeps_pair_decisions(self):
        w, u, r = self.w, self.u, self.w.review
        u.tabWidget.setCurrentIndex(2)
        self.assertFalse(u.checkBox_PETH_sort.isChecked())
        for by_peth in (False, True, False):
            u.checkBox_PETH_sort.setChecked(by_peth)
            self.assertEqual(u.model.horizontalHeaderItem(0).text(), "Cluster ID")
            self.assertEqual(u.model.verticalHeaderItem(19).text(), "#20")
            self.assertIn("↓", u.model.horizontalHeaderItem(3 if by_peth else 2).text())
            expected = w.data.candidates(r.groups, r.main, by_peth)
            self.assertEqual(
                [int(u.model.item(i, 0).text()) for i in range(20)], [c.cid for c in expected]
            )
        QTest.keyClick(w, Qt.Key_Down)
        QTest.keyClick(w, Qt.Key_Right)
        self.assertFalse(r.progress.pairs)
        self.assertIn(r.groups.members[1], r.progress.finished)
        QTest.keyClick(w, Qt.Key_Left)
        self.assertEqual(r.main, 1)
        QTest.keyClick(w, Qt.Key_Return)
        self.assertEqual(len(r.progress.pairs), 1)
        QTest.keyClick(w, Qt.Key_Space)
        self.assertFalse(r.progress.finished)
        self.assertEqual(r.progress.deferred_merge, {r.groups.members[1]})
        self.assertEqual(len(r.progress.pairs), 1)
        u.reviewMode.setCurrentIndex(Browse.DEFERRED)
        self.assertEqual(r.main, 1)
        QTest.keyClick(w, Qt.Key_D)
        self.assertFalse(r.progress.deferred_merge)
        self.assertEqual(len(r.progress.finished), 1)
        self.assertEqual(len(r.progress.pairs), 1)

    def test_progress_changes_with_filters_and_group_edits(self):
        w, u = self.w, self.u
        self.assertTrue(u.checkBox.isChecked() and u.checkBox_2.isChecked())
        self.assertEqual(u.reviewCount.text(), "0 / 1")
        self.assertFalse(u.splitButton.isEnabled())
        w.confirm()
        self.assertEqual(u.reviewProgress.value(), 1)
        u.checkBox.setChecked(False)
        self.assertEqual(u.reviewCount.text(), "1 / 25")
        w.pick_cell(0, 0)
        self.assertTrue(u.splitButton.isEnabled())
        w.split_cluster()
        self.assertEqual(u.reviewCount.text(), "0 / 26")
        w.undo()
        self.assertEqual(u.reviewCount.text(), "1 / 25")
        u.tabWidget.setCurrentIndex(2)
        w.confirm()
        self.assertEqual(u.reviewCount.text(), "0 / 25")
        w.finish()
        self.assertEqual(u.reviewCount.text(), "1 / 25")
        with patch("myapp.QMessageBox.question", new=lambda *_: QMessageBox.Yes):
            w.remove_cluster()
            self.assertEqual(u.reviewCount.text(), "1 / 24")
            u.checkBox_2.setChecked(False)
            self.assertEqual(u.reviewCount.text(), "1 / 25")
            w.review.split = w.review.main
            u.tabWidget.setCurrentIndex(1)
            self.assertTrue(u.restoreButton.isEnabled())
            self.assertFalse(u.removeButton.isEnabled())
            w.remove_cluster(True)
            self.assertFalse(u.restoreButton.isEnabled())
            self.assertTrue(u.removeButton.isEnabled())

    def test_matrix_layout_uses_larger_square_and_keeps_short_scales(self):
        u = self.u
        for width, height, below in ((1920, 1000, True), (1920, 820, False), (1280, 765, True)):
            self.w.resize(width, height)
            self.app.processEvents()
            self.assertEqual(u.similarityMatrixView.size(), u.pethMatrixView.size())
            for panel in (u.dantPanel, u.pethPanel):
                view, title, bar = panel.view, panel.title, panel.bar
                self.assertEqual(view.width(), view.height())
                self.assertEqual(view.geometry().center().x(), title.geometry().center().x())
                if below:
                    self.assertGreater(view.width(), panel.width() - 76)
                    self.assertGreater(bar.y(), view.geometry().bottom())
                    self.assertEqual((bar.width(), bar.height()), (100, 20))
                    self.assertLess(panel.low.x(), bar.x())
                    self.assertGreater(panel.high.x(), bar.geometry().right())
                else:
                    self.assertEqual(view.geometry().bottom(), bar.geometry().bottom())
                    self.assertEqual((bar.width(), bar.height()), (20, 100))
                for label in (panel.caption, panel.low, panel.high):
                    self.assertTrue(panel.rect().contains(label.geometry()))
            # High values in viridis are brighter than low values at either orientation.
            ramp = u.colorbarView.scene().items()[0].pixmap().toImage()
            low = ramp.pixelColor(0, ramp.height() - 1)
            high = ramp.pixelColor(ramp.width() - 1, 0)
            self.assertLess(low.lightness(), high.lightness())

    def test_id_commit_and_twentieth_row(self):
        r, u = self.w.review, self.u
        edit = u.clusterEdit
        edit.setFocus()
        edit.selectAll()
        QTest.keyClicks(edit, "13")
        self.assertEqual(r.split, 1)
        QTest.mouseClick(u.confirmButton, Qt.LeftButton)
        self.assertEqual(r.split, 13)
        self.assertFalse(r.progress.splits)
        u.tabWidget.setCurrentIndex(2)
        u.checkBox_PETH_sort.setChecked(False)
        self.w.show_candidate(self.w.candidates[-1].cid)
        for key in (Qt.Key_S, Qt.Key_Down):
            QTest.keyClick(u.tableView, key)
            self.assertEqual(u.tableView.currentIndex().row(), 19)
            self.assertEqual(self.w.row_number(), 19)
        QTest.keyClick(u.tableView, Qt.Key_Return, Qt.ShiftModifier)
        self.assertEqual(len(r.progress.finished), 1)
        self.assertFalse(r.progress.pairs)

    def test_zoom_and_pan_without_selection(self):
        view = self.u.similarityMatrixView
        vp = view.viewport()
        p = vp.rect().center()
        event = QWheelEvent(
            QPointF(p),
            QPointF(vp.mapToGlobal(p)),
            QPoint(),
            QPoint(0, 240),
            Qt.NoButton,
            Qt.NoModifier,
            Qt.NoScrollPhase,
            False,
        )
        self.app.sendEvent(vp, event)
        self.assertGreater(view.zoom, 1)
        self.assertEqual(view.zoom, self.u.pethMatrixView.zoom)
        self.w.resize(1920, 1080)
        self.app.processEvents()
        peer = self.u.pethMatrixView
        self.assertAlmostEqual(view.transform().m11(), peer.transform().m11())
        self.assertGreater(view.transform().m11() * len(self.w.units), vp.width())
        p = vp.rect().center()
        QTest.mousePress(vp, Qt.LeftButton, pos=p)
        QTest.mouseMove(vp, p + QPoint(30, 10))
        QTest.mouseRelease(vp, Qt.LeftButton, pos=p + QPoint(30, 10))
        self.assertFalse(self.w.mask.any())
        QTest.mouseClick(vp, Qt.LeftButton, pos=view.mapFromScene(1.5, 1.5))
        self.assertTrue(self.w.mask[1])
        QTest.mouseClick(peer.viewport(), Qt.LeftButton, pos=peer.mapFromScene(2.5, 0.5))
        self.assertEqual(self.w.pair, [2, 0])

    def test_acg_and_location_choose_units_without_recoloring(self):
        w, u = self.w, self.u
        depth, acg = w.panels.depth, w.panels.acg
        for tab in (1, 2):
            u.tabWidget.setCurrentIndex(tab)
            self.app.processEvents()
            before = [line.get_color() for line in acg.ax.lines]
            scatter = depth.ax.collections[0]
            sizes = scatter.get_sizes().copy()
            for side, button in enumerate((Qt.LeftButton, Qt.RightButton)):
                pos = acg.rect().center() + QPoint(side * 8, side * 4)
                point = np.array([pos.x(), acg.height() - pos.y()]) * acg.devicePixelRatioF()
                index = nearest_curve(acg.ax, point)
                QTest.mouseClick(acg, button, pos=pos)
                self.assertEqual(w.pair[side], w.units[index])
                index = len(w.units) - 1 - side
                x, y = depth.location_points()[index] / depth.devicePixelRatioF()
                QTest.mouseClick(depth, button, pos=QPoint(round(x), round(depth.height() - y)))
                self.assertEqual(w.pair[side], w.units[index])
            picked = w.pair.copy()
            x, y = depth.ax.bbox.min / depth.devicePixelRatioF()
            blank = QPoint(round(x) + 2, round(depth.height() - y) - 2)
            QTest.mouseClick(depth, Qt.LeftButton, pos=blank)
            self.assertEqual(w.pair, picked)
            for plot in (depth, acg):
                p = plot.rect().center()
                QTest.mousePress(plot, Qt.LeftButton, pos=p)
                QTest.mouseMove(plot, p + QPoint(22, 12))
                QTest.mouseRelease(plot, Qt.LeftButton, pos=p + QPoint(22, 12))
                self.assertEqual(w.pair, picked)
            indices = (len(w.units) - 1, len(w.units) - 2)
            self.assertEqual(depth.marked, indices)
            self.assertEqual(u.similarityMatrixView.marked, indices)
            if w.split:
                self.assertEqual(u.pethMatrixView.marked, indices)
            np.testing.assert_equal([line.get_color() for line in acg.ax.lines], before)
            np.testing.assert_equal(scatter.get_sizes(), sizes)

    def test_peth_click_updates_one_side(self):
        plot = self.w.panels.peth[2]
        center = plot.rect().center()
        for side, button in enumerate([Qt.LeftButton, Qt.RightButton]):
            pos = center + QPoint(side * 10, side * 5)
            point = np.array([pos.x(), plot.height() - pos.y()]) * plot.devicePixelRatioF()
            index = nearest_curve(plot.ax, point)
            expected = self.w.pair.copy()
            expected[side] = self.w.units[index]
            QTest.mouseClick(plot, button, pos=pos)
            self.assertEqual(self.w.pair, expected)
        self.assertFalse(self.w.mask.any())

    def test_external_menu_discovers_without_switching_and_restores_ordinary_positions(self):
        w, u = self.w, self.u
        menu = u.reviewMode
        self.assertEqual(menu.count(), 3)
        path = w.data.path / "external.csv"
        a, b, _, c = w.data.names[:4]
        path.write_text(
            f"UnitName1,UnitName2,Reason\n{a},{b},first\n{a},{c},second\n", encoding="utf-8-sig"
        )
        w.load_data()
        self.assertFalse(w.entries)
        self.assertEqual(menu.currentIndex(), Browse.PENDING)
        self.assertEqual(menu.itemText(Browse.EXTERNAL), "External review (0/2)")
        u.tabWidget.setCurrentIndex(2)
        u.nextButton.click()
        r = w.review
        original = (r.split, r.main, r.other)
        menu.setCurrentIndex(Browse.EXTERNAL)
        self.assertTrue(menu.isEnabled())
        self.assertTrue(w.split)
        self.assertFalse(u.tableView.isEnabled())
        self.assertIn("first", u.reviewStatus.text())
        self.assertEqual(w.pair, [0, 1])
        QTest.keyClick(w, Qt.Key_Return)
        self.assertEqual(menu.currentText(), "External review (1/2)")
        self.assertEqual(w.pair, [0, 3])
        self.assertFalse(w.split)
        self.assertTrue(w.save())
        restored = Review(Dataset(w.data.root))
        self.assertEqual((restored.split, restored.main, restored.other), original)
        self.assertFalse(restored.progress.finished or restored.progress.splits)
        menu.setCurrentIndex(Browse.BY_ID)
        self.assertEqual((r.split, r.main, r.other), original)
        self.assertTrue(u.tableView.isEnabled())
        self.assertFalse(w.entries)
        w.load_data()
        self.assertEqual(menu.count(), 4)
        self.assertEqual(menu.itemText(Browse.EXTERNAL), "External review (1/2)")
        menu.setCurrentIndex(Browse.EXTERNAL)
        self.assertEqual(w.position, 1)
        w.confirm()
        self.assertEqual(menu.currentText(), "External review (2/2)")
        path.unlink()
        w.load_data()
        self.assertFalse(w.entries)
        self.assertTrue(u.tabWidget.tabBar().isEnabled())
        self.assertEqual(menu.count(), 3)

    def test_external_menu_tracks_edits_removal_and_restore(self):
        w, u = self.w, self.u
        path = w.data.path / "external.csv"
        a, b = w.data.names[:2]
        path.write_text(f"UnitName1,UnitName2\n{a},{b}\n", encoding="utf-8")
        w.load_data()
        menu = u.reviewMode
        menu.setCurrentIndex(Browse.EXTERNAL)
        w.confirm()
        menu.setCurrentIndex(Browse.BY_ID)
        self.assertEqual(menu.itemText(Browse.EXTERNAL), "External review (1/1)")
        w.pick_cell(0, 0)
        w.split_cluster()
        self.assertEqual(menu.itemText(Browse.EXTERNAL), "External review (0/1)")
        w.undo()
        self.assertEqual(menu.itemText(Browse.EXTERNAL), "External review (1/1)")
        menu.setCurrentIndex(Browse.EXTERNAL)
        with patch("myapp.QMessageBox.question", new=lambda *_: QMessageBox.Yes):
            w.remove_cluster()
            self.assertEqual(menu.count(), 3)
            self.assertEqual(menu.currentIndex(), Browse.BY_ID)
            self.assertTrue(u.restoreButton.isEnabled())
            w.remove_cluster(restore=True)
        self.assertEqual(menu.itemText(Browse.EXTERNAL), "External review (1/1)")

    def test_unusable_list_does_not_block_ordinary_review(self):
        w, u = self.w, self.u
        path = w.data.path / "external.csv"
        path.write_text("UnitName1\nunknown\n", encoding="utf-8")
        messages = []
        with patch(
            "myapp.QMessageBox.information", new=lambda _, title, text: messages.append(text)
        ):
            w.load_data()
        self.assertIn("unknown", messages[0])
        self.assertEqual(u.reviewMode.count(), 3)
        self.assertTrue(u.confirmButton.isEnabled())

    def test_external_next_browses_and_shortcuts_confirm_only_the_current_entry(self):
        w, u, r = self.w, self.u, self.w.review
        a, b, _, c = w.data.names[:4]
        path = w.data.root / "external.csv"
        path.write_text(f"UnitName1,UnitName2\n{a},{b}\n{a},{c}\n{b},{c}\n", encoding="utf-8")
        w.load_external(path)
        u.nextButton.click()
        self.assertEqual(w.position, 1)
        self.assertEqual(r.progress, Progress())
        self.assertFalse(w.split)
        QTest.keyClick(w, Qt.Key_Right)
        self.assertEqual(w.position, 2)
        self.assertTrue(r.external_done(w.entries[1]))
        self.assertEqual(u.reviewMode.currentText(), "External review (1/3)")
        for key in (Qt.Key_Right, Qt.Key_D, Qt.Key_Return):
            event = QKeyEvent(QEvent.KeyPress, key, Qt.NoModifier, "", True, 2)
            self.app.sendEvent(w, event)
        self.assertEqual(w.position, 2)
        QTest.keyClick(w, Qt.Key_Left)
        u.previousButton.click()
        QTest.keyClick(w, Qt.Key_Space)
        self.assertEqual(w.position, 0)
        self.assertTrue(w.split)
        self.assertEqual(u.reviewCount.text(), "1 / 3")
        QTest.keyClick(w, Qt.Key_D)
        self.assertEqual(w.position, 2)
        self.assertTrue(r.external_done(w.entries[0]))
        self.assertEqual(u.reviewCount.text(), "2 / 3")
        QTest.keyClick(w, Qt.Key_Return)
        self.assertEqual(u.reviewCount.text(), "3 / 3")
        self.assertEqual(w.position, 2)
        self.assertFalse(r.progress.splits or r.progress.finished or r.progress.pairs)

    def test_external_split_and_undo_keep_the_named_pair(self):
        w = self.w
        path = w.data.root / "external.csv"
        a, b = w.data.names[:2]
        path.write_text(f"UnitName1,UnitName2\n{a},{b}\n", encoding="utf-8")
        w.load_external(path)
        self.assertEqual(self.u.reviewCount.text(), "0 / 1")
        w.pick_cell(0, 0)
        w.split_cluster()
        self.assertFalse(w.split)
        self.assertEqual(w.pair, [0, 1])
        w.undo()
        self.assertTrue(w.split)
        self.assertEqual(w.pair, [0, 1])
        w.confirm()
        self.assertEqual(self.u.reviewCount.text(), "1 / 1")
        self.assertTrue(w.review.external_done(w.entries[0]))
        self.assertFalse(w.review.progress.splits)

    def test_conflicts_and_score_click(self):
        w, u = self.w, self.u
        w.review.main = 2
        groups = w.review.groups
        first = w.data.candidates(groups, 2, False)[0].cid
        w.data.sessions[groups.members[first][0]] = w.data.sessions[groups.members[2][0]]
        u.tabWidget.setCurrentIndex(2)
        self.assertTrue(w.candidates[0].conflict)
        self.assertEqual(int(u.model.item(0, 0).text()), first)
        for col in range(u.model.columnCount()):
            item = u.model.item(0, col)
            self.assertEqual(item.background().color().name(), "#e8ebef")
            self.assertIn("session", item.toolTip())
        chosen = next(row for row in w.candidates if not row.conflict)
        self.assertEqual(w.review.other, chosen.cid)

        def selection_color():
            cell = u.tableView.visualRect(u.model.index(w.row_number(), 0))
            return u.tableView.viewport().grab(cell).toImage().pixelColor(3, 3).name()

        index = w.row_number()
        w.click_candidate(u.model.index(0, 0))
        self.assertEqual(w.review.other, first)
        self.assertFalse(u.mergeButton.isEnabled())
        self.assertEqual(selection_color(), "#cbd1d8")
        w.click_candidate(u.model.index(index, 0))
        self.assertTrue(u.mergeButton.isEnabled())
        self.assertEqual(selection_color(), "#cce7f3")
        w.set_colors(False)
        index = u.model.index(w.row_number(), 2)
        w.click_candidate(index)
        self.assertAlmostEqual(w.data.sim[tuple(w.pair)], chosen.sim)
        self.assertFalse(w.separated)
        self.assertFalse(w.review.progress.pairs)
