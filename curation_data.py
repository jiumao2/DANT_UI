"""Read DANT exports and compute only the similarities needed for the current view."""

import csv
import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def read_rows(path):
    """Read a MATLAB or Python CSV, allowing a UTF-8 byte order mark."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _normalize(rows):
    centered = rows.astype(np.float64, copy=True, order="C")
    centered -= centered.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        centered /= np.sqrt(np.einsum("ij,ij->i", centered, centered))[:, None]
    return centered


def _correlate(left, right):
    # Avoid the overhead of a threaded BLAS call for a single short comparison.
    if len(left) <= 2:
        return np.einsum("ik,jk->ij", left, right)
    return left @ right.T


class Peth:
    """Fisher z correlations with the original Reward-only fallback for missing trials."""

    def __init__(self, values):
        self.values = values
        self.full = self.reward = self.missing = None

    def _features(self, units):
        p = self.values[units]
        missing = np.isnan(p[:, :, :2]).any(axis=(1, 2))
        return _normalize(p.reshape(len(p), -1)), _normalize(p[:, :, 2]), missing

    def scores(self, units, other=None):
        """Return a small pair matrix, or rows against all units when other is omitted."""
        if other is None:
            if self.full is None:
                self.full, self.reward, self.missing = self._features(slice(None))
            a, b, missing = self.full, self.reward, self.missing
        elif self.full is not None:
            a, b, missing = self.full[other], self.reward[other], self.missing[other]
        else:
            a, b, missing = self._features(other)

        if self.full is not None:
            x, y, bad = self.full[units], self.reward[units], self.missing[units]
        elif other is units:
            x, y, bad = a, b, missing
        else:
            x, y, bad = self._features(units)

        corr = _correlate(x, a)
        if bad.any():
            corr[bad] = _correlate(y[bad], b)
        if missing.any():
            corr[:, missing] = _correlate(y, b[missing])
        # Keep undefined correlations as NaN and cap both perfect correlations.
        corr = corr.astype(np.float32)
        np.clip(corr, -1, 1, out=corr)
        with np.errstate(invalid="ignore", divide="ignore"):
            np.arctanh(corr, out=corr)
        return np.clip(corr, -6, 6, out=corr)


@dataclass(frozen=True)
class Candidate:
    """A visible row. Scores are maxima across the two complete member sets."""

    cid: int
    size: int
    sim: float
    peth: float
    distance: float
    conflict: bool


class Dataset:
    """Use zero-based original unit rows for all arrays, including after editing."""

    def __init__(self, folder):
        self.root = Path(folder)
        self.path = self.root / "DANT_Curation"

        def array(stem):
            return np.load(self.path / (stem + ".npy"), mmap_mode="r")

        def vector(stem):
            return array(stem).ravel().astype(np.int64)

        meta = read_rows(self.path / "Meta.csv")[0]
        self.animal = meta["Animal"]
        self.n_sessions = int(meta["NumSessions"])
        n = int(meta["NumUnits"])
        self.sessions = vector("session_index")
        self.channels = vector("Channels")
        self.numbers = vector("NumInChannels")
        self.dates = [r["SessionNames"] for r in read_rows(self.path / "session_names.csv")]
        self.names = [
            f"{self.animal}_{s}_Ch{c}_Unit{u}"
            for s, c, u in zip(self.dates, self.channels, self.numbers, strict=True)
        ]
        # All saved files use original row indices. Check identity before reading any of them.
        self.signature = hashlib.sha256("\n".join(self.names).encode()).hexdigest()
        progress = self.path / "review_progress.json"
        self.saved_progress = None
        if progress.exists():
            self.saved_progress = json.loads(progress.read_text(encoding="utf-8"))
            if self.saved_progress.get("unit_order") != self.signature:
                raise ValueError(
                    "The saved UnitName order does not match this dataset. "
                    "Open the original export or use a separate folder for the new data. "
                    "No review files were changed."
                )
        self.locations = array("locations")
        self.channel_locations = array("channel_locations")
        # MATLAB places each time sample in a different disk column. Read these
        # two small traces sequentially rather than faulting thousands of pages per click.
        self.acg = np.load(self.path / "ACG.npy")
        self.peth = Peth(np.load(self.path / "peth.npy"))
        self.sim = array("SimilarityMatrix")
        self.wave = array("waveforms_corrected")
        if (
            self.wave.dtype != np.float32
            or self.wave.ndim not in (3, 4)
            or self.wave.shape[-1] != n
            or self.wave.shape[0] != len(self.channel_locations)
        ):
            raise ValueError(
                "Expected float32 channels × samples × [templates ×] units. "
                "Convert the old NPY with convert_waveforms.py first."
            )
        # MATLAB exports a one-based permutation, not a rank per row.
        order = vector("sort_index") - 1
        if not np.array_equal(np.sort(order), np.arange(n)):
            raise ValueError("sort_index.npy is not a permutation of the unit rows.")
        self.rank = np.argsort(order)
        self.saved = (self.path / "IdxClusters.npy").exists()
        self.labels = vector("IdxClusters" if self.saved else "IdxClustersRaw")
        if (
            len(self.names) != n
            or len(self.labels) != n
            or len(self.sessions) != n
            or len(self.peth.values) != n
            or self.sim.shape != (n, n)
        ):
            raise ValueError("Unit counts differ between the DANT exports.")
        self._recent = OrderedDict()

    def pair(self, main, candidate, column=None):
        """Match the original row-major tie order, using unrounded scores."""
        if column == "Sim":
            scores = self.sim[np.ix_(main, candidate)]
        elif column == "PETH":
            scores = self.peth.scores(main, candidate)
        else:
            scores = None
        if scores is None or np.isnan(scores).all():
            scores = -np.abs(self.sessions[main, None] - self.sessions[candidate])
        i, j = np.unravel_index(np.nanargmax(scores), scores.shape)
        return int(main[i]), int(candidate[j])

    def _maxima(self, main):
        """Cache per-unit maxima, valid even when unrelated clusters are edited."""
        key = tuple(main)
        if key not in self._recent:
            sim = np.full(len(self.labels), np.nan)
            peth = np.full(len(self.labels), np.nan)
            # Limit temporary matrices even for very long tracks.
            # DANT exports a symmetric matrix. For MATLAB's column-major NPY,
            # a column is contiguous; fetching a row can touch the entire file.
            matrix = self.sim.T if self.sim.flags.f_contiguous else self.sim
            for start in range(0, len(main), 64):
                rows = main[start : start + 64]
                np.fmax(sim, np.fmax.reduce(matrix[rows], axis=0), out=sim)
                np.fmax(peth, np.fmax.reduce(self.peth.scores(rows), axis=0), out=peth)
            if len(self._recent) == 16:
                self._recent.popitem(last=False)
            self._recent[key] = sim, peth
        self._recent.move_to_end(key)
        return self._recent[key]

    def candidates(self, groups, cid, by_peth):
        """Rank by maximum pair score, then restrict navigation to the same 20 rows."""
        main = groups.rows(cid)
        sim, peth = self._maxima(main)
        labels = groups.labels

        # Reduce both maxima by current group, ignoring NaNs as in np.nanmax.
        def grouped(scores):
            result = np.full(groups.count, np.nan)
            np.fmax.at(result, labels - 1, scores)
            return result

        sim, peth = grouped(sim), grouped(peth)
        scores = peth if by_peth else sim
        order = np.argsort(np.where(np.isnan(scores), -np.inf, scores))[::-1] + 1
        ids = order[order != cid]
        if by_peth:
            ids = ids[np.isfinite(peth[ids - 1])]
        ids = ids[:20]
        conflicts = set(labels[np.isin(self.sessions, self.sessions[main])])
        return [
            Candidate(
                int(k),
                len(groups.members[k]),
                sim[k - 1],
                peth[k - 1],
                abs(groups.means[k] - groups.means[cid]),
                k in conflicts,
            )
            for k in ids
        ]

    def waveform_traces(self, units):
        """Return the original 14-channel paths and the selected template and peak."""
        wave = np.moveaxis(self.wave[..., units], -1, 0)
        ptt = np.ptp(wave, axis=2)
        template = 0
        if wave.ndim == 4:
            template = int(np.argmax(ptt.mean(axis=(0, 1), dtype=np.float64)))
            wave = wave[..., template]
            ptt = ptt[..., template]
        # np.bincount returns the lowest mode on ties, just like scipy.stats.mode.
        peak = int(np.bincount(ptt.argmax(axis=1)).argmax())
        loc = self.channel_locations
        offsets = np.abs(loc - loc[peak])
        nearest = np.argsort(offsets[:, 1] * 3 + offsets[:, 0])[:14]
        samples = np.arange(wave.shape[2])
        x = loc[nearest, 0, None] * 3 + (samples - samples.mean())
        y = loc[nearest, 1, None] + wave[:, nearest].astype(np.float64) * (
            50 / float(ptt.max()) if ptt.max() else 0
        )
        # Retain the NaN separators between individual channel traces.
        x = np.pad(x, ((0, 0), (0, 1)), constant_values=np.nan).ravel()
        y = np.pad(y, ((0, 0), (0, 0), (0, 1)), constant_values=np.nan)
        return x, y.reshape(len(units), -1), template, peak
