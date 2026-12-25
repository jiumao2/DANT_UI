"""Curation state independent of Qt. IDs are 1-based, original unit rows are 0-based."""

import csv
import json
import shutil
import tempfile
from bisect import bisect_right
from copy import deepcopy
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path

import numpy as np

from curation_data import read_rows

Group = tuple[int, ...]
Pair = tuple[Group, Group]


class Browse(IntEnum):
    """The external list is appended only when the current dataset has usable entries."""

    BY_ID = 0
    PENDING = 1
    DEFERRED = 2
    EXTERNAL = 3


class Groups:
    """Index a partition by DANT mean rank, with the first leaf breaking ties."""

    def __init__(self, labels, rank):
        self.rank = rank
        self.old_ids, index = np.unique(labels, return_inverse=True)
        index = index.ravel()
        counts = np.bincount(index)
        means = np.bincount(index, weights=rank) / counts
        first = np.full(len(counts), len(rank))
        np.minimum.at(first, index, rank)
        order = np.lexsort((first, means))
        self.order_keys = list(zip(means[order], first[order], strict=True))
        self.labels = np.argsort(order)[index] + 1
        self.means = np.r_[np.nan, means[order]]
        self.count = len(order)
        self.mapping = dict(
            zip(self.old_ids.tolist(), (np.argsort(order) + 1).tolist(), strict=True)
        )
        rows = np.argsort(self.labels, kind="stable")
        parts = np.split(rows, np.cumsum(counts[order])[:-1])
        self.members = {i: tuple(part.tolist()) for i, part in enumerate(parts, 1)}

    def rows(self, cid):
        """Return unit rows in the same order as np.where(labels == cid)."""
        return np.asarray(self.members[cid])

    def regroup(self, units, target):
        """Move original unit rows and return a new, consecutively numbered partition."""
        labels = self.labels.copy()
        labels[list(units)] = target
        return Groups(labels, self.rank)


@dataclass
class Progress:
    """Keep separate evidence of within-cluster, between-cluster and external review."""

    splits: set[Group] = field(default_factory=set)
    pairs: set[Pair] = field(default_factory=set)
    finished: dict[Group, tuple[Group, ...]] = field(default_factory=dict)
    local_split: set[Group] = field(default_factory=set)
    local_merge: set[Group] = field(default_factory=set)
    deferred_split: set[Group] = field(default_factory=set)
    deferred_merge: set[Group] = field(default_factory=set)
    external: dict[Group, Group] = field(default_factory=dict)

    def states(self, split):
        """Return completion, recheck and deferral records for one review pass."""
        if split:
            return self.splits, self.local_split, self.deferred_split
        return self.finished, self.local_merge, self.deferred_merge

    def defer(self, split, group):
        """Reopen a cluster for later without erasing individual pair decisions."""
        if split:
            self.splits.discard(group)
        else:
            self.finished.pop(group, None)
        _, local, deferred = self.states(split)
        local.discard(group)
        deferred.add(group)

    def update(self, groups, changed):
        """Reopen only affected comparisons. A renamed, unchanged group keeps its progress."""
        valid = set(groups.members.values())
        self.splits &= valid
        self.pairs = {pair for pair in self.pairs if valid.issuperset(pair)}
        self.local_split.intersection_update(valid)
        self.local_merge.intersection_update(valid)
        self.deferred_split.intersection_update(valid)
        self.deferred_merge.intersection_update(valid)
        self.local_split.update(changed)
        self.local_merge.update(changed)
        # A completed main cluster is independent of changes to its suggested candidates.
        for main in self.finished.keys() - valid:
            del self.finished[main]
        for units, old in list(self.external.items()):
            if relation(groups, units) != old:
                del self.external[units]

    def to_dict(self):
        """Use JSON arrays so membership and progress can be inspected outside Qt."""
        return {
            "splits": sorted(self.splits),
            "pairs": sorted(self.pairs),
            "finished": list(self.finished.items()),
            "local_split": sorted(self.local_split),
            "local_merge": sorted(self.local_merge),
            "deferred_split": sorted(self.deferred_split),
            "deferred_merge": sorted(self.deferred_merge),
            "external": list(self.external.items()),
        }

    @classmethod
    def from_dict(cls, obj):
        """Restore hashable member tuples from the progress file."""
        return cls(
            splits=set(map(tuple, obj["splits"])),
            pairs={(tuple(a), tuple(b)) for a, b in obj["pairs"]},
            finished={tuple(a): tuple(map(tuple, b)) for a, b in obj["finished"]},
            local_split=set(map(tuple, obj["local_split"])),
            local_merge=set(map(tuple, obj["local_merge"])),
            deferred_split=set(map(tuple, obj.get("deferred_split", ()))),
            deferred_merge=set(map(tuple, obj.get("deferred_merge", ()))),
            external={tuple(a): tuple(b) for a, b in obj["external"]},
        )


def relation(groups, units):
    """Track a single unit's entire cluster, or just the same-cluster bit for a pair."""
    cid = int(groups.labels[units[0]])
    if len(units) == 1:
        return groups.members[cid]
    return (int(cid == groups.labels[units[1]]),)


@dataclass(frozen=True)
class Entry:
    """A named lead in the original CSV order, independent of cluster numbering."""

    units: Group
    reason: str

    @property
    def key(self):
        """Identify an external pair independently of its presentation order."""
        return tuple(sorted(self.units))


class Review:
    """Coordinate edits, independent browser positions, explicit confirmations and undo."""

    def __init__(self, data):
        self.data = data
        self.groups = Groups(data.labels, data.rank)
        self.split = self.main = 1
        self.other = None
        self.progress = Progress()
        self.removed = set()
        self.undo_state = None
        self.merge_origin = None
        self.signature = data.signature
        path = data.path
        if (path / "RemovedUnits.npy").exists():
            self.removed = set(np.load(path / "RemovedUnits.npy").ravel().astype(int).tolist())
        if (path / "curation_app.csv").exists():
            # Map the saved IDs before relabelling, including legacy CSVs without progress.
            row = read_rows(path / "curation_app.csv")[0]
            for attr, column in (
                ("split", "split_cluster_id"),
                ("main", "merge_cluster_id1"),
                ("other", "merge_cluster_id2"),
            ):
                old = float(row.get(column) or "nan")
                if old in self.groups.mapping:
                    setattr(self, attr, self.groups.mapping[old])
        if data.saved and data.saved_progress is not None:
            self.progress = Progress.from_dict(data.saved_progress)
            self.progress.update(self.groups, ())

    def save(self, *, positions=None):
        """Stage a complete review and roll back any files replaced before a failure."""
        path = self.data.path
        stage = Path(tempfile.mkdtemp(prefix=".review-", dir=path))
        backup = stage / "previous"
        originals = {}
        replaced = []
        failed = []
        try:
            self._write_files(stage, positions or (self.split, self.main, self.other))
            # Keep copies on the same volume until the last replacement succeeds.
            files = sorted(stage.iterdir())
            backup.mkdir()
            for file in files:
                target = path / file.name
                if target.exists():
                    originals[target] = backup / file.name
                    shutil.copy2(target, originals[target])
            for file in files:
                target = path / file.name
                file.replace(target)
                replaced.append(target)
        except OSError as exc:
            for target in reversed(replaced):
                try:
                    if target in originals:
                        originals[target].replace(target)
                    else:
                        target.unlink(missing_ok=True)
                except OSError:
                    failed.append(target.name)
            if failed:
                raise OSError(
                    f"Could not restore {', '.join(failed)}. Recovery files kept in {stage}."
                ) from exc
            raise
        finally:
            if not failed:
                shutil.rmtree(stage, ignore_errors=True)

    def _write_files(self, path, positions):
        """Serialize all outputs to a private staging folder in the existing formats."""
        np.save(path / "IdxClusters.npy", self.groups.labels.astype(np.float64))
        if self.removed or (self.data.path / "RemovedUnits.npy").exists():
            np.save(path / "RemovedUnits.npy", np.array(sorted(self.removed), dtype=np.int64))
        with (path / "curation_app.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["", "split_cluster_id", "merge_cluster_id1", "merge_cluster_id2"])
            writer.writerow([0, *positions])
        state = dict(unit_order=self.signature, **self.progress.to_dict())
        (path / "review_progress.json").write_text(json.dumps(state), encoding="utf-8")

    def pair_key(self, other):
        """A comparison counts once, regardless of its direction."""
        members = self.groups.members
        return tuple(sorted((members[self.main], members[other])))

    def confirm_split(self):
        """Confirm the current member set without approving any merge candidates."""
        group = self.groups.members[self.split]
        self.progress.splits.add(group)
        self.progress.local_split.discard(group)
        self.progress.deferred_split.discard(group)

    def confirm_pair(self):
        """Confirm just this unordered comparison, leaving the main cluster open."""
        if self.other is not None:
            self.progress.pairs.add(self.pair_key(self.other))

    def finish(self, candidates):
        """Keep the candidate snapshot for compatibility, independent of pair decisions."""
        members = self.groups.members
        main = members[self.main]
        self.progress.finished[main] = tuple(members[row.cid] for row in candidates)
        self.progress.local_merge.discard(main)
        self.progress.deferred_merge.discard(main)

    def included(self, group, split, skip):
        """Apply the same skip rule to navigation and the progress denominator."""
        if not skip:
            return True
        return len(group) > 1 if split else not self.removed.issuperset(group)

    def counts(self, split, skip):
        """Keep the denominator stable when switching between review queues."""
        reviewed, _, deferred = self.progress.states(split)
        total = done = later = 0
        for group in self.groups.members.values():
            if self.included(group, split, skip):
                total += 1
                done += group in reviewed
                later += group in deferred
        return done, total, later

    def eligible(self, cid, split, mode, skip):
        """Apply the independent membership and review-state filters."""
        group = self.groups.members[cid]
        if not self.included(group, split, skip):
            return False
        done, _, deferred = self.progress.states(split)
        if mode == Browse.DEFERRED:
            return group in deferred
        if mode == Browse.PENDING:
            return group not in done and group not in deferred
        return True

    def find_main(self, split, direction, mode, skip, *, manual=False):
        """Continue a Merge pass from the original primary's position in DANT order."""
        current = self.split if split else self.main
        start = current
        automatic = mode == Browse.PENDING and not manual
        if automatic and not split and direction > 0 and self.merge_origin is not None:
            # A merge may shift the new cluster far from the original main cluster.
            start = bisect_right(self.groups.order_keys, self.merge_origin)
        stop = self.groups.count + 1 if direction > 0 else 0
        order = range(start + direction, stop, direction)
        if mode != Browse.BY_ID:
            first = 1 if direction > 0 else self.groups.count
            order = [*order, *range(first, start + direction, direction)]
        if automatic and split:
            _, local, _ = self.progress.states(split)
            order.sort(key=lambda k: self.groups.members[k] not in local)
        for cid in order:
            if cid != current and self.eligible(cid, split, mode, skip):
                return cid
        return None

    def _edit(self, kind, units, target, anchor):
        old = self.groups
        new = old.regroup(units, target)
        self.undo_state = (
            kind,
            old,
            self.split,
            self.main,
            self.other,
            deepcopy(self.progress),
            self.merge_origin,
        )
        if kind == "merge" and self.merge_origin is None:
            # A chain of merges on this same primary should resume at one stable position.
            self.merge_origin = old.order_keys[self.main - 1]
        elif kind == "split" and self.split == self.main:
            self.merge_origin = None
        self.groups = new
        self.split = int(new.labels[anchor if kind == "split" else old.members[self.split][0]])
        self.main = int(new.labels[old.members[self.main][0]])
        if self.other is not None:
            self.other = int(new.labels[old.members[self.other][0]])
            if self.other == self.main:
                self.other = None
        changed = set(new.members.values()).difference(old.members.values())
        self.progress.update(new, changed)

    def split_units(self, selected):
        """Keep the remaining portion active, even when the new part sorts earlier."""
        current = self.groups.members[self.split]
        if not set(selected) < set(current) or not selected:
            raise ValueError("Select some, but not all, members of this cluster.")
        anchor = next(unit for unit in current if unit not in selected)
        self._edit("split", selected, self.groups.count + 1, anchor)

    def merge(self):
        """Merge complete clusters only if their session sets are disjoint."""
        if self.other is None or self.main == self.other:
            raise ValueError("Select two distinct clusters.")
        left = self.groups.rows(self.main)
        right = self.groups.rows(self.other)
        sessions = self.data.sessions
        if np.intersect1d(sessions[left], sessions[right]).size:
            raise ValueError("These clusters contain units from the same session.")
        self._edit("merge", right, self.main, left[0])

    def undo(self, kind):
        """Restore the last edit in its own tab, independent of any new ID ordering."""
        if not self.undo_state or self.undo_state[0] != kind:
            raise ValueError(f"No {kind} to undo in this tab.")
        current = self.progress
        (_, self.groups, self.split, self.main, self.other, self.progress, self.merge_origin) = (
            self.undo_state
        )
        # A user may have reviewed unrelated, unchanged groups since the edit.
        current.update(self.groups, ())
        self.progress.splits.update(current.splits)
        self.progress.pairs.update(current.pairs)
        self.progress.finished.update(current.finished)
        self.progress.external.update(current.external)
        for split in (True, False):
            _, local, deferred = self.progress.states(split)
            confirmed, _, later = current.states(split)
            deferred.difference_update(confirmed)
            local.difference_update(confirmed)
            for group in later:
                self.progress.defer(split, group)
        self.undo_state = None

    def import_entries(self, path, *, include_removed=False):
        """Resolve exact image stems, optionally keeping rows for later restoration."""
        names = {name: i for i, name in enumerate(self.data.names)}
        if len(names) != len(self.data.names):
            raise ValueError("This dataset contains ambiguous UnitNames.")
        entries, skipped = [], []
        for number, row in enumerate(read_rows(path), 2):
            first = (row.get("UnitName1") or "").strip()
            second = (row.get("UnitName2") or "").strip()
            values = (first, second) if second else (first,)
            if any(name not in names for name in values) or first == second:
                skipped.append(f"Row {number}: unknown or duplicate UnitName")
                continue
            units = tuple(names[name] for name in values)
            if not include_removed and self.removed.intersection(units):
                skipped.append(f"Row {number}: removed unit")
                continue
            entries.append(Entry(units, (row.get("Reason") or "").strip()))
        return entries, skipped

    def confirm_external(self, entry):
        """Store the external relationship independently of ordinary confirmations."""
        self.progress.external[entry.key] = relation(self.groups, entry.units)

    def external_done(self, entry):
        """Check whether the current relationship still matches the recorded decision."""
        return self.progress.external.get(entry.key) == relation(self.groups, entry.units)
