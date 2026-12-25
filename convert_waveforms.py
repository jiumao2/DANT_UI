"""Convert a legacy DANT waveform NPY to the unit-contiguous UI format."""

import argparse
import csv
from pathlib import Path

import numpy as np


def convert(source: Path, destination: Path) -> None:
    """Write channels × samples × [templates ×] units without changing the source."""
    source, destination = Path(source), Path(destination)
    wave = np.load(source, mmap_mode="r")
    if wave.ndim not in (3, 4) or (wave.ndim == 4 and wave.shape[3] not in (1, 2)):
        raise ValueError("Expected legacy units × channels × samples [× templates].")
    meta = source.with_name("Meta.csv")
    if meta.exists():
        with meta.open(encoding="utf-8-sig", newline="") as stream:
            if int(next(csv.DictReader(stream))["NumUnits"]) != wave.shape[0]:
                raise ValueError("The first dimension does not match Meta.csv.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Publishing only after the last block avoids mistaking a partial NPY for data.
    if destination.exists():
        raise FileExistsError(destination)
    temporary = destination.with_suffix(destination.suffix + ".part")
    shape = (*wave.shape[1:], wave.shape[0])
    chunk = max(1, (256 << 20) // (4 * int(np.prod(shape[:-1]))))
    with temporary.open("xb") as stream:
        np.lib.format.write_array_header_1_0(
            stream, {"descr": "<f4", "fortran_order": True, "shape": shape}
        )
        for start in range(0, len(wave), chunk):
            block = np.moveaxis(wave[start : start + chunk], 0, -1)
            np.asarray(block, dtype="<f4", order="F").ravel(order="F").tofile(stream)
    temporary.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original waveform NPY")
    parser.add_argument("destination", type=Path, help="New waveform NPY (must not exist)")
    args = parser.parse_args()
    convert(args.source, args.destination)
    print(f"Converted {args.source} to {args.destination}")
