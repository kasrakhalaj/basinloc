"""Adapters for the public LoRa and UJALoc BLE datasets.

Dataset coordinates stay in their native local frame.  Nothing in this module
converts an indoor floor plan to latitude/longitude or invents a metric scale.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class RssiDataset:
    name: str
    rssi_dbm: np.ndarray
    positions: np.ndarray | None
    anchors: np.ndarray | None
    anchor_names: tuple[str, ...]
    coordinate_units: str | None
    reference_rssi_dbm: np.ndarray | None = None

    @property
    def has_metric_geometry(self) -> bool:
        return self.positions is not None and self.anchors is not None and self.coordinate_units == "m"


def _numeric_rows(path: Path) -> list[list[object]]:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:  # pragma: no cover - exercised in lean installations
        raise ImportError("LoRa XLSX loading requires openpyxl (pip install -r requirements.txt)") from exc
    ws = load_workbook(path, read_only=True, data_only=True).active
    return [list(row) for row in ws.iter_rows(values_only=True)]


def load_lora_indoor(root: str | Path) -> RssiDataset:
    """Load the six-anchor, 380-position LoRa indoor localization dataset."""
    root = Path(root)
    anchor_rows = _numeric_rows(root / "Anchor_Data.xlsx")
    target_rows = _numeric_rows(root / "Target_Data.xlsx")
    if len(anchor_rows) < 3 or len(target_rows) < 2:
        raise ValueError("LoRa workbooks are empty or malformed")
    names = tuple(str(row[0]) for row in anchor_rows)
    anchors = np.asarray([[row[1], row[2]] for row in anchor_rows], float)
    reference = np.asarray([row[3] for row in anchor_rows], float)
    header = tuple(str(v) for v in target_rows[0])
    expected = tuple(f"RSSI_{chr(65+i)}" for i in range(len(anchors))) + ("Actual_x", "Actual_y")
    if header != expected:
        raise ValueError(f"unexpected Target_Data columns: {header}")
    values = np.asarray(target_rows[1:], float)
    if values.shape[1] != len(anchors) + 2 or not np.all(np.isfinite(values)):
        raise ValueError("LoRa target matrix has invalid shape or non-finite values")
    return RssiDataset(
        name="Mendeley LoRa indoor",
        rssi_dbm=values[:, : len(anchors)],
        positions=values[:, -2:],
        anchors=anchors,
        anchor_names=names,
        coordinate_units="m",
        reference_rssi_dbm=reference,
    )


def spatial_farthest_split(
    positions: np.ndarray, calibration_fraction: float = 0.25, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Select spatially dispersed calibration positions; never split one position.

    Greedy farthest-point sampling is deterministic for a seed and avoids the
    optimistic leakage caused by randomly splitting repeated measurements at the
    same physical location.
    """
    pos = np.asarray(positions, float)
    if pos.ndim != 2 or pos.shape[1] != 2 or len(pos) < 2:
        raise ValueError("positions must have shape (n>=2, 2)")
    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError("calibration_fraction must lie strictly between 0 and 1")
    unique, inverse = np.unique(pos, axis=0, return_inverse=True)
    if len(unique) < 2:
        raise ValueError("at least two distinct physical positions are required")
    n_cal = int(np.clip(round(calibration_fraction * len(unique)), 1, len(unique) - 1))
    rng = np.random.default_rng(seed)
    selected = [int(rng.integers(len(unique)))]
    min_d2 = np.sum((unique - unique[selected[0]]) ** 2, axis=1)
    while len(selected) < n_cal:
        min_d2[selected] = -1.0
        nxt = int(np.argmax(min_d2))
        selected.append(nxt)
        min_d2 = np.minimum(min_d2, np.sum((unique - unique[nxt]) ** 2, axis=1))
    is_cal = np.isin(inverse, selected)
    return np.flatnonzero(is_cal), np.flatnonzero(~is_cal)


def load_ujaloc_ble(root: str | Path) -> RssiDataset:
    """Aggregate UJALoc-BLE-NLOS packet RSSI to one median per point/beacon.

    The public archive supplies a labelled floor-plan image but no numeric scale,
    so this adapter intentionally returns signal data without metric geometry.
    """
    import csv

    root = Path(root)
    files = sorted(root.glob("p*.csv"), key=lambda p: int(p.stem[1:]))
    if not files:
        raise FileNotFoundError(f"no p<number>.csv files found below {root}")
    records: list[dict[str, list[float]]] = []
    all_beacons: set[str] = set()
    for path in files:
        buckets: dict[str, list[float]] = {}
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError(f"missing header in {path.name}")
            lower = {name.lower().strip(): name for name in reader.fieldnames}
            id_col = next((lower[k] for k in ("beacon", "beacon_id", "mac", "uuid") if k in lower), None)
            rssi_col = next((lower[k] for k in ("rssi", "rssi_dbm", "signal", "dato") if k in lower), None)
            if id_col is None or rssi_col is None:
                # The source files use semicolon separators in some versions.
                handle.seek(0)
                reader = csv.DictReader(handle, delimiter=";")
                lower = {name.lower().strip(): name for name in (reader.fieldnames or [])}
                id_col = next((lower[k] for k in ("beacon", "beacon_id", "mac", "uuid") if k in lower), None)
                rssi_col = next((lower[k] for k in ("rssi", "rssi_dbm", "signal", "dato") if k in lower), None)
            if id_col is None or rssi_col is None:
                raise ValueError(f"cannot identify beacon/RSSI columns in {path.name}: {reader.fieldnames}")
            for row in reader:
                try:
                    value = float(row[rssi_col])
                except (TypeError, ValueError):
                    continue
                key = str(row[id_col]).strip()
                buckets.setdefault(key, []).append(value)
                all_beacons.add(key)
        records.append(buckets)
    names = tuple(sorted(all_beacons))
    matrix = np.full((len(records), len(names)), np.nan)
    for i, buckets in enumerate(records):
        for j, name in enumerate(names):
            if buckets.get(name):
                matrix[i, j] = float(np.median(buckets[name]))
    return RssiDataset("UJALoc-BLE-NLOS", matrix, None, None, names, None)
