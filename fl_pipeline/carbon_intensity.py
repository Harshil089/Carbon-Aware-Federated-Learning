"""Time-varying grid carbon intensity per client.

A ``CarbonIntensityTrace`` holds hourly carbon intensity (kg CO2 per kWh) for one grid region and
answers ``at(t_s)`` for any time in seconds from the trace start, interpolating linearly between
hours and wrapping around at the end. ``ClientCarbonSchedule`` assigns a trace to every client and
returns the vector of current intensities that ``simulate_round_telemetry(grid_overrides=...)`` and
``SlackMatchedScheduler.select(grid_now=...)`` take.

``synthetic_region_traces()`` gives four illustrative daily shapes (coal-heavy, solar-heavy,
wind-heavy and hydro). They are made up to show the effect and are not measurements of any real
grid; load real hourly data with ``CarbonIntensityTrace.from_csv``.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np


@dataclass
class CarbonIntensityTrace:
    """Hourly carbon intensity (kg CO2/kWh) for one region, starting at hour 0."""

    name: str
    hourly_kg_per_kwh: Sequence[float]
    provenance: str = "unspecified"
    _values: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        vals = np.asarray(self.hourly_kg_per_kwh, dtype=float)
        if vals.ndim != 1 or len(vals) == 0:
            raise ValueError("hourly_kg_per_kwh must be a non-empty 1-D sequence.")
        if np.any(~np.isfinite(vals)) or np.any(vals < 0):
            raise ValueError("carbon intensity must be finite and non-negative.")
        self._values = vals

    @property
    def hours(self) -> int:
        return len(self._values)

    def at(self, t_s: float) -> float:
        """Intensity at ``t_s`` seconds from the trace start (linear between hours, wraps)."""
        h = (float(t_s) / 3600.0) % self.hours
        i = int(np.floor(h))
        frac = h - i
        return float((1.0 - frac) * self._values[i] + frac * self._values[(i + 1) % self.hours])

    def mean(self) -> float:
        return float(self._values.mean())

    @classmethod
    def from_csv(cls, path: str, value_column: str = "carbon_intensity", name: Optional[str] = None,
                 grams: bool = False) -> "CarbonIntensityTrace":
        """Load one value per row (hourly, in time order) from ``value_column``.

        Set ``grams=True`` when the file is in g CO2/kWh, as most public exports are.
        """
        vals: List[float] = []
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get(value_column, "") not in ("", None):
                    vals.append(float(row[value_column]))
        if grams:
            vals = [v / 1000.0 for v in vals]
        return cls(name=name or path, hourly_kg_per_kwh=vals, provenance=f"csv:{path}")


def synthetic_region_traces() -> Dict[str, CarbonIntensityTrace]:
    """Four illustrative 24-hour shapes. Synthetic: not measured data from any grid."""
    hours = np.arange(24)
    solar = np.clip(np.sin((hours - 6) / 12 * np.pi), 0, None)  # 0 at night, 1 at 12:00
    evening = np.exp(-0.5 * ((hours - 19) / 2.0) ** 2)
    shapes = {
        "coal_heavy": 0.70 + 0.04 * evening - 0.03 * solar,
        "solar_heavy": 0.32 - 0.24 * solar + 0.08 * evening,
        "wind_heavy": 0.30 + 0.12 * np.cos((hours - 3) / 24 * 2 * np.pi),
        "hydro": 0.04 + 0.01 * evening,
    }
    return {k: CarbonIntensityTrace(k, v.tolist(), provenance="SYNTHETIC_ILLUSTRATIVE")
            for k, v in shapes.items()}


@dataclass
class ClientCarbonSchedule:
    """One trace per client, with an optional start offset (s) shared by every trace."""

    traces: Sequence[CarbonIntensityTrace]
    start_offset_s: float = 0.0

    def intensities(self, t_s: float) -> np.ndarray:
        """Current kg CO2/kWh for every client at ``t_s`` seconds into the run."""
        t = float(t_s) + float(self.start_offset_s)
        return np.array([tr.at(t) for tr in self.traces], dtype=float)

    def means(self) -> np.ndarray:
        """Each client's long-run mean intensity (what a static carbon model would use)."""
        return np.array([tr.mean() for tr in self.traces], dtype=float)
