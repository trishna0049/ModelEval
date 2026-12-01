"""Sequential drift detection with the Page-Hinkley test.

The detector consumes an ordered stream of batch statistics. For a numerical feature the
stream is the batch mean expressed in *reference standard deviations*,
``z_b = (mean_b - mu_ref) / sd_ref``, so ``delta`` and ``threshold`` are effect sizes in
SD units and do not depend on the units of the feature.

Two-sided Page-Hinkley (Page 1954; Hinkley 1971), for each new value x_t::

    mean_t   = running mean of x_1..x_t (since the last reset)
    up_t     = up_{t-1}   + (x_t - mean_t - delta);   PH_up   = up_t   - min(up)
    down_t   = down_{t-1} + (mean_t - x_t - delta);   PH_down = down_t - min(down)
    alarm when PH_up > threshold or PH_down > threshold, then reset.

``delta`` is the magnitude of change tolerated (smaller = more sensitive to slow drift);
``threshold`` (lambda) trades detection delay for false alarms. Batch means of n rows
fluctuate with SD about ``1/sqrt(n)`` reference SDs, so the threshold must sit well
above that noise; the report states the noise level for the chosen batch size.

Limitations: the detector only finds changes *within* the ordered production stream
(the baseline is the start of the stream, not the reference dataset), assumes the rows
are genuinely in time order, reacts to changes in the mean (not variance alone), and
needs enough batches (``min_batches``) before its output means anything. A static
comparison of two datasets is never reported as sequential drift.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class PageHinkleyConfig:
    delta: float = 0.05
    threshold: float = 1.0
    min_batches: int = 10


@dataclass
class SequentialResult:
    detections: list[int]  # batch indices at which an alarm fired
    directions: list[str]  # "increase" / "decrease" per detection
    statistic_up: list[float] = field(default_factory=list)
    statistic_down: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    sufficient: bool = True


def page_hinkley(values: np.ndarray, config: PageHinkleyConfig) -> SequentialResult:
    """Run two-sided Page-Hinkley over a sequence of (standardised) batch statistics."""
    clean = [float(v) for v in values]
    result = SequentialResult(detections=[], directions=[], values=clean)
    if len(clean) < config.min_batches:
        result.sufficient = False
        return result

    count = 0
    mean = 0.0
    up = down = 0.0
    up_min = down_min = 0.0
    for index, value in enumerate(clean):
        if not np.isfinite(value):
            result.statistic_up.append(up - up_min)
            result.statistic_down.append(down - down_min)
            continue
        count += 1
        mean += (value - mean) / count
        up += value - mean - config.delta
        down += mean - value - config.delta
        up_min = min(up_min, up)
        down_min = min(down_min, down)
        ph_up, ph_down = up - up_min, down - down_min
        result.statistic_up.append(ph_up)
        result.statistic_down.append(ph_down)
        if ph_up > config.threshold or ph_down > config.threshold:
            result.detections.append(index)
            result.directions.append("increase" if ph_up > config.threshold else "decrease")
            count, mean = 0, 0.0
            up = down = up_min = down_min = 0.0
    return result


def batch_means(values: np.ndarray, batch_size: int) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Means of consecutive batches (NaNs ignored) and their (start, end) row ranges.

    A trailing partial batch smaller than half a batch is merged into the previous one.
    """
    n = values.size
    bounds = [(start, min(start + batch_size, n)) for start in range(0, n, batch_size)]
    if len(bounds) > 1 and bounds[-1][1] - bounds[-1][0] < batch_size / 2:
        last = bounds.pop()
        bounds[-1] = (bounds[-1][0], last[1])
    means = []
    for start, end in bounds:
        chunk = values[start:end]
        chunk = chunk[np.isfinite(chunk)]
        means.append(float(chunk.mean()) if chunk.size else float("nan"))
    return np.asarray(means), bounds
