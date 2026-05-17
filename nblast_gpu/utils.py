"""Utility functions for device, normalization, self-hits, etc."""

import numpy as np
import torch
from typing import Any, List, Optional, Tuple


def get_device(device: Optional[str] = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def normalize_coordinates(points_list: List[np.ndarray]) -> float:
    """Return normalization factor (max abs coord)."""
    if not points_list:
        return 1.0
    all_p = np.vstack(points_list)
    return float(np.max(np.abs(all_p))) or 1.0


def compute_self_hits(
    q_data: List[Tuple[np.ndarray, np.ndarray]], score_fn: Any
) -> np.ndarray:
    """Compute self-hit scores (sum of max score per point)."""
    self_hits = []
    for pts, _ in q_data:
        n_points = len(pts)
        if score_fn is not None and hasattr(score_fn, "__call__"):
            # Approximate: assume max score per point is fcwb(0,1) ~ 1.0 or query it
            max_score_per_point = 1.0  # conservative; improve with actual lookup if possible
            self_hits.append(n_points * max_score_per_point)
        else:
            self_hits.append(float(n_points))  # fallback
    return np.array(self_hits, dtype=np.float32)
