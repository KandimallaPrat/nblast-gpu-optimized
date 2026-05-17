"""GPU-friendly 2D score lookup for NBLAST."""

import torch
import numpy as np
from typing import Any, Optional


class ScoreFunc2D:
    """2D score function using bucketize on GPU for fast lookup."""

    def __init__(self, score_fn: Any, device: torch.device):
        self.score_fn = score_fn
        self.device = device

        if hasattr(score_fn, "cells") and hasattr(score_fn, "axes"):
            # navis-style Lookup2d
            self.cells = torch.tensor(score_fn.cells, device=device, dtype=torch.float32)
            self.ax1_bounds = torch.tensor(score_fn.axes[0].boundaries, device=device, dtype=torch.float32)
            self.ax2_bounds = torch.tensor(score_fn.axes[1].boundaries, device=device, dtype=torch.float32)
        else:
            # Fallback simple linear scoring (for demo)
            self.cells = None
            self.ax1_bounds = None
            self.ax2_bounds = None

    def __call__(self, dist: torch.Tensor, dotprod: torch.Tensor) -> torch.Tensor:
        if self.cells is not None:
            ax1_ix = torch.bucketize(dist, self.ax1_bounds, right=True) - 1
            ax2_ix = torch.bucketize(dotprod, self.ax2_bounds, right=True) - 1
            ax1_ix = torch.clamp(ax1_ix, 0, self.cells.shape[0] - 1)
            ax2_ix = torch.clamp(ax2_ix, 0, self.cells.shape[1] - 1)
            return self.cells[ax1_ix, ax2_ix]
        else:
            # Simple fallback score
            return dotprod * torch.exp(-dist / 10.0)
