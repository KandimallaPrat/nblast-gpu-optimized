"""Main NBLAST function with clean API and GPU acceleration."""

import warnings
from typing import Any, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

try:
    import navis
    HAS_NAVIS = True
except ImportError:
    HAS_NAVIS = False

try:
    from torch_cluster import knn as torch_cluster_knn
    HAS_TORCH_CLUSTER = True
except ImportError:
    HAS_TORCH_CLUSTER = False

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False


from .scoring import ScoreFunc2D

from .utils import get_device, normalize_coordinates, compute_self_hits


def nblast(
    queries: Any,
    targets: Any,
    device: Optional[str] = None,
    progress: bool = True,
    use_faiss: bool = True,
    score_matrix: Optional[Any] = None,
) -> pd.DataFrame:
    """
    Run NBLAST (forward scores) on GPU using PyTorch.

    This is a cleaner, more modular reimplementation.

    Parameters
    ----------
    queries : navis.NeuronList or list of (points, vectors) tuples or arrays
        Query neurons (dotprops).
    targets : same as queries
        Target neurons.
    device : str, optional
        'cuda', 'cpu', or None (auto).
    progress : bool
        Show progress bar.
    use_faiss : bool
        Prefer FAISS backend if available (faster/scalable).
    score_matrix : optional
        Custom score matrix or navis-style Lookup2d. Defaults to fcwb.

    Returns
    -------
    pd.DataFrame
        Score matrix (queries x targets), indexed by IDs if available.
    """
    dev = get_device(device)

    # Convert inputs to internal format: list of (points, vectors) + ids
    q_data, q_ids = _prepare_data(queries)
    t_data, t_ids = _prepare_data(targets)

    if len(q_data) == 0 or len(t_data) == 0:
        raise ValueError("Empty queries or targets")

    # Normalize coordinates globally (helps stability)
    all_points = np.vstack([p for p, _ in q_data + t_data])
    co_norm = float(np.max(np.abs(all_points))) or 1.0

    # Prepare query tensors (all queries stacked)
    Q_p_list = []
    Q_v_list = []
    Q_splits = []
    cum = 0
    for pts, vecs in q_data:
        Q_p_list.append(torch.from_numpy((pts / co_norm).astype(np.float32)))
        Q_v_list.append(torch.from_numpy(vecs.astype(np.float32)))
        cum += len(pts)
        Q_splits.append(cum)
    Q_p = torch.cat(Q_p_list).to(dev)
    Q_v = torch.cat(Q_v_list).to(dev)
    Q_splits = np.array(Q_splits[:-1]) if Q_splits else np.array([])

    # Score function
    if score_matrix is None:
        # Fallback: create a simple default or try navis
        if HAS_NAVIS:
            from navis.nbl.smat import smat_fcwb
            score_fn = smat_fcwb(False)
        else:
            # Very basic placeholder - user should provide or install navis
            warnings.warn("No score matrix provided and navis not installed. Using dummy scores.")
            score_fn = None  # Will handle simply
    else:
        score_fn = score_matrix

    score_func = ScoreFunc2D(score_fn, device=dev) if score_fn is not None else None

    # Self hits (approximate using max possible score = 1.0 per point for simplicity if no fn)
    self_hits = compute_self_hits(q_data, score_fn)

    # Prepare output
    scores_df = pd.DataFrame(
        np.zeros((len(q_data), len(t_data)), dtype=np.float32),
        index=q_ids or range(len(q_data)),
        columns=t_ids or range(len(t_data)),
    )

    # Choose KNN backend
    knn_fn = _get_knn_backend(use_faiss)

    for t_idx, (t_pts, t_vecs) in enumerate(tqdm(t_data, desc="NBLASTing", disable=not progress)):
        T_p = torch.from_numpy((t_pts / co_norm).astype(np.float32)).to(dev)
        T_v = torch.from_numpy(t_vecs.astype(np.float32)).to(dev)

        # KNN: for each query point, nearest in this target
        if knn_fn is not None:
            _, nn_idx = knn_fn(T_p, Q_p, k=1)
            nn_idx = nn_idx.to(dev)
        else:
            # Fallback CPU brute force (slow)
            warnings.warn("No KNN backend available, using slow CPU fallback.")
            nn_idx = _brute_force_nn(T_p.cpu(), Q_p.cpu())

        # Distances (de-normalize)
        diff = Q_p - T_p[nn_idx]
        dist = torch.sqrt(torch.sum(diff ** 2, dim=1)) * co_norm

        # Absolute dot product of vectors
        dp = torch.abs(torch.sum(Q_v * T_v[nn_idx], dim=1))

        # Scores
        if score_func is not None:
            point_scr = score_func(dist, dp).cpu().numpy()
        else:
            # Fallback: simple score = alignment * exp(-dist) or similar
            point_scr = (dp.cpu().numpy() * np.exp(-dist.cpu().numpy() / 10.0)).astype(np.float32)

        # Aggregate per query neuron
        point_scr_grp = np.array([s.sum() for s in np.split(point_scr, Q_splits)])

        # Normalize
        point_scr_grp = point_scr_grp / np.maximum(self_hits, 1e-8)

        scores_df.iloc[:, t_idx] = point_scr_grp

        # Cleanup
        del T_p, T_v, diff, dist, dp
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del Q_p, Q_v
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return scores_df


def _prepare_data(data: Any) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], Optional[List]]:
    """Convert various inputs to list of (points, vectors) + ids."""
    if HAS_NAVIS and isinstance(data, navis.NeuronList):
        ids = list(data.id) if hasattr(data, "id") else None
        result = []
        for n in data:
            if hasattr(n, "points") and hasattr(n, "vect"):
                result.append((np.asarray(n.points), np.asarray(n.vect)))
            else:
                raise ValueError("Neuron must have .points and .vect (dotprops)")
        return result, ids
    elif isinstance(data, (list, tuple)):
        result = []
        for item in data:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                pts, vecs = np.asarray(item[0]), np.asarray(item[1])
                result.append((pts, vecs))
            else:
                raise ValueError("Each item should be (points, vectors) tuple/array")
        return result, None
    else:
        # Try treating as array of neurons or raise
        raise TypeError("Unsupported input type. Use navis.NeuronList or list of (points, vectors).")


def _get_knn_backend(use_faiss: bool = True):
    if use_faiss and HAS_FAISS:
        def faiss_knn(x: torch.Tensor, y: torch.Tensor, k: int = 1):
            # Simple exact FAISS L2 on GPU if possible, else CPU
            d = x.shape[1]
            # Move to CPU for faiss simplicity in this v1; can optimize later
            x_np = x.detach().cpu().numpy().astype('float32')
            y_np = y.detach().cpu().numpy().astype('float32')
            index = faiss.IndexFlatL2(d)
            if torch.cuda.is_available() and hasattr(faiss, 'StandardGpuResources'):
                try:
                    res = faiss.StandardGpuResources()
                    index = faiss.index_cpu_to_gpu(res, 0, index)
                except Exception:
                    pass
            index.add(x_np)
            D, I = index.search(y_np, k)
            return torch.from_numpy(D), torch.from_numpy(I[:, 0])  # return dists, indices
        return faiss_knn
    elif HAS_TORCH_CLUSTER:
        def tc_knn(x, y, k=1):
            # torch_cluster.knn(x, y, k) -> for each in y, NN in x
            return torch_cluster_knn(x, y, k)
        return tc_knn
    else:
        return None


def _brute_force_nn(target_pts: torch.Tensor, query_pts: torch.Tensor):
    """Very slow fallback."""
    dists = torch.cdist(query_pts, target_pts)
    nn = torch.argmin(dists, dim=1)
    return nn
