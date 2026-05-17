# nblast-gpu-optimized

Clean, modular, and optimized GPU-accelerated NBLAST for neuron morphology comparison.

**Status**: Early development / v0.1.0

This is a from-scratch reimplementation inspired by [navis-nblast-gpu](https://github.com/navis-org/navis-nblast-gpu), with cleaner architecture, better extensibility, optional FAISS support, tensor-first design, and a roadmap for large-scale chunked execution.

## Features (Current)
- GPU-accelerated exact 1-NN search via `torch_cluster` (or optional FAISS)
- 2D score lookup fully on GPU where possible
- Works with raw numpy/torch arrays **or** `navis.NeuronList` (optional dependency)
- Clean, modular code with type hints and documentation
- Automatic device selection (CUDA > CPU)
- Forward scores + normalization (self-hits)

## Planned / Roadmap
- Blocked/chunked execution for datasets larger than GPU memory
- Reverse scores and mean aggregation (full NBLAST)
- Pluggable KNN backends with better batching
- Multi-GPU / distributed support
- Memory estimation utilities
- Benchmarks vs vanilla navis
- Optional approximate NN for very large scale

## Installation

```bash
pip install git+https://github.com/KandimallaPrat/nblast-gpu-optimized.git
```

**Recommended with GPU**:
```bash
pip install torch  # or the appropriate CUDA version from pytorch.org
pip install git+https://github.com/KandimallaPrat/nblast-gpu-optimized.git
pip install torch-cluster  # or faiss-gpu for better performance
```

Optional:
- `navis` for seamless integration with NeuronList / dotprops
- `faiss-cpu` or `faiss-gpu` for faster/more scalable KNN

## Quick Usage (with navis)

```python
import navis
from nblast_gpu import nblast

nl = navis.example_neurons(5)
dp = navis.make_dotprops(nl, k=5)
dp_um = dp / 125   # usually work in microns

scores = nblast(dp_um, dp_um)   # queries vs targets
print(scores)
```

## Quick Usage (tensor-first, no navis)

```python
import numpy as np
from nblast_gpu import nblast

# Example dummy data: list of (points, vectors) for neurons
queries = [
    (np.random.randn(120, 3).astype('float32'), np.random.randn(120, 3).astype('float32')),
    (np.random.randn(80, 3).astype('float32'), np.random.randn(80, 3).astype('float32')),
]
targets = queries  # self

scores = nblast(queries, targets)
print(scores)
```

## Core Ideas & Improvements over Original
- Tensor / array first API (optional navis layer)
- Modular: scoring, KNN backends, utils separated
- Optional FAISS backend for production-scale workloads
- Clear path to chunked large-scale NBLAST
- Better documentation and extensibility

See the source in `nblast_gpu/` for implementation details.

## License
MIT License
