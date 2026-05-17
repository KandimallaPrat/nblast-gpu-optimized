"""Basic usage example."""
import numpy as np
try:
    import navis
    HAS_NAVIS = True
except ImportError:
    HAS_NAVIS = False

from nblast_gpu import nblast


def main():
    print("nblast-gpu-optimized basic example")

    if HAS_NAVIS:
        print("Using navis example neurons...")
        nl = navis.example_neurons(3)
        dp = navis.make_dotprops(nl, k=5)
        scores = nblast(dp, dp)
        print(scores)
    else:
        print("navis not installed. Using random dummy data...")
        queries = [
            (np.random.randn(50, 3).astype("float32"), np.random.randn(50, 3).astype("float32")),
            (np.random.randn(30, 3).astype("float32"), np.random.randn(30, 3).astype("float32")),
        ]
        targets = queries
        scores = nblast(queries, targets)
        print(scores)


if __name__ == "__main__":
    main()
