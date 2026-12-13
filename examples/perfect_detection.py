"""A two-threshold grid can miss a perfect three-point detection."""

import numpy as np

from exact_vus import sparse_vus


def main():
    labels = np.array([0, 0, 1, 1, 1, 0, 0, 0])
    scores = np.array([5, 4, 8, 7, 6, 3, 2, 1], dtype=float)
    result = sparse_vus(labels, scores, max_buffer=0, sample_counts=(2,))

    print(f"Exact PR area: {result['vus_pr']:.12g}")
    print(f"PR area at ranks 1 and 8: {result['sampled'][2]['vus_pr']:.12g} (7/12)")
    print("The grid skips rank 3, so it includes all five false alarms before observing full recall.")


if __name__ == "__main__":
    main()
