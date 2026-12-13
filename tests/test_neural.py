import numpy as np

from experiments.neural import FORECAST_BLOCK, PATCH_WINDOW, moirai_scores, patch_starts
from experiments.neural_replay import audit


def test_frozen_neural_cohort_and_repeated_fit_counts():
    assert audit() == {"PatchTST": 350, "Moirai2": 350, 2025: 350, 2026: 350}


def test_patch_windows_cover_every_stride_remainder():
    for length in range(100, 200):
        starts = patch_starts(length)
        assert starts[0] == 0 and starts[-1] == length - PATCH_WINDOW
        assert (np.diff(starts) > 0).all() and (np.diff(starts) <= 50).all()
        coverage = np.zeros(length, dtype=bool)
        for start in starts:
            coverage[start:start + PATCH_WINDOW] = True
        assert coverage.all()


def test_moirai_alignment_including_partial_and_reversed_blocks():
    def forecast(contexts):
        last = contexts[:, -1:]
        trend = last - contexts[:, -2:-1]
        return last + trend * np.arange(1, FORECAST_BLOCK + 1, dtype=np.float32)

    for length in [*range(256, 320), 16_401]:
        values = np.arange(length, dtype=np.float32)
        np.testing.assert_array_equal(moirai_scores(values, forecast), np.zeros(length))


def test_forecast_context_never_overlaps_its_target_block():
    def forecast(contexts):
        for index, context in enumerate(contexts):
            first = index * FORECAST_BLOCK
            forbidden = np.arange(first, first + FORECAST_BLOCK)
            assert not np.intersect1d(context, forbidden).size
        assert contexts[0, 0] == 191 and contexts[0, -1] == 64
        assert contexts[1, 0] == 255 and contexts[1, -1] == 128
        return np.zeros((len(contexts), FORECAST_BLOCK), dtype=np.float32)

    assert moirai_scores(np.arange(300), forecast).shape == (300,)
