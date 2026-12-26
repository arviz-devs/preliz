import numpy as np
import pytest
from numpy.testing import assert_almost_equal

from preliz import combine_roulette
from preliz.distributions import BetaScaled, LogNormal, Poisson, StudentT

response0 = (
    [1.5, 2.5, 3.5],
    [0.32142857142857145, 0.35714285714285715, 0.32142857142857145],
    28,
    0,
    10,
    10,
    11,
)
response1 = (
    [7.5, 8.5, 9.5],
    [0.32142857142857145, 0.35714285714285715, 0.32142857142857145],
    28,
    0,
    10,
    10,
    11,
)
response2 = ([9.5], [1], 10, 0, 10, 10, 11)
response3 = ([9.5], [1], 10, 0, 10, 10, 14)


@pytest.mark.parametrize(
    "responses, weights, dist_names, params, result",
    [
        ([response0, response1], [0.5, 0.5], None, None, BetaScaled(1.2, 1, 0, 10)),
        (
            [response0, response1],
            [0.5, 0.5],
            ["Beta", "StudentT"],
            "TruncatedNormal(lower=0), StudentT(nu=1000)",
            StudentT(1000, 5.5, 3.1),
        ),
        ([response0, response2], [1, 1], None, None, LogNormal(1.1, 0.6)),
    ],
)
def test_combine_roulette(responses, weights, dist_names, params, result):
    dist = combine_roulette(responses, weights, dist_names, params)
    assert_almost_equal(dist.params, result.params, decimal=1)


@pytest.mark.parametrize("x_max", [1, 100, 10000])
def test_combine_roulette_column_width(x_max):
    weights = [1 / 28, 3 / 28, 6 / 28, 8 / 28, 6 / 28, 3 / 28, 1 / 28]
    x_vals = [2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5]
    scale = x_max / 10
    reference = combine_roulette([(x_vals, weights, 28, 0, 10, 10, 11)], dist_names=["Normal"])
    scaled = combine_roulette(
        [([x * scale for x in x_vals], weights, 28, 0, x_max, 10, 11)], dist_names=["Normal"]
    )
    np.testing.assert_allclose(scaled.params, np.array(reference.params) * scale, rtol=1e-2)


@pytest.mark.parametrize("step", [0.1, 0.5, 1, 2])
def test_combine_roulette_discrete_column_mass(step):
    mu = 4
    x_max = 24
    outcomes = np.arange(x_max)
    columns = (outcomes / step).astype(int)
    masses = np.bincount(columns, weights=Poisson(mu).pdf(outcomes))
    occupied = np.flatnonzero(masses)
    centers = (occupied + 0.5) * step
    weights = masses[occupied] / masses.sum()
    response = (centers, weights, 100, 0, x_max, 10, int(x_max / step) + 1)

    fitted = combine_roulette([response], dist_names=["Poisson"])

    assert fitted.mu == pytest.approx(mu, abs=1e-5)


def test_combine_roulette_error():
    with pytest.raises(ValueError):
        combine_roulette([response0, response3])
