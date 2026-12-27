import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_almost_equal
from scipy import stats

from preliz.distributions import (
    DiscreteUniform,
    Gamma,
    HalfCauchy,
    Hurdle,
    LogNormal,
    NegativeBinomial,
    Normal,
    Poisson,
    Truncated,
    Uniform,
)
from preliz.internal.distribution_helper import eps


@pytest.mark.parametrize(
    "dist, scipy_dist",
    [
        (Gamma(3, 5), stats.gamma(3, scale=1 / 5)),
        (LogNormal(0, 0.5), stats.lognorm(0.5)),
        (Normal(0, 2), stats.halfnorm(scale=2)),
        (Poisson(3.5), None),
        (NegativeBinomial(3, 5), None),
    ],
)
def test_hurdle_vs_truncated(dist, scipy_dist):
    if dist.kind == "discrete":
        lower = 1
    else:
        lower = eps

    hurdle_dist = Hurdle(dist, 1)
    base_dist = Truncated(dist, lower=lower, upper=np.inf)

    rng = np.random.default_rng(1)
    actual_rvs = hurdle_dist.rvs(100_000, random_state=rng)
    expected_rvs = base_dist.rvs(100_000, random_state=rng)
    assert_almost_equal(actual_rvs.mean(), expected_rvs.mean(), decimal=2)
    assert_almost_equal(actual_rvs.var(), expected_rvs.var(), decimal=2)

    assert_almost_equal(hurdle_dist.mean(), base_dist.mean(), decimal=2)
    assert_almost_equal(hurdle_dist.var(), base_dist.var(), decimal=3)
    assert_almost_equal(hurdle_dist.std(), base_dist.std(), decimal=4)
    expected_entropy = base_dist.entropy() if scipy_dist is None else scipy_dist.entropy()
    assert_allclose(hurdle_dist.entropy(), expected_entropy)

    few_rvs = hurdle_dist.rvs(20, random_state=rng)
    assert_almost_equal(hurdle_dist.pdf(few_rvs), base_dist.pdf(few_rvs))
    assert_almost_equal(hurdle_dist.cdf(few_rvs), base_dist.cdf(few_rvs))
    assert_almost_equal(hurdle_dist.logpdf(few_rvs), base_dist.logpdf(few_rvs))
    assert_almost_equal(hurdle_dist._neg_logpdf(few_rvs), base_dist._neg_logpdf(few_rvs))
    x_vals = [-1, 0, 0.25, 0.5, 0.75, 1, 2]
    assert_almost_equal(hurdle_dist.ppf(x_vals), base_dist.ppf(x_vals))


@pytest.mark.parametrize(
    "dist",
    [
        (Gamma(3, 5)),
        (LogNormal(0, 0.5)),
        (Normal(0, 2)),
        (Poisson(3.5)),
        (NegativeBinomial(3, 5)),
    ],
)
def test_hurdle_vs_random(dist):
    hurdle_dist = Hurdle(dist, psi=0.7)

    rng = np.random.default_rng(1)
    rvs = hurdle_dist.rvs(500_000, random_state=rng)

    assert_almost_equal(hurdle_dist.mean(), rvs.mean(), decimal=2)
    assert_almost_equal(hurdle_dist.var(), rvs.var(), decimal=0)
    assert_almost_equal(hurdle_dist.std(), rvs.std(), decimal=0)


@pytest.mark.parametrize(
    "dist, scipy_dist",
    [
        (Gamma(mu=3, sigma=1), stats.gamma(9, scale=1 / 3)),
        (Normal(0, 2), stats.halfnorm(scale=2)),
        (Uniform(1, 3), stats.uniform(1, 2)),
    ],
)
def test_hurdle_continuous_point_mass(dist, scipy_dist):
    psi = 0.6
    var = psi * scipy_dist.moment(2) - (psi * scipy_dist.mean()) ** 2
    entropy = stats.entropy([psi, 1 - psi]) + psi * scipy_dist.entropy()

    hurdle_dist = Hurdle(dist, psi=psi)
    assert_allclose(hurdle_dist.var(), var, rtol=1e-2)
    assert_allclose(hurdle_dist.entropy(), entropy, rtol=1e-2)


@pytest.mark.parametrize(
    "dist, scipy_dist",
    [
        (DiscreteUniform(1, 6), stats.randint(1, 7)),
        (DiscreteUniform(5, 20), stats.randint(5, 21)),
    ],
)
def test_hurdle_discrete_point_mass(dist, scipy_dist):
    psi = 0.6
    var = psi * scipy_dist.moment(2) - (psi * scipy_dist.mean()) ** 2
    entropy = stats.entropy([psi, 1 - psi]) + psi * scipy_dist.entropy()

    hurdle_dist = Hurdle(dist, psi=psi)
    assert_allclose(hurdle_dist.var(), var)
    assert_allclose(hurdle_dist.entropy(), entropy)


def test_hurdle_heavy_tailed_entropy():
    psi = 0.6
    dist = Hurdle(HalfCauchy(1), psi=psi)
    expected = stats.entropy([psi, 1 - psi]) + psi * stats.halfcauchy.entropy()
    assert_allclose(dist.entropy(), expected)
