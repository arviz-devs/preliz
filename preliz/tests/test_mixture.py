import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_almost_equal
from scipy.stats import entropy, kurtosis, poisson, skew

from preliz.distributions import Mixture, Normal, Poisson


@pytest.mark.parametrize(
    "dist0, dist1, weights",
    [
        (Normal(-1.5, 1), Normal(1, 0.5), [0.6, 0.4]),
        (Poisson(4), Poisson(1.5), [0.5, 0.5]),
    ],
)
def test_mixture(dist0, dist1, weights):
    mix_dist = Mixture([dist0, dist1], weights=weights)
    s_s = (np.array(weights) * 10000).astype(int)
    mix_samples = np.concatenate([dist0.rvs(s_s[0]), dist1.rvs(s_s[1])])

    assert_almost_equal(mix_dist.mean(), mix_samples.mean(), decimal=1)
    assert_almost_equal(mix_dist.var(), mix_samples.var(), decimal=0)
    assert_almost_equal(skew(mix_samples), mix_dist.skewness(), decimal=1)
    assert_almost_equal(kurtosis(mix_samples), mix_dist.kurtosis(), decimal=0)
    assert_almost_equal(mix_dist.median(), np.median(mix_samples), decimal=1)
    assert_almost_equal(mix_dist.std(), mix_samples.std(), decimal=1)
    assert_almost_equal(mix_dist.rvs(10000).mean(), mix_samples.mean(), decimal=1)

    # x_vals = cen_dist.rvs(1000000, random_state=1)
    # assert_almost_equal(np.mean(x_vals == lower), dist.cdf(lower), decimal=2)
    # if dist.kind == "discrete":
    #     assert_almost_equal(np.mean(x_vals == upper), 1 - dist.cdf(upper - 1), decimal=2)
    # else:
    #     assert_almost_equal(np.mean(x_vals == upper), 1 - dist.cdf(upper), decimal=2)

    # x_inside = x_vals[(x_vals > lower) & (x_vals < upper)]
    # assert_almost_equal(dist.logpdf(x_inside), cen_dist.logpdf(x_inside))
    # assert_almost_equal(dist.cdf(x_inside), cen_dist.cdf(x_inside))

    # assert_almost_equal(dist.cdf(x_inside), cen_dist.cdf(x_inside))

    # assert_almost_equal(cen_dist.median(), dist.median())
    # assert_almost_equal(x_vals.mean(), cen_dist.mean(), decimal=1)
    # assert_almost_equal(x_vals.var(), cen_dist.var(), decimal=1)
    # assert_almost_equal(skew(x_vals), cen_dist.skewness(), decimal=0)
    # assert_almost_equal(kurtosis(x_vals), cen_dist.kurtosis(), decimal=0)

    # actual_mean = dist.mean()
    # expected_mean = cen_dist_inf.mean()
    # assert_almost_equal(actual_mean, expected_mean, decimal=2)

    # actual_var = dist.var()
    # expected_var = cen_dist_inf.var()
    # assert_almost_equal(actual_var, expected_var, decimal=2)

    # actual_entropy = dist.entropy()
    # expected_entropy = cen_dist_inf.entropy()
    # assert_almost_equal(actual_entropy, expected_entropy, decimal=1)

    # c_l, c_u = cen_dist.hdi()
    # d_l, d_u = dist.hdi()
    # assert c_l >= d_l
    # assert c_u <= d_u
    # assert_almost_equal(cen_dist_inf.hdi(), dist.hdi())


def test_mixture_wide_discrete_support():
    x_vals = np.arange(3000)
    pmf = 0.5 * poisson(500).pmf(x_vals) + 0.5 * poisson(900).pmf(x_vals)
    mean = np.sum(x_vals * pmf)
    var = np.sum((x_vals - mean) ** 2 * pmf)

    mix_dist = Mixture([Poisson(500), Poisson(900)], weights=[0.5, 0.5])
    assert_allclose(mix_dist.entropy(), entropy(pmf), rtol=1e-2)
    assert_allclose(mix_dist.kurtosis(), np.sum((x_vals - mean) ** 4 * pmf) / var**2 - 3, rtol=1e-2)
