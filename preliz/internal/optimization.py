"""Optimization routines and utilities."""

import warnings
from copy import copy

import numpy as np
from scipy.optimize import brentq, least_squares, minimize, minimize_scalar, root_scalar
from scipy.special import i0, i0e, i1, i1e

from preliz.internal.distribution_helper import discrete_xval_batches
from preliz.internal.distribution_helper import init_vals as default_vals


def optimize_max_ent(dist, lower, upper, mass, none_idx, fixed_params, fixed_stat):
    def prob_bound(params, dist, lower, upper, mass):
        params = get_params(dist, params, none_idx, fixed_params)
        dist._parametrization(**params)
        if dist.kind == "discrete":
            lower -= 1
        cdf0 = dist.cdf(lower)
        cdf1 = dist.cdf(upper)
        return (cdf1 - cdf0) - mass

    def stat_bound(params, dist, fixed_stat):
        params = get_params(dist, params, none_idx, fixed_params)
        dist._parametrization(**params)
        return getattr(dist, fixed_stat[0])() - fixed_stat[1]

    def entropy_loss(params, dist):
        params = get_params(dist, params, none_idx, fixed_params)
        dist._parametrization(**params)
        return -dist.entropy()

    cons = [{"type": "eq", "fun": prob_bound, "args": (dist, lower, upper, mass)}]
    if fixed_stat:
        cons.append({"type": "eq", "fun": stat_bound, "args": (dist, fixed_stat)})

    bounds = np.array(dist.params_support)[none_idx]
    current_params = np.array(dist.params)[none_idx]

    init_vals_list = [current_params]
    for scale in [0.75, 0.9, 1.1, 1.25]:
        perturbed = np.clip(current_params * scale, [b[0] for b in bounds], [b[1] for b in bounds])
        init_vals_list.append(perturbed)

    all_results = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Values in x were outside bounds")

        try:
            for init_vals in init_vals_list:
                opt = minimize(
                    entropy_loss, x0=init_vals, bounds=bounds, args=(dist,), constraints=cons
                )
                all_results.append(opt)
        except Exception:
            pass

    best_opt = None
    best_entropy = -np.inf

    for opt in all_results:
        constraint_error = abs(prob_bound(opt.x, dist, lower, upper, mass))
        if fixed_stat:
            constraint_error = max(constraint_error, abs(stat_bound(opt.x, dist, fixed_stat)))
        if constraint_error < 1e-4:
            current_entropy = -opt.fun
            if current_entropy > best_entropy:
                best_entropy = current_entropy
                best_opt = opt

    if best_opt is None:
        best_opt = all_results[0]

    params = get_params(dist, best_opt.x, none_idx, fixed_params)
    dist._parametrization(**params)
    return best_opt


def get_params(dist, params, none_idx, fixed):
    params_ = {}
    pdx = 0
    fdx = 0
    for idx in range(len(dist.params)):
        name = dist.param_names[idx]
        if idx in none_idx:
            params_[name] = params[pdx]
            pdx += 1
        else:
            params_[name] = fixed[fdx]
            fdx += 1

    return params_


def optimize_quartile(dist, x_vals, none_idx, fixed):
    def func(params, dist, x_vals):
        params = get_params(dist, params, none_idx, fixed)
        dist._parametrization(**params)
        loss = dist.cdf(x_vals) - [0.25, 0.5, 0.75]
        return loss

    init_vals = np.array(dist.params)[none_idx]
    bounds = np.array(dist.params_support)[none_idx]
    bounds = list(zip(*bounds))

    opt = least_squares(func, x0=init_vals, args=(dist, x_vals), bounds=bounds)
    params = get_params(dist, opt["x"], none_idx, fixed)
    dist._parametrization(**params)
    return opt


def optimize_pdf(dist, x_vals, epdf, x_min, step, none_idx, fixed):
    if dist.kind == "discrete":
        # Derive both edges from the grid origin so adjacent columns share an edge.
        columns = np.rint((np.asarray(x_vals) - x_min) / step - 0.5)
        # A half-open bin [a, b) contains integers from ceil(a) through ceil(b) - 1.
        lower = np.ceil(x_min + columns * step) - 1
        upper = np.ceil(x_min + (columns + 1) * step) - 1

    def func(params):
        params = get_params(dist, params, none_idx, fixed)
        dist._parametrization(**params)
        if dist.kind == "discrete":
            mass = dist.cdf(upper) - dist.cdf(lower)
        else:
            mass = dist.pdf(x_vals) * step
        return mass - epdf

    init_vals = np.array(dist.params)[none_idx]
    bounds = np.array(dist.params_support)[none_idx]
    bounds = list(zip(*bounds))

    opt = least_squares(func, x0=init_vals, bounds=bounds)
    params = get_params(dist, opt["x"], none_idx, fixed)
    dist._parametrization(**params)
    loss = opt["cost"]
    return loss


def optimize_moments(dist, moments, target, none_idx, fixed):
    def func(params):
        params = get_params(dist, params, none_idx, fixed)
        dist._parametrization(**params)
        vals = dist.moments(moments)
        return np.sum((vals - target) ** 2)

    init_vals = np.array(dist.params)[none_idx]
    bounds = np.array(dist.params_support)[none_idx]

    opt = minimize(func, init_vals, bounds=bounds, method="powell")
    params = get_params(dist, opt["x"], none_idx, fixed)
    dist._parametrization(**params)
    return opt


def optimize_quantiles(dist, quantiles, target, none_idx, fixed):
    def func(params):
        params = get_params(dist, params, none_idx, fixed)
        dist._parametrization(**params)
        vals = dist.ppf(quantiles)
        return np.sum((vals - target) ** 2)

    init_vals = np.array(dist.params)[none_idx]
    bounds = np.array(dist.params_support)[none_idx]

    opt = minimize(func, init_vals, bounds=bounds, method="powell")
    params = get_params(dist, opt["x"], none_idx, fixed)
    dist._parametrization(**params)
    return opt


def optimize_mean_sigma(dist, mean, sigma, params=None):
    def func(params, dist, mean, sigma):
        params = get_params(dist, params, none_idx, fixed)
        dist._parametrization(**params)
        loss = abs(dist.mean() - mean) + abs(dist.std() - sigma)
        return loss

    none_idx, fixed = get_fixed_params(dist)

    if params is not None:
        dist._update(*params)
    else:
        name = dist.__class__.__name__
        if name == "Truncated":
            vals = copy(default_vals["Truncated"])
            vals.update(default_vals[dist.dist.__class__.__name__])
            dist._parametrization(**vals)
        else:
            dist._update(**default_vals[name])

    init_vals = np.array(dist.params)[none_idx]

    if dist.__class__.__name__ in ["HyperGeometric"]:
        opt = least_squares(func, x0=init_vals, args=(dist, mean, sigma))
    else:
        bounds = np.array(dist.params_support)[none_idx]
        bounds = list(zip(*bounds))
        if dist.__class__.__name__ in ["DiscreteWeibull"]:
            opt = least_squares(
                func, x0=init_vals, args=(dist, mean, sigma), bounds=bounds, loss="soft_l1"
            )
        else:
            opt = least_squares(func, x0=init_vals, args=(dist, mean, sigma), bounds=bounds)

    params = get_params(dist, opt["x"], none_idx, fixed)
    dist._parametrization(**params)
    return opt


def optimize_moments_rice(mean, std_dev):
    """
    Moment matching for the Rice distribution.

    This function uses the Koay inversion technique, see: https://doi.org/10.1016/j.jmr.2006.01.016
    and https://en.wikipedia.org/wiki/Rice_distribution
    """
    ratio = mean / std_dev

    if ratio < 1.913:  # Rayleigh distribution
        nu = np.finfo(float).eps
        sigma = 0.655 * std_dev
    else:

        def xi(theta):
            return (
                2
                + theta**2
                - np.pi
                / 8
                * np.exp(-(theta**2) / 2)
                * ((2 + theta**2) * i0(theta**2 / 4) + theta**2 * i1(theta**2 / 4)) ** 2
            )

        def fpf(theta):
            return (xi(theta) * (1 + ratio**2) - 2) ** 0.5

        def func(theta):
            theta0 = theta[0]
            return abs(fpf(theta0) - theta0)

        theta0 = float(fpf(1.0))
        theta = minimize(func, x0=np.array([theta0]), bounds=[(0, None)]).x.item()
        xi_theta = xi(theta)
        sigma = std_dev / xi_theta**0.5
        nu = (mean**2 + (xi_theta - 2) * sigma**2) ** 0.5

    return float(nu), float(sigma)


def optimize_ml(dist, sample, none_idx=None):
    if none_idx is None:
        none_idx = list(range(len(dist.param_names)))

    def negll(params, dist, sample, none_idx, fixed_params):
        params = get_params(dist, params, none_idx, fixed_params)
        params = np.array([params[name] for name in dist.param_names], dtype=float)
        if not np.all(np.isfinite(params)):
            return np.inf
        dist._update(*params)
        return -dist.logpdf(sample).sum()

    dist._fit_moments(np.mean(sample), np.std(sample))
    current_params = np.asarray(dist.params, dtype=float)
    fixed_params = [value for idx, value in enumerate(current_params) if idx not in none_idx]
    init_vals = current_params[none_idx]
    bounds = np.array(dist.params_support)[none_idx]

    opt = minimize(
        negll,
        x0=init_vals,
        bounds=bounds,
        args=(dist, sample, none_idx, fixed_params),
    )

    params = get_params(dist, opt["x"], none_idx, fixed_params)
    dist._update(*[params[name] for name in dist.param_names])

    return opt


def optimize_dirichlet_mode(lower_bounds, mode, target_mass, _dist):
    def prob_approx(tau, lower_bounds, mode, _dist):
        alpha = [1 + tau * mode_i for mode_i in mode]
        a_0 = sum(alpha)
        marginal_prob_list = []
        for a_i, lbi in zip(alpha, lower_bounds):
            _dist._parametrization(a_i, a_0 - a_i)
            marginal_prob_list.append(_dist.cdf(lbi))

        mean_cdf = np.mean(marginal_prob_list)
        return mean_cdf, alpha

    tau = 1
    new_prob, alpha = prob_approx(tau, lower_bounds, mode, _dist)

    while abs(new_prob - target_mass) > 0.0001:
        if new_prob < target_mass:
            tau -= 0.5 * tau
        else:
            tau += 0.5 * tau

        new_prob, alpha = prob_approx(tau, lower_bounds, mode, _dist)

    return new_prob, alpha


def find_hdi(dist, mass):
    """Find the highest density interval (HDI) for a distribution."""
    if dist.kind == "continuous":
        lower, upper = continuous_hdi(dist, mass)
    else:
        x_vals = dist.xvals("full")
        if len(x_vals) < 199:
            lower, upper = discrete_hdi(dist, mass, x_vals)
        else:
            # For discrete distributions with many values, use continuous approximation
            lower, upper = continuous_hdi(dist, mass)

        lower = int(lower)
        upper = int(upper)

    return lower, upper


def discrete_hdi(dist, mass, x_vals):
    """Find the highest density interval for a discrete distribution."""
    pmf_vals = dist.pdf(x_vals)

    sorted_idx = np.argsort(pmf_vals)[::-1]
    sorted_vals = x_vals[sorted_idx]
    sorted_pmf = pmf_vals[sorted_idx]

    total = 0.0
    hdi_vals = []
    for val, prob in zip(sorted_vals, sorted_pmf):
        total += prob
        hdi_vals.append(val)
        if total >= mass:
            break

    return min(hdi_vals), max(hdi_vals)


def continuous_hdi(dist, mass):
    """Find the highest density interval for a continuous distribution."""

    def interval_loss(params):
        cdf = dist.cdf(params)
        loss = (cdf[1] - cdf[0] + censored_mass) - mass
        return loss

    def interval_short(params):
        if params[1] < params[0]:
            return np.inf
        return params[1] - params[0]

    cons = {
        "type": "eq",
        "fun": interval_loss,
    }
    lower, upper = dist.support
    name = dist.__class__.__name__
    if name in ["Censored"]:
        censored_mass = dist.pdf(lower) + dist.pdf(upper)
    else:
        censored_mass = 0
    init_vals = dist.eti(mass=mass, fmt="none")
    bounds = [(lower, upper)]
    opt = minimize(interval_short, x0=init_vals, bounds=bounds, constraints=cons)

    return opt.x


def optimize_pymc_model(
    fmodel,
    target,
    num_draws,
    opt_iterations,
    initial_guess,
    rng,
):
    prior_array = np.zeros((opt_iterations, len(initial_guess)))

    for idx in range(opt_iterations + 1):
        # can we sample systematically from these and less random?
        # This should be more flexible and allow other targets than just
        # a PreliZ distribution
        if isinstance(target, list):
            obs = get_weighted_rvs(target, num_draws, rng)
        else:
            obs = target.rvs(num_draws, idx)
        result = minimize(
            fmodel,
            initial_guess,
            tol=0.001,
            method="powell",
            args=(obs),
        )
        # To help minimize the effect of priors we don't save the first result
        # and instead we use it as the initial guess for the next optimization
        # Updating the initial guess also helps reduce computational times
        if idx:
            prior_array[idx - 1] = result.x
        initial_guess = result.x

    return prior_array


def relative_error(dist, lower, upper, required_mass):
    if dist.kind == "discrete":
        lower -= 1
    computed_mass = dist.cdf(upper) - dist.cdf(lower)
    return abs((computed_mass - required_mass) / required_mass * 100), computed_mass


def fit_to_epdf(selected_distributions, x_vals, epdf, mean, std, x_min, x_max, step, extra_pros):
    """
    Minimize the difference between fitted and empirical column masses.

    Minimization is done over a grid of values defined by x_min and x_max. The values in `epdf`
    are probability masses of columns of width `step`. This function is intended to be used with
    pz.roulette
    """
    fitted = Loss(len(selected_distributions))
    for dist in selected_distributions:
        if dist.__class__.__name__ in extra_pros:
            try:
                dist._parametrization(**extra_pros[dist.__class__.__name__])
            except TypeError:
                pass
        if dist.__class__.__name__ == "BetaScaled":
            update_bounds_beta_scaled(dist, x_min, x_max)

        if dist._check_endpoints(x_min, x_max, raise_error=False):
            none_idx, fixed = get_fixed_params(dist)
            dist._fit_moments(mean, std)
            loss = optimize_pdf(dist, x_vals, epdf, x_min, step, none_idx, fixed)

            fitted.update(loss, dist)

    return fitted.dist


def fit_to_sample(selected_distributions, sample, x_min, x_max):
    """Maximize the likelihood given a sample."""
    fitted = Loss(len(selected_distributions))
    for dist in selected_distributions:
        if dist.__class__.__name__ in ["BetaScaled", "TruncatedNormal"]:
            update_bounds_beta_scaled(dist, x_min, x_max)

        loss = np.inf
        if dist._check_endpoints(x_min, x_max, raise_error=False):
            if sample.ndim > 1:
                dists = []
                neg_logpdf = 0
                for s in sample:
                    dist_i = copy(dist)
                    dist_i._fit_mle(s)
                    neg_logpdf += -dist_i.logpdf(s).sum()
                    dists.append(dist_i)
                new_dict = {}
                for d in dists:
                    params = d.params_dict
                    for k, v in params.items():
                        if k in new_dict:
                            new_dict[k].append(v)
                        else:
                            new_dict[k] = [v]

                dist._parametrization(**{k: np.asarray(v) for k, v in new_dict.items()})
            else:
                dist._fit_mle(sample)
                neg_logpdf = -dist.logpdf(sample).sum()
            corr = get_penalization(sample.size, dist)
            loss = neg_logpdf + corr
        fitted.update(loss, dist)

    return fitted


def fit_to_quartile(selected_distributions, q1, q2, q3, extra_pros):
    error = np.inf
    fitted_dist = None

    for distribution in selected_distributions:
        if distribution.__class__.__name__ in extra_pros:
            distribution._parametrization(**extra_pros[distribution.__class__.__name__])
            if distribution.__class__.__name__ == "BetaScaled":
                update_bounds_beta_scaled(
                    distribution,
                    extra_pros[distribution.__class__.__name__]["lower"],
                    extra_pros[distribution.__class__.__name__]["upper"],
                )
        if distribution._check_endpoints(q1, q3, raise_error=False):
            none_idx, fixed = get_fixed_params(distribution)

            distribution._fit_moments(mean=q2, sigma=(q3 - q1) / 1.35)

            optimize_quartile(distribution, (q1, q2, q3), none_idx, fixed)

            r_error, _ = relative_error(distribution, q1, q3, 0.5)
            if r_error < error:
                fitted_dist = distribution
                error = r_error

    return fitted_dist


def update_bounds_beta_scaled(dist, x_min, x_max):
    dist.lower = x_min
    dist.upper = x_max
    dist.support = (x_min, x_max)
    return dist


def get_penalization(n, dist):
    """
    AIC with a correction for small sample sizes.

    Burnham, K. P.; Anderson, D. R. (2004),
    "Multimodel inference: understanding AIC and BIC in Model Selection"
    https://doi.org/10.1177/0049124104268
    """
    k = len(dist.params)
    return k + ((k + 1) * k) / (-k + n - 1)


class Loss:
    def __init__(self, size=None):
        self.old_loss = np.inf
        self.dist = None
        self.count = 0
        self.distributions = np.empty(size, dtype=object)
        self.losses = np.empty(size)

    def update(self, loss, dist):
        self.distributions[self.count] = dist
        self.losses[self.count] = loss
        self.count += 1
        if loss < self.old_loss:
            self.old_loss = loss
            self.dist = dist


def get_fixed_params(distribution):
    none_idx = []
    fixed = []
    for idx, p_n in enumerate(distribution.param_names):
        value = getattr(distribution, p_n)
        if value is None:
            none_idx.append(idx)
        else:
            fixed.append(value)
    return none_idx, fixed


def find_kappa(data, mu):
    ere = np.mean(np.cos(mu - data))

    if ere > 0:

        def solve_for_kappa(kappa):
            return i1e(kappa) / i0e(kappa) - ere

        root_res = root_scalar(
            solve_for_kappa, method="brentq", bracket=(np.finfo(float).tiny, 1e16)
        )
        return root_res.root
    else:
        return np.finfo(float).tiny


def find_mode(distribution):
    """
    Find mode of a distribution through numerical optimization.

    Parameters
    ----------
    distribution : Distribution
        Distribution object that has pdf method

    Returns
    -------
    float
        Mode of the distribution
    """

    def negative_pdf(x):
        return -distribution.pdf(x)

    bounds = distribution._finite_endpoints("full")
    result = minimize_scalar(negative_pdf, bounds=bounds, method="bounded")
    return result.x


def find_discrete_mode(dist):
    """
    Find mode for a discrete distribution from its pmf.

    Parameters
    ----------
    dist : Distribution
        PreliZ distribution object

    Returns
    -------
    int
        Mode of the distribution
    """
    best_logpmf = -np.inf
    mode = None
    for x_vals in discrete_xval_batches(dist, "full"):
        logpmf = dist.logpdf(x_vals)
        idx = np.argmax(logpmf)
        if mode is None or logpmf[idx] > best_logpmf:
            best_logpmf = logpmf[idx]
            mode = int(x_vals[idx])
    if mode is None:
        raise ValueError("The support contains no integer values.")
    return mode


def find_ppf(dist, q):
    q = np.atleast_1d(q)
    ppf = np.zeros_like(q)
    lower, upper = dist.support
    for idx, q_i in enumerate(q):
        if q_i < 0:
            ppf[idx] = np.nan
        elif q_i > 1:
            ppf[idx] = np.nan
        elif q_i == 0:
            if dist.kind == "discrete":
                ppf[idx] = lower - 1
            else:
                ppf[idx] = lower
        elif q_i == 1:
            ppf[idx] = upper
        elif dist.__class__.__name__ in ["HyperGeometric", "BetaBinomial"]:
            ppf[idx] = _ppf_single(dist, q_i) + 1
        else:
            ppf[idx] = _ppf_single(dist, q_i)
    return ppf[0] if len(ppf) == 1 else ppf


def _ppf_single(dist, q):
    def func(x, dist, q):
        return dist.cdf(x) - q

    factor = 10.0
    left, right = dist.support

    left = min(-factor, right)
    while func(left, dist, q) > 0.0:
        left, right = left * factor, left

    right = max(factor, left)
    while func(right, dist, q) < 0.0:
        left, right = right, right * factor

    return brentq(func, left, right, args=(dist, q))


def get_weighted_rvs(target, size, rng):
    targets = [t[0] for t in target]
    weights = [t[1] for t in target]
    target_rnd_choices = rng.choice(len(targets), size=size, p=weights)
    samples = [target.rvs(size, random_state=rng) for target in targets]
    return np.choose(target_rnd_choices, samples)
