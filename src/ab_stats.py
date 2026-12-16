"""Statistical tests for an A/B test, written out step by step with scipy.

Every function returns a plain dict so the results are easy to print or save.
"""

import numpy as np
from scipy import stats


def srm_check(n_control: int, n_treatment: int, expected_share: float = 0.5) -> dict:
    """Sample ratio mismatch: is the split between groups what the design intended?

    A chi-square goodness-of-fit test compares the observed group sizes with the
    sizes expected from the planned split (50/50 by default).
    """
    total = n_control + n_treatment
    expected = [total * expected_share, total * (1 - expected_share)]
    chi2, p_value = stats.chisquare([n_control, n_treatment], f_exp=expected)
    return {"n_control": n_control, "n_treatment": n_treatment,
            "control_share": n_control / total, "chi2": chi2, "p_value": p_value}


def two_proportion_ztest(successes_a: int, n_a: int, successes_b: int, n_b: int,
                         alpha: float = 0.05) -> dict:
    """Compare two rates (e.g. retention) with a two-sided z-test.

    The test uses the pooled rate (the null hypothesis says both groups share one rate);
    the confidence interval for the difference uses each group's own rate.
    Difference = B - A.
    """
    p_a, p_b = successes_a / n_a, successes_b / n_b
    diff = p_b - p_a

    p_pool = (successes_a + successes_b) / (n_a + n_b)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    z = diff / se_pool
    p_value = 2 * stats.norm.sf(abs(z))

    se_diff = np.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    return {"rate_a": p_a, "rate_b": p_b, "diff": diff, "relative_change": diff / p_a,
            "z": z, "p_value": p_value,
            "ci_low": diff - z_crit * se_diff, "ci_high": diff + z_crit * se_diff}


def bootstrap_rate_diff(successes_a: int, n_a: int, successes_b: int, n_b: int,
                        n_boot: int = 10_000, seed: int = 42) -> dict:
    """Bootstrap the difference in rates (B - A).

    Resampling n yes/no outcomes with replacement gives a count of successes that
    follows a binomial distribution, so we draw that count directly: same result,
    much faster than resampling 45,000 rows 10,000 times.
    """
    rng = np.random.default_rng(seed)
    boot_a = rng.binomial(n_a, successes_a / n_a, n_boot) / n_a
    boot_b = rng.binomial(n_b, successes_b / n_b, n_boot) / n_b
    diffs = boot_b - boot_a
    return {"diffs": diffs,
            "ci_low": np.percentile(diffs, 2.5), "ci_high": np.percentile(diffs, 97.5),
            "prob_b_lower": float(np.mean(diffs < 0))}


def compare_skewed_metric(values_a: np.ndarray, values_b: np.ndarray,
                          n_boot: int = 2_000, seed: int = 42) -> dict:
    """Compare a heavy-tailed metric (e.g. game rounds).

    Mann-Whitney U asks whether one group tends to have larger values, without
    assuming a normal distribution. A bootstrap gives a 95% interval for the
    difference in means (B - A).
    """
    u_stat, p_value = stats.mannwhitneyu(values_a, values_b, alternative="two-sided")
    rng = np.random.default_rng(seed)
    mean_diffs = np.empty(n_boot)
    for i in range(n_boot):
        mean_diffs[i] = (rng.choice(values_b, len(values_b)).mean()
                         - rng.choice(values_a, len(values_a)).mean())
    return {"median_a": float(np.median(values_a)), "median_b": float(np.median(values_b)),
            "mean_a": float(values_a.mean()), "mean_b": float(values_b.mean()),
            "u_stat": u_stat, "p_value": p_value,
            "mean_diff_ci_low": np.percentile(mean_diffs, 2.5),
            "mean_diff_ci_high": np.percentile(mean_diffs, 97.5)}


def minimum_detectable_effect(baseline_rate: float, n_per_group: int,
                              alpha: float = 0.05, power: float = 0.80) -> float:
    """Smallest absolute change in a rate the test can reliably detect.

    MDE = (z_alpha/2 + z_power) * sqrt(2 * p * (1 - p) / n)
    """
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_power = stats.norm.ppf(power)
    return (z_alpha + z_power) * np.sqrt(2 * baseline_rate * (1 - baseline_rate) / n_per_group)


def holm_adjust(p_values: list) -> list:
    """Holm correction: adjust p-values when several metrics are tested at once."""
    order = np.argsort(p_values)
    m = len(p_values)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, value)
        adjusted[idx] = running_max
    return adjusted.tolist()
