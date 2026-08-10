import pandas as pd

import black_box_revelations as bbr
from black_box_revelations_stats import (
    holm_adjustment,
    stats_backend_policy,
    student_t_cdf,
    student_t_ppf,
    two_group_difference,
    wilson_interval,
)
import black_box_revelations_stats as stats_toolkit


def test_stats_toolkit_matches_reference_values():
    assert round(student_t_ppf(0.975, 10), 6) == round(2.2281388519649385, 6)
    assert round(student_t_cdf(2.0, 10), 6) == round(0.9633059826146297, 6)
    assert round(wilson_interval(50, 100)[0], 6) == round(0.4038315303659957, 6)
    assert round(wilson_interval(50, 100)[1], 6) == round(0.5961684696340044, 6)
    assert holm_adjustment([0.01, 0.04, 0.2]) == [0.03, 0.08, 0.2]


def test_monolith_keeps_stats_backward_compatible_aliases():
    left = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    right = pd.Series([2.0, 4.0, 6.0, 8.0, 10.0])

    direct = two_group_difference(left, right)
    compatibility = bbr._two_group_difference(left, right)

    assert direct["difference"] == compatibility["difference"]
    assert direct["ci_low"] == compatibility["ci_low"]
    assert direct["ci_high"] == compatibility["ci_high"]
    assert direct["p_value"] == compatibility["p_value"]


def test_stats_backend_policy_is_explicit():
    policy = stats_backend_policy()

    assert policy["preferred_backend"] == "scipy.stats"
    assert policy["active_backend"] in {"scipy.stats", "zero_dependency_fallback"}
    assert policy["fallback_backend"] == "regularized incomplete beta + binary search"


def test_student_t_fallback_matches_reference_when_scipy_is_disabled():
    original = stats_toolkit.SCIPY_STATS_BACKEND
    stats_toolkit.SCIPY_STATS_BACKEND = None
    try:
        assert abs(stats_toolkit.student_t_ppf(0.975, 30) - 2.0422724563012373) < 1e-9
        assert abs(stats_toolkit.student_t_cdf(3.0, 30) - 0.997305069033212) < 1e-7
    finally:
        stats_toolkit.SCIPY_STATS_BACKEND = original
