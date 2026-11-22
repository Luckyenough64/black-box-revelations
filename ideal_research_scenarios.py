"""Синтетические датафреймы для проверки исследовательского навигатора."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from black_box_revelations import reveal_dataframe


def make_ideal_did_dataframe() -> pd.DataFrame:
    rows = []
    for unit in range(30):
        treated_unit = unit < 15
        for period in range(8):
            post = period >= 4
            rows.append(
                {
                    "unit_id": f"u{unit}",
                    "day": pd.Timestamp("2026-01-01") + pd.Timedelta(days=period),
                    "feature_flag": int(treated_unit and post),
                    "target_metric": 20 + period * 0.8 + unit * 0.05 + (6 if treated_unit and post else 0),
                    "baseline_score": 10 + unit % 7,
                }
            )
    return pd.DataFrame(rows)


def make_did_pretrend_violation_dataframe() -> pd.DataFrame:
    """Нарушает параллельную динамику до события при сохранении формы DiD-панели."""
    frame = make_ideal_did_dataframe().copy()
    treated_units = set(frame.loc[frame["feature_flag"] == 1, "unit_id"])
    event_date = frame.loc[frame["feature_flag"] == 1, "day"].min()
    pre_mask = frame["unit_id"].isin(treated_units) & (frame["day"] < event_date)
    pre_index = (frame.loc[pre_mask, "day"] - frame.loc[pre_mask, "day"].min()).dt.days
    frame.loc[pre_mask, "target_metric"] += pre_index.to_numpy(dtype=float) * 8.0
    return frame


def make_ideal_staggered_did_dataframe() -> pd.DataFrame:
    rows = []
    for unit in range(40):
        adoption_period = 4 + unit % 3 if unit < 30 else None
        for period in range(10):
            treated = adoption_period is not None and period >= adoption_period
            rows.append(
                {
                    "unit_id": f"u{unit}",
                    "day": pd.Timestamp("2026-01-01") + pd.Timedelta(days=period),
                    "feature_flag": int(treated),
                    "target_metric": 30 + period * 0.5 + unit * 0.03 + (4 if treated else 0),
                    "baseline_score": 8 + unit % 5,
                }
            )
    return pd.DataFrame(rows)


def make_ideal_survival_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(180)],
            "duration_days": [5 + i % 45 for i in range(180)],
            "churn_event": [1 if i % 4 in {0, 1} else 0 for i in range(180)],
            "age": [20 + i % 35 for i in range(180)],
            "monthly_spend": [80 + i % 30 for i in range(180)],
        }
    )


def make_non_proportional_hazards_dataframe() -> pd.DataFrame:
    rows = []
    for index in range(300):
        risk_group = index % 2
        duration = 2 + index % 20 if risk_group == 0 else 40 + index % 20
        event = int(index % 11 != 0)
        rows.append(
            {
                "duration_days": duration,
                "churn_event": event,
                "feature_flag": risk_group,
                "baseline_score": index % 7,
            }
        )
    return pd.DataFrame(rows)


def make_ideal_propensity_dataframe() -> pd.DataFrame:
    rows = []
    for i in range(240):
        treatment = i % 2
        age = 25 + i % 30
        tenure = 3 + i % 24
        rows.append(
            {
                "user_id": f"u{i}",
                "feature_flag": treatment,
                "target_metric": 10 + (i % 9) + treatment * 2,
                "age": age,
                "tenure_months": tenure,
                "previous_activity": 40 + i % 17,
            }
        )
    return pd.DataFrame(rows)


def make_ideal_ols_dataframe() -> pd.DataFrame:
    """Создаёт компактный OLS-кейс с категориальным фактором и повторными сотрудниками."""
    rows = []
    formats = ["Remote", "Hybrid", "Office"]
    format_effect = {"Remote": 0.0, "Hybrid": 0.8, "Office": 1.4}
    for employee in range(90):
        work_format = formats[employee % 3]
        baseline = 5 + employee % 11
        for month in range(3):
            rows.append(
                {
                    "employee_id": f"e{employee}",
                    "work_format": work_format,
                    "target_metric": 20 + format_effect[work_format] + baseline * 0.3 + month * 0.2 + (employee % 5) * 0.05,
                    "baseline_score": baseline,
                    "tenure_months": 3 + employee % 36,
                }
            )
    return pd.DataFrame(rows)


def make_ideal_logistic_dataframe() -> pd.DataFrame:
    """Создаёт устойчивый бинарный кейс с категориальным фактором и повторными сущностями."""
    rows = []
    channels = ["Email", "Push", "SMS"]
    channel_effect = {"Email": 0.0, "Push": 1.2, "SMS": 0.6}
    for customer in range(120):
        channel = channels[customer % 3]
        baseline = customer % 10
        for period in range(4):
            noise = (((customer * 17 + period * 11) % 20) - 10) / 4
            latent_score = channel_effect[channel] + baseline * 0.35 + period * 0.15 + noise
            rows.append(
                {
                    "customer_id": f"c{customer}",
                    "contact_channel": channel,
                    "conversion": int(latent_score >= 1.8),
                    "baseline_activity": baseline,
                    "customer_age": 18 + customer % 45,
                }
            )
    return pd.DataFrame(rows)


def make_ideal_poisson_dataframe() -> pd.DataFrame:
    """Создаёт счётчик событий с разной длительностью наблюдения и повторными сущностями."""
    rows = []
    channels = ["Organic", "Paid"]
    for account in range(100):
        channel = channels[account % 2]
        baseline = 1 + account % 6
        for period in range(4):
            exposure_days = 10 + (account + period) % 21
            rate = 0.18 + 0.08 * (channel == "Paid") + 0.015 * baseline
            deterministic_noise = ((account * 7 + period * 5) % 5) - 2
            events = max(0, round(exposure_days * rate + deterministic_noise))
            rows.append(
                {
                    "account_id": f"a{account}",
                    "traffic_channel": channel,
                    "events_count": events,
                    "days_observed": exposure_days,
                    "baseline_activity": baseline,
                }
            )
    return pd.DataFrame(rows)


def make_ideal_ab_dataframe() -> pd.DataFrame:
    pre_activity = [(i // 2) % 10 for i in range(300)]
    experiment_group = [0, 1] * 150
    return pd.DataFrame(
        {
            "user_id": [f"u{i}" for i in range(300)],
            "experiment_group": experiment_group,
            "randomization_unit": [f"u{i}" for i in range(300)],
            "conversion": [
                int(baseline + 2 * treatment >= 7)
                for baseline, treatment in zip(pre_activity, experiment_group)
            ],
            "pre_activity": pre_activity,
            "expected_treatment_share": [0.5] * 300,
        }
    )


def make_ideal_multi_variant_ab_dataframe() -> pd.DataFrame:
    """Создаёт три экспериментальные группы для проверки семейства сравнений."""
    rows = 450
    groups = ["control", "variant_a", "variant_b"] * (rows // 3)
    thresholds = {"control": 3, "variant_a": 4, "variant_b": 5}
    return pd.DataFrame(
        {
            "randomization_unit": [f"u{i}" for i in range(rows)],
            "experiment_group": groups,
            "conversion": [
                int((i % 10) < thresholds[group])
                for i, group in enumerate(groups)
            ],
            "pre_activity": [i % 7 for i in range(rows)],
        }
    )


def make_ideal_iv_dataframe() -> pd.DataFrame:
    rows = []
    for i in range(400):
        lottery = i % 2
        baseline = (i * 7) % 13
        compliance_noise = int(i % 10 == 0)
        treatment = lottery if not compliance_noise else 1 - lottery
        rows.append(
            {
                "user_id": f"u{i}",
                "assignment_lottery": lottery,
                "feature_flag": treatment,
                "target_metric": 15 + baseline * 0.4 + treatment * 4 + (i % 5) * 0.1,
                "baseline_score": baseline,
            }
        )
    return pd.DataFrame(rows)


def make_ideal_rd_dataframe() -> pd.DataFrame:
    rows = []
    for i in range(260):
        score = i - 130
        above = int(score >= 0)
        rows.append(
            {
                "applicant_id": f"a{i}",
                "eligibility_score": score,
                "threshold_cutoff": 0,
                "target_metric": 50 + score * 0.05 + above * 5,
                "pre_score": score * 0.2,
            }
        )
    return pd.DataFrame(rows)


def make_ideal_time_series_dataframe() -> pd.DataFrame:
    rows = []
    for day in range(120):
        post = int(day >= 70)
        rows.append(
            {
                "day": pd.Timestamp("2026-01-01") + pd.Timedelta(days=day),
                "campaign_launch": pd.Timestamp("2026-03-12") if post else pd.NaT,
                "target_metric": 100 + day * 0.2 + post * 12 + (day % 7),
                "control_metric": 80 + day * 0.15 + (day % 5),
            }
        )
    return pd.DataFrame(rows)


def make_ideal_synthetic_control_dataframe() -> pd.DataFrame:
    rows = []
    for unit in range(8):
        treated = unit == 0
        for day in range(90):
            post = day >= 55
            rows.append(
                {
                    "store_id": f"s{unit}",
                    "day": pd.Timestamp("2026-01-01") + pd.Timedelta(days=day),
                    "rollout_date": pd.Timestamp("2026-02-25") if treated and post else pd.NaT,
                    "target_metric": 60 + day * 0.1 + unit * 1.5 + (10 if treated and post else 0),
                    "baseline_sales": 50 + unit * 1.2 + day * 0.08,
                }
            )
    return pd.DataFrame(rows)


def make_ideal_dml_dr_dataframe() -> pd.DataFrame:
    """Создаёт наблюдательный кейс с измеренным смешением и хорошим пересечением групп."""
    rows = []
    for i in range(600):
        baseline = ((i * 7) % 23) / 5
        previous_activity = ((i * 11) % 29) / 6
        treatment = int((baseline + previous_activity + i % 3) % 4 > 1.8)
        rows.append(
            {
                "user_id": f"u{i}",
                "feature_flag": treatment,
                "target_metric": 20 + 3 * treatment + 1.2 * baseline + 0.8 * previous_activity + (i % 7) * 0.2,
                "baseline_score": baseline,
                "previous_activity": previous_activity,
                "age": 20 + i % 35,
            }
        )
    return pd.DataFrame(rows)


def make_weak_iv_dataframe() -> pd.DataFrame:
    """Создаёт явно названный, но практически бесполезный инструмент."""
    df = make_ideal_iv_dataframe()
    df["feature_flag"] = [int(index % 4 in {1, 2}) for index in range(len(df))]
    return df


def make_one_sided_rd_dataframe() -> pd.DataFrame:
    """Оставляет слишком мало наблюдений справа от RD-порога."""
    df = make_ideal_rd_dataframe()
    return df[df["eligibility_score"] <= 5].reset_index(drop=True)


def make_short_post_its_dataframe() -> pd.DataFrame:
    """Оставляет недостаточно временных точек после вмешательства."""
    return make_ideal_time_series_dataframe().iloc[:75].reset_index(drop=True)


def make_synthetic_control_without_donors_dataframe() -> pd.DataFrame:
    """Оставляет обработанную сущность и только двух доноров."""
    df = make_ideal_synthetic_control_dataframe()
    return df[df["store_id"].isin(["s0", "s1", "s2"])].reset_index(drop=True)


def make_dml_without_residual_treatment_variance_dataframe() -> pd.DataFrame:
    """Делает воздействие точной линейной функцией одного из факторов сравнения."""
    rows = []
    for i in range(320):
        treatment = i % 2
        rows.append(
            {
                "user_id": f"u{i}",
                "feature_flag": treatment,
                "target_metric": 20 + treatment * 3 + (i % 7) * 0.2,
                "baseline_score": treatment,
                "previous_activity": i % 11,
                "age": 20 + i % 30,
            }
        )
    return pd.DataFrame(rows)


def make_poor_overlap_dr_dataframe() -> pd.DataFrame:
    """Создаёт наблюдательные группы почти без пересечения факторов сравнения."""
    rows = []
    for i in range(300):
        treatment = int(i >= 150)
        rows.append(
            {
                "user_id": f"u{i}",
                "feature_flag": treatment,
                "target_metric": 10 + treatment * 2 + i % 5,
                "baseline_score": 100 * treatment + i % 3,
                "previous_activity": 80 * treatment + i % 4,
                "age": 20 + i % 30,
            }
        )
    return pd.DataFrame(rows)


def make_ab_srm_failure_dataframe() -> pd.DataFrame:
    """Создаёт эксперимент с явным нарушением плановой аллокации 50/50."""
    rows = 300
    return pd.DataFrame(
        {
            "randomization_unit": [f"u{i}" for i in range(rows)],
            "experiment_group": [0] * 60 + [1] * 240,
            "conversion": [i % 2 for i in range(rows)],
            "expected_treatment_share": [0.5] * rows,
            "pre_activity": [i % 9 for i in range(rows)],
        }
    )


def make_ab_baseline_imbalance_dataframe() -> pd.DataFrame:
    """Создаёт сильный дисбаланс признака до эксперимента между группами."""
    frame = make_ideal_ab_dataframe().copy()
    frame["pre_activity"] = frame["pre_activity"] + frame["experiment_group"] * 100.0
    return frame


def make_ab_differential_attrition_dataframe() -> pd.DataFrame:
    """Создаёт эксперимент с существенно разной потерей результата по группам."""
    rows = 240
    groups = [0, 1] * (rows // 2)
    conversion = [float(i % 2) for i in range(rows)]
    for index in range(1, 81, 2):
        conversion[index] = float("nan")
    return pd.DataFrame(
        {
            "randomization_unit": [f"u{i}" for i in range(rows)],
            "experiment_group": groups,
            "conversion": conversion,
            "expected_treatment_share": [0.5] * rows,
            "pre_activity": [i % 11 for i in range(rows)],
        }
    )


def make_multi_outcome_dataframe() -> pd.DataFrame:
    rows = []
    for i in range(360):
        treatment = i % 2
        baseline = 10 + i % 17
        rows.append(
            {
                "user_id": f"u{i}",
                "experiment_group": treatment,
                "randomization_unit": f"u{i}",
                "conversion": int((i % 10) < (4 if treatment else 2)),
                "revenue": 80 + baseline * 2 + treatment * 12 + i % 7,
                "satisfaction_score": 3 + (i % 5) + treatment * 0.4,
                "baseline_activity": baseline,
            }
        )
    return pd.DataFrame(rows)


SCENARIOS = {
    "ideal_did": make_ideal_did_dataframe,
    "ideal_staggered_did": make_ideal_staggered_did_dataframe,
    "ideal_survival": make_ideal_survival_dataframe,
    "non_proportional_hazards": make_non_proportional_hazards_dataframe,
    "ideal_propensity": make_ideal_propensity_dataframe,
    "ideal_ols": make_ideal_ols_dataframe,
    "ideal_logistic": make_ideal_logistic_dataframe,
    "ideal_poisson": make_ideal_poisson_dataframe,
    "ideal_ab": make_ideal_ab_dataframe,
    "ideal_multi_variant_ab": make_ideal_multi_variant_ab_dataframe,
    "ideal_iv": make_ideal_iv_dataframe,
    "ideal_rd": make_ideal_rd_dataframe,
    "ideal_time_series": make_ideal_time_series_dataframe,
    "ideal_synthetic_control": make_ideal_synthetic_control_dataframe,
    "ideal_dml_dr": make_ideal_dml_dr_dataframe,
    "multi_outcome": make_multi_outcome_dataframe,
}


ADVERSARIAL_SCENARIOS = {
    "did_pretrend_violation": make_did_pretrend_violation_dataframe,
    "weak_iv": make_weak_iv_dataframe,
    "one_sided_rd": make_one_sided_rd_dataframe,
    "short_post_its": make_short_post_its_dataframe,
    "synthetic_without_donors": make_synthetic_control_without_donors_dataframe,
    "dml_without_residual_treatment_variance": make_dml_without_residual_treatment_variance_dataframe,
    "poor_overlap_dr": make_poor_overlap_dr_dataframe,
    "ab_srm_failure": make_ab_srm_failure_dataframe,
    "ab_baseline_imbalance": make_ab_baseline_imbalance_dataframe,
    "ab_differential_attrition": make_ab_differential_attrition_dataframe,
}


def generate_ideal_reports(output_dir: str | Path = "outputs/ideal_reports") -> list[Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, factory in SCENARIOS.items():
        path = output / f"{name}.html"
        reveal_dataframe(factory(), html_path=str(path))
        paths.append(path)
    confirmatory = make_ideal_ab_dataframe()
    confirmatory["exposed"] = 1
    confirmatory_context = {
        "analysis_mode": "confirmatory",
        "primary_method": "A/B Test",
        "primary_estimator": "unadjusted_difference",
        "outcome": "conversion",
        "treatment": "experiment_group",
        "randomization_unit": "randomization_unit",
        "planned_treatment_share": 0.5,
        "exposure_column": "exposed",
        "exclusion_rule": "intent_to_treat",
        "interference_assumption": "no_interference",
    }
    path = output / "ideal_ab_confirmatory_protocol.html"
    reveal_dataframe(confirmatory, research_context=confirmatory_context, html_path=str(path))
    paths.append(path)
    path = output / "ideal_ab_confirmatory_sequential.html"
    reveal_dataframe(
        confirmatory,
        research_context={
            **confirmatory_context,
            "analysis_looks": 3,
            "sequential_method": "obrien_fleming",
            "observed_information_fractions": [0.33, 0.67, 1.0],
            "observed_p_values": [0.40, 0.08, 0.0004],
        },
        html_path=str(path),
    )
    paths.append(path)
    return paths


def generate_adversarial_reports(output_dir: str | Path = "outputs/adversarial_reports") -> list[Path]:
    """Сохраняет отчёты, в которых причинные методы обязаны корректно остановиться."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, factory in ADVERSARIAL_SCENARIOS.items():
        path = output / f"{name}.html"
        reveal_dataframe(factory(), html_path=str(path))
        paths.append(path)
    return paths


if __name__ == "__main__":
    for report_path in generate_ideal_reports():
        print(report_path)
    for report_path in generate_adversarial_reports():
        print(report_path)
