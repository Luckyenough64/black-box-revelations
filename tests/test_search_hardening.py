import numpy as np
import pandas as pd

import black_box_revelations as bbr
from black_box_revelations_conformal import discover_prediction


def test_transition_and_volume_hints():
    from black_box_revelations_profile import _build_profile
    frame = pd.DataFrame({"PreviousAvailability": [1, 0], "Availability": [0, 1],
                          "CreatedAt": pd.date_range("2020-01-01", periods=2),
                          "tasks_total": [1, 2], "reopen_sum": [0, 1]})
    profile = _build_profile(frame)
    assert len(profile["column_timings"]) == 5
    assert any("журнал переходов" in w for w in profile["warnings"])
    assert any("знаменатель" in w for w in profile["warnings"])


def test_small_probabilities_in_late_rows_and_diagnostics():
    from black_box_revelations_reporting_components import _result_table_html, _pipeline_metrics_html
    html = _result_table_html([{"n": 10}, {"n": 20, "p_value": 0.0}])
    assert "&lt; 0.0001" in html
    assert "&lt; 0.0001" in _pipeline_metrics_html({"srm": {"p_value": 1e-10}})


def test_load_smoke():
    from validation_harness import run_load_validation
    assert run_load_validation(300, 10)["passed"]


def test_training_only_semantics():
    rng = np.random.default_rng(42)
    df = pd.DataFrame({"renewed": rng.integers(2, size=300), "tenure": rng.normal(size=300),
                       "post_score": rng.normal(size=300)})
    hints = {"renewed": "целевая метрика", "tenure": "известно до воздействия"}
    work, cfg, _ = discover_prediction(df, descriptions=hints)
    assert cfg.outcome == "renewed" and cfg.features == ("tenure",)
    df.loc[work[cfg.split] != "train", "renewed"] = 42
    assert discover_prediction(df, descriptions=hints)[1] == cfg


def test_card_prompt_cannot_mask_mismatch():
    roles = {"outcome_candidates": ["fcr", "rating"]}
    card = {"research_question": "Что объясняет fcr?", "example": "Модель rating ~ x"}
    assert not bbr._filter_method_cards_by_specification([card], roles)


def test_unknown_binary_and_ambiguity():
    df = pd.DataFrame({"renewed": np.arange(300) % 2, "baseline_age": np.arange(300)})
    assert discover_prediction(df)[1].outcome == "renewed"
    assert discover_prediction(df.assign(other=df.renewed))[1] is None


def test_constant_period_stops_before_adoption(monkeypatch):
    import black_box_revelations_did as did
    df = pd.DataFrame({"user": np.arange(120)//2, "time": pd.Timestamp("2020"),
                       "group": np.arange(120)%2, "amount": np.arange(120)})
    roles = dict(panel_entity_candidates=["user"], time_candidates=["time"],
                 treatment_candidates=["group"], outcome_candidates=["amount"])
    monkeypatch.setattr(did, "_did_adoption_audit", lambda *a: 1/0)
    assert did._build_did_pipeline(df, bbr._build_profile(df), roles)["status"] == "stopped"


def test_event_log_guidance():
    df = pd.DataFrame({"user_id": np.arange(120) // 3,
                       "date": pd.date_range("2020", periods=120), "status": np.arange(120) % 3})
    r = bbr.reveal_dataframe(df, conformal=None)
    km = next(m for m in r["method_safety_matrix"] if m["method"] == "Kaplan-Meier")
    assert km["decision"] == "blocked" and "эпизод" in km["why"]


def test_late_nested_and_exact_counts():
    values = ["one"] * 1100 + [["two"]]
    profile = bbr._build_profile(pd.DataFrame({"values": values}))
    card = profile["column_cards"][0]
    assert card["has_nested_values"] and card["unique"] == 2 and card["is_near_constant"]
