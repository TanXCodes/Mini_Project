
"""Tests for ML delay prediction and accident physics."""

from collections import OrderedDict

import numpy as np
import pandas as pd
import pytest

import src.predict as predict_module

from src.predict import predict_delay, delay_fn


def get_features():
    return {
        "day": 3,
        "time_slot": "evening_peak",
        "free_flow_speed_kmph": 40.0,
        "volume": 1500.0,
        "capacity": 1800.0,
        "incident_flag": False,
        "from_node": 17327139,
        "to_node": 443224605,
        "road_class": "primary",
        "length_km": 0.044631,
        "maxspeed": 50.0,
        "oneway": True,
        "from_lat": 12.934965,
        "from_lon": 77.624072,
        "from_has_signal": 0,
        "to_lat": 12.934000,
        "to_lon": 77.624000,
        "to_has_signal": 0,
        "signal_near_segment": 0,
        "vc_ratio": 1500 / 1800,
    }


def make_static_data(capacity=1000.0):
    """Build minimal traffic, edge and node data for accident tests."""

    affected_segment = "affected_1"
    unaffected_segment = "unaffected_1"

    traffic = pd.DataFrame(
        [
            {
                "segment_id": affected_segment,
                "day": 1,
                "time_slot": "evening_peak",
                "volume": 2500.0,
                "capacity": capacity,
            },
            {
                "segment_id": unaffected_segment,
                "day": 1,
                "time_slot": "evening_peak",
                "volume": 500.0,
                "capacity": capacity,
            },
        ]
    )

    edges = pd.DataFrame(
        [
            {
                "segment_id": affected_segment,
                "from_node": "node_1",
                "to_node": "node_2",
                "road_class": "primary",
                "length_km": 1.0,
                "maxspeed": 50.0,
                "oneway": True,
                "free_flow_speed_kmph": 40.0,
            },
            {
                "segment_id": unaffected_segment,
                "from_node": "node_3",
                "to_node": "node_4",
                "road_class": "primary",
                "length_km": 1.0,
                "maxspeed": 50.0,
                "oneway": True,
                "free_flow_speed_kmph": 40.0,
            },
        ]
    )

    nodes = pd.DataFrame(
        [
            {
                "junction_id": "node_1",
                "lat": 12.0,
                "lon": 77.0,
                "has_signal": 0,
            },
            {
                "junction_id": "node_2",
                "lat": 12.1,
                "lon": 77.1,
                "has_signal": 0,
            },
            {
                "junction_id": "node_3",
                "lat": 12.2,
                "lon": 77.2,
                "has_signal": 0,
            },
            {
                "junction_id": "node_4",
                "lat": 12.3,
                "lon": 77.3,
                "has_signal": 0,
            },
        ]
    )

    return {
        "traffic": traffic,
        "edges": edges,
        "nodes": nodes,
    }


def install_test_data(monkeypatch, capacity=1000.0):
    """Install isolated test data and a deterministic prediction."""

    monkeypatch.setattr(
        predict_module,
        "_STATIC_DATA",
        make_static_data(capacity),
    )

    monkeypatch.setattr(
        predict_module,
        "_SCENARIO_CACHE",
        OrderedDict(),
    )

    # One minute of base prediction for each segment.
    # This isolates the accident physics from model-training behavior.
    monkeypatch.setattr(
        predict_module,
        "predict_delay",
        lambda features: np.ones(len(features), dtype=float),
    )


def test_predict_delay_returns_number():
    """Prediction should return a numeric delay."""
    delay = predict_delay(get_features())

    assert isinstance(delay, (int, float))


def test_predict_delay_is_not_negative():
    """Predicted delay should not be negative."""
    delay = predict_delay(get_features())

    assert delay >= 0


def test_accident_delay_is_higher_than_normal():
    """Affected accident segment should have higher delay."""

    segment = "17327139_309593057_0"

    normal = {
        "name": "midday_normal",
        "time_slot": "midday",
        "accident": False,
        "affected_segments": [],
    }

    accident = {
        "name": "accident",
        "time_slot": "evening_peak",
        "accident": True,
        "affected_segments": [segment],
    }

    normal_delay = delay_fn(segment, normal)
    accident_delay = delay_fn(segment, accident)

    assert accident_delay >= normal_delay


def test_localized_incident_model_keeps_unaffected_unchanged():
    """Unaffected segments must retain their normal prediction."""

    affected_seg = "12451306645_3399067454_0"
    unaffected_seg = "17327139_443224605_0"

    base = {
        "time_slot": "evening_peak",
        "accident": False,
        "affected_segments": [],
    }

    localized = {
        "time_slot": "evening_peak",
        "accident": True,
        "affected_segments": [affected_seg],
        "localized_incident_model": True,
    }

    assert delay_fn(
        unaffected_seg,
        localized,
    ) == pytest.approx(
        delay_fn(unaffected_seg, base)
    )


def test_capacity_drop_physics_exceeds_two_x_heuristic(monkeypatch):
    """75% capacity drop and overflow delay must exceed the 2x heuristic."""

    install_test_data(monkeypatch, capacity=1000.0)

    affected_segment = "affected_1"
    unaffected_segment = "unaffected_1"

    heuristic_scenario = {
        "time_slot": "evening_peak",
        "accident": True,
        "affected_segments": [affected_segment],
        "localized_incident_model": False,
    }

    localized_scenario = {
        "time_slot": "evening_peak",
        "accident": True,
        "affected_segments": [affected_segment],
        "localized_incident_model": True,
    }

    heuristic_affected_delay = delay_fn(
        affected_segment,
        heuristic_scenario,
    )

    localized_affected_delay = delay_fn(
        affected_segment,
        localized_scenario,
    )

    heuristic_unaffected_delay = delay_fn(
        unaffected_segment,
        heuristic_scenario,
    )

    localized_unaffected_delay = delay_fn(
        unaffected_segment,
        localized_scenario,
    )

    # Original capacity = 1000.
    # Localized accident capacity = 1000 * 0.25 = 250.
    # V/C = 2500 / 250 = 10.
    # Overflow delay = (10 - 1) * 12 = 108 seconds.
    # Base prediction = 60 seconds.
    # Localized delay = 60 + 108 = 168 seconds.
    # Heuristic delay = 60 * 2 = 120 seconds.

    assert localized_affected_delay == pytest.approx(168.0)

    assert heuristic_affected_delay == pytest.approx(120.0)

    assert localized_affected_delay > heuristic_affected_delay

    # Both accident models must leave unaffected segments unchanged.
    assert localized_unaffected_delay == pytest.approx(60.0)

    assert heuristic_unaffected_delay == pytest.approx(60.0)

    assert localized_unaffected_delay == pytest.approx(
        heuristic_unaffected_delay
    )


def test_zero_capacity_returns_finite_non_negative_delays(monkeypatch):
    """Zero capacity must not cause division errors or invalid delays."""

    install_test_data(monkeypatch, capacity=0.0)

    affected_segment = "affected_1"
    unaffected_segment = "unaffected_1"

    scenario = {
        "time_slot": "evening_peak",
        "accident": True,
        "affected_segments": [affected_segment],
        "localized_incident_model": True,
    }

    affected_delay = delay_fn(
        affected_segment,
        scenario,
    )

    unaffected_delay = delay_fn(
        unaffected_segment,
        scenario,
    )

    assert np.isfinite(affected_delay)
    assert np.isfinite(unaffected_delay)

    assert affected_delay >= 0.0
    assert unaffected_delay >= 0.0


def test_predict_delay_empty_dataframe_raises():
    """An empty feature DataFrame should raise ValueError."""

    with pytest.raises(ValueError, match="at least one row"):
        predict_delay(pd.DataFrame())
