"""The production rules a retrain deploys on must arrive exactly as the station sent them."""

import pytest

from picture_tool.station_rules import StationRules, parse_station_rules, rules_sha256

# Shared with yolo11_inference's tests/test_production_rules.py: both repos must
# fingerprint a rules config identically or every retrain is refused.
SHARED_VECTOR = {"b": 1, "a": [True, None, 0.4], "c": "中文", "nested": {"z": "x", "y": [1, 2]}}
SHARED_VECTOR_SHA256 = "aaa0b6dcc7677b719f57b98e90fa258d4ad02b31d06dcad79be2c5df9c3a980c"


def test_rules_sha256_matches_the_shared_vector() -> None:
    assert rules_sha256(SHARED_VECTOR) == SHARED_VECTOR_SHA256


def test_parse_station_rules_accepts_a_matching_fingerprint() -> None:
    config = {"conf_thres": 0.4, "product": "新產品"}

    rules = parse_station_rules({"source": "live_config", "sha256": rules_sha256(config), "config": config})

    assert rules == StationRules(source="live_config", sha256=rules_sha256(config), config=config)


def test_parse_station_rules_rejects_a_checksum_mismatch() -> None:
    value = {"source": "live_config", "sha256": rules_sha256({"conf_thres": 0.9}), "config": {"conf_thres": 0.4}}

    with pytest.raises(ValueError, match="checksum"):
        parse_station_rules(value)


@pytest.mark.parametrize(
    "value",
    [
        "rules",
        {"source": "live_config", "sha256": "0" * 64},
        {"source": "", "sha256": "0" * 64, "config": {}},
        {"source": "live_config", "sha256": "0" * 64, "config": ["not", "a", "mapping"]},
    ],
)
def test_parse_station_rules_rejects_malformed_values(value) -> None:
    with pytest.raises(ValueError):
        parse_station_rules(value)
