"""The inspection rules a station's line runs, as handed over for a retrain.

yolo11_inference resolves the rules the line actually runs (the active
inspection release's config snapshot with the station-local fields, or the live
``config.yaml``) and puts them in the operator handoff with a fingerprint. A
retrain replaces the detector only, so deployment builds the station config on
these rules instead of this repo's pipeline presets.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


def rules_sha256(config: Mapping[str, Any]) -> str:
    """Fingerprint a rules config the way yolo11_inference computes it.

    Canonical JSON (sorted keys, no whitespace, UTF-8) so both repos agree
    regardless of YAML formatting or key order.
    """
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class StationRules:
    """Rules config, where the station took it from, and its fingerprint."""

    source: str
    sha256: str
    config: Mapping[str, Any]

    def to_deploy(self) -> dict[str, Any]:
        """A plain copy for the pipeline's deploy settings."""
        return {"source": self.source, "sha256": self.sha256, "config": json.loads(json.dumps(self.config))}


def parse_station_rules(value: object) -> StationRules:
    """Validate a handoff target's ``station_rules`` field.

    Raises:
        ValueError: the field is malformed or its fingerprint does not match.
            A retrain must never deploy on rules it cannot prove came from
            the station unchanged.
    """
    if not isinstance(value, Mapping):
        raise ValueError("station_rules must be a mapping.")
    source = value.get("source")
    sha256 = value.get("sha256")
    config = value.get("config")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("station_rules.source is missing.")
    if not isinstance(sha256, str) or len(sha256) != 64:
        raise ValueError("station_rules.sha256 is missing or malformed.")
    if not isinstance(config, Mapping):
        raise ValueError("station_rules.config must be a mapping.")
    if rules_sha256(config) != sha256:
        raise ValueError("station_rules checksum does not match its config.")
    return StationRules(source=source, sha256=sha256, config=config)
