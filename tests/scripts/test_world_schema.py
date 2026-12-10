import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from scripts.world_schema import DEFAULT_WORLD_PATH, World, load_world


@pytest.fixture
def raw_world() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(Path(DEFAULT_WORLD_PATH).read_text(encoding="utf-8"))
    return data


def test_real_world_file_is_valid() -> None:
    world = load_world()
    assert len(world.people) == 20
    assert len(world.policies) == 20


def test_unknown_reference_is_rejected(raw_world: dict[str, Any]) -> None:
    raw_world["contracts"][0]["approver_id"] = "P99"
    with pytest.raises(ValidationError, match="unknown id P99"):
        World.model_validate(raw_world)


def test_duplicate_id_is_rejected(raw_world: dict[str, Any]) -> None:
    raw_world["suppliers"].append(dict(raw_world["suppliers"][0]))
    with pytest.raises(ValidationError, match="duplicate ids in suppliers"):
        World.model_validate(raw_world)


def test_policy_prefix_must_match_area(raw_world: dict[str, Any]) -> None:
    raw_world["policies"][0]["area_id"] = "TI"
    with pytest.raises(ValidationError, match="id prefix does not match"):
        World.model_validate(raw_world)


def test_policy_needs_single_current_latest_version(raw_world: dict[str, Any]) -> None:
    raw_world["policies"][0]["versions"][0]["status"] = "current"
    with pytest.raises(ValidationError, match="exactly one version"):
        World.model_validate(raw_world)


def test_contract_end_must_follow_start(raw_world: dict[str, Any]) -> None:
    raw_world["contracts"][0]["end_date"] = "2020-01-01"
    with pytest.raises(ValidationError, match="end_date must be after"):
        World.model_validate(raw_world)


def test_management_cycle_is_rejected(raw_world: dict[str, Any]) -> None:
    raw_world["people"][0]["manager_id"] = "P02"  # P02 already reports to P01
    with pytest.raises(ValidationError, match="management cycle"):
        World.model_validate(raw_world)
