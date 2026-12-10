"""Pydantic validation for data/world.json (the fictional company world).

Usage: uv run python -m scripts.world_schema [path/to/world.json]
"""

from __future__ import annotations

import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_WORLD_PATH = Path("data/world.json")

AreaId = Literal["RH", "FIN", "TI", "COMP", "JUR"]
PersonId = Annotated[str, Field(pattern=r"^P\d{2}$")]
SupplierId = Annotated[str, Field(pattern=r"^F\d{2}$")]
ContractId = Annotated[str, Field(pattern=r"^C\d{2}$")]
PolicyId = Annotated[str, Field(pattern=r"^POL-(RH|FIN|TI|COMP|JUR)-\d{2}$")]
MeetingId = Annotated[str, Field(pattern=r"^M\d{2}$")]
NonEmptyStr = Annotated[str, Field(min_length=1)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Company(StrictModel):
    name: NonEmptyStr
    segment: NonEmptyStr
    headquarters: NonEmptyStr
    founded_year: int


class Area(StrictModel):
    id: AreaId
    name: NonEmptyStr


class Person(StrictModel):
    id: PersonId
    name: NonEmptyStr
    role: NonEmptyStr
    area_id: AreaId
    manager_id: PersonId | None


class Supplier(StrictModel):
    id: SupplierId
    name: NonEmptyStr
    service: NonEmptyStr


class Contract(StrictModel):
    id: ContractId
    supplier_id: SupplierId
    description: NonEmptyStr
    value_brl: Annotated[float, Field(gt=0)]
    start_date: date
    end_date: date
    approver_id: PersonId
    area_id: AreaId

    @model_validator(mode="after")
    def _end_after_start(self) -> Contract:
        if self.end_date <= self.start_date:
            raise ValueError(f"{self.id}: end_date must be after start_date")
        return self


class PolicyVersion(StrictModel):
    version: Annotated[str, Field(pattern=r"^\d+\.\d+$")]
    effective_from: date
    status: Literal["current", "superseded"]
    rules: Annotated[list[NonEmptyStr], Field(min_length=1)]


class Policy(StrictModel):
    id: PolicyId
    area_id: AreaId
    title: NonEmptyStr
    owner_id: PersonId
    versions: Annotated[list[PolicyVersion], Field(min_length=1)]

    @model_validator(mode="after")
    def _check_versions(self) -> Policy:
        if self.id.split("-")[1] != self.area_id:
            raise ValueError(f"{self.id}: id prefix does not match area_id {self.area_id}")
        dates = [v.effective_from for v in self.versions]
        if dates != sorted(dates) or len(set(dates)) != len(dates):
            raise ValueError(f"{self.id}: versions must be in strictly increasing date order")
        numbers = [tuple(int(p) for p in v.version.split(".")) for v in self.versions]
        if numbers != sorted(numbers) or len(set(numbers)) != len(numbers):
            raise ValueError(f"{self.id}: version numbers must be strictly increasing")
        statuses = [v.status for v in self.versions]
        if statuses[-1] != "current" or statuses.count("current") != 1:
            raise ValueError(f"{self.id}: exactly one version, the latest, must be current")
        return self

    @property
    def current(self) -> PolicyVersion:
        return self.versions[-1]


class Meeting(StrictModel):
    id: MeetingId
    date: date
    title: NonEmptyStr
    participant_ids: Annotated[list[PersonId], Field(min_length=2)]
    contract_ids: list[ContractId]
    policy_ids: list[PolicyId]
    decisions: Annotated[list[NonEmptyStr], Field(min_length=1)]


class World(StrictModel):
    company: Company
    areas: list[Area]
    people: list[Person]
    suppliers: list[Supplier]
    contracts: list[Contract]
    policies: list[Policy]
    meetings: list[Meeting]

    @model_validator(mode="after")
    def _check_integrity(self) -> World:
        errors = _duplicate_id_errors(self) + _reference_errors(self) + _hierarchy_errors(self)
        if errors:
            raise ValueError("; ".join(errors))
        return self


def _duplicate_id_errors(world: World) -> list[str]:
    collections: dict[str, list[str]] = {
        "areas": [a.id for a in world.areas],
        "people": [p.id for p in world.people],
        "suppliers": [s.id for s in world.suppliers],
        "contracts": [c.id for c in world.contracts],
        "policies": [p.id for p in world.policies],
        "meetings": [m.id for m in world.meetings],
    }
    errors = []
    for name, ids in collections.items():
        dupes = [i for i, n in Counter(ids).items() if n > 1]
        if dupes:
            errors.append(f"duplicate ids in {name}: {dupes}")
    return errors


def _reference_errors(world: World) -> list[str]:
    areas: set[str] = {a.id for a in world.areas}
    people = {p.id for p in world.people}
    suppliers = {s.id for s in world.suppliers}
    contracts = {c.id for c in world.contracts}
    policies = {p.id for p in world.policies}

    refs: list[tuple[str, str, set[str]]] = []
    for p in world.people:
        refs.append((f"person {p.id}.area_id", p.area_id, areas))
        if p.manager_id is not None:
            refs.append((f"person {p.id}.manager_id", p.manager_id, people))
    for c in world.contracts:
        refs.append((f"contract {c.id}.supplier_id", c.supplier_id, suppliers))
        refs.append((f"contract {c.id}.approver_id", c.approver_id, people))
        refs.append((f"contract {c.id}.area_id", c.area_id, areas))
    for pol in world.policies:
        refs.append((f"policy {pol.id}.owner_id", pol.owner_id, people))
        refs.append((f"policy {pol.id}.area_id", pol.area_id, areas))
    for m in world.meetings:
        refs += [(f"meeting {m.id}.participant_ids", i, people) for i in m.participant_ids]
        refs += [(f"meeting {m.id}.contract_ids", i, contracts) for i in m.contract_ids]
        refs += [(f"meeting {m.id}.policy_ids", i, policies) for i in m.policy_ids]

    return [f"{where} -> unknown id {value}" for where, value, valid in refs if value not in valid]


def _hierarchy_errors(world: World) -> list[str]:
    managers = {p.id: p.manager_id for p in world.people}
    errors = []
    for person_id in managers:
        seen = {person_id}
        current = managers.get(person_id)
        while current is not None:
            if current in seen:
                errors.append(f"management cycle involving {person_id}")
                break
            seen.add(current)
            current = managers.get(current)
    return errors


def load_world(path: Path = DEFAULT_WORLD_PATH) -> World:
    return World.model_validate_json(path.read_text(encoding="utf-8"))


def summarize(world: World) -> str:
    superseded = sum(1 for p in world.policies if len(p.versions) > 1)
    return (
        f"{world.company.name}: {len(world.areas)} areas, {len(world.people)} people, "
        f"{len(world.suppliers)} suppliers, {len(world.contracts)} contracts, "
        f"{len(world.policies)} policies ({superseded} with superseded versions), "
        f"{len(world.meetings)} meetings"
    )


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_WORLD_PATH
    print(f"OK - {summarize(load_world(path))}")


if __name__ == "__main__":
    main()
