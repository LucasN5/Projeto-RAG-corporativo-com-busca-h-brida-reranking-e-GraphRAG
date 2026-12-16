import pytest

from evals.graph_quality import evaluate, world_relations
from scripts.world_schema import World, load_world
from src.ingest.graph import GraphData, GraphEntity, GraphRelation, surface


@pytest.fixture(scope="module")
def world() -> World:
    return load_world()


def perfect_graph(world: World) -> GraphData:
    """The graph a flawless extraction would build."""
    keys: dict[str, tuple[str, str]] = {}  # world id -> (graph key, type)
    for c in world.contracts:
        keys[c.id] = (f"contract:{c.id}", "contract")
    for pol in world.policies:
        keys[pol.id] = (f"policy:{pol.id}", "policy")
    for m in world.meetings:
        keys[m.id] = (f"meeting:{m.id}", "meeting")
    for kind, items in (("supplier", world.suppliers), ("person", world.people)):
        for item in items:
            keys[item.id] = (f"{kind}:{surface(item.name)}", kind)
    for a in world.areas:
        keys[a.id] = (f"area:{surface(a.name)}", "area")
    names: dict[str, str] = {}
    for named in (world.suppliers, world.people, world.areas):
        names.update({x.id: x.name for x in named})
    for coded in (world.contracts, world.policies, world.meetings):
        names.update({x.id: x.id for x in coded})
    entities = [
        GraphEntity(key=k, type=t, name=names[i], aliases=[], mentioned_in=[], about_in=[])
        for i, (k, t) in keys.items()
    ]
    relations = [
        GraphRelation(source=keys[s][0], type=r, target=keys[o][0], doc_ids=["doc"])
        for s, r, o in sorted(world_relations(world))
    ]
    return GraphData(documents=[], entities=entities, relations=relations)


def test_perfect_graph_scores_one(world: World) -> None:
    summary = evaluate(perfect_graph(world), world)["summary"]
    assert summary == {
        "entity_recall": 1.0,
        "entity_precision": 1.0,
        "relation_recall": 1.0,
        "relation_precision": 1.0,
    }


def test_missing_and_wrong_relations_are_counted(world: World) -> None:
    graph = perfect_graph(world)
    supplied = [r for r in graph.relations if r.type == "SUPPLIED_BY"]
    graph.relations.remove(supplied[0])  # missing
    supplied[1].target = supplied[2].target  # wrong supplier
    graph.entities.append(
        GraphEntity(
            key="supplier:nexora",
            type="supplier",
            name="Nexora",
            aliases=[],
            mentioned_in=[],
            about_in=[],
        )
    )

    report = evaluate(graph, world)

    rel = report["relations"]["SUPPLIED_BY"]
    assert rel["recall"] == pytest.approx(13 / 15)
    assert rel["precision"] == pytest.approx(13 / 14)
    assert report["entities"]["supplier"]["extras"] == ["Nexora"]
