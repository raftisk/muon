"""Finds the entity that a cited chunk or reified node belongs to, with reads of the graph only.

A text chunk belongs to the entity it describes, by the core ontology. A record that a model
extracts belongs to the subject it hangs on: the `link` and the `classes` of each
`[[extraction]]` entry of the universe manifest name that edge and those nodes. A node of any
other class belongs to nothing here.
"""

from collections import defaultdict
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import LiteralString

from muon.agent.routing import UniverseScope
from muon.evaluation.eval_scores import ScoredNode
from muon.graph import GraphClient
from muon.ontology.materializer import LabelMaterializer, format_relationship_type
from muon.ontology.model import CORE_NAMESPACE
from muon.plugins import UniverseManifest
from muon.retrieval.evidence import NodeKey
from muon.retrieval.schema import find_leaf_label

TEXT_CHUNK = CORE_NAMESPACE + "TextChunk"
DESCRIBES = CORE_NAMESPACE + "describes"

# Both queries return 1 row per existing node, with a null owner when it has none.
READ_END_OWNERS: LiteralString = """
UNWIND $ids AS id
MATCH (n:$([$label, $universe]) {id: id})
OPTIONAL MATCH (n)-[:$($type)]->(owner:$($universe))
RETURN id, labels(owner) AS owner_labels, owner.id AS owner_id, owner.name AS owner_name
"""
READ_START_OWNERS: LiteralString = """
UNWIND $ids AS id
MATCH (n:$([$label, $universe]) {id: id})
OPTIONAL MATCH (n)<-[:$($type)]-(owner:$($universe))
RETURN id, labels(owner) AS owner_labels, owner.id AS owner_id, owner.name AS owner_name
"""


@dataclass(frozen=True)
class OwnerLink:
    """The edge between a node and its owner, and the query that follows it to the owner."""

    relationship_type: str
    query: LiteralString


@dataclass(frozen=True)
class OwnerLookup:
    """The owners of each node that has one, and the nodes the graph does not hold."""

    owners: Mapping[NodeKey, tuple[ScoredNode, ...]] = field(default_factory=dict)
    missing: frozenset[NodeKey] = frozenset()


def build_owner_links(
    manifest: UniverseManifest, materializer: LabelMaterializer
) -> dict[str, OwnerLink]:
    """Return the owner edge per label of an owned node."""
    links = {
        class_name: OwnerLink(format_relationship_type(entry.link), READ_START_OWNERS)
        for entry in manifest.extraction
        for class_name in entry.classes
    }
    chunk_label = materializer.map_class_label(TEXT_CHUNK)
    links[chunk_label] = OwnerLink(materializer.map_relationship_type(DESCRIBES), READ_END_OWNERS)
    return links


async def find_owners(
    keys: Collection[NodeKey], scope: UniverseScope, client: GraphClient
) -> OwnerLookup:
    """Look up the owners of `keys`. Keys of a class that has no owner edge are not read."""
    links = build_owner_links(scope.plugin.manifest, scope.materializer)
    ids_by_label: dict[str, list[str]] = defaultdict(list)
    for key in keys:
        if key.label in links:
            ids_by_label[key.label].append(key.id)
    ancestor_labels = scope.materializer.map_ancestor_labels()
    owners: dict[NodeKey, tuple[ScoredNode, ...]] = {}
    missing: set[NodeKey] = set()
    for label, ids in ids_by_label.items():
        link = links[label]
        parameters = {
            "ids": ids,
            "label": label,
            "universe": scope.universe_label,
            "type": link.relationship_type,
        }
        rows = await client.execute_read(link.query, parameters)
        missing.update(NodeKey(label=label, id=node_id) for node_id in ids)
        for row in rows:
            key = NodeKey(label=label, id=row["id"])
            missing.discard(key)
            if row["owner_id"] is None:
                continue
            leaf = find_leaf_label(row["owner_labels"], ancestor_labels, scope.universe_label)
            owner = ScoredNode(key=NodeKey(label=leaf, id=row["owner_id"]), name=row["owner_name"])
            owners[key] = (*owners.get(key, ()), owner)
    return OwnerLookup(owners, frozenset(missing))
