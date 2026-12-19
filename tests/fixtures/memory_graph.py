"""A change set applied to a `GraphState` in memory, as `Runner.write_changes` writes it."""

from muon.ingestion.changes import ChangeSet
from muon.ingestion.state import GraphState

EMPTY_STATE = GraphState(nodes={}, edges={})


def apply_in_memory(state: GraphState, changes: ChangeSet) -> GraphState:
    nodes = dict(state.nodes)
    edges = dict(state.edges)
    nodes.update({change.key: change.state for change in changes.node_creates})
    nodes.update({change.key: change.after for change in changes.node_updates})
    edges.update({change.key: change.state for change in changes.edge_creates})
    edges.update({change.key: change.after for change in changes.edge_updates})
    for edge in changes.edge_deletes:
        del edges[edge.key]
    for node in changes.node_deletes:
        del nodes[node.key]
    dangling = [key for key in edges if key.start not in nodes or key.end not in nodes]
    assert not dangling, f"Relationships with a missing end: {dangling}"
    return GraphState(nodes=nodes, edges=edges)
