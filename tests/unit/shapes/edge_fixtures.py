"""REQUIRES and HAS_EXCEPTION edges as Turtle snippets, as the projection writes them."""


def reified_edge(subject: str, edge_property: str, role: str, target: str) -> str:
    """The reified node alone, which carries the role."""
    return (
        f"[] rdf:subject {subject} ; rdf:predicate pkmn:{edge_property} ; "
        f'rdf:object {target} ; pkmn:role "{role}" .'
    )


def role_edge(subject: str, edge_property: str, role: str, target: str) -> str:
    """The direct triple and the reified one."""
    direct = f"{subject} pkmn:{edge_property} {target} ."
    return direct + reified_edge(subject, edge_property, role, target)
