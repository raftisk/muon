"""Score the stored answers of eval runs again and print old and new means.

Usage: `uv run python scripts/rescore_eval.py PREFIX RUN_FOLDER ...`. It reads the graph,
calls no model and writes no file of a run.
"""

import argparse
import asyncio
from pathlib import Path

from muon.agent.routing import build_scope
from muon.config import get_settings
from muon.evaluation.rescore import render_rescore, rescore_run
from muon.graph import Neo4jGraphClient
from muon.plugins import discover_universes


async def run(prefix: str, folders: list[Path]) -> None:
    settings = get_settings()
    registry = discover_universes(settings.universes.universes_dir, settings.ontology.ontology_dir)
    async with Neo4jGraphClient(settings.neo4j) as client:
        scope = await build_scope(client, registry.get(prefix), settings)
        for folder in folders:
            print(f"# {folder.name}\n{render_rescore(await rescore_run(folder, scope, client))}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", help="universe prefix")
    parser.add_argument("folders", nargs="+", type=Path, help="run folders under data/evals")
    arguments = parser.parse_args()
    asyncio.run(run(arguments.prefix, arguments.folders))


if __name__ == "__main__":
    main()
