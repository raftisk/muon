<!-- Logo slot: replace with <p align="center"><img src="docs/assets/logo.svg" width="160" alt="muon logo"></p> -->

<h1 align="center">muon</h1>

<p align="center">
  A GraphRAG engine for fictional universes, built on a shared ontology.
</p>

<p align="center">
  <a href="https://github.com/raftisk/muon/actions/workflows/ci.yml"><img src="https://github.com/raftisk/muon/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.12-3776AB" alt="Python 3.12">
  <img src="https://img.shields.io/badge/Neo4j-2025.10-4581C3" alt="Neo4j 2025.10">
  <img src="https://img.shields.io/badge/ontology-OWL%20%2B%20SHACL-6B4FBB" alt="OWL and SHACL">
  <img src="https://img.shields.io/badge/types-mypy%20strict-2A6DB2" alt="mypy strict">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
</p>

muon (multi-universe ontology) answers questions about fictional worlds from a knowledge graph, and shows the nodes and paths each answer rests on.

Most retrieval systems treat knowledge as one flat pile of documents. muon treats it as a set of self-contained universes. Each universe has its own ontology and its own subgraph, and all of them extend a small core ontology that knows what a character, a place, a species or a source is. A question is routed to its universe first, and only then does retrieval start.

The first universe is Pokemon. It holds nearly 4,900 Bulbapedia pages turned into a graph of about 188,000 nodes and 645,000 relationships, every write checked against the ontology before it lands.

<!-- Screenshot slot: a Toki chat answer with its citations and graph panel. -->

## One vocabulary, many universes

Every universe specializes the same core vocabulary. A Pokemon species and the races of a fantasy novel would both be a core `Species`, and a Bulbapedia page and a novel chapter would both be a `Source`. Routing, retrieval and answer writing work on the core terms only, so a new universe needs its own ontology and ingestion, and the engine stays the same.

## How it works

```mermaid
flowchart LR
    subgraph Ingestion
        A[Source pages] --> B[Parsers and LLM extraction]
        B --> C[Graph batches]
        C --> D{Validator<br/>SHACL + ontology}
    end
    D -->|accepted| E[(Neo4j<br/>one subgraph per universe)]
    subgraph Answering
        Q[Question] --> R[Route to universe]
        R --> L[Resolve names]
        L --> T[Agent loop<br/>Cypher over the schema]
        T --> G[Cited answer<br/>+ graph artifact]
    end
    E --> T
    O[[Ontologies<br/>core + universe]] -.-> D
    O -.-> T
```

1. Ontology first. Every class, relationship and property exists in a Turtle file before any data uses it. The ttl files are the schema's single source of truth.
2. Validated writes. Ingestion produces typed graph batches, and a validator checks each one against the SHACL shapes before it reaches Neo4j. Writes are planned, diffed and idempotent: running an ingest twice changes nothing.
3. Route, then retrieve. A question resolves to a universe, then its entity names resolve to graph nodes through a full-text index, then an agent queries the graph with the universe schema in its context.
4. Grounded answers. Every claim in an answer links to the node it came from and to the source page revision behind that node. The answer also carries a small graph of the cited nodes and their neighbours.

## The ontology

The core ontology (`mo:`) splits the world into 2 planes. The diegetic plane holds what exists inside a story. The meta plane holds the real-world sources that establish it.

```mermaid
flowchart TB
    subgraph core["Core ontology (mo:)"]
        direction TB
        Entity --> Agent & Location & Group & Object & Event & Concept
        Concept --> Species & Power
        Meta --> Universe & Source
        Source --> Work & TextChunk
    end
    subgraph pkmn["Pokemon ontology (pkmn:)"]
        PokemonSpecies
        Move
        Evolution
        Item
        Version
    end
    PokemonSpecies -.subClassOf.-> Species
    Move -.subClassOf.-> Power
    Evolution -.subClassOf.-> Concept
    Item -.subClassOf.-> Object
    Version -.subClassOf.-> Work
```

A universe ontology imports the core and specializes it. In Neo4j each node carries its full class lineage as labels, so a held item is `:HeldItem:Item:Object:pkmn`, and a query can ask for any level of that hierarchy.

Two design rules shape the graph:

- Reification only where needed. A fact gets its own node only when an edge cannot carry it. An evolution has a trigger, a level and required items, so it is a node.
- A term enters the core only when at least 3 universes need it.

Here is the evolution of Onix into Steelix, which happens by trade while Onix holds a Metal Coat:

```mermaid
flowchart LR
    onix([Onix<br/>PokemonSpecies]) -- FROM_SPECIES --- evo{{Evolution<br/>trigger: trade}}
    evo -- TO_SPECIES --> steelix([Steelix<br/>PokemonSpecies])
    evo -- "REQUIRES {role: hold}" --> coat([Metal Coat<br/>HeldItem])
    onix -. EVOLVES_TO .-> steelix
    chunk[/TextChunk<br/>aspect: biology/] -- DESCRIBES --> steelix
```

The dotted `EVOLVES_TO` edge is a shortcut derived from the reified node, so simple questions stay simple to query and detailed ones still have the detail.

## The Pokemon universe in numbers

Figures from the live graph, December 2026. Run `uv run muon summary --labels` for the full counts.

| Measure | Count |
| --- | --- |
| Bulbapedia pages ingested (species, moves, abilities, items, locations) | ~4,900 |
| Nodes | 188,025 |
| Relationships | 644,522 |
| Species and forms | 1,250 |
| Moves | 942 |
| Abilities | 314 |
| Items | 3,870 |
| Learnset entries | 51,196 |
| Encounters | 54,333 |
| Text chunks | 48,573 |
| Core ontology classes | 34 |
| Pokemon ontology classes | 39 |
| SHACL rules | 39 |
| Validation violations across the full graph | 0 |

## Answering questions

`muon ask` and the chat server run the same pipeline. The agent receives a compact description of the universe schema, generated from the live graph and the plugin notes, and answers through Cypher queries. The questions it is evaluated on range from lookups to multi-hop joins:

- What abilities does Greninja have, and what do they do?
- Which Pokemon appear at Mt. Moon in the Generation I games?
- Which Water-type Pokemon evolve from a Pokemon that learns Surf?
- Which Pokemon found at Mt. Moon in the Generation I games can learn Stealth Rock?

Each eval question comes with a gold Cypher query that returns the nodes a correct answer must rest on, so answers are scored on what they cite as well as what they say.

The server streams answers over [AG-UI](https://docs.ag-ui.com), with the agent's steps, the text and a graph artifact of the cited nodes. Its first client is Toki, a generic chat frontend I am building alongside muon.

## Engineering

- Universe-free engine. Only ingestion modules know their universe. Validation, storage, routing, retrieval and generation never name one, and tests run them against a toy universe to keep it that way.
- Plan, then apply. An ingest can write a plan of batches and their diff against the graph, and a separate step applies it and logs every statement.
- LLM extraction as a job. Facts that live in prose (unusual evolution conditions, move effects) go through a generic extractor: a slice of the ontology becomes the output schema, the model fills it, and the result passes the same validator as parsed data.
- Quality gates. CI runs ruff, strict mypy, a parse check of every ttl file, a SHACL meta-check of the shapes and over 3,000 offline unit tests. Integration tests run against a live Neo4j.

## Status

muon is in active development, and Pokemon is its only universe so far.

| Area | State |
| --- | --- |
| Core and Pokemon ontologies, SHACL shapes | Done, versioned |
| Deterministic ingestion of 5 page types | Done |
| Validator and plan/apply writes | Done |
| Cited answers, eval sets, AG-UI chat server | Done |
| LLM extraction of prose facts | In progress |
| Embeddings and text search | Planned |
| Purpose-built retrieval tools beyond Cypher | Planned |
| A second universe and a real router | Planned |

## Getting started

muon needs Python 3.12 with [uv](https://docs.astral.sh/uv/), a Neo4j 2025.10+ instance and an OpenAI-compatible model endpoint. Copy `.env.example` to `.env` and fill in the settings.

```bash
uv sync
uv run muon seed pkmn                      # load the closed vocabularies
uv run muon ingest bulbapedia species      # repeat per page type
uv run muon ask "Which Pokemon learn both Stealth Rock and U-turn?"
uv run muon start                          # serve the chat API
```

Building the full graph runs fetch, parse and ingest per page type. A single rebuild command is on the roadmap.

## Data and attribution

Pokemon text and facts come from [Bulbapedia](https://bulbapedia.bulbagarden.net), licensed under [CC BY-NC-SA 2.5](https://creativecommons.org/licenses/by-nc-sa/2.5/). Some values are cross-checked against [PokeAPI](https://pokeapi.co). muon is a non-commercial research project and is not affiliated with Nintendo, Game Freak, The Pokemon Company or Bulbapedia. Pokemon and its names are trademarks of their respective owners.

## License

The code is released under the [MIT License](LICENSE) and the files in `ontology/` under [CC BY 4.0](ontology/LICENSE). Both licenses cover this repository only. Bulbapedia content keeps its own CC BY-NC-SA 2.5 terms. Fetched pages are not committed: the repository holds the page titles and revision ids muon pins, and short wikitext samples in unit tests.

## Author

Built by Konstantinos Raftis, AI engineer. <!-- Link: LinkedIn or personal site -->
