# muon ontologies

This directory holds the schema of the muon knowledge graph as RDF/OWL Turtle. The ttl files are the source of truth for every label, relationship and property in the graph. The graph itself lives in Neo4j as a labeled property graph (LPG), derived from the ttl by the rules in [LPG realization](#lpg-realization).

| File | Namespace | Content |
| --- | --- | --- |
| `core/muon.ttl` | `mo:` `https://w3id.org/muon/core#` | Core T-Box, version 0.8.0, shared by every universe. 34 classes, 21 object properties, 8 datatype properties |
| `universes/pkmn.ttl` | `pkmn:` `https://w3id.org/muon/pkmn#` | Pokemon T-Box, version 0.17.0. Imports the core. 39 classes, 52 object properties, 75 datatype properties |
| `individuals/pkmn.ttl` | `pkmn:` | Pokemon A-Box: 252 enumerable individuals in 20 classes |
| `shapes/pkmn.shacl.ttl` | `pkmn-shape:` `https://w3id.org/muon/pkmn-shapes#` | Pokemon SHACL shapes, version 0.12.0. Imports the pkmn T-Box. 45 rules, listed in [Shapes](#shapes) |

A universe gets a short lowercase prefix (`pkmn`). Its T-Box goes in `universes/<prefix>.ttl` and declares `owl:imports <https://w3id.org/muon/core>`. Its closed vocabularies go in `individuals/<prefix>.ttl` under the same namespace.

## Vocabularies and annotations

- `rdfs:` carries the hierarchy (`subClassOf`, `subPropertyOf`) and `domain`, `range`, `label`, `comment`.
- `owl:` declares terms (`Class`, `ObjectProperty`, `DatatypeProperty`) and their traits (`TransitiveProperty`, `inverseOf`, `disjointWith`, `unionOf`, `propertyChainAxiom`).
- `skos:definition` states what a term means. `rdfs:comment` holds modelling notes, such as scope limits and "not to be confused with".
- `skos:scopeNote` says how a term is used and how it differs from its neighbours, for readers of the ontology. The instructions for the extraction model are in `extraction_notes.toml` of the universe plugin.
- `xsd:` types every datatype property range.
- `rdfs:label` is the display name in readable words, always tagged `@en`, 1 per term. A class uses title case (`Learnset Entry`) and a property lowercase (`base HP`). HP, PP, EV, URL and Pokédex keep their own spelling. `tests/unit/ontology/test_annotations.py` checks these rules.
- `dcterms:`, `vann:` and `bibo:` describe the ontology itself in its header, see [Versions and deprecation](#versions-and-deprecation).

Individuals are typed by their class only (no `owl:NamedIndividual`). Cardinality and value constraints are not expressed in OWL.

## Naming

| Kind | RDF | Example |
| --- | --- | --- |
| Class | `UpperCamelCase`, singular | `pkmn:PokemonSpecies` |
| Reified fact | Noun for the fact | `pkmn:Evolution`, `pkmn:MoveEffect` |
| Object property | `lowerCamelCase`, verb first | `pkmn:inflictsCondition` |
| State or membership | Preposition form | `mo:locatedIn`, `pkmn:inEggGroup` |
| Datatype property | `lowerCamelCase` noun | `pkmn:catchRate` |
| Boolean | `is` or `has` prefix | `pkmn:isLegendary` |
| Individual | `lowerCamelCase`, class prefix on a name clash | `pkmn:adamant`, `pkmn:eggGroupBug` |

A property shared by unrelated classes declares `rdfs:range` only, with no `rdfs:domain`.

## Versions and deprecation

The header of the core, of each universe T-Box and of each shapes file carries the title, description, creator, created and modified dates, license, version, version IRI, preferred prefix and namespace, and status. Every file has the status draft.

- A change to a file raises `owl:versionInfo`, `owl:versionIRI` and `dcterms:modified` together. The version IRI is the ontology IRI, a slash and the version (`https://w3id.org/muon/pkmn/0.17.0`).
- After the first release a term is never deleted or renamed. It gets `owl:deprecated true`, and `dcterms:isReplacedBy` points at its replacement when it has one. Its label and definition stay.

## Release

The documentation site has 1 page per ontology and is served from the branch `gh-pages`. To release:

1. Raise the version of every file that changed, as described above, and merge it into `main`.
2. On GitHub, open Actions, choose "Publish ontology" and run the workflow on `main`.

The workflow replaces the latest pages and adds a folder for each new version. The folder of a published version never changes: when an ontology changed and its version did not, the build fails, names the ontology and publishes nothing. The shapes files have no version folders.

To build the site locally, with Java 17 and the jar named in `.github/workflows/publish-ontology.yml`:

```bash
uv run python -m widoco.build --widoco-jar widoco.jar
python3 -m http.server 8000 --bind 127.0.0.1 -d dist/ontology-site
```

## License

The files in this directory are licensed under [CC BY 4.0](LICENSE), not under the MIT license of the code. The pkmn ontology is an unofficial fan project, not affiliated with Nintendo, Game Freak or The Pokémon Company.

## Core ontology (mo:)

The core is universe-agnostic and splits into 2 planes.

The diegetic plane holds everything that exists inside a fictional universe. Its root is `mo:Entity`:

```
Entity
  Agent: Person, Creature, Deity            (Person and Creature are disjoint)
  Location: World, Region, GeoFeature, Settlement, Structure, Route
  Group: Organization, Kin, Community, Party, Collective
  Object
  Event
  TimePeriod
  Concept: Species, Language, Power, System
```

The meta plane holds the real-world sources that describe a universe. Its root is `mo:Meta`:

```
Meta
  Universe
  Source: Series, Work, Chapter, TextChunk
  Creator
```

### Core object properties

| Property | Domain -> Range | Notes |
| --- | --- | --- |
| `locatedIn` | Location -> Location | Transitive |
| `foundIn` | Agent, Object or Species -> Location | Chain `foundIn o locatedIn` |
| `occursAt` | Event -> Location | |
| `memberOf`, `affiliatedWith` | Agent -> Group | Formal membership, looser association |
| `parentOf`, `childOf` | Agent -> Agent | Inverses |
| `owns` | Agent -> Entity | Open range |
| `participatesIn` | Agent -> Event | |
| `hasSpecies`, `speaks`, `hasPower` | Agent -> Species, Language, Power | |
| `partOf` | Source -> Source | Transitive. Chapter in a work, work in a series or a larger work |
| `appearsIn`, `mentionedIn` | Entity -> Source | Depiction in a work. Reference in a work, or by a text chunk that describes another entity |
| `createdBy` | Series, Work or Universe -> Creator | |
| `fromWork` | TextChunk -> Work | |
| `describes` | TextChunk -> Entity | Exactly 1 per chunk |
| `ofUniverse` | Source -> Universe | RDF only |
| `inUniverse` | Entity -> Universe | RDF only |

### Core datatype properties

- `aliases` (Entity, repeated string): other names, such as other languages, trademark and beta names. Names in all languages share 1 flat list, since a Neo4j property cannot hold a map.
- `text` (TextChunk): the verbatim chunk text.
- `aspect` (TextChunk): the kind of content, one of biology, effect, flavor, trivia, origin, profile, geography, anime, manga, side_game. pkmn adds pokedex, evolution and form.
- `source` (TextChunk): the non-canon origin of a chunk. The values are `bulbapedia` and `pokeapi`. Canon origins use `fromWork`.
- `section` (TextChunk): the heading path inside the source page, e.g. `Biology > Forms`.
- `sourceUrl` (TextChunk, Entity): permalink to the revision of the source page a node was parsed from.
- `extractedBy` (Entity): the extraction run that produced a node, `{entry}:{prompt version}:{model}`, with `entry` the name of an extraction entry of `universe.toml`.
- `sequenceNumber` (Source): the position of a source among the sources of the same parent, in publication order, from 1. Sources released together share a number.

## Pokemon ontology (pkmn:)

The pkmn ontology models species and game mechanics. It holds no individual Pokemon. Structured facts describe the Scarlet/Violet snapshot, except learnset entries, machines and encounters, which are scoped to a version group or version.

### Classes

| Core parent | pkmn classes |
| --- | --- |
| `mo:Species` | `PokemonSpecies` (forms are `PokemonSpecies` nodes too) |
| `mo:Power` | `Move` |
| `mo:Concept` | `Type`, `Stat`, `BattleStat`, `Nature`, `Flavor`, `EggGroup`, `Ability`, `MoveDamageClass`, `MoveFlag` |
| `mo:Concept` (reified) | `MoveEffect`, `AbilityEffect`, `ItemEffect`, `LearnsetEntry`, `Evolution`, `FormChange`, `Encounter`, `ItemFind` |
| `mo:Concept` | `BattleCondition` > `StatusCondition`, `VolatileCondition`, `FieldCondition` > `Weather`, `Terrain`, `EntryHazard`, `FieldEffect` |
| `mo:Object` | `Item` > `Berry`, `Machine`, `HeldItem` |
| `mo:Group` | `SpeciesGroup` > `LegendaryGroup`, `StarterTrio` |
| `mo:Location` | `LocationArea` (regions use `mo:Region`) |
| `mo:Series` | `Generation` |
| `mo:Work` | `VersionGroup`, `Version` |
| `mo:Meta` | `GenerationMechanic` |

### Individuals

`individuals/pkmn.ttl` enumerates the closed vocabularies that edges point at: 18 Types, 6 Stats, 3 BattleStats (Accuracy, Evasion, Critical Hit Ratio), 3 MoveDamageClasses, 15 EggGroups, 25 Natures, 5 Flavors, 8 StatusConditions, 30 VolatileConditions, 9 Weathers, 4 Terrains, 5 EntryHazards, 10 FieldEffects, 20 MoveFlags, 9 Generations, 11 Regions, 6 GenerationMechanics, 24 VersionGroups, 40 Versions and the `pkmn:pokemon` Universe, 252 individuals in all. `introducedIn` sits on Types, Natures, Flavors, Terrains, Regions, GenerationMechanics, EggGroups, EntryHazards, StatusConditions and Weathers (106 edges). The A-Box also holds reference facts between these individuals: 120 type chart edges, 40 nature stat edges, 40 nature flavor edges, 10 weather and terrain type edges, 64 `partOf` edges and 45 condition edges. A condition enters the A-Box when at least 2 distinct entities (moves, abilities, items, types, terrains) inflict, cure, block, ignore or react to it, or when PokeAPI lists it as a move ailment (Nightmare, Embargo, Landed); the others stay in text. A condition carries `aliases` for the move-derived name (Taunted: Taunt). A condition that lasts a fixed number of turns carries `minTurns` and `maxTurns` (Sleep 2 to 4, Bound 4 to 5, the 5 regular weathers and 4 terrains 5); 32 conditions do. A condition without them lasts until something removes it. The 9 Generations carry `sequenceNumber` 1 to 9. Every other instance is created by ingestion.

### Species, types and natures

- A species has a type through `primaryType` and `secondaryType`, both sub-properties of `hasType`. A move has exactly 1 `hasType`.
- Type effectiveness uses sub-properties of `effectiveAgainst`, so the multiplier is in the property name: `superEffectiveAgainst` (x2), `notVeryEffectiveAgainst` (x0.5), `noEffectAgainst` (x0). The A-Box holds the current chart as 51, 61 and 8 edges. A pair at x1 has no edge and a pair holds at most 1 of the 3.
- A nature points at stats with `boostsStat` and `reducesStat`, both sub-properties of `affectsStat`. The 20 non-neutral natures carry 1 of each, to 2 different stats other than HP. The 5 neutral natures carry none.
- Other species edges: `hasAbility`, `inEggGroup`, `yieldsEv` (to Stat), `inGroup`, `designedBy` (to `mo:Creator`), `introducedIn`.
- Species properties: `pokedexNumber`, the 6 base stats (`baseHp` to `baseSpeed`), `height` (m), `weight` (kg), `femaleRate`, `isGenderless`, `catchRate`, `baseExpYield`, `shape`, `genus`, `eggCycles`, `baseFriendship`, `growthRate`, `color`, `isLegendary`, `isMythical`, `isStarter`, `isDefaultForm`.

### Moves and learnsets

- Move properties: `power`, `accuracy`, `pp`, `priority`, `target` (targeting code), `critStage`, `minHits`, `maxHits`, `minTurns`, `maxTurns`, `isProtectable`, `isMirrorable`, `effectText`.
- `priority` is the bracket from -7 to +5; a move with no priority in its source gets 0.
- `target` holds 1 of 16 codes: any_adjacent, self, all_adjacent_foes, any, all_adjacent, entire_field, user_side, user_and_allies, random_foe, varies, all, foe_side, adjacent_ally, user_or_adjacent_ally, adjacent_foe, all_allies. The `rdfs:comment` of `target` lists them for the shapes.
- `isProtectable` says whether Protect and the moves that work like it block the move; `isMirrorable` says whether Mirror Move can copy it. A move whose source gives no value has neither.
- `minTurns` and `maxTurns` on a move are its own duration: the turns it keeps acting once used, with its user locked into it (Outrage 2 to 3, Rollout 5). A move that acts in 1 turn has neither. `minHits` and `maxHits` count the hits within 1 turn.
- Move edges: `hasType`, `hasDamageClass`, `hasFlag`, `hasEffect`, `introducedIn`.
- `LearnsetEntry` reifies 1 (species, move, version group, method, level) fact. It links `teachesMove`, `inVersionGroup` and, where relevant, `viaMachine` or `viaParent`. `method` is one of level, machine, egg, tutor, evolution, reminder, special.
- Move flags: `contact` (the move makes physical contact with its target), `sound` (sound-based; Soundproof blocks it), `reflectable` (Magic Coat and Magic Bounce send it back), `snatchable` (Snatch takes its effect), `punch` (Iron Fist powers it up), `bite` (Strong Jaw powers it up), `ballistic` (a ball or bomb move; Bulletproof blocks it), `powder` (a powder or spore move; Grass types and Overcoat ignore it), `pulse` (Mega Launcher powers it up), `wind` (Wind Rider and Wind Power react to it), `slicing` (Sharpness powers it up), `dance` (Dancer copies it), `pivot` (the user leaves the field after the move), `multihit` (strikes more than once in 1 turn), `ohko` (knocks out its target when it hits), `two-turn` (charges, or leaves the field, on its 1st turn and acts on the 2nd), `recoil` (the user loses HP when it hits), `drain` (heals its user by a share of the HP it takes), `healing` (restores HP to its user or an ally as its main effect), `explosive` (an explosion move; Damp stops it).
- `Machine` is 1 TM, HM or TR in 1 version group, with `machineKind`, `machineNumber`, `isReusable`, `teachesMove` and `inVersionGroup`.
- `canLearn` is a species-to-move shortcut over the learnset entries of every version group. The graph holds only Scarlet/Violet entries today.

### Effects

Moves, abilities and items share 1 effect model. `hasEffect` links the owner to reified `MoveEffect`, `AbilityEffect` or `ItemEffect` nodes, one node per effect.

`validIn` (`VALID_IN`) links an effect to each generation it holds in, 1 edge per generation, with or without a gap. An effect has no `introducedIn` and no `lastValidIn`: `introducedIn` is the debut of an entity. `inVersionGroup` on an effect limits it to the games of the version groups it names, and an effect with none holds in every game of its generations. An effect that is current has `VALID_IN` to the generation with the highest `sequenceNumber`.

Action edges say what the effect does:

- `inflictsCondition`, `curesCondition`, `blocksCondition` (status, volatile or weather)
- `immuneTo` (Type, MoveFlag, StatusCondition, VolatileCondition or FieldCondition)
- `setsField`, `removesField` (FieldCondition)
- `setsType` (Type)
- `affectsStat`, `blocksStatDrop` (Stat or BattleStat), `restoresStat` (Stat)

`blocksCondition` on a status or volatile condition means the recipient cannot get it. On a weather it means the weather has no effect on anyone, or cannot be set, while the owner or the blocking condition is active, and it is not ended. `removesField` ends a field condition, which does not come back when the owner leaves. `immuneTo` covers 1 side only: a type is immune itself, and an ability or item effect makes its holder immune. Immunity to a field condition means that the condition does not harm the holder, which can still react to it.

`action` states what an effect does when no action edge or multiplier can: force_switch, block_forced_switch, steal_item, remove_item, pass_item, recover_item, ignore_ability, copy_ability, replace_ability, reset_stat_stages, copy_stat_stages, swap_stat_stages, block_moves, redirect_moves, never_miss, endure, block_critical_hits, faint, call_move, hit_semi_invulnerable. An effect with `action` has no action edge and no multiplier, and one with `action` faint names who faints in `target`.

`requires` links an effect to a named thing it depends on, and `hasException` to a named thing that cancels it while present (any 1 is enough). Both carry `role`:

| `role` | About | Target classes on an effect |
| --- | --- | --- |
| `move` | The move involved | Type, MoveFlag, MoveDamageClass, Move |
| `field` | The field, while active | FieldCondition |
| `self` | The holder or user | StatusCondition, VolatileCondition, Type, Ability, Item, PokemonSpecies |
| `foe` | The other Pokémon the effect involves | Same as `self` |
| `ally` | An ally of the holder or user | Same as `self` |

`requires` edges with the same role and the same class of target are alternatives, and all other edges must hold together. StatusCondition and VolatileCondition count as 1 class, and so do the 4 classes of FieldCondition.

Magnitudes are node properties: `probability`, `statStages`, `statMultiplier`, `powerMultiplier`, `damageMultiplier`, `hpChange` with `hpBasis` (max_hp, current_hp, damage_dealt), `hpBelowThreshold`, `hpAboveThreshold`, `amount`, `durationTurns`. Both HP limits are inclusive shares of the maximum HP of the holder. With `trigger` low_hp the effect fires when the HP falls to `hpBelowThreshold`. `powerBasis` on a `MoveEffect` says what the power of the move depends on: hp, weight, speed, stat_stages, friendship, consecutive_uses, random.

`durationTurns` is how many turns an effect lasts once it happens. An effect without it lasts until something ends it, or its source gives no number: Drizzle sets rain with no `durationTurns` up to Generation V and with 5 from Generation VI. `minTurns` and `maxTurns` stay the usual length of the condition itself. Items and single moves that change a duration (Grip Claw, Light Clay, Psychic Noise) stay in text.

`isOverworld` marks a `MoveEffect` or `AbilityEffect` that applies outside of battle (Cut clears small trees, Pickup finds items). Such a node may have no action edge. `overworldEffect` says in 1 short sentence what it does, and an overworld `AbilityEffect` with no action must have it. An owner has 1 node per overworld effect. Absent means a battle effect.

`isProtectable` on an `AbilityEffect` gives the value for the moves that pass the effect's filters: Unseen Fist has `isProtectable` false, `requires` contact with `role` `move` and `trigger` on_attack.

`condition` is free text on an `Evolution` or an effect node for the limit that no trigger, edge, number or closed value holds, such as a move power limit of 60 or less (Technician). A magnitude with a `condition` does not hold without it.

`target` names the recipient (self, ally, foe, field, move, all), which is the Pokémon that an action edge or an `action` changes. `trigger` names the moment an effect or form change fires: switch_in, switch_out, on_attack, on_hit, on_knock_out, low_hp, end_of_turn, passive, on_condition_gained, on_stat_lowered, on_other_faint, on_self_faint. A move effect with no `trigger` applies when the move is used.

Weather and terrain individuals point at types with `amplifiesType` and `dampensType`, both sub-properties of `modifiesType`. The A-Box holds 7 `amplifiesType` and 3 `dampensType` edges for type-based damage changes only. Weather damage, the damage changes of Strong Winds and the rules that make a move fail stay in text.

The A-Box holds 45 condition edges: 15 `immuneTo` (Fire to Burn, Ice to Freeze, Frostbite and Hail, Electric to Paralysis, Poison and Steel to Poison and Badly Poisoned, Grass to the `powder` flag and Leech Seeded, Rock, Ground and Steel to Sandstorm, Ghost to Can't Escape), 28 `blocksCondition` (Electric Terrain to Sleep and Drowsy, Misty Terrain and Safeguard to the 6 non-volatile statuses and Confused, and Extremely Harsh Sunlight, Heavy Rain and Strong Winds each to Harsh Sunlight, Rain, Sandstorm and Hail) and 2 `inflictsCondition` (Toxic Spikes to Poison and Badly Poisoned). Frostbite and Drowsy exist in the Legends games only and point at them with `mo:appearsIn`. Edges from abilities and items to conditions, and from a weather to a status or volatile condition, are not in the A-Box; ingestion adds them.

### Evolution and forms

- `Evolution` reifies 1 method by which a species evolves into another, with `fromSpecies`, `toSpecies`, `requires` and the properties `evoTrigger`, `minLevel`, `timeOfDay`, `gender`, `condition`. `evolvesTo` is the species-to-species shortcut.
- `hasForm` links a species to a form node that differs in battle (stats, type, ability or learnset).
- `FormChange` reifies 1 method by which a species reaches a form: `fromSpecies`, `toSpecies`, `requires`, `trigger`, `hpBelowThreshold`, `hpAboveThreshold`, `formKind` (alternate, battle, mega, primal, ultra_burst, gigantamax, terastal) and `isBattleOnly`.
- `requires` points at an Item, Move, Location, PokemonSpecies, Type or Ability. An `Evolution` or `FormChange` also takes the roles `field` (to a FieldCondition) and `self` (to an Ability, StatusCondition or VolatileCondition). A held item keeps `hold` and a known move keeps `knownMove`.
- A species pair holds 1 node per method. The earliest method is keyed `{from id}:{to id}`, and a method that starts in a later generation is keyed `{from id}:{to id}:gen{n}`, with `n` that generation.
- Every method has `introducedIn`, the first generation in which it applied. A method that ended also has `lastValidIn` (`LAST_VALID_IN`), the last generation, inclusive. A query for current methods filters on `WHERE NOT (e)-[:LAST_VALID_IN]->()`. Effects use `validIn` instead, see [Effects](#effects).

### Items

- `Item` properties: `category`, `buyPrice`, `sellPrice`, `flingPower`, `isConsumable`, `effectText`. The prices are the Scarlet/Violet shop prices. `Berry` links to a `Flavor` with `hasFlavor`, written `HAS_FLAVOR` with the edge property `potency`, an integer above 0. A flavor the berry lacks has no edge.
- `Flavor` has 5 individuals (Spicy, Dry, Sweet, Bitter, Sour). A nature likes the flavor of the stat it boosts (`likesFlavor`) and dislikes the flavor of the stat it reduces (`dislikesFlavor`). The 5 neutral natures have neither.
- `ItemFind` reifies 1 find of an item at a location in a version, linked with `hasFind`, `atLocation` and `inVersion`, and carries an optional `isHidden` and a `method`, one of `rock-smash`, `fishing`, `berry-tree` or `gift`.
- Items with a battle effect use the effect model. Items that only gate something (evolution stones, Mega Stones) are reached through `requires`.

### Generations, versions and encounters

- `Version` is part of a `VersionGroup`, which is part of a `Generation`, through `mo:partOf`. The A-Box holds the 24 groups and 40 versions of the main series games, Colosseum and XD included, with 64 `partOf` edges. Downloadable content belongs to its base game.
- `GenerationMechanic` records a battle mechanic (Mega Evolution, Primal Reversion, Z-Move, Dynamax, Gigantamax, Terastallization) and its generation.
- `Encounter` reifies 1 encounter of any kind: a species caught or received at a location in a version. It links `atLocation` (a `LocationArea` or a location) and `inVersion`, and carries exactly 1 `encounterKind` (`wild`, `raid`, `static`, `gift`, `snag`, `migration`) and at most 1 `method` from the encounter methods of the `method` definition. `conditions`, `minLevel`, `maxLevel` and `chance` are optional, so a coarse encounter has none of them. A species links to it with `hasEncounter`, and `mo:foundIn` is the shortcut from the species to the location. No `locatedIn` edge connects a location to its region yet.
- `LocationArea` is a subdivision of a location (a floor, a sector) and chains to it with `mo:locatedIn`.

### Location pages

A location page of the core series games gives 3 passes of batches. A page whose title is an A-Box Region (Kanto to Paldea) gives chunks only, and the run never sets a property, label or edge on a seed Region.

- Pass 1 owns the `Location` of the page with the class its infobox and categories give (`Settlement`, `Route`, `GeoFeature`, `Structure`, or `Location` when no rule fits) and its `LocationArea` nodes. The id of an area is the id of its location, a hyphen and the area key, so `B1F (Feebas lake)` and `B1F` are 1 area. The page gives `LOCATED_IN` (to its parents), `ADJACENT_TO` (with the edge property `direction`), `APPEARS_IN` (to every `Version` of the core game categories), `INTRODUCED_IN`, `REQUIRES` (`role` `fieldMove` or `fieldItem`, from the route infobox fields with the value `yes`) and `LOCATED_IN` from its areas.
- Pass 2 owns the `TextChunk` nodes of the page. The lead, Description, Geography, Route description, Places of interest and Layout give `geography`, Trivia gives `trivia` and Origin gives `origin`. Every chunk `DESCRIBES` the location.
- Pass 3 owns the `ItemFind` nodes. A find is `AT_LOCATION` the location or one of its areas and `IN_VERSION` of 1 version, and its item `HAS_FIND` it. The id is `{place}:{version}:{item}[:{method}][:hidden]`. The `FOUND_IN` shortcut from each item points at the page location and never at an area.
- A reference to another place carries the class of that place's own page, because a node written with a class in the batch scope loses the labels of its other classes. A place no page owns is a plain `Location` stub.

## Shapes

`shapes/pkmn.shacl.ttl` holds the constraints a pkmn node or edge must meet. The Validator loads it with `pyshacl` and checks every batch before its write, using the T-Box as the ontology graph. Its sections follow `universes/pkmn.ttl`. A shape's `sh:name` is its rule id and `sh:message` names the values involved.

| Section | Rules |
| --- | --- |
| Node keys | L2 node key pattern |
| Species | S1 dex number, S2 types, S3 female rate and growth rate, S4 EV amount |
| Natures | N1 nature stat edges, N2 liked and disliked flavor |
| Moves and types | M1 one type and one damage class, M2 move values (required `pp`, `priority`, `target` and `introducedIn`, value ranges, hit and turn counts in pairs, hit counts with the `multihit` flag), K1 one effectiveness per type pair |
| Battle conditions | B1 `minTurns` and `maxTurns` together, at least 1, in order |
| Items | I1 item values (at most 1 `category`, prices at or above 0, `flingPower` above 0, 1 `introducedIn` except for machines), I2 `HAS_FLAVOR` potency, C2 machine links, kind (TM, HM, TR) and number |
| Meta and text | G1 version part of a version group, G2 version group part of a generation, G3 generation scope of an `Evolution` or `FormChange` node (1 `introducedIn`, at most 1 `lastValidIn` that is not earlier), G4 1 `sequenceNumber` per generation, G5 generations of an effect (at least 1 `validIn`, no `introducedIn` or `lastValidIn`, and with `inVersionGroup` the generations of those games and of `validIn` are the same), X1 text chunk completeness, X2 `fromWork` by aspect, X5 `extractedBy` format (at most 1 value on an effect, `Evolution` or `FormChange` node) |
| Moves: flags, effects, learnset | C2 learnset entry, E1 effect values and booleans (`isOverworld`, `isProtectable`), `overworldEffect` only with `isOverworld` true, `powerBasis` on a `MoveEffect` only, E2 1 action property per effect node, and `action` with no action edge or multiplier, E3 at most 1 `REQUIRES` edge from a `FormChange` to an Ability, E4 at most 1 multiplier above 0 (`statMultiplier` with `affectsStat`, `powerMultiplier` and `damageMultiplier` without it, no HP target and no Critical Hit Ratio drop), E5 `hpChange` in -1 to 1 and not 0 with `hpBasis`, `restoresStat` HP with `amount` or a positive `hpChange`, and a positive `hpChange` with `restoresStat` HP, E6 `target` `move` with `setsType` or a power or damage multiplier, E7 `immuneTo` from an ability or item effect to a Type, MoveFlag or FieldCondition with `trigger` `passive`, E9 a move or ability effect states an action (an action edge, a multiplier, `action`, `hpChange`, `powerBasis`, `isProtectable` or `overworldEffect`), E10 `hpBelowThreshold` with `trigger` `low_hp`, E11 1 `target` with `action` `faint`, X3 `effectText` owner |
| Evolution and forms | V1 species links, V2 form kind, V3 evolution values (`evoTrigger` `level`, `item`, `trade`, `friendship`; `timeOfDay` `day`, `night`, `dusk`; `gender` `male`, `female`), V4 `evoTrigger` or `condition` on an `Evolution`, E8 form change per `formKind` (`trigger`, the ability and the `REQUIRES` roles, where `mega` needs `hold` or `knownMove`; HP limits from 0 to 1), R1 `REQUIRES` and `HAS_EXCEPTION` roles, their target classes and the roles each start node may use (an effect takes `move`, `field`, `self`, `foe` and `ally`, and a location `fieldMove` and `fieldItem`) |
| Encounters and locations | C1 encounter links, kind, level order and chance, C3 encounter method, C4 item find links, C5 `ADJACENT_TO` direction, C6 item find method (`rock-smash`, `fishing`, `berry-tree`, `gift`), C7 `LocationArea` parent |

Every shape carries `pkmn-shape:scope`, the classes it checks, or `pkmn-shape:Always` for the shapes that run on every touched node (L2). `validate(batch, scope)` runs a shape when its scope class is in the requested scope or a subclass of it. A node outside the scope may be a stub with only `id`, `name` and labels, and the Always shapes still apply to it. `scope=None` runs every shape and is the final sweep after all ingestion passes.

The shapes check a projection of the batch, not the Neo4j data:

- The node key `id` becomes `pkmn:id` and `name` becomes `rdfs:label`. Neither is declared in the ttl.
- A stub that names an A-Box individual also carries that individual's datatype properties, so G3 can compare `sequenceNumber`. A stub that names an A-Box individual with `mo:partOf` also carries those edges, so a shape can read the generation of a version group. The batch itself keeps the stub with `name` only and has neither.
- Each label becomes an `rdf:type`, and the T-Box subclass closure resolves `sh:class`.
- An edge property that the `[[projection]]` table of `universe.toml` maps replaces the edge's property: `HAS_TYPE {slot:1}` becomes `pkmn:primaryType` and `{slot:2}` becomes `pkmn:secondaryType`, with no reified node. The table has `property`, `edge_property` and `values`, and the manifest also holds `namespace` and `shapes_namespace`.
- An edge with properties (`REQUIRES {role}`, `YIELDS_EV {amount}`) becomes a reified edge node with `rdf:subject`, `rdf:predicate`, `rdf:object` and the edge properties.

The label hierarchy check (L1), `id` uniqueness and edge typing (T1) are not SHACL. The Validator runs them in code. T1 reads `rdfs:domain` and `rdfs:range` from the T-Box. As a SPARQL shape on `mo:Entity` and `mo:Meta` it would cost 2 queries per node, about 93% of the validation time. Every `sh:in` list repeats values from a ttl definition, and `tests/unit/shapes/test_vocabularies.py` checks that they agree.

### Gate order

`Validator.validate(batch)` runs 6 steps. Step 1 ends the run when it finds a violation, because the later steps cannot read an IRI the T-Box does not declare. The others all run.

1. `IRI`: every scope class, node class, node property and edge property IRI is declared in the T-Box.
2. `ID`: no 2 nodes of the batch share an `id` when they share a key class label or one class is an ancestor of the other.
3. `T1`: every edge end has a class, or an ancestor, in the property's `rdfs:domain` and `rdfs:range`.
4. `ABOX`: a stub of an A-Box class matches an A-Box individual.
5. `REF`: with `GraphBatch.can_create_stubs` false, every stub is a node in the graph. The Bulbapedia producers set it true, so their batches skip this read.
6. Shapes: the projection of the batch against the shapes selected for the batch scope.

A rejected batch leaves its whole page out of the run, so the data of that page stays as it was. The plan lists the page and its violations.

### Writes and deletes

`muon ingest` writes no data. Each batch goes through the job's write policy when it has one and then the Validator. The run is then compared with the graph, and the changes land in a plan folder. `muon apply PLAN_DIR` computes the changes again, refuses when they differ from the plan's, and writes them. `muon seed` compares and writes in 1 step.

- A producer is `seed`, `bulbapedia-{page type}` or `extract-{entry}`. A unit is `{producer}/{page}`, with the page id, `abox` for the seed or the input key of an extraction entry.
- A node and a relationship carry `_owners`, the units that give them. A node carries `_fields`, 1 `{producer}|{property}` entry per property. No reader of facts shows a property whose name starts with `_`.
- A run replaces the units of its producer for the pages it read. A mark it no longer gives is removed, and an element with no owner left is deleted. Data of other producers stays.
- A stub has no owner. It goes when it has no relationship.
- Pages that own 1 node merge their properties. A source value beats an extraction value and the plan counts the difference. 2 different source values stop the planning.

### Sweep

`muon validate PREFIX` runs read-only checks on the graph that no single batch can see, and writes `data/validation/<prefix>-sweep-report.json`. It exits 1 on a finding in the first 3 checks.

- L1: a node whose ontology labels match no class.
- T1: relationships whose start or end carries none of the labels the T-Box allows.
- A-Box: individuals missing from the graph.
- Stubs and orphan stubs (stubs with no relationship) are reported and do not fail the sweep.

## LPG realization

The Neo4j graph follows the ttl through these rules.

| RDF | Neo4j | Example |
| --- | --- | --- |
| Class | Label with the same local name | `pkmn:Move` -> `:Move` |
| Object property | Relationship in `SCREAMING_SNAKE_CASE`, subject -> object | `hasDamageClass` -> `HAS_DAMAGE_CLASS` |
| Datatype property | Node property with the same name | `baseSpeed` |
| Universe prefix | Lowercase label on every node | `:pkmn` |
| `rdfs:label` of an individual | `name` | `"Fire"` |

- Labels. A node carries its class and every ancestor class as co-labels, so `pkmn:Berry` becomes `:Berry:Item:Object:pkmn`. Abstract classes never become labels: `mo:Entity`, `mo:Concept`, `mo:Meta`, `mo:Source`, `pkmn:BattleCondition`, `pkmn:FieldCondition`.
- Universe. Every node of a universe carries its prefix label, meta nodes included. `mo:inUniverse` and `mo:ofUniverse` have no relationship in Neo4j.
- Sub-properties. Only the most specific property becomes a relationship. An effect node may write the general `AFFECTS_STAT`, because its magnitude lives on the node.
- Exception: `pkmn:primaryType` and `pkmn:secondaryType` both become `HAS_TYPE`, with the edge property `slot` 1 or 2. A move has 1 `HAS_TYPE` and no `slot`.
- Shortcuts. `EVOLVES_TO`, `CAN_LEARN` and `FOUND_IN` are derived from reified nodes and exist next to them.
- `mo:adjacentTo` is written `ADJACENT_TO`. It is not symmetric: each location writes its own edges, and the edge carries `direction`, the direction in which the target lies (north, south, east or west).
- Edge properties are Neo4j relationship properties: `isHidden` on `HAS_ABILITY`, `amount` on `YIELDS_EV`, `potency` on `HAS_FLAVOR`, `direction` on `ADJACENT_TO` and `role` on `REQUIRES` and `HAS_EXCEPTION` (use, hold, knownMove, knownMoveType, atLocation, partySpecies, partyType, tradedFor, fusesWith, fieldMove, fieldItem, move, field, self, foe, ally). Of these, `role` is declared in the T-Box as `pkmn:role`, with no domain.
- Individuals from `individuals/` become nodes with their class labels, the universe label and `name`.
- Node key. `id` is the lowercase hyphenated English name (`shadow-ball`, `diglett-alola`), unique per label, and unique per class family for a key class. Apostrophes are dropped, not hyphenated (`Farfetch'd` gives `farfetchd`). `name` is not a key, since names repeat across labels ("Psychic" is a Type and a Move).
- Key classes. `key_classes` in `universe.toml` lists the class local names that key a family (`Item` and `Location` for pkmn). The Runner, the seed lookup and the Validator find a node by `id` on the label of its nearest key class, so an owner finds a stub that a page wrote with a sibling class (`HeldItem` becomes `Berry`). The schema applier ensures the `id` constraint on each class label and on each key label (`id_unique_Item`). A key class must not have a key class ancestor.
- Datatypes. `xsd:string` -> `STRING`, `xsd:integer` -> `INTEGER`, `xsd:decimal` -> `FLOAT`, `xsd:boolean` -> `BOOLEAN`. A repeated string (`aliases`, `conditions`) becomes `LIST<STRING>`.
- Text. Only `TextChunk` nodes carry an `embedding` (`VECTOR`), which is not declared in the ttl.
- Indexes. The full-text index `entity_names` covers `name` and `aliases` on the core labels `Entity`, `Work` and `Series`, so 1 index serves every universe and retrieval filters by the universe label. It is not declared in the ttl. `Runner.ensure_constraints` creates it with the `id` constraints, and `scripts/create_name_index.py` creates it on a graph that exists. Neo4j scores a name match above an alias match through a field boost in the query, not in the index. `TextChunk`, `GenerationMechanic` and `Universe` nodes carry none of the 3 labels and stay out.

```cypher
(:PokemonSpecies:Species:pkmn {id:"charmander"})-[:EVOLVES_TO]->(:PokemonSpecies:Species:pkmn {id:"charmeleon"})
(:Type:pkmn {name:"Fire"})-[:SUPER_EFFECTIVE_AGAINST]->(:Type:pkmn {name:"Grass"})
(:Move:Power:pkmn {id:"flamethrower", power:90})-[:HAS_EFFECT]->(:MoveEffect:pkmn {probability:10})-[:INFLICTS_CONDITION]->(:StatusCondition:pkmn {name:"Burn"})
(:Ability:pkmn {id:"iron-fist"})-[:HAS_EFFECT]->(:AbilityEffect:pkmn {trigger:"on_attack", powerMultiplier:1.2})-[:REQUIRES {role:"move"}]->(:MoveFlag:pkmn {name:"punch"})
(:Evolution:pkmn {evoTrigger:"trade"})-[:REQUIRES {role:"hold"}]->(:HeldItem:Item:Object:pkmn {name:"Metal Coat"})
(:Version:Work:pkmn {id:"diamond"})-[:PART_OF]->(:VersionGroup:Work:pkmn)-[:PART_OF]->(:Generation:Series:pkmn)
(:TextChunk:pkmn {aspect:"biology"})-[:DESCRIBES]->(:PokemonSpecies:Species:pkmn {id:"diglett"})
```
