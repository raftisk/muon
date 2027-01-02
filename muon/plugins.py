"""Universe plugins: manifest, discovery and registry.

A plugin is a folder `<universes_dir>/<prefix>/` with a `universe.toml` manifest and a
notes file. The engine finds plugins by their manifests and never imports one by name.
The T-Box files of a plugin come from `muon.ontology.model.list_ontology_paths`.
"""

import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from muon.files import TEXT_ENCODING
from muon.ontology.model import UNIVERSE_PREFIX_PATTERN, OntologyError, list_ontology_paths

MANIFEST_FILE_NAME = "universe.toml"
NOTES_FIELD = "notes"
EXTRACTION_NOTES_FIELD = "extraction_notes"
EVALS_FIELD = "evals"
EVAL_SET_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9-]*$")
CLASS_NAME_PATTERN = re.compile(r"^[A-Z][A-Za-z0-9]*$")
REJECTED_DIR_NAME = "rejected"
CORRECTED_DIR_NAME = "corrected"
RECORD_FILE_SUFFIX = ".toml"
IGNORED_FOLDER_NAMES = frozenset({"__pycache__"})
HIDDEN_FOLDER_PREFIX = "."
NAMESPACE_TERMINATORS = ("#", "/")


class UniverseError(Exception):
    """A plugin folder or manifest that is missing, malformed or inconsistent."""


class ProjectionEntry(BaseModel):
    """One `[[projection]]` table of `universe.toml`.

    An edge of `property` that carries `edge_property` is projected as the sub-property that
    `values` names for the edge property's value. `values` maps the value as a string to a
    property local name, resolved against the universe namespace.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    property: str
    edge_property: str
    values: dict[str, str]


class ArtifactManifest(BaseModel):
    """The `[artifact]` table of `universe.toml`.

    `properties` maps a class local name to the datatype property names that an answer
    artifact keeps on the nodes of that class and its subclasses.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    properties: dict[str, tuple[str, ...]] = {}

    @field_validator("properties")
    @classmethod
    def check_properties(cls, properties: dict[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
        for class_name, names in properties.items():
            if not CLASS_NAME_PATTERN.fullmatch(class_name):
                raise ValueError(
                    f"artifact class {class_name!r} does not match {CLASS_NAME_PATTERN.pattern}"
                )
            repeated = sorted({name for name in names if names.count(name) > 1})
            if repeated:
                raise ValueError(
                    f"artifact properties of {class_name!r} repeat: {', '.join(repeated)}"
                )
        return properties


class VersionFields(BaseModel):
    """The `versions` table of an entry: the edge of a record to each version it holds in,
    and the edge of the subject to its first version."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    field: str
    since: str


class ExtractionEntry(BaseModel):
    """One `[[extraction]]` table of `universe.toml`: a kind of fact a model extracts.

    `source` and `pages` name the parsed pages. `sections` are the top sections whose text is
    sent and `skip_sections` the titles left out at any depth. `link` is the edge from the
    subject of a page to each new record, and `inherit` names the facts of the subject that
    a record takes when the model leaves them empty. `versions` names how a record states
    the versions it holds in. `classes` maps a class to the fields the model may fill.
    `edge_values` maps an edge to the properties it carries and the values the model may give
    each. `skip_unknown` names the edges that leave out a target with no node, or listed
    twice with different values, and keep the record. `detail_fields` names the fields that
    only detail a fact, which the run report compares records by.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    source: str
    pages: str
    sections: tuple[str, ...] = Field(min_length=1)
    skip_sections: tuple[str, ...] = ()
    link: str
    inherit: tuple[str, ...] = ()
    versions: VersionFields | None = None
    classes: dict[str, tuple[str, ...]] = Field(min_length=1)
    edge_values: dict[str, dict[str, tuple[str, ...]]] = {}
    skip_unknown: tuple[str, ...] = ()
    detail_fields: tuple[str, ...] = ()

    @model_validator(mode="after")
    def check_edges(self) -> Self:
        listed = {name for names in self.classes.values() for name in names}
        unlisted = sorted({*self.edge_values, *self.skip_unknown} - listed)
        unlisted_details = sorted(set(self.detail_fields) - listed)
        if unlisted:
            raise ValueError(f"edges that no class lists: {', '.join(unlisted)}")
        if unlisted_details:
            raise ValueError(f"detail fields that no class lists: {', '.join(unlisted_details)}")
        lists = {"skip_unknown": self.skip_unknown, "detail_fields": self.detail_fields}
        for edge, properties in self.edge_values.items():
            if not properties:
                raise ValueError(f"edge_values of {edge!r} is empty")
            for name, values in properties.items():
                if not values:
                    raise ValueError(f"edge_values of {edge!r}: {name!r} has no value")
                lists[f"{edge}.{name}"] = values
        for label, values in lists.items():
            repeated = sorted({value for value in values if values.count(value) > 1})
            if repeated:
                raise ValueError(f"values of {label} repeat: {', '.join(repeated)}")
        return self

    @field_validator("name")
    @classmethod
    def check_name(cls, name: str) -> str:
        if not EVAL_SET_NAME_PATTERN.fullmatch(name):
            raise ValueError(
                f"extraction name {name!r} does not match {EVAL_SET_NAME_PATTERN.pattern}"
            )
        return name

    @field_validator("classes")
    @classmethod
    def check_classes(cls, classes: dict[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
        for class_name, names in classes.items():
            if not CLASS_NAME_PATTERN.fullmatch(class_name):
                raise ValueError(
                    f"extraction class {class_name!r} does not match {CLASS_NAME_PATTERN.pattern}"
                )
            if not names:
                raise ValueError(f"extraction class {class_name!r} has no field")
            repeated = sorted({name for name in names if names.count(name) > 1})
            if repeated:
                raise ValueError(f"fields of {class_name!r} repeat: {', '.join(repeated)}")
        return classes


class ExtractionNotes(BaseModel):
    """The contents of the extraction notes file: 1 note per term under its local name.

    `class_notes` maps a class to notes of its own, which go before those of `notes` in that
    class only.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    notes: dict[str, str]
    class_notes: dict[str, dict[str, str]] = {}


class RejectedRecord(BaseModel):
    """1 extracted record that must not be written, by its node id, and why."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    id: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class CorrectedRecord(BaseModel):
    """1 record written by hand for the input `key`, and why. `fields` are those of the
    extraction form, and a field that is not written is empty."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    key: str = Field(min_length=1)
    class_name: str = Field(alias="class", min_length=1)
    reason: str = Field(min_length=1)
    fields: dict[str, Any]


class CorrectedRecords(BaseModel):
    """The contents of `corrected/<entry>.toml`: a `[[record]]` table per hand-written record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    record: tuple[CorrectedRecord, ...]


class RejectedRecords(BaseModel):
    """The contents of `rejected/<entry>.toml`: a `[[record]]` table per rejected record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    record: list[RejectedRecord]

    @field_validator("record")
    @classmethod
    def check_ids(cls, records: list[RejectedRecord]) -> list[RejectedRecord]:
        ids = [record.id for record in records]
        repeated = sorted({record_id for record_id in ids if ids.count(record_id) > 1})
        if repeated:
            raise ValueError(f"record ids repeat: {', '.join(repeated)}")
        return records


class UniverseManifest(BaseModel):
    """The contents of `universe.toml`.

    `notes` is a path relative to the plugin folder, and so is `extraction_notes`, the file
    with what the extraction model is told about each term. `evals` is an optional table of eval set
    name to the path of its question file, relative to the plugin folder. `attribution` is
    the credit line an answer prints when it cites text from the universe's source.
    `namespace` and `shapes_namespace` are the IRI prefixes of the universe T-Box and its
    shapes; both end with `#` or `/`. `projection` maps edge properties to sub-properties
    for the Validator. `key_classes` lists the local names of the classes whose label keys
    a node by `id` for the whole class family below them. `skip_name_lookup` lists the local
    names of the classes whose nodes the name lookup of a question leaves out. `artifact`
    lists the node properties that answer artifacts keep, per class. `extraction` lists the
    kinds of fact a model extracts, each with its own name.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    prefix: str
    name: str
    notes: str
    extraction_notes: str | None = None
    namespace: str
    shapes_namespace: str
    attribution: str | None = None
    evals: dict[str, str] | None = None
    projection: tuple[ProjectionEntry, ...] = ()
    key_classes: tuple[str, ...] = ()
    skip_name_lookup: tuple[str, ...] = ()
    artifact: ArtifactManifest = ArtifactManifest()
    extraction: tuple[ExtractionEntry, ...] = ()

    @field_validator("namespace", "shapes_namespace")
    @classmethod
    def check_namespace_terminator(cls, namespace: str) -> str:
        if not namespace.endswith(NAMESPACE_TERMINATORS):
            raise ValueError(f"namespace {namespace!r} must end with '#' or '/'")
        return namespace

    @field_validator("key_classes", "skip_name_lookup")
    @classmethod
    def check_class_names(cls, names: tuple[str, ...], info: ValidationInfo) -> tuple[str, ...]:
        for name in names:
            if not CLASS_NAME_PATTERN.fullmatch(name):
                raise ValueError(
                    f"{info.field_name}: {name!r} does not match {CLASS_NAME_PATTERN.pattern}"
                )
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(f"{info.field_name} repeat: {', '.join(repeated)}")
        return names

    @field_validator("extraction")
    @classmethod
    def check_extraction(cls, entries: tuple[ExtractionEntry, ...]) -> tuple[ExtractionEntry, ...]:
        names = [entry.name for entry in entries]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(f"extraction names repeat: {', '.join(repeated)}")
        return entries

    @field_validator("evals")
    @classmethod
    def check_eval_set_names(cls, evals: dict[str, str] | None) -> dict[str, str] | None:
        for name in evals or {}:
            if not EVAL_SET_NAME_PATTERN.fullmatch(name):
                raise ValueError(
                    f"eval set name {name!r} does not match {EVAL_SET_NAME_PATTERN.pattern}"
                )
        return evals


@dataclass(frozen=True)
class UniversePlugin:
    """A validated plugin: its manifest, folder, notes text and T-Box files."""

    manifest: UniverseManifest
    folder: Path
    notes_text: str
    ontology_paths: tuple[Path, ...]

    @property
    def prefix(self) -> str:
        return self.manifest.prefix

    @property
    def name(self) -> str:
        return self.manifest.name

    @property
    def notes_path(self) -> Path:
        return self.folder / self.manifest.notes

    @property
    def eval_paths(self) -> dict[str, Path]:
        """The eval question file of each set in manifest order; empty when the plugin has none."""
        evals = self.manifest.evals or {}
        return {name: self.folder / relative_path for name, relative_path in evals.items()}


class UniverseRegistry:
    """The plugins found by discovery, by prefix."""

    def __init__(self, plugins: Mapping[str, UniversePlugin]) -> None:
        self.plugins = dict(plugins)

    def list_prefixes(self) -> tuple[str, ...]:
        return tuple(sorted(self.plugins))

    def get(self, prefix: str) -> UniversePlugin:
        if prefix not in self.plugins:
            known = ", ".join(self.list_prefixes()) or "none"
            raise UniverseError(f"Unknown universe {prefix!r}; known: {known}")
        return self.plugins[prefix]


def read_manifest(folder: Path) -> UniverseManifest:
    """Parse `<folder>/universe.toml`."""
    path = folder / MANIFEST_FILE_NAME
    if not path.is_file():
        raise UniverseError(f"Plugin folder {folder} has no {MANIFEST_FILE_NAME}")
    try:
        raw_manifest = tomllib.loads(path.read_text(TEXT_ENCODING))
    except tomllib.TOMLDecodeError as error:
        raise UniverseError(f"Invalid TOML in {path}: {error}") from error
    try:
        return UniverseManifest.model_validate(raw_manifest)
    except ValidationError as error:
        raise UniverseError(f"Invalid manifest {path}: {error}") from error


def check_plugin_file(folder: Path, field: str, relative_path: str) -> Path:
    """Return the file that manifest `field` names, which must exist inside `folder`."""
    path = folder / relative_path
    if not path.resolve().is_relative_to(folder.resolve()):
        raise UniverseError(
            f"{field.capitalize()} path {relative_path!r} in {folder} leaves the plugin folder"
        )
    if not path.is_file():
        raise UniverseError(f"Missing {field} file {path} (field {field!r} of {folder})")
    return path


def read_extraction_notes(folder: Path, manifest: UniverseManifest) -> ExtractionNotes:
    """Return the extraction notes of a plugin by local name, empty when it names no file."""
    if manifest.extraction_notes is None:
        return ExtractionNotes(notes={})
    path = check_plugin_file(folder, EXTRACTION_NOTES_FIELD, manifest.extraction_notes)
    try:
        raw_notes = tomllib.loads(path.read_text(TEXT_ENCODING))
        return ExtractionNotes.model_validate(raw_notes)
    except tomllib.TOMLDecodeError as error:
        raise UniverseError(f"Invalid TOML in {path}: {error}") from error
    except ValidationError as error:
        raise UniverseError(f"Invalid extraction notes {path}: {error}") from error


def read_rejected_records(folder: Path, entry_name: str) -> Mapping[str, str]:
    """Return the reason per rejected record id of an extraction entry.

    The mapping is empty when the plugin has no `rejected/<entry>.toml`.
    """
    path = folder / REJECTED_DIR_NAME / f"{entry_name}{RECORD_FILE_SUFFIX}"
    if not path.exists():
        return {}
    try:
        raw_records = tomllib.loads(path.read_text(TEXT_ENCODING))
        records = RejectedRecords.model_validate(raw_records).record
    except (OSError, UnicodeDecodeError) as error:
        raise UniverseError(f"Cannot read {path}: {error}") from error
    except tomllib.TOMLDecodeError as error:
        raise UniverseError(f"Invalid TOML in {path}: {error}") from error
    except ValidationError as error:
        raise UniverseError(f"Invalid rejected records {path}: {error}") from error
    return {record.id: record.reason for record in records}


def read_corrected_records(folder: Path, entry_name: str) -> tuple[CorrectedRecord, ...]:
    """Return the hand-written records of an extraction entry, none when the plugin has no
    `corrected/<entry>.toml`."""
    path = folder / CORRECTED_DIR_NAME / f"{entry_name}{RECORD_FILE_SUFFIX}"
    if not path.exists():
        return ()
    try:
        raw_records = tomllib.loads(path.read_text(TEXT_ENCODING))
        return CorrectedRecords.model_validate(raw_records).record
    except (OSError, UnicodeDecodeError) as error:
        raise UniverseError(f"Cannot read {path}: {error}") from error
    except tomllib.TOMLDecodeError as error:
        raise UniverseError(f"Invalid TOML in {path}: {error}") from error
    except ValidationError as error:
        raise UniverseError(f"Invalid corrected records {path}: {error}") from error


def validate_plugin(folder: Path, manifest: UniverseManifest, ontology_dir: Path) -> UniversePlugin:
    """Check a manifest against its folder and the ontology files, then read its notes."""
    if not UNIVERSE_PREFIX_PATTERN.fullmatch(manifest.prefix):
        raise UniverseError(
            f"Invalid prefix {manifest.prefix!r} in {folder / MANIFEST_FILE_NAME}: "
            f"expected {UNIVERSE_PREFIX_PATTERN.pattern}"
        )
    if manifest.prefix != folder.name:
        raise UniverseError(
            f"Prefix {manifest.prefix!r} in {folder / MANIFEST_FILE_NAME} "
            f"differs from the folder name {folder.name!r}"
        )
    notes_path = check_plugin_file(folder, NOTES_FIELD, manifest.notes)
    if manifest.extraction_notes is not None:
        check_plugin_file(folder, EXTRACTION_NOTES_FIELD, manifest.extraction_notes)
    for relative_path in (manifest.evals or {}).values():
        check_plugin_file(folder, EVALS_FIELD, relative_path)
    try:
        ontology_paths = list_ontology_paths(ontology_dir, manifest.prefix)
    except OntologyError as error:
        raise UniverseError(f"Plugin folder {folder} has no usable T-Box: {error}") from error
    return UniversePlugin(
        manifest=manifest,
        folder=folder,
        notes_text=notes_path.read_text(TEXT_ENCODING),
        ontology_paths=ontology_paths,
    )


def discover_universes(universes_dir: Path, ontology_dir: Path) -> UniverseRegistry:
    """Validate every plugin folder under `universes_dir` and return the registry."""
    if not universes_dir.is_dir():
        raise UniverseError(f"Universes folder {universes_dir} does not exist")
    plugins: dict[str, UniversePlugin] = {}
    for folder in sorted(universes_dir.iterdir()):
        if not folder.is_dir() or is_ignored_folder(folder):
            continue
        manifest = read_manifest(folder)
        plugins[manifest.prefix] = validate_plugin(folder, manifest, ontology_dir)
    return UniverseRegistry(plugins)


def is_ignored_folder(folder: Path) -> bool:
    return folder.name.startswith(HIDDEN_FOLDER_PREFIX) or folder.name in IGNORED_FOLDER_NAMES
