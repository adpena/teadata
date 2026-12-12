"""Resolve one verified data release rather than discover independent assets."""

from __future__ import annotations

from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from functools import lru_cache, partial
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
import errno
from hashlib import sha256
import json
import gzip
import os
from pathlib import Path
import stat
import sys
import tempfile
from threading import Lock, RLock
from typing import TYPE_CHECKING, Any, BinaryIO, Literal, overload
import unicodedata
from urllib.parse import urljoin
from urllib.request import urlopen

from platformdirs import user_cache_path

from .analytical import ANALYTICAL_DATASETS, ANALYTICAL_ROLES, analytical_dataset, validate_artifact, validate_leaf_artifact
from .dataset_metadata import ArtifactRef, COLUMN_SCHEMA_MAX_BYTES, ColumnSchemaRef, EditionKey, EditionMetadataRef, validate_http_url
from .dataset_metadata import DataPeriod, FieldBinding, NativeSourceRef, _parse_school_year, _validate_observation_selection
from .dataset_metadata import _digest_text, _native_manifest_location, parse_native_sources
from .manifest import (
    ContractError,
    DatasetCatalog,
    canonical_json,
    file_identity,
    read_sqlite_catalog,
)

if TYPE_CHECKING:
    from .release_inventory import CatalogDiff, CatalogInventory
    from .source_views import _SourceNameIndex
    from .source_series import ObservationSeries, ObservationSeriesCollection
    from .export_provenance import ExportProvenance
    from .entities import Campus, District
    from .source_views import EntitySources, PartitionedSourceTable, SourceTable
    from .tprs_statewide_intake import ReportSelection, TPRSStudentCampusIndex

_StudentCohort = tuple[str, str, str, str]
_ManifestStamp = tuple[int, int, int, int, int]
_LocalManifest = tuple[Path, _ManifestStamp]
_MetadataStamp = tuple[Path, tuple[int, ...]]
_VerifiedMetadata = tuple[Path, tuple[int, ...], bytes | None]
_ArtifactStamp = tuple[int, int, int, int]
_ARTIFACT_LOCK_REGISTRY = Lock()


def _reset_artifact_lock_registry() -> None:
    # A parent thread may own this short-held lock at fork. Never acquire its
    # inherited copy; instance PID checks replace inherited artifact locks too.
    global _ARTIFACT_LOCK_REGISTRY
    _ARTIFACT_LOCK_REGISTRY = Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_artifact_lock_registry)


ROLES = frozenset({"snapshot", "entities", "maps", "boundaries"})
ANALYTICAL_RELEASE_ROLES = ROLES | ANALYTICAL_ROLES
SNAPSHOT_MAGIC = b"TEADATA_SNAPSHOT_V1 "
_MAX_MANIFEST_BYTES = 4 * 1024 * 1024
_ACTIVE_RELEASE: ContextVar[DataRelease | None] = ContextVar(
    "teadata_active_release", default=None
)


@dataclass(frozen=True, slots=True)
class _CampusRouteAdmission:
    index: TPRSStudentCampusIndex
    location: tuple[Path, Path]
    files: tuple[_MetadataStamp, ...]

    def matches_files(self, child: DataRelease) -> bool:
        return (child.path, child.cache) == self.location and _matches_metadata_files(self.files)


@dataclass(frozen=True, slots=True)
class _CampusObservationPlan:
    request: tuple[tuple[str, ...], int | None]
    year: int
    source: NativeSourceRef
    keys: frozenset[EditionKey]
    route: _CampusRouteAdmission
    files: tuple[_MetadataStamp, ...]
    route_source: NativeSourceRef | None = None
    location: tuple[Path, Path] | None = None

    def matches_files(self, child: DataRelease, route_child: DataRelease | None = None) -> bool:
        return ((self.location is None or (child.path, child.cache) == self.location)
                and self.route.matches_files(child if route_child is None else route_child)
                and _matches_metadata_files(self.files))


def _matches_metadata_files(files: tuple[_MetadataStamp, ...]) -> bool:
    try:
        for path, stamp in files:
            _require_cache_file(path)
            if _metadata_stamp(path.stat(follow_symlinks=False)) != stamp:
                return False
    except (ContractError, OSError, ValueError):
        return False
    return bool(files)


def _release_reference(location: str, parent: str | Path) -> str:
    if "://" in location:
        return location
    return urljoin(str(parent), location) if "://" in str(parent) else str(Path(parent).parent / location)


def _open_native_source(ref: NativeSourceRef, parent: str | Path, *, offline: bool,
                        cache_dir: Path | None = None) -> DataRelease:
    location = _release_reference(ref.location, parent)
    child = DataRelease(location, expected_sha256=ref.manifest_sha256, offline=offline, cache_dir=cache_dir)
    if not child._v3 or child.build_id != ref.build_id:
        raise ContractError("Native source manifest has a different catalog type or build ID")
    editions = {EditionKey.from_dict({name: value for name, value in row.items() if name != "edition_id"})
                for row in child.catalog.editions(include_metadata=False)}
    if editions != set(ref.editions):
        raise ContractError("Native source editions differ from the entity catalog")
    return child


def _safe_filename(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or Path(value).name != value
        or value in {".", ".."}
        or "\\" in value
    ):
        raise ContractError("Release artifact names must be portable filenames")
    return value


def _require_cache_file(path: Path) -> None:
    if not stat.S_ISREG(path.stat(follow_symlinks=False).st_mode) or path.resolve(strict=True) != path:
        raise ContractError("Release cache entries must be regular files without symlink paths")


def _download(url: str, path: Path, *, expected: dict | None = None) -> None:
    validate_http_url(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with (
            urlopen(url, timeout=60) as response,
            tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream,
        ):
            temporary = Path(stream.name)
            size = 0
            digest = sha256()
            limit = expected.get("size_bytes", _MAX_MANIFEST_BYTES) if expected else _MAX_MANIFEST_BYTES
            while block := response.read(1024 * 1024):
                size += len(block)
                if size > limit:
                    raise ContractError("Download exceeds the declared artifact size")
                stream.write(block)
                digest.update(block)
        observed = {"sha256": digest.hexdigest(), "size_bytes": size}
        if expected and any(observed[key] != expected[key] for key in ("sha256", "size_bytes") if key in expected):
            raise ContractError("Downloaded artifact checksum or size mismatch")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _metadata_stamp(state: os.stat_result) -> tuple[int, ...]:
    return (state.st_dev, state.st_ino, state.st_mode, state.st_uid, state.st_size, state.st_mtime_ns, state.st_ctime_ns)


def _capture_column_schema(path: Path, descriptor: ColumnSchemaRef | EditionMetadataRef, *,
                           cached: _VerifiedMetadata | None = None) -> tuple[bytes, tuple[int, ...]]:
    """Admit one regular metadata file before reading its exact verified buffer."""
    def regular(state):
        return stat.S_ISREG(state.st_mode) and not (
            getattr(state, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)

    nofollow = getattr(os, "O_NOFOLLOW", 0)
    try:
        state = path.stat(follow_symlinks=False)
        if (not regular(state) or not 0 < descriptor.size_bytes <= COLUMN_SCHEMA_MAX_BYTES
                or state.st_size != descriptor.size_bytes):
            raise ContractError("Column-schema resource must be regular and match its declared bounded size")
        before = _metadata_stamp(state)
        if nofollow and cached is not None and cached[:2] == (path, before) and cached[2] is not None:
            return cached[2], before
        flags = os.O_RDONLY | nofollow | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        fd = os.open(path, flags)
        with os.fdopen(fd, "rb") as stream:
            opened = os.fstat(stream.fileno())
            opened_stamp = _metadata_stamp(opened)
            # Windows pathname and descriptor stat expose different identity
            # fields. Compare their size and mtime, then recheck each separately.
            matches = (opened_stamp == before if nofollow else
                       (opened.st_size, opened.st_mtime_ns) == (state.st_size, state.st_mtime_ns))
            if not regular(opened) or not matches:
                raise ContractError("Column-schema resource changed before reading")
            raw = stream.read(descriptor.size_bytes + 1)
            current = os.fstat(stream.fileno())
            if not regular(current) or _metadata_stamp(current) != opened_stamp:
                raise ContractError("Column-schema resource changed during reading")
            current = path.stat(follow_symlinks=False)
            if not regular(current) or _metadata_stamp(current) != before:
                raise ContractError("Column-schema resource changed during reading")
        if len(raw) != descriptor.size_bytes or sha256(raw).hexdigest() != descriptor.sha256:
            raise ContractError("Column-schema resource checksum, size or identity mismatch")
        return raw, before
    except OSError as error:
        raise ContractError("Invalid column-schema resource filesystem entry") from error


def _schema_publication_destinations(
    catalog: DatasetCatalog,
) -> tuple[tuple[ColumnSchemaRef | EditionMetadataRef, ...], tuple[str, ...]]:
    """Reject every colliding local destination before metadata resolution/writes."""
    names = {"release.json"}
    def reserve(location):
        name = _safe_filename(location)
        key = unicodedata.normalize("NFC", name).casefold().rstrip(" .")
        if not key or "\0" in name or key in names:
            raise ContractError("Schema3 publication destinations collide with a reserved root or another resource")
        names.add(key)
    document = catalog.to_dict()
    if document["schema_version"] == 4:
        # Child metadata must be read to discover destinations; no schema/leaf
        # is opened until every destination has passed this same preflight.
        resources, descriptors = catalog._publication_metadata()
    else:
        resources = catalog.column_schema_refs()
        descriptors = tuple(ArtifactRef.from_dict(row) for row in document["artifacts"].values())
    attachments = {item for descriptor in descriptors for item in _student_attachments(catalog, descriptor).values()}
    for attachment in attachments:
        reserve(attachment.location)
    for artifact in descriptors:
        if "://" not in artifact.location:
            reserve(artifact.location)
    for resource in resources:
        reserve(resource.location)
    locations = sorted([*(artifact.location for artifact in descriptors),
                        *(resource.location for resource in resources),
                        *(attachment.location for attachment in attachments)])
    return resources, tuple(locations)


def _student_attachments(catalog: DatasetCatalog, artifact: ArtifactRef) -> dict[str, ColumnSchemaRef]:
    if artifact.edition.dataset != "tprs_student_membership_enrollment_reports":
        return {}
    from .tprs_statewide_intake import student_report_resources

    refs = student_report_resources(catalog._processing_record(artifact))
    if refs and not getattr(catalog, "_v4", False):
        raise ContractError("Statewide student attachments require a schema4 release")
    return refs


def _manifest_stamp(state: os.stat_result) -> _ManifestStamp:
    return state.st_dev, state.st_ino, state.st_size, state.st_mtime_ns, state.st_ctime_ns


def _local_manifest_stamp(path: Path) -> _ManifestStamp:
    if os.name == "nt":
        # Windows pathname stat reports creation time as ctime. Use the
        # descriptor's change time to match the checks around the read.
        with path.open("rb") as stream:
            return _manifest_stamp(os.fstat(stream.fileno()))
    return _manifest_stamp(path.stat())


def _artifact_stamp(path: Path) -> _ArtifactStamp:
    _, inode, size, modified, changed = _local_manifest_stamp(path)
    return inode, size, modified, changed


def _artifact_cache_reusable() -> bool:
    # Match the manifest policy below. Windows/Python 3.11 reports creation
    # time even from fstat, so a preserved-mtime rewrite cannot invalidate it.
    return not (os.name == "nt" and sys.version_info < (3, 12))


def _require_unchanged_artifact(path: Path, signature: _ArtifactStamp) -> None:
    if _artifact_stamp(path) != signature:
        raise ContractError("Release artifact changed during verification")


def _read_manifest(path: Path, local: _LocalManifest | None = None) -> bytes:
    with path.open("rb") as stream:
        if local is not None and _manifest_stamp(os.fstat(stream.fileno())) != local[1]:
            raise ContractError("Local release manifest changed before reading")
        raw = stream.read(_MAX_MANIFEST_BYTES + 1)
        if local is not None and _manifest_stamp(os.fstat(stream.fileno())) != local[1]:
            raise ContractError("Local release manifest changed during reading")
    if len(raw) > _MAX_MANIFEST_BYTES:
        raise ContractError("Release manifest is too large")
    return raw


def _cached_manifest(path: Path) -> tuple[bytes, str]:
    _require_cache_file(path)
    raw = _read_manifest(path)
    return raw, sha256(raw).hexdigest()


def _remember_manifest(path: Path, raw: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(raw)
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _remote_manifest(url: str, cache: Path, *, pin: str | None, offline: bool) -> tuple[Path, bytes, str]:
    validate_http_url(url)
    directory = cache / "manifests"
    unpinned = directory / (sha256(f"unpinned:{url}".encode()).hexdigest() + ".json")
    if pin is None:
        if offline:
            raise ContractError("Offline remote roots require an expected manifest SHA-256")
        # An unpinned refresh must not replace any old pinned URL cache entry.
        path = unpinned
    else:
        path = directory / f"{pin}.json"
        try:
            raw, digest = _cached_manifest(path)
        except FileNotFoundError:
            legacy = directory / (sha256(url.encode()).hexdigest() + ".json")
            found_other_pin = False
            for candidate in (legacy, unpinned):
                try:
                    raw, digest = _cached_manifest(candidate)
                except FileNotFoundError:
                    continue
                if digest == pin:
                    if candidate == unpinned and not offline:
                        _remember_manifest(path, raw)
                        return path, raw, digest
                    return candidate, raw, digest
                found_other_pin = True
            if offline:
                if found_other_pin:
                    raise ContractError("Cached release manifest checksum differs from its trusted pin")
                raise FileNotFoundError(errno.ENOENT, "Pinned release manifest is not cached for offline use", path)
        else:
            if digest != pin:
                raise ContractError("Cached release manifest checksum differs from its trusted pin")
            return path, raw, digest
    if directory.resolve() != directory:
        raise ContractError("Release cache entries must be regular files without symlink paths")
    _download(url, path, expected={"sha256": pin} if pin is not None else None)
    raw, digest = _cached_manifest(path)
    return path, raw, digest


class DataRelease:
    """A complete bundle with one catalog and content hashes for every artifact."""

    _metadata_trace: set[_MetadataStamp] | None = None
    _source_name_indexes: dict[tuple[str, tuple[str, ...]], _SourceNameIndex]
    _core_release: DataRelease | None = None

    def __init__(self, manifest: str | Path, *, expected_sha256: str | None = None, offline: bool = False,
                 cache_dir: Path | None = None, _local_manifest: _LocalManifest | None = None,
                 _required_schema: int | None = None):
        self._reset_artifact_locks()
        self.source = str(manifest)
        self.remote = "://" in self.source
        self._cache_dir = cache_dir.expanduser().resolve() if cache_dir is not None else None
        self.cache = self._cache_dir or Path(user_cache_path("teadata")) / "releases"
        if expected_sha256 is not None and (not isinstance(expected_sha256, str) or len(expected_sha256) != 64
                or any(c not in "0123456789abcdef" for c in expected_sha256)):
            raise ContractError("Manifest pin must be a SHA-256 identity")
        if type(offline) is not bool:
            raise ContractError("Offline selection must be explicit boolean")
        self.offline = offline
        if self.remote:
            path, raw, digest = _remote_manifest(self.source, self.cache, pin=expected_sha256, offline=offline)
        else:
            path = Path(manifest).expanduser().resolve()
            if _local_manifest is not None and path != _local_manifest[0]:
                raise ContractError("Local release manifest changed during selection")
            raw = _read_manifest(path, _local_manifest)
            digest = sha256(raw).hexdigest()
        self.path = path
        self._manifest_sha256 = digest
        if expected_sha256 is not None and digest != expected_sha256:
            raise ContractError("Release manifest checksum differs from its trusted pin")
        document = json.loads(raw)
        if not isinstance(document, dict):
            raise ContractError("Release manifest must be a JSON object")
        version = document.get("schema_version")
        if _required_schema is not None and (type(version) is not int or version != _required_schema):
            raise ContractError(f"A composed release requires a schema {_required_schema} entity core")
        self._v3 = type(version) is int and version in (3, 4)
        if type(version) is int and version == 5:
            if expected_sha256 is None:
                raise ContractError("A composed release requires an exact manifest SHA-256 pin")
            self._open_composition(document)
            return
        if self._v3:
            if (set(document) != {"schema_version", "catalog"}
                    or type(document["catalog"].get("schema_version")) is not int
                    or document["catalog"]["schema_version"] != version):
                raise ContractError(f"Schema{version} roots require one authoritative edition catalog")
            self._verified = {}
            self._verified_bytes: dict[str, tuple[Path, tuple[int, int, int, int]]] = {}
            self._column_schema_data: dict[str, _VerifiedMetadata] = {}
            self.catalog = DatasetCatalog(document["catalog"], column_schema_loader=self._column_schema_bytes,
                                          edition_metadata_loader=self._column_schema_bytes)
            return
        expected_roles = {1: ROLES, 2: ANALYTICAL_RELEASE_ROLES}.get(version) if type(version) is int else None
        if expected_roles is None or set(document.get("artifacts", {})) != expected_roles:
            raise ContractError("A release requires the complete artifact set for its schema version")
        catalog_document = document["catalog"]
        if catalog_document.get("schema_version") != 2:
            raise ContractError("Legacy release roots require a schema2 catalog")
        self.catalog = DatasetCatalog(catalog_document)
        processing = document.get("processing", {})
        record = processing.get("record", {})
        if (
            processing.get("record_id")
            != sha256((canonical_json(record) + "\n").encode()).hexdigest()
        ):
            raise ContractError("Release requires a verified processing receipt")
        if (
            record.get("kind") != "processing"
            or record.get("parameters", {}).get("build_id") != self.catalog.build_id
        ):
            raise ContractError("Processing receipt belongs to a different data build")
        self._processing = canonical_json(processing)
        self._artifacts = document["artifacts"]
        self._verified: dict[str, tuple[Path, tuple[int, int, int, int]]] = {}
        if record["parameters"].get("native_sources", []) != [ref.to_dict() for ref in self.catalog.native_sources]:
            raise ContractError("Processing receipt differs from the entity catalog's native sources")
        names = {Path(self.source).name.casefold()}
        for artifact in self._artifacts.values():
            names.add(_safe_filename(artifact.get("filename")).casefold())
            digest = artifact.get("sha256")
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
            ):
                raise ContractError("Release artifacts require SHA-256 hashes")
            if (
                type(artifact.get("size_bytes")) is not int
                or artifact["size_bytes"] <= 0
            ):
                raise ContractError("Release artifacts require positive byte sizes")
        if any(ref.location.casefold() in names for ref in self.catalog.native_sources):
            raise ContractError("Native manifest location collides with an entity release file")
        for role, artifact in self._artifacts.items():
            output = record.get("outputs", {}).get(role, {})
            if any(
                output.get(key) != artifact[key] for key in ("sha256", "size_bytes")
            ):
                raise ContractError("Artifact does not match its processing receipt")

    def _open_composition(self, document: dict) -> None:
        try:
            if set(document) != {"schema_version", "core", "native_sources"}:
                raise ValueError("A composed release needs exactly a core and native source selections")
            descriptor = document["core"]
            if not isinstance(descriptor, dict) or set(descriptor) != {"location", "manifest_sha256"}:
                raise ValueError("Invalid composed release core descriptor")
            core_pin = _digest_text(descriptor["manifest_sha256"])
            core_location = descriptor["location"]
            if core_location != "release.json":
                core_location = _native_manifest_location(core_location)
            added = parse_native_sources(document["native_sources"])
            if not added:
                raise ValueError("A composed release must add at least one native source")
        except (TypeError, ValueError) as error:
            raise ContractError(str(error)) from error
        parent = self.source if self.remote else self.path
        location = _release_reference(core_location, parent)
        if core_pin == self.manifest_sha256 or location == str(parent):
            raise ContractError("A composed release cannot point to itself as its core")
        core = DataRelease(location, expected_sha256=core_pin, offline=self.offline,
                           cache_dir=self._cache_dir, _required_schema=2)
        original = core.catalog.native_sources
        combined = original + added
        try:
            parse_native_sources([ref.to_dict() for ref in combined])
        except ValueError as error:
            raise ContractError(f"Conflicting composed release attachments: {error}") from error
        def logical_key(key: EditionKey) -> tuple[str, str, str, str]:
            return key.dataset, key.edition, key.scope, key.table

        existing = {logical_key(key) for ref in original for key in ref.editions}
        appended = [logical_key(key) for ref in added for key in ref.editions]
        if existing.intersection(appended):
            raise ContractError("A composed release cannot replace a core source edition")
        if len(set(appended)) != len(appended):
            raise ContractError("A composed release cannot add conflicting versions of a source edition")
        if any(ref.manifest_sha256 in {core_pin, self.manifest_sha256} for ref in added):
            raise ContractError("A composed release cannot attach either entity manifest as a native source")
        if any(_release_reference(ref.location, parent) in {location, str(parent)} for ref in added):
            raise ContractError("A native source location collides with a composed entity manifest")
        self.catalog, self._processing, self._artifacts = core.catalog, core._processing, core._artifacts
        self._composition_sources = combined
        self._added_attachment_pins = frozenset(ref.manifest_sha256 for ref in added)
        self._core_release = core

    @property
    def core_manifest_sha256(self) -> str:
        """Exact manifest binding the serialized entity artifacts."""
        return self._core_release.manifest_sha256 if self._core_release is not None else self.manifest_sha256

    @property
    def core_manifest_path(self) -> Path:
        """Local path of the manifest binding the serialized entity artifacts."""
        return self._core_release.path if self._core_release is not None else self.path

    @property
    def native_sources(self) -> tuple[NativeSourceRef, ...]:
        """Native selections visible to this release, including any composition."""
        return self._composition_sources if self._core_release is not None else self.catalog.native_sources

    def _native_parent(self, ref: NativeSourceRef) -> str | Path:
        core = self._core_release
        owner = core if core is not None and ref.manifest_sha256 not in self._added_attachment_pins else self
        return owner.source if owner.remote else owner.path

    def _open_attached_source(self, ref: NativeSourceRef) -> DataRelease:
        return _open_native_source(ref, self._native_parent(ref), offline=self.offline,
                                   cache_dir=getattr(self, "_cache_dir", None))

    @property
    def processing(self) -> dict:
        if self._v3:
            raise ContractError("Schema3 processing receipts are bound per selected leaf")
        return json.loads(self._processing)

    @property
    def build_id(self) -> str:
        return self.catalog.build_id

    @property
    def manifest_sha256(self) -> str:
        """SHA-256 of the manifest bytes parsed by this release."""
        return self._manifest_sha256

    def iter_catalog_editions(
        self, *, include_variables: bool = False, dataset: str | None = None, scope: str | None = None,
    ) -> Generator[dict[str, Any], None, None]:
        """Stream detached native edition rows in manifest order without reading observations.

        Exact selectors must match the open index. Only include_variables=True
        reads additional files, as needed during iteration under the release's
        offline policy. Close a partially consumed iterator to drop its reader.
        """
        from .release_inventory import iter_catalog_editions

        return iter_catalog_editions(self, include_variables=include_variables, dataset=dataset, scope=scope)

    def catalog_inventory(self, *, include_variables: bool = False) -> CatalogInventory:
        """Describe this exact release without opening observation leaves.

        Default index mode reads only the already opened root. Variable mode
        explicitly reads verified source/schema metadata using disposable readers.
        """
        from .release_inventory import catalog_inventory

        return catalog_inventory(self, include_variables=include_variables)

    def catalog_diff(self, other: DataRelease, *, include_variables: bool = False) -> CatalogDiff:
        """Compare this release to another exact release; never infer comparability."""
        from .release_inventory import catalog_diff

        return catalog_diff(self, other, include_variables=include_variables)

    def native_source_ref(self, *, location: str) -> NativeSourceRef:
        """Describe this exact native source for an entity build, without reading observations.

        This derives metadata only; it does not qualify, stage or publish data.
        The location is the child's adjacent manifest filename or pinned URL in
        the destination entity release, not a new source selection.
        """
        if not self._v3:
            raise ContractError("native_source_ref requires a native schema3/schema4 source release; "
                                "use release.native_sources to inspect an entity release's attachments")
        from .dataset_metadata import _native_manifest_location

        _native_manifest_location(location)
        editions = tuple(EditionKey.from_dict({name: row[name] for name in EditionKey.__dataclass_fields__})
                         for row in self.catalog.editions(include_metadata=False))
        return NativeSourceRef(location, self.manifest_sha256, self.build_id, editions)

    def _resource_path(self, location: str, digest: str, size: int) -> Path:
        """One location/cache/download path for selected v3 bytes."""
        if "://" in location or self.remote:
            path = self.cache / "objects" / digest
            if self.offline and path.exists():
                _require_cache_file(path)
            if not path.exists():
                if self.offline:
                    raise ContractError("Selected resource is not cached for offline use")
                _download(location if "://" in location else urljoin(self.source, location), path,
                          expected={"sha256": digest, "size_bytes": size})
            return path
        return self.path.parent / location

    def _column_schema_bytes(self, descriptor: ColumnSchemaRef | EditionMetadataRef) -> bytes:
        path = self._resource_path(descriptor.location, descriptor.sha256, descriptor.size_bytes)
        raw, before = _capture_column_schema(path, descriptor, cached=self._column_schema_data.get(descriptor.sha256))
        # Inventory records successful verification even when bytes cannot be reused.
        self._column_schema_data[descriptor.sha256] = path, before, raw if getattr(os, "O_NOFOLLOW", 0) else None
        if (trace := getattr(self, "_metadata_trace", None)) is not None and len(trace) <= 256:
            trace.add((path, before))
        return raw

    def __getstate__(self) -> dict:
        from .tprs_partitions import STUDENT_DERIVED_ROUTES

        if self._v3 or self._core_release is not None:
            return {"_reopen": True, "source": self.source, "pin": self.manifest_sha256, "offline": self.offline,
                    "cache_dir": self._cache_dir}
        return {key: value for key, value in self.__dict__.items()
                if key not in {"_campus_observation_routes", "_campus_observation_plan",
                               "_tprs_name_indexes", "_source_name_indexes", "_artifact_locks", "_artifact_lock_pid",
                               *(route.memo_attribute for route in STUDENT_DERIVED_ROUTES.values())}}

    def __setstate__(self, state: dict) -> None:
        if state.get("_reopen") is True or state.get("_v3") is True:
            self.__init__(state["source"], expected_sha256=state["pin"], offline=state["offline"],
                          cache_dir=state.get("cache_dir"))
        else:
            self.__dict__.update(state)
            self._reset_artifact_locks()

    def _reset_artifact_locks(self) -> None:
        self._artifact_locks: dict[str, RLock] = {}
        self._artifact_lock_pid = os.getpid()

    def _artifact_lock(self, digest: str) -> RLock:
        with _ARTIFACT_LOCK_REGISTRY:
            if self._artifact_lock_pid != os.getpid():
                self._reset_artifact_locks()
            lock = self._artifact_locks.get(digest)
            if lock is None:
                lock = self._artifact_locks[digest] = RLock()
            return lock

    def artifact(self, role: str, *, discard_cached_reads: bool = False) -> Path:
        if self._core_release is not None:
            return self._core_release.artifact(role, discard_cached_reads=discard_cached_reads)
        if self._v3:
            digest = self.catalog.artifact_ref(role).sha256
        else:
            if role not in ANALYTICAL_RELEASE_ROLES:
                raise ContractError(f"Unknown artifact role: {role}")
            if role not in self._artifacts:
                raise ContractError("This release has no analytical read model; select a rebuilt release")
            digest = self._artifacts[role]["sha256"]
        with self._artifact_lock(digest):
            return self._artifact(role, discard_cached_reads=discard_cached_reads)

    @contextmanager
    def _open_artifact(self, role: str):
        """Own a v3 reader bound to the existing successful byte admission.

        No file survives this context and no new verification cache is created.
        The lock covers admission/open only, rather than a slow consumer.
        """
        if not self._v3:
            raise ContractError("An owned native reader requires a schema3/schema4 source release")
        descriptor = self.catalog.artifact_ref(role)
        with self._artifact_lock(descriptor.sha256):
            path = self.artifact(role, discard_cached_reads=True)
            admitted_path, signature = self._verified_bytes[descriptor.sha256]
            if path != admitted_path:
                raise ContractError("Native reader differs from its admitted artifact")
            stream = path.open("rb")
            try:
                state = os.fstat(stream.fileno())
                if (state.st_ino, state.st_size, state.st_mtime_ns, state.st_ctime_ns) != signature:
                    raise ContractError("Native artifact changed between verification and opening")
            except BaseException:
                stream.close()
                raise
        try:
            yield stream, signature
        finally:
            stream.close()

    def _artifact(self, role: str, *, discard_cached_reads: bool = False) -> Path:
        identify = partial(file_identity, discard_cached_reads=True) if discard_cached_reads else file_identity
        reusable = _artifact_cache_reusable()
        if self._v3:
            descriptor = self.catalog.artifact_ref(role)
            path = self._resource_path(descriptor.location, descriptor.sha256, descriptor.size_bytes)
            signature = _artifact_stamp(path)
            if not reusable or self._verified_bytes.get(descriptor.sha256) != (path, signature):
                observed = identify(path)
                if observed["sha256"] != descriptor.sha256 or observed["size_bytes"] != descriptor.size_bytes:
                    raise ContractError("Selected leaf checksum or size mismatch")
                _require_unchanged_artifact(path, signature)
                self._verified_bytes[descriptor.sha256] = path, signature
            # Acceptance includes the full immutable descriptor, not merely SHA or a role.
            semantic = sha256(canonical_json(descriptor.to_dict()).encode()).hexdigest()
            if not reusable or self._verified.get(semantic) != (path, signature):
                validate_leaf_artifact(path, descriptor)
                _require_unchanged_artifact(path, signature)
                self._verified[semantic] = path, signature
            return path
        expected = self._artifacts[role]
        if self.remote:
            path = self.cache / "objects" / expected["sha256"]
            if self.offline and path.exists():
                _require_cache_file(path)
            if not path.exists():
                if self.offline:
                    raise ContractError("Release artifact is not cached for offline use")
                _download(
                    urljoin(self.source, expected["filename"]), path, expected=expected
                )
        else:
            path = self.path.parent / expected["filename"]
        signature = _artifact_stamp(path)
        if reusable and self._verified.get(role) == (path, signature):
            return path
        identity = identify(path)
        if any(identity[key] != expected[key] for key in ("sha256", "size_bytes")):
            raise ContractError(f"Release artifact checksum or size mismatch: {role}")
        _require_unchanged_artifact(path, signature)
        if role in ROLES - {"snapshot"} and read_sqlite_catalog(path, immutable=True).build_id != self.build_id:
            raise ContractError(f"Artifact belongs to a different data build: {role}")
        if role in ANALYTICAL_ROLES:
            validate_artifact(path, self.catalog, role, entities_sha256=self._artifacts["entities"]["sha256"])
        if role == "snapshot" and snapshot_build_id(path) != self.build_id:
            raise ContractError("Snapshot belongs to a different data build")
        _require_unchanged_artifact(path, signature)
        self._verified[role] = (path, signature)
        return path

    def verify(self, *, discard_cached_reads: bool = False) -> dict[str, Path]:
        """Verify the complete bundle, optionally releasing already hashed file pages."""
        paths = self._verify_artifacts(discard_cached_reads=discard_cached_reads)
        self.verify_native_sources(discard_cached_reads=discard_cached_reads)
        return paths

    def _verify_artifacts(self, *, discard_cached_reads: bool) -> dict[str, Path]:
        artifact = partial(self.artifact, discard_cached_reads=True) if discard_cached_reads else self.artifact
        if self._v3:
            self.catalog.verify_metadata()
            document = self.catalog.to_dict()
            paths = {identifier: artifact(identifier) for identifier in document["artifacts"]}
            if document["schema_version"] == 4:
                self._verify_student_cohorts(document, paths)
            else:
                for descriptor in document["artifacts"].values():
                    if descriptor["edition"]["dataset"] == "tprs_student_membership_enrollment_reports":
                        _student_attachments(self.catalog, ArtifactRef.from_dict(descriptor))
            return paths
        return {role: artifact(role) for role in sorted(self._artifacts)}

    def verify_native_sources(self, *, discard_cached_reads: bool = False) -> dict[str, dict[str, Path]]:
        """Verify attached native roots and return their manifests and content-addressed files."""
        verified = {}
        for ref in self.native_sources:
            child = self._open_attached_source(ref)
            try:
                child.verify(discard_cached_reads=discard_cached_reads)
                verified[ref.manifest_sha256] = {
                    "manifest": child.path,
                    **{digest: path for digest, (path, _) in child._verified_bytes.items()},
                    **{digest: path for digest, (path, _, _) in child._column_schema_data.items()},
                }
            finally:
                # The child is local to this pass. Its catalog holds bound
                # loaders, so waiting for cyclic GC can retain every parsed
                # edition while the next child is being verified.
                child.catalog._clear_edition_caches()
                child._column_schema_data.clear()
        return verified

    def verified_cache_inventory(self) -> dict[str, dict[str, str | int]]:
        """Verify an offline URL release and list the exact cache files it needs."""
        if not self.remote or not self.offline or self._v3:
            raise ContractError("A cache inventory requires an offline entity release URL")
        roots = (self, self._core_release) if self._core_release is not None else (self,)
        for root in roots:
            _require_cache_file(root.path)
            if file_identity(root.path)["sha256"] != root.manifest_sha256:
                raise ContractError("Cached root manifest changed after selection")
        paths = self._verify_artifacts(discard_cached_reads=True)
        selected = [(root.path, root.manifest_sha256) for root in roots]
        selected.extend((path, self._artifacts[role]["sha256"]) for role, path in paths.items())
        for pin, files in self.verify_native_sources(discard_cached_reads=True).items():
            selected.extend((path, pin if name == "manifest" else name) for name, path in files.items())
        inventory: dict[str, dict[str, str | int]] = {}
        for path, digest in selected:
            if not path.is_file() or path.resolve(strict=True) != path or not path.is_relative_to(self.cache):
                raise ContractError("Release cache files must be regular files within the selected cache")
            relative = path.relative_to(self.cache).as_posix()
            identity = {"sha256": digest, "size_bytes": path.stat().st_size}
            if relative in inventory and inventory[relative] != identity:
                raise ContractError("Release cache paths have contradictory identities")
            inventory[relative] = identity
        return dict(sorted(inventory.items()))

    def _verify_student_cohorts(self, document: dict, paths: dict[str, Path]) -> None:
        cohorts: dict[_StudentCohort, set[str]] = {}
        for identifier, edition_id in document["artifacts"].items():
            if document["editions"][edition_id]["key"]["dataset"] != "tprs_student_membership_enrollment_reports":
                continue
            artifact = self.catalog.artifact_ref(identifier)
            refs = _student_attachments(self.catalog, artifact)
            if not refs:
                continue
            cohort = self._verify_student_report_leaf(artifact, paths[identifier], refs)
            if cohort is None:
                continue
            scope = artifact.edition.scope
            seen = cohorts.setdefault(cohort, set())
            if scope in seen:
                raise ContractError("Duplicate student leaf in the statewide cohort")
            seen.add(scope)
        if any(scopes != {"district", "state"} for scopes in cohorts.values()):
            raise ContractError("A statewide student cohort requires matching district and Texas leaves")

    def _student_report_ledger(
        self, artifact: ArtifactRef, refs: dict[str, ColumnSchemaRef],
    ) -> tuple[tuple[ReportSelection, ...], _StudentCohort | None]:
        from .tprs_statewide_intake import CAMPUS_COHORT_OPERATION, CAMPUS_PARTITION_OPERATION, student_report_ledger
        record = self.catalog._processing_record(artifact)
        key = artifact.edition
        try:
            recipe = record["parameters"]["recipe"]
            campus = recipe["operation"] in (CAMPUS_COHORT_OPERATION, CAMPUS_PARTITION_OPERATION)
            if campus:
                if (key.edition != "2026" or key.scope != "campus" or key.table != "campus"
                        or key.grain != "one row per campus_number" or artifact.contract["key_columns"] != ["campus_number"]):
                    raise ContractError("Campus cohort requires the exact campus edition key and grain")
            elif recipe["cohort"].get(key.scope) != key.identity:
                raise ContractError("Statewide student leaf does not belong to its cohort")
            document = json.loads(self.catalog.edition_metadata_bytes(key.identity))
            reports = student_report_ledger(document, key, self._column_schema_bytes(refs["roster"]), record)
            hashes = [item.sha256 for item in reports]
            if (artifact.contract["inputs"] != hashes or artifact.contract["rows"] != len(reports)
                    or key.revision_sha256 != EditionKey.source_revision(tuple(hashes))):
                raise ContractError("Student leaf differs from its ordered publisher receipts")
            if campus:
                return reports, None
            return reports, (recipe["cohort"]["district"], recipe["cohort"]["state"],
                             recipe["intake_sha256"], refs["roster"].sha256)
        except (KeyError, OSError, EOFError, TypeError, ValueError) as error:
            raise ContractError("Invalid roster-bound student ledger") from error

    def _verify_student_report_leaf(
        self, artifact: ArtifactRef, path: Path, refs: dict[str, ColumnSchemaRef],
    ) -> _StudentCohort | None:
        import pyarrow.parquet as pq

        from .tprs_statewide_intake import verify_audit_coverage
        from .tprs_students import _STATEWIDE_ROW_GROUP_ROWS

        reports, cohort = self._student_report_ledger(artifact, refs)
        try:
            scope = artifact.edition.scope
            identifier_column = f"{scope}_number"
            columns = ([] if scope == "state" else [identifier_column]) + ["tprs_report_receipt", "tprs_report_sha256"]
            parquet = pq.ParquetFile(path)
            if scope == "campus" and any(parquet.metadata.row_group(index).num_rows > _STATEWIDE_ROW_GROUP_ROWS
                                         for index in range(parquet.num_row_groups)):
                raise ContractError("Campus student leaf exceeds its row-group bound")
            expected = iter(reports)
            for batch in parquet.iter_batches(columns=columns, batch_size=256):
                for row in batch.to_pylist():
                    item = next(expected, None)
                    if (item is None or (row.get(identifier_column, "S"), row["tprs_report_receipt"], row["tprs_report_sha256"])
                            != (item.identifier, item.receipt, item.sha256)):
                        raise ContractError("Student row identity differs from its report ledger")
            if next(expected, None) is not None:
                raise ContractError("Statewide student leaf omits report rows")
            metadata = self.catalog.metadata(artifact.edition.dataset, edition=artifact.edition)
            grid, = [ref for ref in metadata.references if ref.reference_id == "report_grid"]
            if refs["grid"].sha256 != grid.reviewed_sha256:
                raise ContractError("Statewide student audit grid differs from the reviewed source reference")
            count = self.catalog._processing_record(artifact)["validation"]["raw_field_hold_count"]
            if type(count) is not int or count != verify_audit_coverage(
                self._column_schema_bytes(refs["raw_audit"]), reports, self._column_schema_bytes(refs["grid"]),
            ):
                raise ContractError("Statewide student raw audit count differs")
            return cohort
        except (KeyError, OSError, EOFError, TypeError, ValueError) as error:
            raise ContractError("Invalid statewide student leaf or attachment") from error

    def analytical_dataset(self, name: str):
        """Return a standard Arrow Dataset for campus, district, attributes or sources.

        Use Arrow's native columns/filter/to_batches APIs or pass the dataset to
        another Arrow consumer. An older release refuses this explicit request;
        it never silently computes a different read model at request time.
        """
        if self._v3:
            import pyarrow.dataset as ds
            return ds.dataset(self.artifact(name, discard_cached_reads=True), format="parquet")
        try:
            role = ANALYTICAL_DATASETS[name]
        except KeyError as error:
            raise ContractError(f"Unknown analytical dataset: {name}") from error
        return analytical_dataset(self.artifact(role, discard_cached_reads=True), self.catalog, role,
                                  entities_sha256=self._artifacts["entities"]["sha256"])

    def for_entity(self, entity: District | Campus, *, edition: str) -> EntitySources:
        """Bind a public district or campus to exact native dataset namespaces."""
        from .entities import Campus, District
        from .source_views import EntitySources

        if isinstance(entity, District):
            scope, identifier = "district", entity.district_number_canon
        elif isinstance(entity, Campus) and not entity.is_private:
            scope, identifier = "campus", entity.lookup_key
        else:
            raise ValueError("Native source access requires a public district or campus")
        if not identifier or not isinstance(edition, str) or not edition:
            raise ValueError("Native source access requires an entity number and explicit edition")
        return EntitySources(self, scope, identifier, edition)

    def _native_edition_release(self, edition: EditionKey) -> DataRelease:
        if not isinstance(edition, EditionKey):
            raise TypeError("Native table selection requires an exact EditionKey")
        if self._v3:
            return self
        for ref in self.native_sources:
            if edition in ref.editions:
                return self._open_attached_source(ref)
        raise ContractError(
            f"Exact native edition {edition.dataset}/{edition.scope}/{edition.edition}/{edition.table} "
            f"with revision {edition.revision_sha256} is not attached. See release.native_sources."
        )

    def table(self, edition: EditionKey) -> SourceTable:
        """Start a lazy scan bound to an exact standalone or attached native edition."""
        from .source_views import SourceTable

        return SourceTable(self._native_edition_release(edition), edition,
                           _entity_build=None if self._v3 else (self.build_id, self.manifest_sha256))

    def tprs_student_campus_index(self, *, edition: str) -> TPRSStudentCampusIndex:
        """Prepare reusable point routes for one literal TPRS Student report edition."""
        from .tprs_statewide_intake import DATASET, TPRSStudentCampusIndex

        if not isinstance(edition, str) or len(edition) != 4 or not edition.isascii() or not edition.isdigit():
            raise ValueError("Select a four-digit publisher edition, such as '2026'")
        # Reuse the same verified routes as cohort observations. Discovery uses
        # a disposable catalog, not the caller's potentially long-lived views.
        child = None
        if getattr(os, "O_NOFOLLOW", 0):
            if self._v3 and getattr(self.catalog, "_v4", False):
                child = DataRelease(self.source if self.remote else self.path, expected_sha256=self.manifest_sha256,
                                    offline=self.offline, cache_dir=self._cache_dir)
            elif not self._v3:
                refs = [ref for ref in self.native_sources if any(
                    (key.dataset, key.scope, key.edition) == (DATASET, "campus", edition) for key in ref.editions)]
                if len(refs) == 1:
                    child = self._open_attached_source(refs[0])
        if child is not None:
            try:
                route = self._automatic_student_campus_index(child, edition, reuse_catalog=True, require_ledger=True)
                if route is not None and route.files and route.matches_files(child):
                    return TPRSStudentCampusIndex(self.manifest_sha256, edition, route.index._routes)
            finally:
                child.catalog._clear_edition_caches()
                child._column_schema_data.clear()
        return self._build_student_campus_index(edition)

    def _build_student_campus_index(
        self, edition: str, trace: set[_MetadataStamp] | None = None, *, reuse_catalog: bool = False,
    ) -> TPRSStudentCampusIndex:
        from .tprs_statewide_intake import DATASET, TPRSStudentCampusIndex

        if not isinstance(edition, str) or len(edition) != 4 or not edition.isascii() or not edition.isdigit():
            raise ValueError("Select a four-digit publisher edition, such as '2026'")

        def matches(key: EditionKey) -> bool:
            return (key.dataset, key.scope, key.edition) == (DATASET, "campus", edition)

        def sources() -> Iterator[DataRelease]:
            if self._v3:
                yield self
            else:
                for ref in self.native_sources:
                    if any(matches(key) for key in ref.editions):
                        yield self._open_attached_source(ref)

        routes: dict[str, EditionKey] = {}
        for child in sources():
            keys = [key for key in child.catalog._edition_keys.values() if matches(key)]
            if not keys:
                continue
            if not getattr(child.catalog, "_v4", False):
                raise ContractError("Campus routing requires schema4 Student report ledgers")
            artifacts: dict[str, list[str]] = {}
            for artifact_id, edition_id in child.catalog._artifact_routes.items():
                artifacts.setdefault(edition_id, []).append(artifact_id)
            source = child.source if child.remote else child.path

            def reopen() -> DataRelease:
                return DataRelease(source, expected_sha256=child.manifest_sha256,
                                   offline=child.offline, cache_dir=child._cache_dir)

            if reuse_catalog:
                pinned = reopen()
                if (pinned.path, pinned.cache) != (child.path, child.cache):
                    raise ContractError("Campus Student manifest location changed before routing")
            for key in keys:
                ids = artifacts.get(key.identity, [])
                if len(ids) != 1:
                    raise ContractError("Campus routing requires one artifact per Student edition")
                selected = child if reuse_catalog else reopen()
                if not reuse_catalog:
                    selected._metadata_trace = trace
                metadata = selected.catalog._edition_child(key.identity)
                try:
                    bindings = (FieldBinding.from_dict(value) for value in metadata["field_bindings"])
                    foreign = any(dependency != key.identity for binding in bindings
                                  for dependency, _ in binding.dependencies)
                except (KeyError, TypeError, ValueError) as error:
                    raise ContractError(f"Invalid Student edition bindings: {error}") from error
                if foreign:
                    raise ContractError("Campus routing requires a self-contained Student edition")
                artifact = selected.catalog.artifact_ref(ids[0])
                if artifact.output != "leaf":
                    raise ContractError("Campus Student routing requires the analytical leaf processing output")
                refs = _student_attachments(selected.catalog, artifact)
                if not refs:
                    raise ContractError("Campus routing requires an admitted Student report ledger")
                reports, cohort = selected._student_report_ledger(artifact, refs)
                if cohort is not None:
                    raise ContractError("Campus routing requires a campus Student report ledger")
                for report in reports:
                    if report.identifier in routes:
                        raise ContractError(f"Multiple Student editions contain campus {report.identifier}")
                    routes[report.identifier] = key
            if reuse_catalog:
                pinned = reopen()
                if (pinned.path, pinned.cache) != (child.path, child.cache):
                    raise ContractError("Campus Student manifest location changed during routing")
        return TPRSStudentCampusIndex(self.manifest_sha256, edition, routes)

    def _observation_year_options(
        self, dataset: str, fields: tuple[str, ...], scope: str, edition: EditionKey | None,
        trace_metadata: bool = False, *, cleanup_on_error: bool = False,
    ) -> Iterator[tuple[DataRelease, EditionKey, dict[str, int]]]:
        _validate_observation_selection(dataset, fields, scope, edition)

        def sources():
            if self._v3:
                yield self, (
                    EditionKey.from_dict({name: value for name, value in row.items() if name != "edition_id"})
                    for row in self.catalog.editions(dataset=dataset, scope=scope, include_metadata=False)
                )
                return
            for ref in self.native_sources:
                keys = [key for key in ref.editions if key.dataset == dataset and key.scope == scope
                        and (edition is None or key == edition)]
                if keys:
                    child = self._open_attached_source(ref)
                    if trace_metadata and getattr(child.catalog, "_v4", False):
                        child._metadata_trace = set()
                    yield child, keys

        for child, keys in sources():
            complete = False
            try:
                for key in keys:
                    if edition is not None and key != edition:
                        continue
                    resolved = child.catalog._observation_fields(key, fields)
                    periods = child.catalog._field_periods(key, tuple(resolved.values()))
                    yield child, key, {
                        field: period.end_year
                        for field, canonical in resolved.items()
                        if (period := periods[canonical]).kind == "school_year" and period.end_year is not None
                    }
                complete = True
            finally:
                if cleanup_on_error and not complete and child is not self:
                    child.catalog._clear_edition_caches()
                    child._column_schema_data.clear()

    @staticmethod
    def _years_by_field(
        fields: tuple[str, ...], options: Iterable[tuple[DataRelease, EditionKey, dict[str, int]]],
    ) -> dict[str, tuple[int, ...]]:
        years: dict[str, set[int]] = {}
        for _, _, periods in options:
            for field, year in periods.items():
                years.setdefault(field, set()).add(year)
        return {field: tuple(sorted(years.get(field, ()))) for field in fields}

    def observation_years(self, dataset: str, *fields: str, scope: str,
                          edition: EditionKey | None = None) -> dict[str, tuple[int, ...]]:
        """List exact measurement years per field from release metadata without opening data leaves."""
        return self._years_by_field(fields, self._observation_year_options(dataset, fields, scope, edition))

    def observations(self, dataset: str, *fields: str, school_year: int | str | None = None,
                     scope: str, edition: EditionKey | None = None) -> SourceTable:
        """Plan one native table by exact or latest shared measurement school year."""
        school_year = _parse_school_year(school_year)
        options = list(self._observation_year_options(dataset, fields, scope, edition))
        return self._select_observation_view(fields, scope, school_year, options)

    def _select_observation_view(
        self, fields: tuple[str, ...], scope: str, school_year: int | None,
        options: Sequence[tuple[DataRelease, EditionKey, dict[str, int]]],
    ) -> SourceTable:
        school_year, matches = self._observation_matches(fields, scope, school_year, options)
        if len(matches) > 1:
            choices = [key.to_dict() for _, key in sorted(matches, key=lambda match: match[1].identity)]
            raise ContractError(f"Multiple editions match school year {school_year} and {scope}. Select edition: {choices}")
        child, key = matches[0]
        return self._observation_view(fields, school_year, child, key)

    def _observation_matches(
        self, fields: tuple[str, ...], scope: str, school_year: int | None,
        options: Sequence[tuple[DataRelease, EditionKey, dict[str, int]]],
    ) -> tuple[int, list[tuple[DataRelease, EditionKey]]]:
        available = self._years_by_field(fields, options)
        if any(not years for years in available.values()) and options:
            from .selectors import _field_suggestions

            names = {name for child, key, _ in options for name in child.catalog._edition_field_names(key)}
            folded = {name.casefold() for name in names}
            unknown = {field: _field_suggestions(field, names) for field, years in available.items()
                       if not years and field.casefold() not in folded}
            if unknown:
                raise ContractError(
                    f"Unknown source field for {scope}. Did you mean: {unknown}? "
                    "See catalog.variables() for exact names."
                )
            unsupported = {
                field: sorted({period.kind for child, key, _ in options
                               for name in child.catalog._observation_fields(key, (field,)).values()
                               for period in child.catalog._field_periods(key, (name,)).values()
                               if period.kind not in {"school_year", "unknown"}})
                for field, years in available.items() if not years
            }
            if any(unsupported.values()):
                raise ContractError(
                    f"School-year selection does not support these measurement period kinds: {unsupported}. "
                    "Do not substitute the publisher edition for the measurement year. "
                    "Use release.for_entity(entity, edition=publisher_edition).dataset(exact_key) "
                    "with an exact EditionKey from datasets() for these sources."
                )
        if school_year is None:
            latest = {years[-1] for years in available.values() if years}
            if len(latest) != 1 or any(not years for years in available.values()):
                raise ContractError(f"Fields do not share a latest school year for {scope}. Available years: {available}")
            school_year = latest.pop()

        matches = [(child, key) for child, key, years in options
                   if all(years.get(field) == school_year for field in fields)]
        if not matches:
            raise ContractError(f"Fields are unavailable together for school year {school_year} and {scope}. "
                                f"Available years: {available}")
        return school_year, matches

    def _observation_view(
        self, fields: tuple[str, ...], school_year: int, child: DataRelease, key: EditionKey,
    ) -> SourceTable:
        from .observations import _ObservationModel, _ObservationRequest
        from .source_views import SourceTable

        period = DataPeriod("school_year", school_year - 1, school_year)
        canonical_fields = tuple(child.catalog._observation_fields(key, fields).values())
        plan = _ObservationModel(self.catalog, [child]).plan(
            _ObservationRequest(key, field, period) for field in canonical_fields
        )
        if len(plan.projections) != 1:
            raise ContractError("Observation view requires fields from one native table")
        return SourceTable(child, key, _fields=canonical_fields, _period=period,
                           _entity_build=None if self._v3 else (self.build_id, self.manifest_sha256))

    def _entity_observations(
        self, dataset: str, fields: tuple[str, ...], *, school_year: int | None, scope: str,
        edition: EditionKey | None, identifiers: tuple[str, ...],
        _options: Sequence[tuple[DataRelease, EditionKey, dict[str, int]]] | None = None,
    ) -> SourceTable | PartitionedSourceTable:
        from .tprs_statewide_intake import DATASET
        from .tprs_partitions import STUDENT_DERIVED_ROUTES

        route_campuses = dataset == DATASET and scope == "campus" and edition is None and bool(identifiers)
        derived_route = STUDENT_DERIVED_ROUTES.get(dataset)
        route_derived = derived_route is not None and scope == "campus" and edition is None and bool(identifiers)
        memoize = (_options is None and (route_campuses or route_derived) and not self._v3
                   and bool(getattr(os, "O_NOFOLLOW", 0))
                   and 0 < len(fields) <= 32 and all(isinstance(name, str) and len(name) <= 256 for name in fields))
        request = (fields, school_year)
        memo_name = derived_route.memo_attribute if route_derived and derived_route else "_campus_observation_plan"
        if memoize:
            memo: _CampusObservationPlan | None = getattr(self, memo_name, None)
            if memo is not None and memo.request == request:
                child = self._open_attached_source(memo.source)
                route_child = (self._open_attached_source(memo.route_source)
                               if memo.route_source is not None else None)
                if memo.matches_files(child, route_child):
                    if route_derived:
                        returned = False
                        try:
                            result = self._routed_student_campuses(fields, memo.year, child, memo.keys, memo.route.index,
                                                                   identifiers, dataset=dataset)
                            returned = True
                            return result
                        finally:
                            if not returned:
                                child.catalog._clear_edition_caches()
                                child._column_schema_data.clear()
                            if route_child is not None:
                                route_child.catalog._clear_edition_caches()
                                route_child._column_schema_data.clear()
                    return self._routed_student_campuses(fields, memo.year, child, memo.keys, memo.route.index,
                                                         identifiers)
                self.__dict__.pop(memo_name, None)
        selected_options = (_options if _options is not None else
                            self._observation_year_options(dataset, fields, scope, edition, memoize, cleanup_on_error=True)
                            if route_derived else
                            self._observation_year_options(dataset, fields, scope, edition, True) if memoize else
                            self._observation_year_options(dataset, fields, scope, edition))
        options = []
        try:
            for option in selected_options:
                options.append(option)
        except BaseException:
            if route_derived:
                for source in {source for source, _, _ in options if source is not self}:
                    source.catalog._clear_edition_caches()
                    source._column_schema_data.clear()
            raise
        if route_derived:
            return self._derived_student_campus_observations(dataset, fields, school_year, options, identifiers,
                                                             memoize=memoize)
        if route_campuses:
            year, matches = self._observation_matches(fields, scope, school_year, options)
            child, first = matches[0]
            identity = (child.manifest_sha256, first.edition)
            if getattr(child.catalog, "_v4", False) and all(
                (source.manifest_sha256, key.edition) == identity for source, key in matches
            ):
                reuse_catalog = memoize and child is not self and child._metadata_trace is not None
                route = self._automatic_student_campus_index(child, first.edition, reuse_catalog=reuse_catalog)
                if route is None:
                    return self._select_observation_view(fields, scope, year, options)._for_entity_ids(identifiers)
                matching_keys = frozenset(key for _, key in matches)
                trace = getattr(child, "_metadata_trace", None)
                if (memoize and route.files and trace and len(trace) <= 256 and len(options) <= 64
                        and all(len(str(path)) <= 4096 for path, _ in trace)
                        and all(source is child for source, _, _ in options)):
                    ref, = (ref for ref in self.native_sources if ref.manifest_sha256 == child.manifest_sha256)
                    memo = _CampusObservationPlan(request, year, ref, matching_keys, route, tuple(trace))
                    selected = self._open_attached_source(ref)
                    if not route.matches_files(selected):
                        route = self._automatic_student_campus_index(child, first.edition, reuse_catalog=reuse_catalog)
                        if route is None:
                            return self._select_observation_view(fields, scope, year, options)._for_entity_ids(identifiers)
                    elif _matches_metadata_files(memo.files):
                        # Keep returned views independent of catalogs used only for discovery.
                        result = self._routed_student_campuses(fields, year, selected, matching_keys, route.index, identifiers)
                        self._campus_observation_plan = memo
                        return result
                return self._routed_student_campuses(fields, year, child, matching_keys, route.index, identifiers)
        return self._select_observation_view(fields, scope, school_year, options)._for_entity_ids(identifiers)

    def _derived_student_campus_observations(
        self, dataset: str, fields: tuple[str, ...], school_year: int | None,
        options: Sequence[tuple[DataRelease, EditionKey, dict[str, int]]], identifiers: tuple[str, ...], *,
        memoize: bool,
    ) -> SourceTable | PartitionedSourceTable:
        from .tprs_statewide_intake import DATASET
        from .tprs_partitions import STUDENT_DERIVED_ROUTES

        route_definition = STUDENT_DERIVED_ROUTES[dataset]
        request = (fields, school_year)
        selected, student_child = None, None
        returned = False
        try:
            year, matches = self._observation_matches(fields, "campus", school_year, options)
            child, first = matches[0]
            if not all((source.manifest_sha256, key.edition) == (child.manifest_sha256, first.edition)
                       for source, key in matches):
                view = self._select_observation_view(fields, "campus", year, options)
                selected = view.release
                result = view._for_entity_ids(identifiers)
                returned = True
                return result
            route, route_source = None, None
            refs = [ref for ref in self.native_sources if any(
                (key.dataset, key.scope, key.edition) == (DATASET, "campus", first.edition) for key in ref.editions)]
            if memoize and len(refs) == 1:
                route_source = refs[0]
                student_child = self._open_attached_source(route_source)
                route = self._automatic_student_campus_index(student_child, first.edition,
                    reuse_catalog=bool(getattr(student_child.catalog, "_v4", False)))
                if route is not None and not route.files:
                    # A declined admission can represent a failed final guard,
                    # not only an unavailable memo. Discard its index and build
                    # the canonical Student route afresh, once, below.
                    route = None
            index = route.index if route is not None else self.tprs_student_campus_index(edition=first.edition)
            matching_keys = frozenset(key for _, key in matches)
            derived_refs = [ref for ref in self.native_sources if ref.manifest_sha256 == child.manifest_sha256]
            selected = (self._open_attached_source(derived_refs[0])
                        if len(derived_refs) == 1 else child)
            trace = getattr(child, "_metadata_trace", None)
            candidate = None
            if (memoize and route is not None and route.files and route_source is not None
                    and len(derived_refs) == 1 and trace and len(trace) <= 256 and len(options) <= 64
                    and all(len(str(path)) <= 4096 for path, _ in trace)
                    and all(source is child for source, _, _ in options)):
                candidate = _CampusObservationPlan(request, year, derived_refs[0], matching_keys, route, tuple(trace),
                                                   route_source=route_source, location=(child.path, child.cache))
                if not candidate.matches_files(selected, student_child):
                    self.__dict__.pop(route_definition.memo_attribute, None)
                    raise ContractError(f"{route_definition.topic} metadata changed during planning; "
                                        "retry with verified source artifacts")
            result = self._routed_student_campuses(fields, year, selected, matching_keys, index,
                                                   identifiers, dataset=dataset)
            if candidate is not None:
                setattr(self, route_definition.memo_attribute, candidate)
            returned = True
            return result
        finally:
            discovery = {source for source, _, _ in options if source is not self and source is not selected}
            if student_child is not None:
                discovery.add(student_child)
            if selected is not None and selected is not self and not returned:
                discovery.add(selected)
            for source in discovery:
                source.catalog._clear_edition_caches()
                source._column_schema_data.clear()

    def _routed_student_campuses(
        self, fields: tuple[str, ...], year: int, child: DataRelease, matching_keys: frozenset[EditionKey],
        index: TPRSStudentCampusIndex, identifiers: tuple[str, ...], *, dataset: str | None = None,
    ) -> SourceTable | PartitionedSourceTable:
        from .source_views import PartitionedSourceTable
        from .tprs_partitions import STUDENT_DERIVED_ROUTES, derived_campus_edition

        groups: dict[EditionKey, list[str]] = {}
        missing, unavailable = [], []
        for identifier in identifiers:
            key = index.edition_for(identifier)
            if key is None:
                missing.append(identifier)
            else:
                if dataset is not None:
                    key = derived_campus_edition(key, dataset)
                if key not in matching_keys:
                    unavailable.append(identifier)
                else:
                    groups.setdefault(key, []).append(identifier)
        if missing or unavailable:
            topic = STUDENT_DERIVED_ROUTES[dataset].topic if dataset is not None else "Student Information"
            raise ContractError(
                f"Campus {topic} is incomplete for school year {year} "
                f"in report edition {index.edition}. "
                f"No report for {len(missing)} campus IDs: {missing[:5]}. "
                f"Selected fields unavailable for {len(unavailable)} campus IDs: {unavailable[:5]}."
            )
        parts = tuple(self._observation_view(fields, year, child, key)._for_entity_ids(tuple(ids))
                      for key, ids in groups.items())
        return parts[0] if len(parts) == 1 else PartitionedSourceTable(parts)

    def _automatic_student_campus_index(
        self, child: DataRelease, edition: str, *, reuse_catalog: bool = False, require_ledger: bool = False,
    ) -> _CampusRouteAdmission | None:
        from .tprs_statewide_intake import DATASET

        identity = (child.manifest_sha256, edition)
        indexes: dict[tuple[str, str], _CampusRouteAdmission] = self.__dict__.setdefault("_campus_observation_routes", {})
        if (cached := indexes.get(identity)) is not None:
            if cached.matches_files(child):
                return cached
            indexes.pop(identity, None)
        if not require_ledger:
            catalog = child.catalog
            keys = {key.identity for key in catalog._edition_keys.values()
                    if (key.dataset, key.scope, key.edition) == (DATASET, "campus", edition)}
            artifacts = [catalog.artifact_ref(identifier) for identifier, key in catalog._artifact_routes.items() if key in keys]
            roster_backed = [_student_attachments(catalog, artifact) for artifact in artifacts]
            if not all(roster_backed) or len(artifacts) != len(keys):
                return None
        trace: set[_MetadataStamp] | None = set() if getattr(os, "O_NOFOLLOW", 0) else None
        if reuse_catalog:
            discovery_trace = child._metadata_trace
            discovery_buffers = child._column_schema_data.copy()
            child._metadata_trace = trace
            try:
                index = child._build_student_campus_index(edition, trace, reuse_catalog=True)
            finally:
                child._metadata_trace = discovery_trace
                child._column_schema_data = discovery_buffers
        else:
            index = child._build_student_campus_index(edition, trace)
        files = tuple(trace) if trace and len(trace) <= 256 and all(len(str(path)) <= 4096 for path, _ in trace) else ()
        admission = _CampusRouteAdmission(index, (child.path, child.cache), files)
        if admission.matches_files(child):
            indexes[identity] = admission
            return admission
        return _CampusRouteAdmission(index, admission.location, ())

    @overload
    def series(
        self, dataset: str, *fields: str, scope: str, years: Sequence[int | str],
        ids: Sequence[int | str] | None = None, editions: Mapping[int | str, EditionKey] | None = None,
        names: Sequence[str] | None = None, entity_release: DataRelease | None = None,
    ) -> ObservationSeries: ...

    @overload
    def series(
        self, dataset: Mapping[str, Sequence[str]], *, scope: str,
        years: Sequence[int | str] | Mapping[str, Sequence[int | str]],
        ids: Sequence[int | str] | None = None, editions: Mapping[str, Mapping[int | str, EditionKey]] | None = None,
        names: Sequence[str] | None = None, entity_release: DataRelease | None = None,
    ) -> ObservationSeriesCollection: ...

    def series(
        self, dataset: str | Mapping[str, Sequence[str]], *fields: str, scope: str,
        years: Sequence[int | str] | Mapping[str, Sequence[int | str]],
        ids: Sequence[int | str] | None = None,
        editions: Mapping[int | str, EditionKey] | Mapping[str, Mapping[int | str, EditionKey]] | None = None,
        names: Sequence[str] | None = None, entity_release: DataRelease | None = None,
    ) -> ObservationSeries | ObservationSeriesCollection:
        """Plan fields for explicit school years, optionally across several named datasets."""
        from .source_series import ObservationSeries, ObservationSeriesCollection

        if editions is not None and not isinstance(editions, Mapping):
            raise TypeError("editions must map requested school years to EditionKey objects.")
        if isinstance(dataset, Mapping):
            if fields or not dataset:
                raise ValueError("Pass a nonempty mapping from dataset names to field sequences without positional fields.")
            if isinstance(years, Mapping) and years.keys() != dataset.keys():
                raise ValueError("Pass a school-year sequence for every selected dataset.")
            if editions is not None and (not set(editions) <= set(dataset) or
                                         any(not isinstance(value, Mapping) for value in editions.values())):
                raise ValueError("For multiple datasets, pass edition pins keyed by the selected dataset names.")
            views: dict[str, ObservationSeries] = {}
            named_selection: ObservationSeries | None = None
            for name, selected in dataset.items():
                if isinstance(selected, (str, bytes)) or not isinstance(selected, Sequence) or not selected:
                    raise ValueError(f"Select a nonempty sequence of field names for {name!r}.")
                selected_editions = editions.get(name) if editions is not None else None
                view = ObservationSeries._plan(
                    self, name, tuple(selected), scope=scope, years=years[name] if isinstance(years, Mapping) else years,
                    ids=named_selection.ids if named_selection else ids,
                    editions=selected_editions if isinstance(selected_editions, Mapping) else None,
                    names=None if named_selection else names, entity_release=None if named_selection else entity_release,
                )
                if named_selection is not None:
                    view = replace(view, _registry=named_selection._registry)
                elif names is not None:
                    named_selection = view
                views[name] = view
            return ObservationSeriesCollection(views)

        if editions is not None and any(not isinstance(value, EditionKey) for value in editions.values()):
            raise ValueError("For one dataset, pass EditionKey pins keyed by school year.")
        if isinstance(years, Mapping):
            raise ValueError("For one dataset, pass a sequence of school years, such as [23, 24, 25].")
        pins = None if editions is None else {year: key for year, key in editions.items() if isinstance(key, EditionKey)}
        return ObservationSeries._plan(self, dataset, fields, scope=scope, years=years, ids=ids, editions=pins,
                                       names=names, entity_release=entity_release)

    def district_transfer_totals(
        self, *, years: Sequence[int | str], ids: Sequence[int | str] | None = None,
        direction: Literal["out", "in"] = "out",
    ) -> ObservationSeries:
        """Plan published district totals with the exact raw count, status and citation."""
        from .transfer_sources import publisher_total_query

        predicate, parameters = publisher_total_query(direction)
        return self.series("district_transfer_reports", "student_transfer_count", scope="district",
                           years=years, ids=ids).query(predicate, params=parameters, record=True)

    def to_csv(self, edition: EditionKey, path_or_buf: str | Path | BinaryIO, *,
               restore_original_headers: bool = False) -> None:
        """Stream one native table to a CSV path or writable binary stream."""
        from .source_views import prepare_export, write_csv

        table = prepare_export(self._native_edition_release(edition), edition,
                               restore_original_headers=restore_original_headers)
        write_csv(table, path_or_buf)

    def provenance(self, edition: EditionKey, *, restore_original_headers: bool = False) -> ExportProvenance:
        """Describe the direct table export without opening the data leaf."""
        from .source_views import _plan_export

        release = self._native_edition_release(edition)
        selection = _plan_export(release, edition, restore_original_headers=restore_original_headers,
                                 selected_fields=None, include_support=False, period=None)
        return selection.provenance(release, period=None, entity_build=None, entity_ids=None, opaque_filter=False)

    def to_excel(self, edition: EditionKey, path_or_buf: str | Path | BinaryIO, *,
                 restore_original_headers: bool = False) -> None:
        """Stream one native table to an XLSX path or writable binary stream."""
        from .source_views import prepare_export, write_excel

        table = prepare_export(self._native_edition_release(edition), edition,
                               restore_original_headers=restore_original_headers)
        write_excel(table, path_or_buf)

    def to_df(self, edition: EditionKey, *, restore_original_headers: bool = False):
        """Materialize one native table as a pandas DataFrame."""
        from .source_views import prepare_export

        return prepare_export(self._native_edition_release(edition), edition,
                              restore_original_headers=restore_original_headers).to_df()


@lru_cache(maxsize=4)
def _load_release(source: str, local_manifest: _LocalManifest | None, expected_sha256: str | None = None,
                  offline: bool = False) -> DataRelease:
    return DataRelease(source, expected_sha256=expected_sha256, offline=offline, _local_manifest=local_manifest)


def release_offline() -> bool:
    """Return the scoped or configured offline policy without opening a manifest."""
    active = _ACTIVE_RELEASE.get()
    if active is not None:
        return active.offline
    value = os.environ.get("TEADATA_RELEASE_OFFLINE", "0")
    if value not in {"0", "1"}:
        raise ContractError("TEADATA_RELEASE_OFFLINE must be 0 or 1")
    return value == "1"


def _packaged_default_release() -> tuple[str, str]:
    """Read the small immutable default pin; never guess or select old data."""
    import re
    from urllib.parse import urlsplit

    resource = Path(__file__).with_name("default_release.json")
    try:
        with resource.open("rb") as stream:
            raw = stream.read(65_537)
        if len(raw) > 65_536:
            raise ValueError("Selector exceeds 64 KiB")
        def unique_object(pairs):
            value = {}
            for key, item in pairs:
                if key in value:
                    raise ValueError("Duplicate selector key")
                value[key] = item
            return value
        value = json.loads(raw, object_pairs_hook=unique_object)
        if (not isinstance(value, dict) or set(value) != {"schema_version", "url", "sha256"}
                or type(value["schema_version"]) is not int or value["schema_version"] != 1):
            raise ValueError("Expected schema_version 1, url and sha256")
        url, digest = value["url"], value["sha256"]
        validate_http_url(url)
        if not isinstance(url, str) or any(ord(character) <= 32 or ord(character) == 127 for character in url):
            raise ValueError("Default manifest URLs cannot contain spaces or controls")
        parsed = urlsplit(url)
        if (parsed.scheme != "https" or parsed.netloc != "github.com" or parsed.query or parsed.fragment
                or not re.fullmatch(r"/adpena/teadata/releases/download/v[0-9]+\.[0-9]+\.[0-9]+/release\.json", parsed.path)):
            raise ValueError("Expected a versioned TEA Data release manifest URL")
        if not isinstance(digest, str) or re.fullmatch("[0-9a-f]{64}", digest) is None:
            raise ValueError("Expected a finalized lowercase SHA-256 pin")
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise ContractError(
            "The packaged default release selector is missing, malformed or unfinalized. "
            "Select an explicit retained manifest with TEADATA_RELEASE or using_release()."
        ) from error
    return url, digest


def current_release() -> DataRelease:
    active = _ACTIVE_RELEASE.get()
    if active is not None:
        return active
    source = os.environ.get("TEADATA_RELEASE") or os.environ.get("TEADATA_RELEASE_URL")
    expected_sha256 = os.environ.get("TEADATA_RELEASE_SHA256")
    if not source:
        source, packaged_sha256 = _packaged_default_release()
        if expected_sha256 is not None and expected_sha256 != packaged_sha256:
            raise ContractError("TEADATA_RELEASE_SHA256 conflicts with the packaged default release pin. "
                                "Select TEADATA_RELEASE explicitly for another release.")
        expected_sha256 = packaged_sha256
    offline = release_offline()
    local_manifest = None
    if "://" not in source:
        configured_path = Path(source).expanduser()
        if os.name == "nt" and sys.version_info < (3, 12):
            # Python 3.11 on Windows also reports creation time from fstat.
            configured_path.stat()
            return DataRelease(source, expected_sha256=expected_sha256, offline=offline)
        path = configured_path.resolve(strict=True)
        local_manifest = path, _local_manifest_stamp(configured_path)
    return _load_release(source, local_manifest, expected_sha256, offline)


@contextmanager
def using_release(release: DataRelease | None = None):
    """Pin a request or cache refresh to one release, even during activation."""
    token = _ACTIVE_RELEASE.set(release or current_release())
    try:
        yield _ACTIVE_RELEASE.get()
    finally:
        _ACTIVE_RELEASE.reset(token)


def snapshot_build_id(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        compressed = stream.read(2) == b"\x1f\x8b"
    opener = gzip.open if compressed else open
    with opener(path, "rb") as stream:
        header = stream.readline(100)
    if not header.startswith(SNAPSHOT_MAGIC) or len(header) != len(SNAPSHOT_MAGIC) + 65:
        raise ContractError("Legacy snapshot requires a rebuild from source")
    return header[len(SNAPSHOT_MAGIC) : -1].decode("ascii")


def _install_candidate(stage: Path, output: Path) -> None:
    """Reserve the candidate name and expose its verified manifest last."""
    output.mkdir(mode=0o700)
    moved = []
    try:
        for entry in sorted(stage.iterdir(), key=lambda item: item.name == "release.json"):
            destination = output / entry.name
            entry.rename(destination)
            moved.append((destination, entry))
    except BaseException:
        for destination, entry in reversed(moved):
            destination.rename(entry)
        output.rmdir()
        raise


def publish_release(
    directory: Path,
    catalog: DatasetCatalog,
    artifacts: dict[str, Path] | None = None,
    *,
    processing: dict | None = None,
    schema_version: int | None = None,
) -> Path:
    """Activate only a complete validated bundle; keep the previous pointer on failure."""
    if type(schema_version) is int and schema_version in (3, 4):
        if artifacts is not None or processing is not None or catalog.to_dict().get("schema_version") != schema_version:
            raise ContractError("Edition publication uses only its catalog artifact registry with a matching schema version")
        document = {"schema_version": schema_version, "catalog": catalog.to_dict()}
        if len(canonical_json(document).encode()) + 1 > 4 * 1024 * 1024:
            raise ContractError("Release manifest is too large")
        if (directory / "release.json").exists() or (directory / "release.json").is_symlink():
            raise FileExistsError("Schema3 candidate root already exists")
        resources, _ = _schema_publication_destinations(catalog)
        catalog.verify_metadata()
        admitted = []
        for descriptor in resources:
            destination = directory / descriptor.location
            if isinstance(descriptor, EditionMetadataRef):
                identifier = next(row["edition_id"] for row in catalog.editions(include_metadata=False)
                                  if catalog.to_dict()["editions"][row["edition_id"]]["metadata"] == descriptor.to_dict())
                raw = catalog.edition_metadata_bytes(identifier)
            else:
                raw = catalog.column_schema_bytes(descriptor.sha256)
            try:
                destination.stat(follow_symlinks=False)
            except FileNotFoundError:
                present = False
            else:
                _capture_column_schema(destination, descriptor)
                present = True
            admitted.append((destination, raw, present))
        directory.mkdir(parents=True, exist_ok=True)
        for destination, raw, present in admitted:
            if not present:
                resource_temporary = None
                try:
                    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
                        resource_temporary = Path(stream.name)
                        stream.write(raw)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.link(resource_temporary, destination)
                finally:
                    if resource_temporary is not None:
                        resource_temporary.unlink(missing_ok=True)
    elif schema_version is not None:
        raise ContractError("Select explicit schema3/schema4 or the unchanged legacy publisher")
    elif catalog.to_dict().get("schema_version") != 2:
        raise ContractError("Legacy release publication requires a schema2 catalog")
    elif artifacts is None or processing is None or set(artifacts) not in (ROLES, ANALYTICAL_RELEASE_ROLES):
        raise ContractError("Cannot publish an incomplete release")
    else:
        directory.mkdir(parents=True, exist_ok=True)
        names = {}
        for role, source in artifacts.items():
            suffix = ".parquet" if role in ANALYTICAL_ROLES else ".pkl.gz" if role == "snapshot" else ".sqlite"
            name = f"{role}_{catalog.build_id}{suffix}"
            destination = directory / name
            if (
                role in ROLES - {"snapshot"}
                and read_sqlite_catalog(source, immutable=True).build_id != catalog.build_id
            ):
                raise ContractError(f"Cannot publish mixed data builds: {role}")
            if role in ANALYTICAL_ROLES:
                validate_artifact(source, catalog, role, entities_sha256=file_identity(artifacts["entities"])["sha256"])
            identity = file_identity(source)
            if destination.exists():
                if file_identity(destination)["sha256"] != identity["sha256"]:
                    raise ContractError(
                        "A build identity already has different artifact bytes"
                    )
            else:
                # Same-filesystem staging makes activation atomic and avoids partial downloads.
                os.link(source, destination)
            names[role] = {**identity, "filename": name}
        document = {
            "schema_version": 2 if set(artifacts) == ANALYTICAL_RELEASE_ROLES else 1,
            "catalog": catalog.to_dict(),
            "artifacts": names,
            "processing": processing,
        }
    with tempfile.NamedTemporaryFile(dir=directory, mode="w", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(canonical_json(document) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        DataRelease(temporary, offline=True).verify()
        if schema_version in (3, 4):
            os.link(temporary, directory / "release.json")
        else:
            os.replace(temporary, directory / "release.json")
    finally:
        temporary.unlink(missing_ok=True)
    return directory / "release.json"
