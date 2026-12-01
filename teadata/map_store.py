from contextlib import closing
import gzip
from hashlib import sha256
import json
import logging
import sqlite3
from pathlib import Path
from typing import Any, Iterable, Literal, Optional, Tuple
from zlib import error as ZlibError

from ._sqlite import readonly_connection
from .manifest import ContractError, read_sqlite_catalog, read_sqlite_catalog_connection
from .release import current_release
from .teadata_config import canonical_district_number
from .identifiers import normalize_campus_lookup_key

_GZIP_MAGIC = b"\x1f\x8b"
_CAMPUS_TABLES = ("campus_profile", "campus_profile_compact", "campus_boundary")
_COMPACT_QUERY = """
    SELECT campus.payload, campus.district_boundary, boundary.payload
    FROM campus_profile_compact AS campus
    LEFT JOIN campus_boundary AS boundary ON campus.district_boundary = boundary.digest
    WHERE campus.lookup_key = ?
"""

logger = logging.getLogger(__name__)


def map_store_path_for_snapshot(snapshot_path: Path) -> Path:
    base = snapshot_path.name.removeprefix("repo_").removesuffix(".gz").removesuffix(".pkl")
    return snapshot_path.with_name(f"map_payloads_{base}.sqlite")


def _map_path(explicit: str | Path | None) -> Path:
    if explicit is None:
        # DataRelease owns main-file checksum/catalog validation and its stat cache.
        return current_release().artifact("maps")
    return Path(explicit)


def discover_map_store(explicit: str | Path | None = None) -> Path:
    path = _map_path(explicit)
    if explicit is not None:
        read_sqlite_catalog(path)
    with closing(readonly_connection(path, immutable=explicit is None)) as connection:
        _campus_layout(connection)
    return path


def _campus_layout(connection: sqlite3.Connection) -> Literal["inline", "compact"]:
    inline = {row[1] for row in connection.execute("PRAGMA table_info(campus_profile)")}
    tables = dict(connection.execute(
        "SELECT lower(name), type FROM sqlite_master WHERE lower(name) IN (?, ?, ?)", _CAMPUS_TABLES,
    ))
    if tables == {"campus_profile": "table"}:
        if {"lookup_key", "payload"} <= inline:
            return "inline"
        raise ContractError("Legacy map campus identity schema requires a source-bound rebuild")
    if tables == {"campus_profile_compact": "table", "campus_boundary": "table"}:
        campus = {(row[1], row[2], row[3], row[5], row[6])
                  for row in connection.execute("PRAGMA table_xinfo(campus_profile_compact)")}
        boundary = {(row[1], row[2], row[3], row[5], row[6])
                    for row in connection.execute("PRAGMA table_xinfo(campus_boundary)")}
        edge = [tuple(row[2:5]) for row in connection.execute("PRAGMA foreign_key_list(campus_profile_compact)")]
        if (
            campus == {("lookup_key", "TEXT", 1, 1, 0), ("payload", "BLOB", 1, 0, 0), ("district_boundary", "BLOB", 0, 0, 0)}
            and boundary == {("digest", "BLOB", 1, 1, 0), ("payload", "BLOB", 1, 0, 0)}
            and edge == [("campus_boundary", "district_boundary", "digest")]
        ):
            return "compact"
    raise ContractError("Campus map schema is incomplete or ambiguous and requires a source-bound rebuild")


def _json_bytes(payload: dict) -> bytes:
    return json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8")


def encode_map_payload(payload: dict) -> bytes:
    return gzip.compress(_json_bytes(payload), compresslevel=6, mtime=0)


def write_compact_campus_maps(
    connection: sqlite3.Connection, rows: Iterable[tuple[str, dict]],
) -> None:
    """Write each campus once and share exact canonical district boundary bytes."""
    connection.execute("""
        CREATE TABLE campus_boundary (
            digest BLOB PRIMARY KEY NOT NULL, payload BLOB NOT NULL
        ) WITHOUT ROWID
    """)
    connection.execute("""
        CREATE TABLE campus_profile_compact (
            lookup_key TEXT PRIMARY KEY NOT NULL, payload BLOB NOT NULL,
            district_boundary BLOB REFERENCES campus_boundary(digest)
        ) WITHOUT ROWID
    """)
    seen: set[bytes] = set()
    for lookup_key, original in rows:
        boundary = original.get("districtBoundary")
        digest = None
        payload = original
        if isinstance(boundary, dict) and boundary:
            raw = _json_bytes(boundary)
            digest = sha256(raw).digest()
            if digest not in seen:
                connection.execute("INSERT INTO campus_boundary VALUES (?, ?)",
                                   (digest, gzip.compress(raw, compresslevel=6, mtime=0)))
                seen.add(digest)
            payload = {**original, "districtBoundary": None}
        connection.execute("INSERT INTO campus_profile_compact VALUES (?, ?, ?)",
                           (lookup_key, encode_map_payload(payload), digest))
    if connection.execute("PRAGMA foreign_key_check(campus_profile_compact)").fetchone():
        raise ContractError("A compact campus map references a missing district boundary")


def _district_lookup_keys(district_number: Optional[str]) -> Iterable[str]:
    if not district_number:
        return ()
    keys = []
    canonical = canonical_district_number(district_number)
    if canonical:
        keys.append(canonical)
    raw = str(district_number).strip()
    if raw and raw not in keys:
        keys.append(raw)
    if raw.startswith("'") and len(raw) > 1:
        digits = raw[1:]
        if digits not in keys:
            keys.append(digits)
        if digits.isdigit():
            normalized = str(int(digits))
            if normalized not in keys:
                keys.append(normalized)
    return keys




def _decode_payload(payload: Any) -> Optional[dict]:
    if payload is None:
        return None
    if isinstance(payload, memoryview):
        payload = payload.tobytes()
    if isinstance(payload, bytes):
        data = payload
        if data.startswith(_GZIP_MAGIC):
            try:
                data = gzip.decompress(data)
            except Exception:
                return None
        try:
            text = data.decode("utf-8")
        except Exception:
            return None
        # A compressed row's expanded bytes are no longer needed while JSON
        # parsing builds the Python object graph from the decoded text.
        del data
        return json.loads(text) if text else None
    if isinstance(payload, str):
        return json.loads(payload) if payload else None
    return None


def _decode_compact_payload(payload: object, digest: bytes | None = None) -> dict:
    if not isinstance(payload, bytes) or not payload.startswith(_GZIP_MAGIC):
        raise ContractError("Compact campus map or district boundary is missing or invalid")
    try:
        raw = gzip.decompress(payload)
    except (OSError, EOFError, ZlibError) as error:
        raise ContractError("Invalid compact campus map JSON or gzip payload") from error
    if digest is not None and sha256(raw).digest() != digest:
        raise ContractError("Compact campus map district boundary checksum differs")
    try:
        value = json.loads(raw.decode("utf-8"))
    except ValueError as error:
        raise ContractError("Invalid compact campus map JSON or gzip payload") from error
    if not isinstance(value, dict):
        raise ContractError("Compact campus map and district boundary payloads must be JSON objects")
    return value


def load_map_payload_parts(
    district_number: str, *, store_path: str | Path | None = None
) -> Tuple[Optional[dict], Optional[dict]]:
    path = discover_map_store(store_path)
    if not path:
        return None, None

    try:
        with closing(readonly_connection(path, immutable=store_path is None)) as conn:
            for key in _district_lookup_keys(district_number):
                row = conn.execute(
                    "SELECT payload_base, payload_transfers FROM closures_map WHERE district_number = ?",
                    (key,),
                ).fetchone()
                if row:
                    base = _decode_payload(row[0])
                    transfers = _decode_payload(row[1]) or {}
                    return base, transfers
    except Exception:
        logger.exception(
            "map_store.load_map_payload_parts_failed path=%s district_number=%s",
            path,
            district_number,
        )
        return None, None

    return None, None


def load_campus_profile_payload(
    campus_number: str, *, store_path: str | Path | None = None
) -> Optional[dict]:
    key = normalize_campus_lookup_key(campus_number)
    if key is None:
        return None
    path = _map_path(store_path)
    try:
        with closing(readonly_connection(path, immutable=store_path is None)) as conn:
            conn.execute("BEGIN")
            if store_path is not None:
                read_sqlite_catalog_connection(conn)
            if _campus_layout(conn) == "inline":
                row = conn.execute("SELECT payload FROM campus_profile WHERE lookup_key = ?", (key,)).fetchone()
                return _decode_payload(row[0]) if row else None
            row = conn.execute(_COMPACT_QUERY, (key,)).fetchone()
            if row is None:
                return None
            base, digest, boundary_raw = row
            payload = _decode_compact_payload(base)
            if digest is not None:
                if not isinstance(digest, bytes) or len(digest) != 32 or (
                    "districtBoundary" not in payload or payload["districtBoundary"] is not None
                ):
                    raise ContractError("Compact campus map has an invalid district boundary reference")
                payload["districtBoundary"] = _decode_compact_payload(boundary_raw, digest)
            return payload
    except sqlite3.OperationalError as error:
        raise ContractError("Cannot read the campus map schema. A source-bound rebuild may be required") from error
