from __future__ import annotations

from contextlib import closing
import logging
import sqlite3
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ._sqlite import readonly_connection
from .manifest import read_sqlite_catalog
from .release import current_release
from .identifiers import district_lookup_aliases

from shapely import wkb as shapely_wkb

logger = logging.getLogger(__name__)


def boundary_store_path_for_snapshot(snapshot_path: Path) -> Path:
    base = snapshot_path.name.removeprefix("repo_").removesuffix(".gz").removesuffix(".pkl")
    return snapshot_path.with_name(f"boundaries_{base}.sqlite")


def discover_boundary_store(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        path = Path(explicit)
        read_sqlite_catalog(path)
        return path
    return current_release().artifact("boundaries")


def load_boundary(
    district_number: Any,
    *,
    store_path: str | Path | None = None,
) -> Any:
    if shapely_wkb is None:
        return None
    keys = district_lookup_aliases(district_number)
    if not keys:
        return None
    path = discover_boundary_store(store_path)
    if not path:
        return None
    try:
        with closing(readonly_connection(path, immutable=store_path is None)) as conn:
            for key in keys:
                row = conn.execute(
                    "SELECT wkb FROM boundaries WHERE district_number = ?",
                    (key,),
                ).fetchone()
                if row:
                    return shapely_wkb.loads(row[0])
    except Exception:
        logger.exception(
            "boundary_store.load_boundary_failed path=%s district_number=%s",
            path,
            district_number,
        )
        return None
    return None


@dataclass
class BoundaryStore:
    path: Path
    max_cache: int = 16
    _conn: Optional[sqlite3.Connection] = field(default=None, init=False, repr=False)
    _cache: OrderedDict[str, Any] = field(
        default_factory=OrderedDict, init=False, repr=False
    )

    def _connect(self) -> Optional[sqlite3.Connection]:
        if self._conn is not None:
            return self._conn
        if not self.path.exists():
            return None
        uri = self.path.resolve().as_uri() + "?mode=ro"
        self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        return self._conn

    def get(self, district_number: Any) -> Any:
        if shapely_wkb is None:
            return None
        keys = district_lookup_aliases(district_number)
        if not keys:
            return None
        canonical = keys[0]
        cached = self._cache.get(canonical)
        if cached is not None:
            self._cache.move_to_end(canonical)
            return cached
        conn = self._connect()
        if conn is None:
            return None
        for key in keys:
            row = conn.execute(
                "SELECT wkb FROM boundaries WHERE district_number = ?",
                (key,),
            ).fetchone()
            if row is not None:
                geom = shapely_wkb.loads(row[0])
                self._cache[canonical] = geom
                if len(self._cache) > self.max_cache:
                    self._cache.popitem(last=False)
                return geom
        return None

    def close(self) -> None:
        """Release the connection and owned geometries; later reads reopen lazily."""
        try:
            if self._conn is not None:
                self._conn.close()
        except Exception:
            pass
        finally:
            self._conn = None
            self._cache.clear()
