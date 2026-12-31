"""Owned SQLite readers close even when callers retain their connections."""

from contextlib import closing
from decimal import Decimal
from fractions import Fraction
import sqlite3

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

from teadata import boundary_store, map_store
from teadata.manifest import ContractError, write_sqlite_catalog


@pytest.fixture
def stores(tmp_path, catalog):
    maps = tmp_path / "maps #? café.sqlite"
    boundaries = tmp_path / "boundaries #? café.sqlite"
    for path in (maps, boundaries):
        with closing(sqlite3.connect(path)) as connection:
            write_sqlite_catalog(connection, catalog)
            if path == maps:
                connection.execute("CREATE TABLE campus_profile(lookup_key TEXT,payload BLOB)")
                connection.execute("CREATE TABLE closures_map(district_number TEXT,payload_base BLOB,payload_transfers BLOB)")
                connection.execute("INSERT INTO campus_profile VALUES (?,?)", ("123456789", '{"campus":true}'))
                connection.execute("INSERT INTO closures_map VALUES (?,?,?)", ("123456", '{"district":true}', '{"transfers":true}'))
            else:
                connection.execute("CREATE TABLE boundaries(district_number TEXT,wkb BLOB)")
                connection.execute("INSERT INTO boundaries VALUES (?,?)", ("'123456", Point(0, 0).wkb))
            connection.commit()
    return maps, boundaries


@pytest.fixture
def connections(monkeypatch):
    connect = sqlite3.connect
    retained = []

    def tracked(*args, **kwargs):
        connection = connect(*args, **kwargs)
        retained.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, "connect", tracked)
    try:
        yield retained
    finally:
        # Keep regressions hygienic even when an assertion discovers an open reader.
        for connection in retained:
            connection.close()


def assert_closed(connections):
    assert connections
    for connection in connections:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")


def test_compact_campus_map_shares_boundaries_and_preserves_the_response(stores, connections):
    maps, _ = stores
    polygon = {"type": "Polygon", "coordinates": [[[0, 0], [2, 0], [0, 2], [0, 0]]]}
    rows = {
        "123456001": {"districtBoundary": polygon, "origin": {"students": 5}},
        "123456002": {"districtBoundary": polygon, "origin": {"students": 0}},
        "123456003": {"districtBoundary": None, "origin": {}},
        "123456004": {"districtBoundary": {}, "origin": {}},
        "123456005": {"origin": {}},
    }
    with closing(sqlite3.connect(maps)) as conn:
        conn.execute("DROP TABLE campus_profile")
        map_store.write_compact_campus_maps(conn, rows.items())
        assert conn.execute("SELECT count(*) FROM campus_boundary").fetchone() == (1,)
        conn.commit()
    for key, expected in rows.items():
        assert map_store.load_campus_profile_payload(key, store_path=maps) == expected
    assert map_store.load_campus_profile_payload("123456999", store_path=maps) is None
    assert map_store.load_map_payload_parts("123456", store_path=maps) == ({"district": True}, {"transfers": True})
    assert_closed(connections)


def test_legacy_reader_accepts_case_insensitive_table_name(stores):
    maps, _ = stores
    with closing(sqlite3.connect(maps)) as conn:
        conn.executescript("""
            ALTER TABLE campus_profile RENAME TO old_profiles;
            ALTER TABLE old_profiles RENAME TO CAMPUS_PROFILE;
        """)
    assert map_store.load_campus_profile_payload("123456789", store_path=maps) == {"campus": True}


@pytest.mark.parametrize("damage", ["missing_boundary", "wrong_bytes", "both_layouts", "incomplete_layout", "no_foreign_key"])
def test_compact_campus_map_rejects_invalid_disk_state(stores, damage):
    maps, _ = stores
    with closing(sqlite3.connect(maps)) as conn:
        conn.execute("PRAGMA foreign_keys=OFF")
        conn.execute("DROP TABLE campus_profile")
        map_store.write_compact_campus_maps(conn, [
            ("123456789", {"districtBoundary": {"type": "Polygon"}}),
        ])
        if damage == "missing_boundary":
            conn.execute("DELETE FROM campus_boundary")
        elif damage == "wrong_bytes":
            conn.execute("UPDATE campus_boundary SET payload = ?", (map_store.encode_map_payload({"other": True}),))
        elif damage == "both_layouts":
            conn.execute("CREATE TABLE CAMPUS_PROFILE(lookup_key TEXT,payload BLOB)")
        elif damage == "incomplete_layout":
            conn.execute("DROP TABLE campus_boundary")
        else:
            conn.executescript("""
                DROP TABLE campus_profile_compact;
                CREATE TABLE campus_profile_compact (
                    lookup_key TEXT PRIMARY KEY NOT NULL, payload BLOB NOT NULL, district_boundary BLOB
                ) WITHOUT ROWID;
            """)
        conn.commit()
    with pytest.raises(ContractError, match="boundary|schema"):
        map_store.load_campus_profile_payload("123456789", store_path=maps)


@pytest.mark.parametrize("reader", ["campus", "district", "boundary", "boundary_store"])
def test_snapshot_payload_connections_reject_writes(stores, monkeypatch, reader):
    maps, boundaries = stores
    connect = sqlite3.connect

    def readonly_connect(*args, **kwargs):
        connection = connect(*args, **kwargs)
        try:
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                connection.execute("CREATE TABLE unexpected_write(value)")
        except BaseException:
            connection.close()
            raise
        return connection

    monkeypatch.setattr(sqlite3, "connect", readonly_connect)
    if reader == "campus":
        assert map_store.load_campus_profile_payload("123456789", store_path=maps) == {"campus": True}
    elif reader == "district":
        assert map_store.load_map_payload_parts("123456", store_path=maps) == ({"district": True}, {"transfers": True})
    elif reader == "boundary":
        assert boundary_store.load_boundary("123456", store_path=boundaries).equals(Point(0, 0))
    else:
        store = boundary_store.BoundaryStore(boundaries)
        try:
            assert store.get("123456").equals(Point(0, 0))
        finally:
            store.close()


@pytest.mark.parametrize("reader", ["campus", "district", "boundary"])
def test_removed_snapshot_is_not_recreated_after_discovery(stores, monkeypatch, reader):
    maps, boundaries = stores
    module, name, path = (
        (boundary_store, "discover_boundary_store", boundaries)
        if reader == "boundary"
        else (map_store, "_map_path" if reader == "campus" else "discover_map_store", maps)
    )
    discover = getattr(module, name)

    def removed_after_discovery(explicit):
        resolved = discover(explicit)
        resolved.unlink()
        return resolved

    monkeypatch.setattr(module, name, removed_after_discovery)
    if reader == "campus":
        with pytest.raises(ContractError):
            map_store.load_campus_profile_payload("123456789", store_path=path)
    elif reader == "district":
        assert map_store.load_map_payload_parts("123456", store_path=path) == (None, None)
    else:
        assert boundary_store.load_boundary("123456", store_path=path) is None
    assert not path.exists()


@pytest.mark.parametrize("reader", ["campus", "district", "boundary"])
@pytest.mark.parametrize("found", [True, False])
def test_payload_readers_close_owned_connections_on_hit_and_miss(stores, connections, reader, found):
    maps, boundaries = stores
    if reader == "campus":
        result = map_store.load_campus_profile_payload("123456789" if found else "987654321", store_path=maps)
        assert result == ({"campus": True} if found else None)
    elif reader == "district":
        result = map_store.load_map_payload_parts("123456" if found else "987654", store_path=maps)
        assert result == (({"district": True}, {"transfers": True}) if found else (None, None))
    else:
        result = boundary_store.load_boundary("123456" if found else "987654", store_path=boundaries)
        assert result.equals(Point(0, 0)) if found else result is None
    assert_closed(connections)


@pytest.mark.parametrize("reader", ["campus", "district", "boundary"])
def test_payload_decode_errors_preserve_policy_and_close_owned_connections(stores, connections, reader):
    maps, boundaries = stores
    with closing(sqlite3.connect(boundaries if reader == "boundary" else maps)) as connection:
        if reader == "campus":
            connection.execute("UPDATE campus_profile SET payload='invalid json'")
        elif reader == "district":
            connection.execute("UPDATE closures_map SET payload_base='invalid json'")
        else:
            connection.execute("UPDATE boundaries SET wkb=x'00'")
        connection.commit()
    if reader == "campus":
        with pytest.raises(ValueError):
            map_store.load_campus_profile_payload("123456789", store_path=maps)
    elif reader == "district":
        assert map_store.load_map_payload_parts("123456", store_path=maps) == (None, None)
    else:
        assert boundary_store.load_boundary("123456", store_path=boundaries) is None
    assert_closed(connections)


@pytest.mark.parametrize("failure", ["schema", "sqlite"])
def test_map_discovery_failure_closes_owned_connections(stores, connections, failure, monkeypatch):
    maps, _ = stores
    with closing(sqlite3.connect(maps)) as connection:
        connection.execute("DROP TABLE campus_profile")
        if failure == "schema":
            connection.execute("CREATE TABLE campus_profile(campus_number TEXT,payload BLOB)")
        connection.commit()
    class BrokenProbe(sqlite3.Connection):
        def execute(self, sql, *args, **kwargs):
            if sql == "PRAGMA table_info(campus_profile)":
                raise sqlite3.OperationalError("fixture schema query failed")
            return super().execute(sql, *args, **kwargs)

    if failure == "schema":
        with pytest.raises(ContractError, match="rebuild"):
            map_store.discover_map_store(maps)
    else:
        tracked = sqlite3.connect
        monkeypatch.setattr(sqlite3, "connect", lambda *args, **kwargs: tracked(*args, **kwargs, factory=BrokenProbe))
        with pytest.raises(sqlite3.OperationalError, match="fixture schema query"):
            map_store.discover_map_store(maps)
    assert_closed(connections)


@pytest.mark.parametrize("reader", ["campus", "district", "boundary"])
def test_payload_sqlite_errors_preserve_policy_and_close_owned_connections(stores, connections, monkeypatch, reader):
    maps, boundaries = stores

    class BrokenRead(sqlite3.Connection):
        def execute(self, sql, *args, **kwargs):
            if sql.startswith(("SELECT payload", "SELECT wkb")):
                raise sqlite3.OperationalError("fixture payload query failed")
            return super().execute(sql, *args, **kwargs)

    tracked = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *args, **kwargs: tracked(*args, **kwargs, factory=BrokenRead))
    if reader == "campus":
        with pytest.raises(ContractError, match="rebuild"):
            map_store.load_campus_profile_payload("123456789", store_path=maps)
    elif reader == "district":
        assert map_store.load_map_payload_parts("123456", store_path=maps) == (None, None)
    else:
        assert boundary_store.load_boundary("123456", store_path=boundaries) is None
    assert_closed(connections)


class _MisleadingFloat(float):
    def __float__(self):
        raise AssertionError("Float subclass conversion hook ran")

    def __int__(self):
        return 1902

    def __ne__(self, other):
        return False


class _MisleadingInt(int):
    def __int__(self):
        return 1902


class _MisleadingNumpyInt(np.int64):
    def __int__(self):
        raise AssertionError("NumPy subclass conversion hook ran")


@pytest.mark.parametrize("stored_key", ["'001902", "001902", "1902", "'1902"])
def test_district_map_and_boundary_resolve_valid_historical_spellings(stores, stored_key):
    from teadata.identifiers import district_lookup_aliases

    maps, boundaries = stores
    for path, table in ((maps, "closures_map"), (boundaries, "boundaries")):
        with closing(sqlite3.connect(path)) as connection:
            connection.execute(f"UPDATE {table} SET district_number = ?", (stored_key,))
            connection.commit()
    valid = [
        "'001902", "001902", "1902", "'1902", " 1902 ", "1902.0", 1902, 1902.0,
        np.int32(1902), np.int64(1902), np.uint64(1902), np.float32(1902),
        np.float64(1902), Fraction(1902, 1), _MisleadingFloat(1902.0),
        _MisleadingInt(1902),
    ]
    expected_aliases = ("'001902", "001902", "1902", "'1902")
    store = boundary_store.BoundaryStore(boundaries)
    try:
        cached = None
        for value in valid:
            assert district_lookup_aliases(value) == expected_aliases
            assert map_store.load_map_payload_parts(value, store_path=maps) == (
                {"district": True}, {"transfers": True},
            )
            assert boundary_store.load_boundary(value, store_path=boundaries).equals(Point(0, 0))
            geom = store.get(value)
            assert geom.equals(Point(0, 0))
            if cached is not None:
                assert geom is cached
            cached = geom
        assert tuple(store._cache) == ("'001902",)
    finally:
        store.close()


@pytest.mark.parametrize("value", [
    None, "", "   ", "district 001902", "001902-001", "1902.1",
    "-1902", -1902, "٠٠١٩٠٢", "’001902", "`001902",
    "000000", "'000000", "001902103", "1e3", "001902.01",
    True, False, 1902.1, float("nan"), float("inf"),
    np.timedelta64(1902, "ns"), np.timedelta64(1902, "D"), np.timedelta64("NaT", "ns"),
    np.datetime64("1970-01-01T00:00:00.000001902"), np.datetime64("NaT", "ns"),
    pd.Timedelta(1902, unit="ns"), pd.NA, pd.NaT, np.bool_(True),
    np.complex128(1902), Decimal("1902"), Fraction(3805, 2),
    Fraction(10**400, 1), [1902], np.array([1902]), {"id": 1902},
    _MisleadingFloat(-1.5), _MisleadingFloat(1902.5), _MisleadingFloat(float("nan")),
    _MisleadingInt(-1), _MisleadingNumpyInt(-1),
])
def test_invalid_district_map_boundary_lookup_does_not_open_store(stores, value, monkeypatch):
    from teadata.identifiers import district_lookup_aliases

    maps, boundaries = stores
    assert district_lookup_aliases(value) == ()
    def invalid(*_a, **_kw):
        pytest.fail("Malformed district lookup opened a store")

    monkeypatch.setattr(map_store, "discover_map_store", invalid)
    monkeypatch.setattr(boundary_store, "discover_boundary_store", invalid)
    store = boundary_store.BoundaryStore(boundaries)
    monkeypatch.setattr(store, "_connect", invalid)
    assert map_store.load_map_payload_parts(value, store_path=maps) == (None, None)
    assert boundary_store.load_boundary(value, store_path=boundaries) is None
    assert store.get(value) is None


def test_boundary_store_close_releases_cache_and_lazily_reopens(stores):
    _, boundaries = stores
    store = boundary_store.BoundaryStore(boundaries)
    try:
        first = store.get("123456")
        assert first.equals(Point(0, 0))
        connection = store._conn
        assert connection is not None
        assert store.get("'123456") is first

        store.close()
        assert not store._cache
        assert store._conn is None
        assert_closed([connection])
        store.close()
        assert not store._cache
        assert store._conn is None

        reopened = store.get("123456")
        assert reopened.equals(first)
        assert reopened is not first
        assert store._conn is not None and store._conn is not connection
        assert store.get("'123456") is reopened
    finally:
        store.close()


@pytest.mark.parametrize("close_failure", [False, True])
def test_boundary_store_close_clears_cache_even_without_live_connection(stores, close_failure):
    _, boundaries = stores
    store = boundary_store.BoundaryStore(boundaries)
    store._cache["'123456"] = Point(0, 0)
    if close_failure:
        class CloseFailure(sqlite3.Connection):
            def close(self):
                super().close()
                raise sqlite3.OperationalError("simulated close failure")

        store._conn = sqlite3.connect(":memory:", factory=CloseFailure)
    store.close()
    assert not store._cache
    assert store._conn is None


def test_engine_clear_indexes_releases_owned_boundary_cache(stores, catalog):
    import uuid

    from teadata.classes import DataEngine, District

    _, boundaries = stores
    repo = DataEngine()
    repo.catalog = catalog
    repo.attach_boundary_store(boundaries)
    district = District(id=uuid.uuid4(), name="Example ISD", district_number="123456")
    repo.add_district(district)
    store = repo._boundary_store
    assert store is not None and store._conn is None
    try:
        first = repo.ensure_boundary(district)
        assert first.equals(Point(0, 0))
        assert store.get("123456") is first
        connection = store._conn
        assert connection is not None

        repo.clear_indexes()
        assert repo._boundary_store is store
        assert store._conn is None
        assert not store._cache
        assert_closed([connection])
        # An entity may still own its loaded geometry; clearing indexes only
        # releases the store's ownership. A later unmaterialized read reopens.
        assert district.boundary is first
        district.boundary = None
        second = repo.ensure_boundary(district)
        assert second.equals(first)
        assert second is not first
        assert store._conn is not None and store._conn is not connection
        assert store.get("'123456") is second
    finally:
        store.close()
