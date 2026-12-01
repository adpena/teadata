"""Owned SQLite readers close even when callers retain their connections."""

from contextlib import closing
import sqlite3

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
