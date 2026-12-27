"""Build and read an offline school district roster projection by geography."""

from __future__ import annotations

from collections.abc import Generator, Iterable, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import file_digest
from itertools import groupby
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from typing import Literal, TypedDict

from ._sqlite import verified_database
from .askted_directory import AskTEDDirectory, DirectoryEntry, DirectoryField, Season, _place_code, read_askted_directory
from .comptroller_pvs import ComptrollerCountyRoster, _COUNTIES, read_comptroller_county_roster
from .dataset_metadata import DataPeriod
from .legislative_rosters import LegislativePlan, LegislativeSchoolRoster, ResidentOverlap, RosterSource, read_legislative_school_rosters
from .manifest import canonical_json
from .provenance import ProvenanceStore

_ESC_FIELDS = (DirectoryField.ESC_REGION_SERVED, DirectoryField.ESC_REGION_PEIMS,
               DirectoryField.ESC_REGION_GEOGRAPHIC)
_APPLICATION_ID = 0x54475253
_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class GeographyRosterMember:
    district_number: str
    publisher_label: str | None
    source_records: tuple[int, ...]
    overlap: ResidentOverlap | None = None


@dataclass(frozen=True, slots=True)
class GeographyRosterIssue:
    district_number: str
    status: Literal["missing", "conflict"]
    candidate_regions: tuple[str, ...]
    source_records: tuple[int, ...]


class GeographyAcquisition(TypedDict):
    receipt: str
    sha256: str
    url: str
    retrieved_at: str
    publisher: str
    edition: str | None


@dataclass(frozen=True, slots=True)
class GeographyRosterCitation:
    period: DataPeriod
    census_year: int | None
    acquisitions: tuple[GeographyAcquisition, ...]


@dataclass(frozen=True, slots=True)
class GeographyRoster:
    relationship: LegislativePlan | DirectoryField
    geography_number: str
    citation: GeographyRosterCitation
    members: tuple[GeographyRosterMember, ...]


@dataclass(frozen=True, slots=True)
class AdministrativeCountyAssignment:
    district_number: str
    status: Literal["resolved", "missing", "conflict"]
    county_code: str | None
    county_name: str | None
    source_records: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class AdministrativeCountyDirectory:
    citation: GeographyRosterCitation
    assignments: tuple[AdministrativeCountyAssignment, ...]


@dataclass(frozen=True, slots=True)
class ComptrollerCountyRosterSource:
    tax_year: int
    index_receipt: str
    county_page_receipts: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class CountyGeography:
    county_code: str
    county_name: str


@dataclass(frozen=True, slots=True)
class CountyGeographyRosterMember:
    district_number: str
    publisher_label: str
    worksheet_url: str


@dataclass(frozen=True, slots=True)
class CountyGeographyRoster:
    county_code: str
    county_name: str
    citation: GeographyRosterCitation
    members: tuple[CountyGeographyRosterMember, ...]


def _acquisition(store: ProvenanceStore, receipt: str) -> GeographyAcquisition:
    record = store.read_record(receipt)
    return {"receipt": receipt, "sha256": record["artifact"]["sha256"], "url": record["requested_url"],
            "retrieved_at": record["downloaded_at"], "publisher": record["source_metadata"]["publisher"],
            "edition": record["source_metadata"].get("version")}


def _create(connection: sqlite3.Connection, *, include_counties: bool) -> None:
    connection.executescript(f"""
        PRAGMA application_id = {_APPLICATION_ID};
        PRAGMA user_version = {_SCHEMA_VERSION};
        PRAGMA foreign_keys = ON;
        CREATE TABLE source (
            relationship TEXT PRIMARY KEY, citation TEXT NOT NULL
        ) WITHOUT ROWID;
        CREATE TABLE geography (
            relationship TEXT REFERENCES source NOT NULL,
            number TEXT NOT NULL,
            PRIMARY KEY (relationship, number)
        ) WITHOUT ROWID;
        CREATE TABLE member (
            relationship TEXT NOT NULL, number TEXT NOT NULL, district_number TEXT NOT NULL,
            publisher_label TEXT, source_records TEXT NOT NULL,
            residents INTEGER, under_18 INTEGER, percent_of_district INTEGER,
            PRIMARY KEY (relationship, number, district_number),
            FOREIGN KEY (relationship, number) REFERENCES geography
        ) WITHOUT ROWID;
        CREATE TABLE directory_issue (
            relationship TEXT REFERENCES source NOT NULL, district_number TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('missing', 'conflict')),
            candidate_regions TEXT NOT NULL, source_records TEXT NOT NULL,
            PRIMARY KEY (relationship, district_number)
        ) WITHOUT ROWID;
        CREATE TABLE administrative_county (
            district_number TEXT PRIMARY KEY, status TEXT NOT NULL,
            county_code TEXT, county_name TEXT, source_records TEXT NOT NULL,
            CHECK ((status = 'resolved' AND county_code IS NOT NULL AND county_name IS NOT NULL)
                OR (status IN ('missing', 'conflict') AND county_code IS NULL AND county_name IS NULL))
        ) WITHOUT ROWID;
    """)
    if include_counties:
        # These tables extend v1 without changing the established ESC or legislative tables.
        connection.executescript("""
            CREATE TABLE county (
                code TEXT PRIMARY KEY, name TEXT NOT NULL, citation TEXT NOT NULL
            ) WITHOUT ROWID;
            CREATE TABLE county_member (
                code TEXT NOT NULL REFERENCES county, district_number TEXT NOT NULL,
                publisher_label TEXT NOT NULL, worksheet_url TEXT NOT NULL,
                PRIMARY KEY (code, district_number)
            ) WITHOUT ROWID;
        """)


def _citation_json(period: DataPeriod, acquisitions: tuple[GeographyAcquisition, ...],
                   census_year: int | None = None) -> str:
    return canonical_json({"period": period.to_dict(), "census_year": census_year, "acquisitions": acquisitions})


def _decode_citation(encoded: str) -> GeographyRosterCitation:
    citation = json.loads(encoded)
    return GeographyRosterCitation(DataPeriod.from_dict(citation["period"]), citation["census_year"],
                                   tuple(citation["acquisitions"]))


def _register(connection: sqlite3.Connection, relationship: str, numbers: Iterable[str], *,
              period: DataPeriod, acquisitions: tuple[GeographyAcquisition, ...], census_year: int | None = None) -> None:
    connection.execute("INSERT INTO source VALUES (?, ?)", (relationship, _citation_json(period, acquisitions, census_year)))
    connection.executemany("INSERT INTO geography VALUES (?, ?)", ((relationship, number) for number in numbers))


def _administrative_county(entry: DirectoryEntry) -> AdministrativeCountyAssignment:
    # Check the pair on every row. Independent sets of nonblank fields could
    # manufacture an assignment from two different, incomplete observations.
    field = DirectoryField.ADMINISTRATIVE_COUNTY_NUMBER
    records = tuple(row.record for row in entry.observations)
    pairs = {(_place_code(field, row.fields.get(field, "")),
              row.fields.get(DirectoryField.ADMINISTRATIVE_COUNTY_NAME, "").strip())
             for row in entry.observations}
    if len({code for code, _ in pairs if code}) > 1 or len({name for _, name in pairs if name}) > 1:
        return AdministrativeCountyAssignment(entry.identifier, "conflict", None, None, records)
    if len(pairs) == 1:
        code, name = next(iter(pairs))
        if code and name:
            return AdministrativeCountyAssignment(entry.identifier, "resolved", code, name, records)
    return AdministrativeCountyAssignment(entry.identifier, "missing", None, None, records)


def _write_directory(connection: sqlite3.Connection, directory: AskTEDDirectory, store: ProvenanceStore) -> None:
    source = directory.source
    acquisitions = tuple(_acquisition(store, receipt) for receipt in (source.receipt, source.index_receipt))
    period = DataPeriod("as_of", as_of=source.publisher_declared_as_of)
    names: dict[str, str] = {}
    for entry in directory.districts.values():
        county = _administrative_county(entry)
        if county.county_code and county.county_name:
            if names.setdefault(county.county_code, county.county_name) != county.county_name:
                raise ValueError(f"Conflicting AskTED names for administrative county {county.county_code}")
        connection.execute("INSERT INTO administrative_county VALUES (?, ?, ?, ?, ?)",
                           (county.district_number, county.status, county.county_code, county.county_name,
                            canonical_json(county.source_records)))
    for field in _ESC_FIELDS:
        _register(connection, field, (f"{number:02}" for number in range(1, 21)),
                  period=period, acquisitions=acquisitions)
        for identifier, entry in directory.districts.items():
            codes = entry.values(field)
            if len(codes) == 1:
                records = tuple(row.record for row in entry.observations if row.fields[field].strip())
                connection.execute("INSERT INTO member VALUES (?, ?, ?, ?, ?, NULL, NULL, NULL)",
                                   (field, codes[0], identifier, entry.value(DirectoryField.NAME), canonical_json(records)))
            else:
                records = tuple(row.record for row in entry.observations)
                status = "conflict" if codes else "missing"
                connection.execute("INSERT INTO directory_issue VALUES (?, ?, ?, ?, ?)",
                                   (field, identifier, status, canonical_json(codes), canonical_json(records)))


def _write_legislative(connection: sqlite3.Connection, roster: LegislativeSchoolRoster, store: ProvenanceStore) -> None:
    numbers = sorted({row.legislative_district_number for row in roster.rows})
    workbook = store.read_record(roster.workbook.receipt)
    catalog, = workbook["source_metadata"]["provenance_ids"]
    acquisitions = tuple(_acquisition(store, receipt)
                         for receipt in (roster.workbook.receipt, catalog, roster.district_locator.receipt))
    _register(connection, roster.plan, map(str, numbers), period=roster.school_boundary_period,
              acquisitions=acquisitions, census_year=roster.census_year)
    connection.executemany("INSERT INTO member VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                           ((roster.plan, str(row.legislative_district_number), row.school_district_number,
                             row.source_label, canonical_json((row.worksheet_row, row.worksheet_row + 1)),
                             row.overlap.residents, row.overlap.under_18, row.overlap.percent_of_district)
                            for row in roster.rows))


def _write_counties(connection: sqlite3.Connection, roster: ComptrollerCountyRoster, store: ProvenanceStore) -> None:
    index = _acquisition(store, roster.index_receipt)
    for code, findings in groupby(roster.rows, key=lambda row: row.county_code):
        rows = tuple(findings)
        first = rows[0]
        page = _acquisition(store, first.county_page_receipt)
        connection.execute("INSERT INTO county VALUES (?, ?, ?)",
                           (code, first.county_name, _citation_json(roster.period, (index, page))))
        connection.executemany("INSERT INTO county_member VALUES (?, ?, ?, ?)",
                               ((code, row.district_id, row.source_district_label, row.worksheet_url) for row in rows))


def build_geography_rosters(store: ProvenanceStore, *, directory: RosterSource, year: int, season: Season,
                            district_locator: RosterSource, workbooks: Mapping[LegislativePlan, RosterSource],
                            output: Path, county: ComptrollerCountyRosterSource | None = None) -> str:
    """Build a new immutable roster artifact and return its SHA-256 pin."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    archive = read_askted_directory(store, directory.receipt, year=year, season=season,
                                   expected_sha256=directory.sha256)
    legislative = read_legislative_school_rosters(store, district_locator=district_locator, workbooks=workbooks)
    counties = None
    if county is not None:
        counties = read_comptroller_county_roster(store, index_receipt=county.index_receipt,
                                                 county_page_receipts=county.county_page_receipts,
                                                 tax_year=county.tax_year)
    with TemporaryDirectory(prefix=".geography-rosters-", dir=output.parent) as temp:
        path = Path(temp) / "rosters.sqlite3"
        with closing(sqlite3.connect(path)) as connection, connection:
            _create(connection, include_counties=counties is not None)
            _write_directory(connection, archive, store)
            for roster in legislative:
                _write_legislative(connection, roster, store)
            if counties is not None:
                _write_counties(connection, counties, store)
        with path.open("rb") as stream:
            pin = file_digest(stream, "sha256").hexdigest()
        os.link(path, output)
    return pin


class GeographyRosters:
    """Indexed reads over one verified local roster file."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection
        fields = {column[1] for column in connection.execute("PRAGMA table_info(member)")}
        overlap = fields.intersection({"residents", "under_18", "percent_of_district"})
        if overlap and len(overlap) != 3:
            raise ValueError("Incomplete resident fields in geography roster")
        self._has_overlap = bool(overlap)
        county_tables, = connection.execute("""SELECT count(*) FROM sqlite_schema
            WHERE type = 'table' AND name IN ('county', 'county_member')""").fetchone()
        if county_tables == 1:
            raise ValueError("Incomplete county tables in geography roster")
        self._has_counties = county_tables == 2

    def administrative_counties(self) -> AdministrativeCountyDirectory | None:
        """Read the dated AskTED district assignments, or None for earlier roster files."""
        if not self._connection.execute(
            "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='administrative_county'"
        ).fetchone():
            return None
        # This projection and every ESC assignment use the same AskTED bulk file.
        field = DirectoryField.ESC_REGION_PEIMS
        citation = self._connection.execute("SELECT citation FROM source WHERE relationship = ?", (field,)).fetchone()
        expected = {row[0] for row in self._connection.execute("""
            SELECT district_number FROM member WHERE relationship = ?
            UNION ALL SELECT district_number FROM directory_issue WHERE relationship = ?
        """, (field, field))}
        rows = self._connection.execute("""
            SELECT district_number, status, county_code, county_name, source_records
            FROM administrative_county ORDER BY district_number
        """)
        assignments = tuple(AdministrativeCountyAssignment(identifier, status, code, name, tuple(json.loads(records)))
                            for identifier, status, code, name, records in rows)
        if not citation or not expected or expected != {row.district_number for row in assignments}:
            raise ValueError("Incomplete AskTED administrative county directory")
        return AdministrativeCountyDirectory(_decode_citation(citation[0]), assignments)

    def counties(self) -> tuple[CountyGeography, ...]:
        """List the counties in the selected Comptroller edition by publisher name."""
        if not self._has_counties:
            return ()
        rows = self._connection.execute("SELECT code, name FROM county ORDER BY name COLLATE NOCASE, code")
        return tuple(CountyGeography(code, name) for code, name in rows)

    def county(self, code: str) -> CountyGeographyRoster:
        """Read one county's taxable-property reporting roster by its Comptroller code."""
        if not isinstance(code, str) or code not in _COUNTIES:
            raise ValueError("Expected a Comptroller county code from '001' through '254'")
        if not self._has_counties:
            raise KeyError(f"County {code} is unavailable")
        record = self._connection.execute("SELECT name, citation FROM county WHERE code = ?", (code,)).fetchone()
        if record is None:
            raise KeyError(f"County {code} is unavailable")
        name, citation = record
        rows = self._connection.execute("""SELECT district_number, publisher_label, worksheet_url FROM county_member
            WHERE code = ? ORDER BY district_number""", (code,))
        return CountyGeographyRoster(code, name, _decode_citation(citation),
                                     tuple(CountyGeographyRosterMember(*row) for row in rows))

    def get(self, relationship: LegislativePlan | DirectoryField, number: int) -> GeographyRoster:
        esc = isinstance(relationship, DirectoryField) and relationship in _ESC_FIELDS
        if not (esc or isinstance(relationship, LegislativePlan)) or type(number) is not int or number < 1:
            raise ValueError("Choose an ESC assignment field or legislative plan and a positive geography number")
        key = f"{number:02}" if esc else str(number)
        params = (relationship, key)
        record = self._connection.execute("""SELECT source.citation FROM geography JOIN source USING (relationship)
            WHERE relationship = ? AND number = ?""", params).fetchone()
        if record is None:
            raise KeyError(f"Geography {key} is unavailable for {relationship}")
        extra = ", residents, under_18, percent_of_district" if self._has_overlap and not esc else ""
        rows = self._connection.execute(f"""SELECT district_number, publisher_label, source_records{extra} FROM member
            WHERE relationship = ? AND number = ? ORDER BY district_number""", params)
        return GeographyRoster(relationship, key, _decode_citation(record[0]),
            tuple(GeographyRosterMember(identifier, label, tuple(json.loads(records)),
                                        ResidentOverlap(*counts) if counts else None)
                  for identifier, label, records, *counts in rows))

    def directory_issues(self, assignment: DirectoryField) -> tuple[GeographyRosterIssue, ...]:
        if not isinstance(assignment, DirectoryField) or assignment not in _ESC_FIELDS:
            raise ValueError("Choose a served, PEIMS reporting or geographic ESC assignment field")
        rows = self._connection.execute("""SELECT district_number, status, candidate_regions, source_records
            FROM directory_issue WHERE relationship = ? ORDER BY district_number""", (assignment,))
        return tuple(GeographyRosterIssue(identifier, status, tuple(json.loads(codes)), tuple(json.loads(records)))
                     for identifier, status, codes, records in rows)


@contextmanager
def open_geography_rosters(path: Path, *, expected_sha256: str) -> Generator[GeographyRosters]:
    """Verify exact local bytes once, then serve indexed read-only selections."""
    with verified_database(path, expected_sha256=expected_sha256, application_id=_APPLICATION_ID,
                           schema_version=_SCHEMA_VERSION, label="Geography roster") as connection:
        yield GeographyRosters(connection)
