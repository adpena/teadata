"""Private district and Texas TAPR STUD enrollment projections.

PNT is kept separate from PET membership and from PEIMS. Exact replay of
publisher fields does not qualify a comparison or select a public release.
"""
from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from .dataset_metadata import ArtifactRef
from .manifest import canonical_json, file_identity
from .native_campus_program_shares import _CONTROLS, _codes, _controls, _printed_value, _replay
from .native_membership_groups import _STUD_2026, _STUD_CONTROLS, _StudProjection, _review, _stage_stud, _stud_dictionary
from .native_tapr_membership_history import (
    _COUNT, _PERCENT, _RECORD, _Selection, _district, _input, _publish_student_tables,
    _require, _retain, _student_support,
)
from .provenance import ProvenanceStore
from .release import DataRelease, _install_candidate

if TYPE_CHECKING:
    from .tprs_students import StudentReport
    import pyarrow as pa

_VERSION = "district_state_pnt_v1"
_TOTAL = "enrollment_total_students_count"
# Full ordered header records of the independently screened PNT layouts.
# Includes the input SHA, year, original descriptions and district key.
_HEADERS = {
    ("district", 2020): "81d5760982b6a8f4f6baec8e92dbff3108c850f380d0700ee0f70aff45e712eb",
    ("district", 2021): "263219b281e0aec73aa3767a18750147c6b8d7f61aadb2c6bef8f37db28e7ab9",
    ("district", 2022): "7c78bc81ad4c067fca560908061cae921801ecc0de49c659f537c1c01b0eba80",
    ("district", 2023): "94d4f8c05762fb743d0ded27a811999c5b6f3449daf448eee749af7feffd4f46",
    ("district", 2024): "31b3721ec5f491855ae37cefb67e969e7a01f9864059ddd2d6a9ec7767a0830b",
    ("district", 2025): "c332f365b36850c90aa61eb2d1b2c562a92c397e2e2affe0b01d2303a90a19de",
    ("district", 2026): "a848fd4d071087d803537102f27a0588ea6d0379eb4bcf6c0ccfd21e99a526ca",
    ("state", 2020): "58e4d60482b1738575970ebf8f7e52f02ba85ca35c3f907628563d7ddcde8526",
    ("state", 2021): "fc37ead0c2a4ba25fa915615096a433dd8a6996c8c17fcb342f6835bc01cb6fd",
    ("state", 2022): "60808f3e7fe83f866838230dd54b1b8a6b32fd869ed6810c55316e358d63d675",
    ("state", 2023): "1c52634bdd4fdd21f11782e1ef39fc4ebf00e46ba5156d0bccf8cadb15208bbf",
    ("state", 2024): "e6eec76ba93456632b52fadd283be888b648d3cfa071a431b7f8b9012650b621",
    ("state", 2025): "1bc920d3d994ffe72ed3ac2166da3655e20bb88f21a2f1ac1f64688a9c0d59b1",
    ("state", 2026): "14df1f8ad3dd4a910510733ad2364155f8acfae0bb66a7cd3e058979e7bfdaed",
}


@dataclass(frozen=True, slots=True)
class _Source:
    scope: str
    year: int
    rows: int
    receipt: str
    dictionary: str
    master: str | None
    header: int

    @property
    def closure(self) -> tuple[str, ...]:
        return (self.receipt, self.dictionary) + ((self.master,) if self.master else ())

    @property
    def codes(self) -> dict[str, str]:
        return {field: self.scope[0].upper() + code[1:] for field, code in _codes(True).items()}

    def selection(self, column: int) -> _Selection:
        return _Selection(self.year, self.scope, f"{self.scope}_tapr_student_profile", _TOTAL,
                          self.receipt, self.header, column, self.rows, {}, "student_enrollment")


def _source(scope: str, year: int) -> _Source:
    _require((scope, year) in _HEADERS, "Unsupported district or state STUD enrollment edition")
    if year == 2026:
        rows, receipt, dictionary = _STUD_2026[scope]
        return _Source(scope, year, rows, receipt, dictionary, None, 2)
    item = _review()[f"{scope}-{year}"]
    return _Source(scope, year, item["rows"], item.get("replacement", item["previous"]),
                   item["dictionary"], item.get("master"), item["header"])


def export_columns(release: DataRelease, artifact: ArtifactRef, headers: list[dict]) -> dict[str, str] | None:
    key = artifact.edition
    if key.dataset not in {"district_tapr_student_enrollment", "state_tapr_student_enrollment"}:
        return None
    _require(len(key.edition) == 4 and key.edition.isascii() and key.edition.isdecimal(),
             "Unknown STUD enrollment year")
    spec = _source(key.scope, int(key.edition))
    records = release.catalog.acquisitions(key.dataset, edition=key)
    _require(len(records) == 1 and records[0]["parameters"] == {
        "projection_id": _VERSION, "original_publisher_receipt": spec.receipt,
    }, "Unreviewed STUD enrollment projection or receipt")
    _require(sha256(canonical_json(headers).encode()).hexdigest() == _HEADERS[spec.scope, spec.year],
             "Unexpected STUD enrollment headers")
    refs = release.catalog.metadata(key.dataset, edition=key).references
    expected = {"data_dictionary": [spec.dictionary], "source_notes": [r for r in spec.closure if r != spec.dictionary]}
    for role, receipts in expected.items():
        _require(sorted(pid for ref in refs if ref.role == role for pid in ref.provenance_ids) == sorted(receipts),
                 "STUD enrollment references differ")
    selection = spec.selection(1)
    keys = selection.key_columns
    codes = {"district_number": "DISTRICT", **spec.codes} if keys else spec.codes
    digest = headers[0]["input_sha256"]
    _require(key == selection.edition_key(digest) and records[0]["artifact"]["sha256"] == digest
             and {h["field"]: h["code"] for h in headers} == codes
             and set(artifact.public_columns) == codes.keys()
             and artifact.contract["key_columns"] == keys
             and artifact.contract.get("column_support") == _student_support(keys, tuple(spec.codes)),
             "STUD enrollment source or support differs")
    return {field: "tapr_raw_" + field for field in codes}


def _observations(spec: _Source, path: Path, header: list[str], positions: dict[str, int]) -> pa.Table:
    import pyarrow as pa

    columns: dict[str, list] = {_RECORD: []}
    for name in positions:
        columns[name], columns["tapr_raw_" + name] = [], []
    seen: set[str] = set()
    codes = spec.codes
    with path.open(encoding="cp1252", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        for _ in range(spec.header):
            next(reader)
        for number, row in enumerate(reader, spec.header + 1):
            _require(len(row) == len(header), f"Invalid STUD record width at {number}")
            columns[_RECORD].append(number)
            for name, pos in positions.items():
                raw = row[pos]
                columns["tapr_raw_" + name].append(raw)
                if name == "district_number":
                    district = _district(raw)
                    _require(district not in seen, f"Duplicate STUD district {district}")
                    seen.add(district)
                    columns[name].append(district)
                else:
                    percent = name.endswith("_percent")
                    _require((_PERCENT if percent else _COUNT).fullmatch(raw) is not None,
                             f"Unexpected STUD token for {name} at record {number}")
                    columns[name].append(Decimal(raw) if percent else int(raw))
            total = columns[_TOTAL][-1]
            _require(total > 0, "Missing positive STUD enrollment denominator")
            for field in codes:
                if field.endswith("_percent"):
                    count = columns[field.removesuffix("_percent") + "_count"][-1]
                    rate = columns[field][-1]
                    # Check consistency at the publisher's tenth; never replace the printed value.
                    _require(count <= total and rate <= 100 and 2 * abs(rate * 10 * total - count * 1000) <= total,
                             f"Inconsistent STUD enrollment at {number} for {field}")
    _require(len(columns[_RECORD]) == spec.rows, "Unexpected STUD enrollment roster size")
    arrays = {name: pa.array(values, type=pa.decimal128(4, 1) if name in codes and name.endswith("_percent") else None)
              for name, values in columns.items()}
    observed = pa.repeat(pa.scalar("observed"), spec.rows)
    arrays.update({"tapr_status_" + name: observed for name in codes})
    return pa.table(arrays)


def _project(spec: _Source, store: ProvenanceStore) -> _StudProjection:
    path = _input(store, spec.receipt, spec.year)
    digest = store.read_record(spec.receipt)["artifact"]["sha256"]
    with path.open(encoding="cp1252", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        labels = next(reader, []) if spec.header == 2 else None
        header = next(reader, [])
    codes = spec.codes
    _require(len(set(header)) == len(header) and codes[_TOTAL] in header
             and (labels is None or len(labels) == len(header)), "Invalid STUD source header")
    selection = spec.selection(header.index(codes[_TOTAL]) + 1)
    key = selection.edition_key(digest)
    basis, definitions = _stud_dictionary(store, key, {"dictionary": spec.dictionary, "master": spec.master})
    names = {code: name for name, code in codes.items()}
    if spec.scope == "district":
        names["DISTRICT"] = "district_number"
    fields, positions = [], {}
    for pos, code in enumerate(header):
        if code not in names:
            continue
        name = names[code]
        kind = description = None
        if code != "DISTRICT":
            lookup = basis[0].upper() + code[1:]
            matches = [(k, d) for c, k, d in definitions if c == lookup]
            _require(len(matches) == 1, f"Missing or repeated STUD definition for {lookup}")
            kind, description = matches[0]
            _require(kind in ("Numeric", "Number") and bool(description), f"Invalid definition for {code}")
        fields.append(dict(field=name, code=code, label=labels[pos] if labels else code,
                           disposition="fact" if description else "identity",
                           dictionary_status="documented" if description else "not_applicable",
                           publisher_type=kind, publisher_description=description))
        positions[name] = pos
    _require(len(fields) == len(names), "Missing enrollment field in STUD")
    return _StudProjection(selection, key, digest, header, fields, _observations(spec, path, header, positions))


def prepare_stud_enrollment(*, sources: Sequence[ProvenanceStore], output: Path) -> Path:
    """Stage the 14 retained district/state editions offline. No scientific admission."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent, prefix=".stud-enrollment-") as tmp:
        stage = Path(tmp)
        store = ProvenanceStore(stage / "provenance")
        config: dict = {"data_sources": {}, "value_policies": {}}
        projections, prepared = [], []
        for scope, year in _HEADERS:
            spec = _source(scope, year)
            for receipt in spec.closure:
                _retain(store, sources, receipt)
            projection = _project(spec, store)
            projections.append(projection)
            entry = _stage_stud(stage, store, config, projection, spec.dictionary, spec.closure,
                                spec.codes, projection_id=_VERSION)
            if spec.master:
                entry[2].update(dictionary_basis="district_reference_for_state", master_receipt=spec.master)
            prepared.append(entry)
        manifest = _publish_student_tables(stage, store, config, prepared)
        release = DataRelease(manifest, expected_sha256=file_identity(manifest)["sha256"], offline=True)
        release.verify()
        for projection in projections:
            _replay(release, projection, store)
        _install_candidate(stage, output)
    return output / "release.json"


_AUDIT_MANIFEST = "cdc9c21f0d80c218e24b98aaa38b7168b6c46254751d7270a78d668fd6e646c6"


def _report_values(spec: _Source, identifier: str, report: StudentReport) -> dict[str, Decimal]:
    from .tprs_students import PERIOD, _CTE_MEMBERSHIP_GRID

    _require(spec.year == 2026 and report.grid_sha256 == _CTE_MEMBERSHIP_GRID
             and (report.scope, report.identifier) == (spec.scope, identifier),
             f"Wrong Student Information grid or entity for {identifier}")
    codes = spec.codes
    values: dict[str, Decimal] = {}
    for cell in report.cells:
        if cell.geography_role != "local" or cell.field not in codes:
            continue
        name = cell.field
        percent = name.endswith("_percent")
        _require(cell.population == "enrollment" and cell.period == PERIOD and not cell.hold
                 and cell.measure == ("percent" if percent else "count") and codes[name] not in values,
                 f"Ambiguous Student Information control for {identifier} {name}")
        values[codes[name]] = _printed_value(cell.raw, percent=percent)
    _require(len(values) == 37, f"Incomplete Student Information report for {identifier}")
    return values


def _compare_report(spec: _Source, table: pa.Table, identifier: str, values: dict[str, Decimal],
                    receipt: str) -> tuple[str, ...]:
    index = 0
    if spec.scope == "district":
        ids = table["district_number"].to_pylist()
        _require(identifier in ids, f"Missing STUD district {identifier} in {spec.year}")
        index = ids.index(identifier)
    else:
        _require(identifier == "S" and table.num_rows == 1, "Expected direct Texas STUD row")
    checked = []
    for field, code in spec.codes.items():
        if spec.year < 2026 and field != _TOTAL and field.endswith("_count"):
            continue
        _require(code in values and values[code] == table[field][index].as_py(),
                 f"STUD enrollment mismatch for {identifier} {spec.year} {code} against {receipt}")
        checked.append(code)
    return tuple(checked)


def audit_stud_enrollment(manifest: Path, *, campus_reports: ProvenanceStore,
                          student_reports: ProvenanceStore) -> dict:
    """Replay one offline candidate and compare every retained report, without admission."""
    import json
    from importlib.resources import files

    from .tprs_students import _CTE_MEMBERSHIP_GRID, _CTE_MEMBERSHIP_RESOURCE, read_student_report
    from .verification import _retained_store

    release = DataRelease(manifest, expected_sha256=_AUDIT_MANIFEST, offline=True)
    release.verify()
    store = _retained_store(manifest.parent / "provenance")
    raw = files("teadata").joinpath(_CTE_MEMBERSHIP_RESOURCE).read_bytes()
    _require(sha256(raw).hexdigest() == _CTE_MEMBERSHIP_GRID, "Student Information grid differs")
    grid = json.loads(raw)
    checks = []
    facts: set[tuple[int, str, str]] = set()
    rows = comparisons = 0
    for year in range(2020, 2027):
        historical = year < 2026
        controls = _controls(campus_reports, year, expanded=True, benchmarks=True) if historical else {}
        for scope in ("district", "state"):
            spec = _source(scope, year)
            projection = _project(spec, store)
            _replay(release, projection, store)
            rows += projection.table.num_rows
            reports = _CONTROLS[year] if historical else _STUD_CONTROLS[scope]
            for reporter, receipt in reports.items():
                if historical:
                    identifier = reporter[:6] if scope == "district" else "S"
                    values = controls[reporter]
                else:
                    identifier = reporter
                    report = read_student_report(
                        student_reports, receipt, scope=scope, identifier=identifier, contract=grid,
                        expected_sha256=student_reports.read_record(receipt)["artifact"]["sha256"],
                    )
                    values = _report_values(spec, identifier, report)
                codes = _compare_report(spec, projection.table, identifier, values, receipt)
                comparisons += len(codes)
                facts.update((year, identifier, code) for code in codes)
                checks.append(dict(year=year, scope=scope, identifier=identifier, report_entity=reporter,
                                   receipt=receipt, source=spec.receipt, dictionary=spec.dictionary,
                                   checked=codes, unchecked=tuple(c for c in spec.codes.values() if c not in codes)))
    _require((len({c["receipt"] for c in checks}), comparisons, len(facts)) == (18, 679, 413),
             "Incomplete STUD report evidence")
    return dict(manifest_sha256=release.manifest_sha256, grid_sha256=_CTE_MEMBERSHIP_GRID,
                rows_replayed=rows, comparisons=comparisons, distinct_facts=len(facts), reports=checks)
