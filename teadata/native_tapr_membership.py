"""Qualify one reviewed TAPR district membership field against retained TEA sources."""

from __future__ import annotations

import csv
import re
from shutil import which
from subprocess import check_output
from typing import TYPE_CHECKING, Any

from .dataset_metadata import DataPeriod, EditionKey
from .manifest import ContractError
from .source_parity import validate_source_parity
from .tapr_dictionary import extract_tapr_dictionary

if TYPE_CHECKING:
    from pathlib import Path

    from .provenance import ProvenanceStore
    from .release import DataRelease


MANIFEST = "96c8337b4447cb5c40ad7b8ae9aae30d1200330571605c7e3ef4fb0309a867f0"
_BUILD = "6553307c7490532f8557110408134a543ac9000a2a14b91f7396b422e9deb595"
_EDITION = EditionKey("district_tapr_student_profile", "2024",
                      "a73ddd33694f97c0bfb0c80f980829851eaae747decb0c7da6f089435becc717",
                      "district", "student_profile", "one row per district_number")
_FIELD = "district_2024_student_membership_all_students_count"
_CODE = "DPETALLC"
_LABEL = "District 2024 Student Membership: All Students Count"
_ROWS = 1207
_CROSSWALK = ("ad35fbfb33f9f9651c611863647c7e993dce2a4ea2518c387c8c29559b3d2120",
              "abb6196de760d6156af23d31f32b91ce3599350d8b53259feb60cb96b37792cd")
_TAPR = ("7751ad5be1a4b99a80902d2d8370dbbfc4c4d7c620a1498b1ed965c0bf66aaa7",
         "f595728ad54e4e49986fc060ee8f492964127ebb8f6b262b725e1daf30c96984")
_DICTIONARY = ("457b51f5da28051f04166675ffca42fedfd480044110da323f310bd20bcd45b7",
               "b38d8255e5717bc82a8b7083d2fbc34cd8be9f19c88fc2d65807552ecf97934b")
_GLOSSARY = ("0c7bf8fcad671a0fe5181bfe59a6c63d6a7682d167a3e87e9361f14f8912fabb",
             "e92631bfd01e9e2e5f4197bfe996069822c852dd5db423fe3faeea5ab7aa62e8")
_SNAPSHOT_DATA = ("40ab2981e10a46b533e4e02cfdbced102f40304dea218890864b4a5835d8bbe8",
                  "dd921ae1524aea7d910df587afe2c29f0d14a082524191e3a1d6c8fce153ab69")
_SNAPSHOT_LAYOUT = ("eda492a2d8b19e7caadc722f32bc48628df3ca4a675bab3acca8845839e8089d",
                    "0232608a91ad85d07fb0f01619752f70c2c2a4ca1bb25f401f735686be399f00")
_PUBLISHER_EVIDENCE = (_TAPR, _DICTIONARY, _GLOSSARY, _SNAPSHOT_DATA, _SNAPSHOT_LAYOUT)
PUBLISHER_ROOTS = tuple(receipt for receipt, _ in _PUBLISHER_EVIDENCE)
_SOURCE_LAYOUT = re.compile(r"^\s*([0-9]+)\s+(\w+)\s+(Numeric|Character)\s+[0-9]+\s+(.+?)\s*$")


def _snapshot_header(path: Path) -> list[str]:
    layout = path.read_text(encoding="cp1252")
    fields = [match.groups() for line in layout.splitlines() if (match := _SOURCE_LAYOUT.fullmatch(line))]
    codes = [code for _, code, _, _ in fields]
    if (not re.match(r"Dataset\s*:\s*DISTRICT\b", layout)
            or not re.search(r"^Records in file:\s*1,207\s*$", layout, re.M)
            or [int(position) for position, _, _, _ in fields] != list(range(1, len(fields) + 1))
            or len(codes) != len(set(codes))
            or [(kind, label) for _, code, kind, label in fields if code == _CODE] != [("Numeric", "TOTAL STUDENTS")]):
        raise ContractError("TAPR membership Snapshot layout differs from the reviewed district edition")
    return codes


def _publisher_rows(path: Path, *, snapshot_header: list[str] | None = None) -> dict[str, tuple[str, int]]:
    with path.open(encoding="cp1252", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        labels = next(reader, []) if snapshot_header is None else None
        header = next(reader, [])
        if (len(header) != len(set(header)) or not {"DISTRICT", _CODE} <= set(header)
                or (snapshot_header is not None and header != snapshot_header)
                or (labels is not None and (len(labels) != len(header) or labels[header.index(_CODE)] != _LABEL))):
            raise ContractError("TAPR membership publisher headers differ from the reviewed district edition")
        district_column, count_column = header.index("DISTRICT"), header.index(_CODE)
        rows = {}
        for ordinal, row in enumerate(reader, 3 if labels is not None else 2):
            if len(row) != len(header):
                raise ContractError(f"TAPR membership source record {ordinal} has the wrong width")
            district, token = row[district_column], row[count_column]
            if (not re.fullmatch(r"[0-9]{6}", district) or district == "000000" or district in rows
                    or not re.fullmatch(r"0|[1-9][0-9]*", token)):
                raise ContractError(f"TAPR membership source record {ordinal} has an invalid district or count")
            rows[district] = token, ordinal
    if len(rows) != _ROWS:
        raise ContractError("TAPR membership source does not contain the full reviewed district roster")
    return rows


def qualify_tapr_district_membership(release: DataRelease, processing_store: ProvenanceStore,
                                    publisher_store: ProvenanceStore) -> dict[str, Any]:
    """Replay the exact child and independently reconcile its all-student count roster."""
    if not release.offline or release.manifest_sha256 != MANIFEST or release.build_id != _BUILD:
        raise ContractError("Select the reviewed offline 2023–24 district TAPR membership manifest")
    if [row["edition_id"] for row in release.catalog.editions(include_metadata=False)] != [_EDITION.identity]:
        raise ContractError("TAPR membership qualification requires exactly the reviewed district STUD edition")
    release.verify()
    records = publisher_store.verify_record_closure(PUBLISHER_ROOTS)
    for receipt, digest in _PUBLISHER_EVIDENCE:
        record = records[receipt]
        if (record["kind"], record["method"], record["artifact"]["sha256"]) != ("acquisition", "download", digest):
            raise ContractError("TAPR membership publisher acquisition differs from its reviewed identity")

    metadata = release.catalog.metadata(_EDITION.dataset, edition=_EDITION)
    period = DataPeriod("school_year", 2023, 2024)
    metric = metadata.metrics.get("student_membership_all_students_count")
    if metric is None or (metric.field, metric.unit, metric.period) != (_FIELD, "count", period):
        raise ContractError("TAPR membership field, unit or measurement period differs")
    references = {ref.reference_id: (ref.provenance_ids, ref.reviewed_sha256) for ref in metadata.references}
    for role, (receipt, digest) in (("dictionary", _DICTIONARY), ("glossary", _GLOSSARY), ("columns_source", _CROSSWALK)):
        if references.get(role) != ((receipt,), digest):
            raise ContractError(f"TAPR membership {role} reference differs from the reviewed binding")
    schema = processing_store.verify_record_closure([_CROSSWALK[0]])[_CROSSWALK[0]]
    if (schema["kind"], schema["method"], schema["artifact"]["sha256"]) != ("acquisition", "local_observation", _CROSSWALK[1]):
        raise ContractError("TAPR membership crosswalk lacks its reviewed schema observation")

    dictionary = publisher_store.verify_artifact(_DICTIONARY[1])
    entries = [entry for entry in extract_tapr_dictionary(dictionary.read_bytes(), encoding="cp1252") if entry.code == _CODE]
    if [(entry.publisher_type, entry.publisher_description) for entry in entries] != [("Number", _LABEL.replace(":", ""))]:
        raise ContractError("TAPR membership dictionary code, type or publisher heading differs")
    tool = which("pdftotext")
    if tool is None:
        raise ContractError("TAPR membership qualification requires Poppler pdftotext")
    glossary = publisher_store.verify_artifact(_GLOSSARY[1])
    page = check_output([tool, "-f", "28", "-l", "28", "-layout", str(glossary), "-"], encoding="utf-8", timeout=30)
    if not all(term in page for term in ("Student Information (2023–24)", "Membership: Membership differs from enrollment",
                                         "less than two hours per day", "alternative attendance accounting program")):
        raise ContractError("TAPR membership definition differs on the reviewed glossary page")

    parity = validate_source_parity(release, processing_store, edition_ids=[_EDITION.identity], verify_export=True)
    if parity["status"] != "PASS_RAW_PARITY":
        return {"status": "HOLD", "manifest_sha256": MANIFEST, "parity": parity}
    [parity_edition] = parity["editions"]
    lineage = parity_edition["lineage"]
    if (parity_edition["rows"], parity_edition["fields"], lineage["raw_sha256"], lineage["crosswalk_sha256"]) != (
            _ROWS, 242, _TAPR[1], _CROSSWALK[1]):
        raise ContractError("TAPR membership raw parity differs from the reviewed source, schema or coverage")

    tapr = _publisher_rows(publisher_store.verify_artifact(_TAPR[1]))
    snapshot = _publisher_rows(publisher_store.verify_artifact(_SNAPSHOT_DATA[1]),
                               snapshot_header=_snapshot_header(publisher_store.verify_artifact(_SNAPSHOT_LAYOUT[1])))
    expected = {district: token for district, (token, _) in tapr.items()}
    if expected != {district: token for district, (token, _) in snapshot.items()}:
        raise ContractError("TAPR membership counts or district roster differ from the retained Snapshot publisher records")

    dataset, scope = _EDITION.dataset, _EDITION.scope
    if release.observation_years(dataset, _FIELD, scope=scope) != {_FIELD: (2024,)}:
        raise ContractError("TAPR membership series has unexpected years")
    series = release.series(dataset, _FIELD, scope=scope, years=(2024,))
    [source] = series.provenance()["sources"]
    provenance = source["provenance"]
    columns = [item for column in provenance["columns"] for item in column["fields"] if item["field"] == _FIELD]
    if (len(columns) != 1 or (columns[0]["code"], columns[0]["label"], columns[0]["selected"]) != (_CODE, _LABEL, True)
            or not any((item["record_id"], item["artifact_sha256"]) == _TAPR for item in provenance["edition_acquisitions"])):
        raise ContractError("TAPR membership series is not bound to the reviewed publisher column and acquisition")
    rows = series.to_arrow().to_pylist()
    if (len(rows) != _ROWS or {row["measurement_school_year"] for row in rows} != {2024}
            or {row["district_number"]: row[_FIELD] for row in rows} != expected):
        raise ContractError("TAPR membership series does not reproduce the complete original literal counts")
    return {
        "status": "PASS_REVIEWED_NATIVE", "manifest_sha256": MANIFEST, "build_id": _BUILD,
        "qualification_scope": "2023–24 TAPR district all-student membership count only",
        "edition": _EDITION.to_dict(), "year_ending": 2024, "field": _FIELD, "publisher_column": _CODE,
        "raw_parity": parity["coverage"], "original_header_csv": parity_edition["csv_export"],
        "publisher_receipts": list(PUBLISHER_ROOTS), "snapshot_matched_districts": _ROWS,
        "austin_isd": {"district_number": "227901", "count_token": tapr["227901"][0], "tapr_record": tapr["227901"][1]},
        "snapshot_membership_definition_qualified": False, "normalized_values_or_statuses_qualified": False,
    }
