"""Extend the same TAPR membership tables, retaining each edition's publisher terms."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass, replace
from decimal import Decimal
from functools import lru_cache
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from .column_schema import source_schema_fingerprint
from .dataset_metadata import ArtifactRef, DatasetMetadata, EditionKey, ResolvedDataset
from .manifest import ContractError, canonical_json, file_identity
from .native_tapr_membership_history import (
    _COUNT, _FIELD, _PERCENT, _RECORD, _Selection, _column_support, _district, _publish_student_tables, _read_csv,
    _require, _retain,
)
from .native_witnesses import _Rows
from .provenance import ProvenanceStore
from .release import DataRelease, _install_candidate

if TYPE_CHECKING:
    from .tapr_dictionary import TaprDictionaryOccurrence
    import pyarrow as pa

# The language cohort overlaps the ethnicity partition. Never sum it into that partition.
_GROUPS = {
    "IND": ("american_indian", "American Indian", "Native American"),
    "ASI": ("asian", "Asian"),
    "PCI": ("pacific_islander", "Pacific Islander"),
    "TWO": ("two_or_more_races", "Two or More Races"),
    "BLA": ("african_american", "African American"),
    "HIS": ("hispanic", "Hispanic"),
    "WHI": ("white", "White"),
    "LEP": ("eb_students_el", "LEP", "EL", "EB/EL"),
}
_FIELDS = {f"{group[0]}_membership_{unit}": code + unit[0].upper()
           for code, group in _GROUPS.items() for unit in ("count", "percent")}
_BASE = {_FIELD: "ALLC", "economically_disadvantaged_membership_count": "ECOC",
         "economically_disadvantaged_membership_percent": "ECOP", "special_education_membership_count": "SPEC",
         "special_education_membership_percent": "SPEP"}
_OPERATION = "tapr_published_membership_groups_v1"


@lru_cache(maxsize=1)
def _review() -> dict[str, dict]:
    return json.loads(files("teadata").joinpath("reference_cases/tapr_membership_groups.json").read_bytes())["editions"]


def publisher_roots() -> list[str]:
    """Pinned raw tables, dictionaries and independent reports for offline review."""
    roots = {item[k] for item in _review().values()
             for k in ("previous", "report", "replacement", "dictionary", "master") if k in item}
    roots.update(pid for item in _review().values() for pid in item.get("snapshot", {}).values())
    return sorted(roots)


_GRADES = {
    "GEE": ("early_childhood_education", "EE"),
    "GPK": ("pre_kindergarten", "PK"),
    "GP3": ("pre_kindergarten_age_3_and_under", "PK Ages 3 and Under"),
    "GP4": ("pre_kindergarten_age_4_and_over", "PK Ages 4 and Over"),
    "GKN": ("kindergarten", "KG"),
    **{f"G{n:02d}": (f"grade_{n}", f"{n:02d}") for n in range(1, 13)},
}
_GRADE_FIELDS = {f"{name}_membership_{unit}": code + unit[0].upper()
                 for code, (name, _) in _GRADES.items() for unit in ("count", "percent")}
_GRADE_PROJECTION = "tapr_stud_membership_grades_2026_v1"
_GRADE_HEADERS = {
    "state": "de1b5a53019b78b020584e3543d6f7aa6ef096073e2adad4bcded4244f6465ec",
    "district": "bf4c4906b67f9b7a9ad117fa40d3db9b3414661a1ce4e5ca500d69edae9bc067",
    "campus": "7ea346c31c028466cbc056b1e3337a42af016cdd7eb5a8dae769a9efc63b80d1",
}


def _codes(scope: str, *, include_grades: bool = False) -> dict[str, str]:
    fields = _BASE if scope == "region" else _BASE | _FIELDS
    if include_grades:
        fields = fields | _GRADE_FIELDS
    return {name: scope[0].upper() + "PET" + suffix for name, suffix in fields.items()}


def _selection(key: EditionKey, item: dict, acquisition: str, header: list[str]) -> _Selection:
    return _Selection(int(key.edition), key.scope, key.dataset, _FIELD, acquisition, item["header"],
                      header.index(_codes(key.scope)[_FIELD]) + 1, item["rows"], {})


def export_columns(release: DataRelease, artifact: ArtifactRef, headers: list[dict]) -> dict[str, str] | None:
    """Preserve legacy export checks unless the extended membership contract is present."""
    key = artifact.edition
    grades = not _GRADE_FIELDS.keys().isdisjoint(artifact.public_columns)
    if key.table != "student_membership" or (not grades and _FIELDS.keys().isdisjoint(artifact.public_columns)):
        return None
    _require(not grades or key.edition == "2026", "Unreviewed TAPR membership grade edition")
    item = _review().get(f"{key.scope}-{key.edition}")
    if key.edition == "2026":
        item = _stud_export_layout(key.scope, headers, include_grades=grades)
    if item is None:
        raise ContractError("Unreviewed TAPR membership edition")
    _require(key.dataset == f"{key.scope}_tapr_student_membership"
             and key.revision_sha256 == EditionKey.source_revision((item["raw"],)),
             "Unknown TAPR membership subgroup source")
    codes = _codes(key.scope, include_grades=grades)
    expected = dict(codes)
    if key.scope != "state":
        expected[key.scope + "_number"] = key.scope.upper()
    acquisition, = release.catalog.acquisitions(key.dataset, edition=key)
    if key.edition == "2026":
        _check_stud_identity(acquisition["parameters"], grades)
    selection = _selection(key, item, acquisition["record_id"], [h["code"] for h in headers])
    _require(acquisition["artifact"]["sha256"] == item["raw"]
             and (acquisition["parameters"].get("original_publisher_receipt") == item["replacement"]
                  if "replacement" in item else acquisition["record_id"] == item["previous"])
             and len(headers) == len(expected) and {h["field"]: h["code"] for h in headers} == expected
             and set(artifact.public_columns) == set(expected)
             and artifact.contract["key_columns"] == selection.key_columns
             and artifact.contract.get("column_support") == _column_support(selection, tuple(codes)),
             "Extended TAPR membership headers or source bindings differ")
    return {field: "tapr_raw_" + field for field in expected}


def _stud_dictionary(store: ProvenanceStore, key: EditionKey, item: dict) -> tuple[str, Sequence[tuple[str, str | None, str | None]]]:
    from .tapr_dictionary import extract_tapr_dictionary

    record = store.read_record(item["dictionary"])
    year = int(key.edition)
    _require(record["resolved_year"] == year, "TAPR dictionary edition differs")
    raw = store.verify_artifact(record["artifact"]["sha256"]).read_bytes()
    if year < 2024:
        entries = [(r[0], r[1], r[3]) for r in _Rows(raw.decode("cp1252")).rows if len(r) == 4]
    else:
        entries = [(e.code, e.publisher_type, e.publisher_description)
                   for e in extract_tapr_dictionary(raw, encoding="utf-8")]
    inherited = key.scope == "state" and year < 2024
    if inherited:
        guide = store.read_record(item["master"])
        text = store.verify_artifact(guide["artifact"]["sha256"]).read_text(encoding="cp1252")
        _require(guide["resolved_year"] == year and "SPETALLC" in text and "DPETALLC" in text
                 and "district-level element reference" in " ".join(re.sub(r"<[^>]*>", "", text).split()),
                 "Missing TEA state prefix instruction")
    scope = "district" if inherited else key.scope
    return scope, entries


def _dictionary(store: ProvenanceStore, key: EditionKey, item: dict) -> dict[str, dict]:
    year = int(key.edition)
    scope, entries = _stud_dictionary(store, key, item)
    fields = {}
    for name, suffix in _FIELDS.items():
        code = scope[0].upper() + "PET" + suffix
        matches = [(kind, label) for column, kind, label in entries if column == code]
        _require(len(matches) == 1, f"Missing or repeated TAPR dictionary entry for {code}")
        kind, label = matches[0]
        unit = "Count" if suffix.endswith("C") else "Percent"
        _require(label is not None and label.startswith(f"{scope.title()} {year} Student")
                 and any(label.endswith(f" {term} {unit}") for term in _GROUPS[suffix[:3]][1:]),
                 f"TAPR dictionary disagrees with {code} for {year}")
        fields[name] = dict(field=name, code=_codes(key.scope)[name], disposition="fact",
                            dictionary_status="documented", label=label, publisher_type=kind,
                            publisher_description=label)
    return fields


def _append_groups(table: pa.Table, scope: str, header: list[str], rows: list[list[str]], *,
                   include_grades: bool = False) -> pa.Table:
    import pyarrow as pa
    import pyarrow.compute as compute

    pc: Any = compute

    totals = table[_FIELD]
    partition = pa.repeat(pa.scalar(0, type=pa.int64()), len(rows))
    codes = _codes(scope, include_grades=include_grades)
    groups = _GROUPS | _GRADES if include_grades else _GROUPS
    for code, (group, *_) in groups.items():
        for unit, dtype, pattern in (("count", pa.int64(), _COUNT), ("percent", pa.decimal128(4, 1), _PERCENT)):
            name = f"{group}_membership_{unit}"
            i = header.index(codes[name])
            tokens = pa.array([row[i] for row in rows], type=pa.string())
            _require(pc.all(pc.match_substring_regex(tokens, f"^({pattern.pattern})$")).as_py(),
                     f"Unexpected token or mask for {codes[name]}")
            values = pc.cast(tokens, dtype)
            table = (table.append_column(name, values).append_column("tapr_raw_" + name, tokens)
                     .append_column("tapr_status_" + name, pa.repeat(pa.scalar("observed"), len(rows))))
        if code in _GRADES:  # Separate partition, already reconciled by audit_stud_membership_2026.
            continue
        counts = table[f"{group}_membership_count"]
        if code != "LEP":
            partition = pc.add_checked(partition, counts)
        # Compare in tenths using integers. A half step is valid in either direction.
        rates = pc.cast(pc.multiply(values, 10), pa.int64())
        delta = pc.abs_checked(pc.subtract_checked(pc.multiply_checked(rates, totals), pc.multiply_checked(counts, 1000)))
        _require(pc.all(pc.less_equal(counts, totals)).as_py() and pc.max(rates).as_py() <= 1000
                 and pc.all(pc.less_equal(pc.multiply_checked(delta, 2), totals)).as_py(),
                 f"Published {code} count or percent disagrees with membership")
    _require(pc.all(pc.equal(partition, totals)).as_py(), "Ethnicity counts do not partition total membership")
    return table


def _witness(store: ProvenanceStore, item: dict, key: EditionKey, table: pa.Table) -> int:
    """Use report columns independent of the bulk extraction, never the later enrollment columns."""
    scope = key.scope
    ids = table[scope + "_number"].to_pylist() if scope != "state" else [""]
    if "snapshot" in item:
        receipt = store.read_record(item["snapshot"]["data"])
        header, rows = _read_csv(store.verify_artifact(receipt["artifact"]["sha256"]))
        if scope == "state":
            positions = [header.index(k) for k in ("CATEGORY", "SUBCAT") if k in header]
            rows = [r for r in rows if positions and all(r[i] == "State Total (incl Charters)" for i in positions)]
        index = {(_district(r[header.index("DISTRICT")]) if scope == "district" else ""): r for r in rows}
        _require(len(rows) == len(ids) and set(ids) == index.keys(), "Snapshot roster differs")
        for code, group in _GROUPS.items():
            i = header.index("DPET" + code + "P")
            _require([Decimal(index[k][i]) for k in ids] == table[group[0] + "_membership_percent"].to_pylist(),
                     f"Independent Snapshot percentages differ for {code}")
        return len(rows) * len(_GROUPS)
    receipt = store.read_record(item["report"])
    path = store.verify_artifact(receipt["artifact"]["sha256"])
    with path.open("rb") as stream:
        pdf = stream.read(4) == b"%PDF"
    if pdf:
        text = subprocess.check_output(["pdftotext", "-layout", str(path), "-"]).decode()
    else:
        grid = _Rows(path.read_text(encoding="cp1252")).rows
        _require(grid[4] == ["", "Membership", "Enrollment"], "Expected membership before enrollment")
        text = "\n".join("|".join(r) for r in grid)
    edition = f"{int(key.edition) - 1}-{key.edition[-2:]}"
    _require(item["control"] in text and edition in text and "Ethnic Distribution" in text,
             "Named control report or period differs")
    section = text.split("Ethnic Distribution", 1)[1].splitlines()[:22]
    n = ids.index(item["control"])
    for code, group in _GROUPS.items():
        label = r"(?:English Language Learners \(ELL\)|English Learners \(EL\)|EB Students/EL)" if code == "LEP" else group[1]
        pattern = re.compile(rf"^\s*{label}[|\s]+([\d,]+)[|\s]+([\d.]+)%")
        cells = next((match for line in section if (match := pattern.match(line))), None)
        _require(cells is not None and int(cells[1].replace(",", "")) == table[group[0] + "_membership_count"][n].as_py()
                 and Decimal(cells[2]) == table[group[0] + "_membership_percent"][n].as_py(),
                 f"Named {scope} {key.edition} control differs for {code}")
    return len(_FIELDS)


def _mapping(stage: Path, store: ProvenanceStore, key: EditionKey, header: list[str], fields: list[dict],
             digest: str, period: dict) -> tuple[Path, str]:
    scope, year = key.scope, int(key.edition)
    fields.sort(key=lambda f: header.index(f["code"]))
    for position, field in enumerate(fields, 1):
        field["position"] = position
    family = key.table.removeprefix("student_")
    mapping = stage / f"{family}-{scope}-{year}.json"
    mapping.write_text(canonical_json({"schema_version": 2, "mapping_version": 1, "datasets": [{
        "dataset": key.dataset, "edition": key.edition, "source_only": True, "tables": [{
            "table": key.table, "metric_period": period, "fields": fields, "input_sha256": digest,
            "source_schema_sha256": source_schema_fingerprint([f["label"] for f in fields], [f["code"] for f in fields]),
        }]}]}) + "\n", encoding="utf-8")
    mapping_id = store.record_acquisition(mapping, ResolvedDataset(
        f"reference:{key.dataset}:{family}_projection", "reference", year, year, "",
        DatasetMetadata(title=f"Reviewed TAPR {family} columns")))
    return mapping, mapping_id


def _prepare(parent: DataRelease, key: EditionKey, sources: Sequence[ProvenanceStore],
             stage: Path, store: ProvenanceStore, config: dict) -> tuple[_Selection, pa.Table, dict, list[str], str]:
    item = _review()[f"{key.scope}-{key.edition}"]
    year, scope = int(key.edition), key.scope
    view = parent.table(key)
    provenance = view.provenance().to_dict()
    _require(parent.manifest_sha256 == item["parent"]
             and provenance["artifact"]["processing_receipt"] == item["upstream"]
             and [r["record_id"] for r in provenance["edition_acquisitions"]] == [item["previous"]],
             "Select the reviewed offline TAPR membership parent")
    closure = [item["upstream"], item["previous"], *item.get("snapshot", {}).values(),
               *(item[k] for k in ("replacement", "master", "dictionary", "report") if k in item)]
    for record in closure:
        _retain(store, sources, record)
    digest = item["raw"]
    header, rows = _read_csv(store.verify_artifact(digest), item["header"])
    metadata = view.source_metadata().to_dict()
    references = [r for r in metadata["references"] if r["reference_id"] != "membership_projection"]
    acquisition = item["previous"]
    if "replacement" in item:
        old = store.read_record(acquisition)["artifact"]["sha256"]
        original, body = _read_csv(store.verify_artifact(old), item["header"])
        positions = [header.index(code) for code in original]
        _require(len(original) == 42 and len(header) == 56 and len(body) == len(rows)
                 and all([r[i] for i in positions] == old_row for r, old_row in zip(rows, body, strict=True)),
                 "Expanded campus file changed a previously published column")
        acquisition = store.record_acquisition(store.verify_artifact(digest), ResolvedDataset(
            key.dataset, "data_sources", year, year, "", DatasetMetadata(title=metadata["title"],
                version=str(year), period=view.source_metadata().period)),
            parameters={"original_publisher_receipt": item["replacement"]})
        metadata["provenance_ids"] = [acquisition]
        closure.append(acquisition)
        for ref in references:
            if ref["reference_id"] == "publisher_download":
                ref.update(reviewed_sha256=digest, provenance_ids=[item["replacement"]])
    selection = _selection(key, item, acquisition, header)
    table = parent.series(key.dataset, *_BASE, scope=scope, years=(year,)).to_arrow().drop(
        ["measurement_school_year"]).replace_schema_metadata(None).sort_by(_RECORD)
    _require(len(rows) == item["rows"] == len(table)
             and table[_RECORD].to_pylist() == list(range(item["header"] + 1, len(rows) + item["header"] + 1)),
             "TAPR source rows differ from retained membership")
    fields: list[dict[str, Any]] = [{k: f.get(k) for k in ("field", "code", "label", "disposition", "publisher_type",
                                     "publisher_description", "dictionary_status")} for f in view.header_records()]
    for field in fields:
        column = header.index(field["code"])
        _require(table["tapr_raw_" + field["field"]].to_pylist() == [r[column] for r in rows],
                 f"Existing membership column differs for {field['code']}")
    if scope != "region":
        notes = (metadata.get("notes") or "").replace(" Other fields retain unknown units and periods.", "")
        if "master" in item:
            notes += " State fields follow TEA’s state prefix instruction. Dictionary descriptions retain district wording."
        metadata["notes"] = (notes + " These are reported membership counts and percentages. "
                             "TEA calls the language group LEP, EL or EB/EL depending on the edition. "
                             "It overlaps the race and ethnicity groups.").strip()
        if not metadata.get("source_url"):
            metadata["source_url"] = f"https://rptsvr1.tea.texas.gov/perfreport/tapr/{year}/index.html"
        table = _append_groups(table, scope, header, rows)
        additions = _dictionary(store, key, item)
        if item["header"] == 2:
            with store.verify_artifact(digest).open(encoding="cp1252", newline="") as stream:
                labels = next(csv.reader(stream))
            for field in additions.values():
                field["label"] = labels[header.index(field["code"])]
        fields.extend(additions.values())
        for name in additions:
            metadata["metrics"][name] = {"field": name, "unit": name.rsplit("_", 1)[1], "period": metadata["period"]}
        for kind, title in (("dictionary", "TAPR student definitions"), ("master", "TEA state prefix instructions")):
            if kind not in item or any(item[kind] in ref["provenance_ids"] for ref in references):
                continue
            evidence = store.read_record(item[kind])
            references.append({"reference_id": "membership_group_" + kind, "role": "data_dictionary",
                               "title": title, "url": evidence["requested_url"], "provenance_ids": [item[kind]],
                               "reviewed_sha256": evidence["artifact"]["sha256"]})
    mapping, mapping_id = _mapping(stage, store, key, header, fields, digest, metadata["period"])
    for ref in references:
        for pid in ref["provenance_ids"]:
            if pid not in closure:
                _retain(store, sources, pid)
                closure.append(pid)
    metadata["references"] = [*references, {"reference_id": "membership_projection", "role": "schema",
        "path": mapping.name, "provenance_ids": [mapping_id], "reviewed_sha256": file_identity(mapping)["sha256"]}]
    if metadata.get("value_policy"):
        policy = parent.catalog.policy(key.dataset, edition=key).to_dict()
        identifier = policy.pop("policy_id")
        config["value_policies"][identifier] = policy
    config["data_sources"].setdefault(key.dataset, {})[key.edition] = {
        "path": f"provenance/objects/{digest}", "metadata": metadata,
        "reader": {"encoding": "cp1252", "profiles": {"source": {"column_schema": mapping.name}}}}
    recipe = {"operation": _OPERATION, "parent_manifest": parent.manifest_sha256,
              "parent_processing_id": item["upstream"], "publisher_csv_header_row": item["header"],
              "publisher_csv_columns": {f["field"]: header.index(f["code"]) + 1 for f in fields},
              "dictionary_basis": "district_with_state_prefix" if "master" in item else "direct" if scope != "region" else "unchanged"}
    return selection, table, recipe, [*closure, mapping_id], digest


def _keys(release: DataRelease) -> list[EditionKey]:
    return [EditionKey.from_dict({n: row[n] for n in EditionKey.__dataclass_fields__})
            for row in release.catalog.editions(include_metadata=False)]


def materialize_membership_groups(parents: Sequence[DataRelease], sources: Sequence[ProvenanceStore], output: Path) -> Path:
    """Rebuild once from exact predecessors. No downloads or edits to earlier releases."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    _require(len(parents) == 4 and all(p.offline for p in parents)
             and {p.manifest_sha256 for p in parents} == {e["parent"] for e in _review().values()},
             "Select all four reviewed offline TAPR membership parents")
    with TemporaryDirectory(dir=output.parent, prefix=".membership-") as temporary:
        stage = Path(temporary)
        store = ProvenanceStore(stage / "provenance")
        config: dict = {"data_sources": {}, "value_policies": {}}
        prepared = [_prepare(p, k, sources, stage, store, config)
                    for p in sorted(parents, key=lambda p: p.manifest_sha256) for k in _keys(p)]
        manifest = _publish_student_tables(stage, store, config, prepared)
        release = DataRelease(manifest, expected_sha256=file_identity(manifest)["sha256"], offline=True)
        release.verify()
        qualify_membership_groups(release, store)
        _install_candidate(stage, output)
    return output / "release.json"


def qualify_membership_groups(release: DataRelease, store: ProvenanceStore) -> dict[str, Any]:
    """Check the typed observations, all predecessor cells, physical locations and independent controls."""
    import io

    import pyarrow.parquet as pq

    keys = _keys(release)
    _require(release.offline and len(keys) == len(_review())
             and {f"{k.scope}-{k.edition}" for k in keys} == _review().keys(), "Incomplete TAPR membership coverage")
    checks = rows = 0
    totals = {}
    for key in keys:
        item = _review()[f"{key.scope}-{key.edition}"]
        view = release.table(key)
        pid = view.provenance().to_dict()["artifact"]["processing_receipt"]
        closure = store.verify_record_closure([pid])
        metadata = view.source_metadata()
        roots = {item[k] for k in ("upstream", "previous", "report", "replacement", "dictionary", "master") if k in item}
        roots.update(item.get("snapshot", {}).values())
        roots.update(r for ref in metadata.references for r in ref.provenance_ids)
        recipe = closure[pid]["parameters"]["recipe"]
        _require(roots <= closure.keys() and recipe["operation"] == _OPERATION
                 and recipe["parent_processing_id"] == item["upstream"] and recipe["parent_manifest"] == item["parent"]
                 and recipe["publisher_csv_header_row"] == item["header"], "Incomplete TAPR evidence or predecessor link")
        prior, = closure[item["upstream"]]["outputs"].values()
        previous = pq.read_table(store.verify_artifact(prior["sha256"])).replace_schema_metadata(None).sort_by(_RECORD)
        header, body = _read_csv(store.verify_artifact(item["raw"]), item["header"])
        actual = view.to_arrow().replace_schema_metadata(None).sort_by(_RECORD)
        expected = previous if key.scope == "region" else _append_groups(previous, key.scope, header, body)
        _require(len(body) == item["rows"] and set(actual.column_names) == set(expected.column_names)
                 and actual.select(expected.column_names).equals(expected, check_metadata=False),
                 f"Published values or prior fields changed in {key.scope} {key.edition}")
        fields = view.header_records()
        positions = {f["field"]: header.index(f["code"]) + 1 for f in fields}
        _require(positions == recipe["publisher_csv_columns"]
                 and recipe["dictionary_basis"] == ("district_with_state_prefix" if "master" in item
                                                     else "unchanged" if key.scope == "region" else "direct"), "Incorrect physical membership columns")
        if key.scope != "region":
            definitions = _dictionary(store, key, item)
            for name, definition in definitions.items():
                field, = (f for f in fields if f["field"] == name)
                metric = metadata.metrics[name]
                _require(field["publisher_description"] == definition["publisher_description"]
                         and field["code"] == definition["code"] and metric.unit == name.rsplit("_", 1)[1]
                         and metric.period == metadata.period and metric.period.end_year == int(key.edition),
                         "Incorrect membership heading, unit or period")
            checks += _witness(store, item, key, actual)
            rows += len(body)
            totals[key.scope, key.edition] = tuple(sum(actual[f].to_pylist()) for f in _FIELDS if f.endswith("_count"))
        output = io.BytesIO()
        view.to_csv(output, restore_original_headers=True)
        reader = csv.reader(io.StringIO(output.getvalue().decode("utf-8-sig"), newline=""))
        indices = sorted(i - 1 for i in positions.values())
        _require(next(reader) == [header[i] for i in indices] and
                 sorted(reader) == sorted([r[i] for i in indices] for r in body), "Original CSV round trip differs")
    for year in range(2013, 2026):
        _require(totals["campus", str(year)] == totals["district", str(year)] == totals["state", str(year)],
                 f"Published subgroup counts do not reconcile across scopes in {year}")
    return {"status": "PASS_REVIEWED_NATIVE", "manifest_sha256": release.manifest_sha256,
            "build_id": release.build_id, "editions": len(keys), "original_header_csv": True,
            "rows": rows, "added_cells": rows * len(_FIELDS), "independent_controls": checks,
            "qualification_scope": "TAPR 2013–2025 state, district and campus membership groups, retaining two ESC editions"}


# Scientific qualification is specific to this offline child. Publication is a separate decision.
STUD_GRADES_2026_SHA256 = "8e6fbca98b7c06422d0809b6467dc3b821ad39fee9ecbc6356e7413d710d6ed5"
STUD_MEMBERSHIP_2026_SHA256 = "2f98f48afc649fad4779a360de701ec2f04cce463892aa491d09e9c717bcb4f9"

_STUD_2026 = {
    "state": (1,
        "10a1c6507db0c0f9beeaed881e946e2f3e293078dfa7c3ec1f9502fcfba34af8",
        "d380dd82eec2d290037bf99f22cddfa73d6b3de32488142d457729d64b826995"),
    "region": (20,
        "fde4e936913a338b040eb017a2a4db60e6a667886cbf245480d79c2f6901c7f3",
        "05ea8162ea3b4a4ad1b03941753aac4e40c654bc8907a3eac25009586c9ffea8"),
    "district": (1202,
        "d5b02c1fce91870c74ea25510453f6b190532744da4a27f87b3664e8213b1bae",
        "a96d88a43b28f21fdb4bf124623259cbc948d71bbc30d4b36b54998ba0fc956f"),
}


# Reviewed header records include original codes, positions, descriptions, period
# and the input digest. Layout approval never registers a scientific release.
_STUD_HEADERS = {
    "state": "93fb009214f4bf221719da8778ccc4f619a914d1dfbd3c54ffaa2c6dbfa94a09",
    "district": "058da387a3bb52cae9e549cece0dfbbc1f7b5246d8498d99a19c23524da465a6",
    "campus": "b61e35bd7979aeaf21effc52019b9617b57b10b1c5c372958b4dbb13fa147441",
}


def _stud_inputs() -> dict[str, tuple[int, str, str]]:
    from .native_tapr_campus_enrollment import _source

    campus = _source(2026)
    return {**_STUD_2026, "campus": (campus.campuses, campus.csv_receipt, campus.dictionary_receipt)}


def _check_stud_identity(parameters: Mapping[str, Any], grades: bool) -> None:
    _require(parameters.get("projection_id") == _GRADE_PROJECTION if grades else "projection_id" not in parameters,
             "Unexpected STUD membership projection")


def _stud_export_layout(scope: str, headers: list[dict], *, include_grades: bool = False) -> dict:
    approved = _GRADE_HEADERS if include_grades else _STUD_HEADERS
    _require(scope in approved and sha256(canonical_json(headers).encode()).hexdigest() == approved[scope],
             f"Unreviewed TAPR 2026 membership layout for {scope}")
    rows, receipt, _ = _stud_inputs()[scope]
    return {"header": 2, "rows": rows, "raw": headers[0]["input_sha256"], "replacement": receipt}


def _check_rollup(expected: Mapping[str, tuple[int, ...]], actual: Mapping[str, tuple[int, ...]],
                  columns: tuple[str, ...]) -> None:
    _require(expected.keys() == actual.keys(), "TAPR membership rosters differ across reporting levels")
    for identifier, counts in expected.items():
        for code, published, summed in zip(columns, counts, actual[identifier], strict=True):
            _require(published == summed, f"TAPR membership mismatch for {identifier} {code}")


def _grade_positions(scope: str, header: list[str], labels: list[str], definitions: Sequence[TaprDictionaryOccurrence]
                     ) -> dict[str, tuple[int, int]]:
    """Pair the two measures by TEA code, never by adjacent column or consecutive grade."""
    positions = {}
    for code, (_, term) in _GRADES.items():
        if scope != "campus":
            term = term.replace("PK Ages", "PK Count Ages")
        stem = scope[0].upper() + "PET" + code
        for unit in ("Count", "Percent"):
            field = stem + unit[0]
            matches = [entry for entry in definitions if entry.code == field]
            description = f"{scope.title()} 2026 Student Membership {term} {unit}"
            _require(len(matches) == 1 and matches[0].publisher_type == "Number"
                     and matches[0].publisher_description == description and header.count(field) == 1
                     and len(labels) == len(header)
                     and labels[header.index(field)] == description.replace("Membership ", "Membership: "),
                     f"Missing or changed STUD grade definition for {field}")
        positions[code] = (header.index(stem + "C"), header.index(stem + "P"))
    return positions


def _check_grade_row(entity: str, row: list[str], total: int, positions: Mapping[str, tuple[int, int]]) -> None:
    _require(total > 0, f"Nonpositive STUD membership for {entity}")
    counts = {}
    for code, (c, p) in positions.items():
        _require(_COUNT.fullmatch(row[c]) is not None and _PERCENT.fullmatch(row[p]) is not None,
                 f"Missing or malformed STUD grade for {entity} {code}")
        count = counts[code] = int(row[c])
        # Check the publisher's tenths using integer half-up. Always retain the original percentage.
        tenths = int(row[p].replace(".", "")) if "." in row[p] else int(row[p]) * 10
        _require(count <= total and tenths == (2000 * count + total) // (2 * total),
                 f"STUD grade percentage mismatch for {entity} {code}")
    _require(counts.pop("GP3") + counts.pop("GP4") == counts["GPK"], f"PK ages differ for {entity}")
    _require(sum(counts.values()) == total, f"STUD grade partition differs for {entity}")


def audit_stud_membership_2026(store: ProvenanceStore, *, include_grades: bool = False) -> dict[str, int]:
    """Reconcile direct STUD membership counts offline. Never infer rates or admit an edition."""
    from .native_tapr_membership_history import _input
    from .tapr_dictionary import extract_tapr_dictionary

    inputs = _stud_inputs()
    columns = tuple(code[1:] for code in _codes("district").values() if code.endswith("C"))
    terms = {"ALL": ("All Students",), "SPE": ("Special Ed",), "ECO": ("Econ Disadv",),
             **{code: names[1:] for code, names in _GROUPS.items()}}
    if include_grades:
        columns += tuple("PET" + code + "C" for code in _GRADES)
    pattern = {"state": "S", "region": "0[1-9]|1[0-9]|20", "district": "[0-9]{6}", "campus": "[0-9]{9}"}
    levels: dict[str, tuple[int, ...]] = {}
    districts: dict[str, tuple[int, ...]] = {}
    campuses: dict[str, tuple[int, ...]] = {}
    for scope, (size, data, dictionary) in inputs.items():
        for receipt in (data, dictionary):
            _require(store.read_record(receipt)["dataset"] == f"{scope}_tapr_student_profile",
                     f"Wrong STUD source for {scope}")
        definitions = extract_tapr_dictionary(_input(store, dictionary, 2026).read_bytes(), encoding="utf-8")
        header, rows = _read_csv(_input(store, data, 2026), 2)
        _require(len(rows) == size, f"Unexpected {scope} STUD roster")
        grades = {}
        if include_grades:
            with _input(store, data, 2026).open(encoding="cp1252", newline="") as stream:
                grades = _grade_positions(scope, header, next(csv.reader(stream, strict=True)), definitions)
        positions = []
        for suffix in columns:
            if suffix[3:-1] in grades:
                positions.append(grades[suffix[3:-1]][0])
                continue
            code = scope[0].upper() + suffix
            matches = [e for e in definitions if e.code == code]
            _require(len(matches) == 1 and matches[0].publisher_type == "Number"
                     and matches[0].publisher_description in {
                f"{scope.title()} 2026 Student Membership {name} Count" for name in terms[suffix[3:-1]]
            } and code in header, f"Missing or changed STUD definition for {code}")
            positions.append(header.index(code))
        seen: set[str] = set()
        totals = [0] * len(columns)
        key = header.index(scope.upper()) if scope != "state" else None
        operator = header.index("DISTRICT") if scope == "campus" else None
        for row in rows:
            entity = row[key] if key is not None else "S"
            _require(entity not in seen and re.fullmatch(pattern[scope], entity) is not None,
                     f"Invalid or repeated STUD identifier in {scope}")
            seen.add(entity)
            _require(all(_COUNT.fullmatch(row[i]) for i in positions), f"Missing STUD count for {entity}")
            counts = tuple(int(row[i]) for i in positions)
            if grades:
                _check_grade_row(entity, row, counts[columns.index("PETALLC")], grades)
            for i, count in enumerate(counts):
                totals[i] += count
            if scope == "district":
                districts[entity] = counts
            if operator is not None:
                district = row[operator]
                _require(district == entity[:6], f"Campus operator differs for {entity}")
                prior = campuses.get(district, (0,) * len(columns))
                campuses[district] = tuple(a + b for a, b in zip(prior, counts, strict=True))
        levels[scope] = tuple(totals)
    _check_rollup(districts, campuses, columns)
    _check_rollup({level: levels["state"] for level in levels}, levels, columns)
    return dict(zip(columns, levels["state"], strict=True))


# Retained November Student Information reports are independent of the December CSV download.
_STUD_CONTROLS = {
    "state": {
        "S": "d34f50017162d98dd6afb1614de879ac82eec7c5d616e5771cd3e58b77454768",
    },
    "district": {
        "015910": "4447760b6076f43c12d722c9e16cec13c4448adc357742607fc2c1040b6651f5",
        "015911": "6c65087ac3b757efcd68e8dc07fc2d6aa21290f9b9f607f7d6e5510d7d38e168",
        "057829": "726fe51d58608a0066ca3383c1b1472187edd2536f3daad2b8267d9f188e5ab3",
        "211901": "ff959709793c90eca25ec304adcfc32bc6dfe8574ca184b09f7331876bf3b114",
    },
    "campus": {
        "227901119": "426623668283324f62aa63a82b92e454ef3267db6232186aab0306804abab2af",
        "057829001": "ab8f46632a36dd040cbdd516d6bb351302592ca7303a6d5425fe5415fd1b213b",
        "211901101": "a9239d99769bf62ecba05ae28127eb1daa0781adbe89ad516126fe8eaf7d614e",
    },
}


def _check_stud_report(store: ProvenanceStore, scope: str, identifier: str, receipt: str,
                       table: pa.Table, *, include_grades: bool = False) -> int:
    from .tprs_students import _CTE_MEMBERSHIP_GRID, definition, read_student_report

    report = read_student_report(store, receipt, scope=scope, identifier=identifier,
                                 expected_sha256=store.read_record(receipt)["artifact"]["sha256"],
                                 contract=definition() if include_grades else None)
    if include_grades:
        _require(report.grid_sha256 == _CTE_MEMBERSHIP_GRID, "Unreviewed Student Information grade grid")
    index = 0 if scope == "state" else table[scope + "_number"].to_pylist().index(identifier)
    expected = {("membership_total_students_count" if name == _FIELD else
                 "membership_" + name.replace("_membership_", "_")): name for name in _codes(scope)}
    if include_grades:
        # The reports omit nonoffered grades and use single ages, unlike STUD's PK age bands.
        controls = {"227901119": (False, 5), "057829001": (True, 6), "211901101": (True, 4)}
        pk, last = controls[identifier] if scope == "campus" else (True, 12)
        grades = ["kindergarten", *(f"grade_{n}" for n in range(1, last + 1))]
        if pk:
            grades.append("pre_kindergarten")
        if scope != "campus":
            grades.append("early_childhood_education")
        expected.update({f"membership_{g}_{u}": f"{g}_membership_{u}" for g in grades for u in ("count", "percent")})
    seen: set[str] = set()
    for cell in report.cells:
        if cell.geography_role != "local" or cell.field not in expected:
            continue
        _require(cell.field not in seen, f"Duplicate Student Information control for {identifier} {cell.field}")
        seen.add(cell.field)
        name = expected[cell.field]
        _require(cell.population == "membership" and cell.period.end_year == 2026 and not cell.hold
                 and Decimal(cell.raw.replace(",", "").removesuffix("%")) == table[name][index].as_py(),
                 f"Student Information control differs for {identifier} {name}")
    missing = expected.keys() - seen
    _require(not missing, f"Missing Student Information controls for {identifier}: {sorted(missing)}")
    return len(seen)


def _stud_roots(scope: str) -> list[str]:
    _, raw, dictionary = _stud_inputs()[scope]
    roots = [raw, dictionary, *_STUD_CONTROLS[scope].values()]
    if scope == "state":
        roots.extend(_STUD_2026["region"][1:])
    return roots


def stud_membership_publisher_roots() -> list[str]:
    return sorted({root for scope in _STUD_CONTROLS for root in _stud_roots(scope)})


@dataclass(frozen=True)
class _StudProjection:
    selection: _Selection
    key: EditionKey
    digest: str
    header: list[str]
    fields: list[dict]
    table: pa.Table
    independent_controls: int = 0

    def recipe(self) -> dict:
        return {"operation": f"tapr_stud_{self.key.table.removeprefix('student_')}_candidate",
                "publisher_csv_header_row": self.selection.header_record,
                "publisher_csv_columns": {f["field"]: self.header.index(f["code"]) + 1 for f in self.fields},
                "dictionary_basis": "direct"}


def _stud_projection(store: ProvenanceStore, scope: str, *, include_grades: bool = False) -> _StudProjection:
    from .native_tapr_membership_history import _CampusSource, _arrow, _campus_rows, _publisher_rows
    from .tapr_dictionary import extract_tapr_dictionary

    count, raw, dictionary = _stud_inputs()[scope]
    digest = store.read_record(raw)["artifact"]["sha256"]
    data = store.verify_artifact(digest)
    header, rows = _read_csv(data, 2)
    codes = _codes(scope)
    selection = _Selection(2026, scope, scope + "_tapr_student_profile", _FIELD, raw, 2,
                           header.index(codes[_FIELD]) + 1, count, {})
    key = selection.edition_key(digest)
    additions = _dictionary(store, key, {"dictionary": dictionary})
    if scope == "campus":
        base_fields = {name: (code, header.index(code) + 1, name.rsplit("_", 1)[1])
                       for name, code in codes.items() if name not in additions}
        _, base = _campus_rows(store, _CampusSource(selection, digest, base_fields))
    else:
        _, facts, groups = _publisher_rows(data, selection, economic=True, special=True)
        base = _arrow(facts, scope == "district", groups, special=True)
    table = _append_groups(base, scope, header, rows, include_grades=include_grades)
    if include_grades:
        import pyarrow as pa
        codes = _codes(scope, include_grades=True)
        table = pa.Table.from_batches(table.to_batches(max_chunksize=4096))
    controls = sum(_check_stud_report(store, scope, identifier, receipt, table, include_grades=include_grades)
                   for identifier, receipt in _STUD_CONTROLS[scope].items())
    with data.open(encoding="cp1252", newline="") as stream:
        labels = next(csv.reader(stream, strict=True))
    definitions = extract_tapr_dictionary(
        store.verify_artifact(store.read_record(dictionary)["artifact"]["sha256"]).read_bytes(), encoding="utf-8")
    fields: list[dict] = []
    for name, code in (codes | {k: scope.upper() for k in selection.key_columns}).items():
        entry = None
        if name in codes:
            entry, = (e for e in definitions if e.code == code)
        fields.append({"field": name, "code": code, "label": labels[header.index(code)],
                       "disposition": "fact" if entry else "identity",
                       "dictionary_status": "documented" if entry else "not_applicable",
                       "publisher_type": entry.publisher_type if entry else None,
                       "publisher_description": entry.publisher_description if entry else None})
    return _StudProjection(selection, key, digest, header, fields, table, controls)


def _prepare_stud(stage: Path, store: ProvenanceStore, scope: str, config: dict, *, include_grades: bool = False
                  ) -> tuple[_Selection, pa.Table, dict, list[str], str]:
    projection = _stud_projection(store, scope, include_grades=include_grades)
    return _stage_stud(stage, store, config, projection, _stud_inputs()[scope][2], _stud_roots(scope),
                       _codes(scope, include_grades=include_grades),
                       projection_id=_GRADE_PROJECTION if include_grades else None)


def _stage_stud(stage: Path, store: ProvenanceStore, config: dict, projection: _StudProjection,
                dictionary: str, closure: Sequence[str], fields: Mapping[str, str],
                *, projection_id: str | None = None
                ) -> tuple[_Selection, pa.Table, dict, list[str], str]:
    selection, key, digest = projection.selection, projection.key, projection.digest
    year, scope = selection.year, selection.scope
    family = key.table.removeprefix("student_")
    raw = selection.acquisition
    dataset = key.dataset
    title = f"{year - 1}–{year % 100:02d} TAPR {scope.title()} Student Information"
    period = selection.period.to_dict()
    mapping, mid = _mapping(stage, store, key, projection.header, projection.fields, digest, period)
    parameters = {"original_publisher_receipt": raw}
    if projection_id is not None:
        parameters["projection_id"] = projection_id
    bound = store.record_acquisition(store.verify_artifact(digest), ResolvedDataset(dataset, "data_sources", year, year, "",
        DatasetMetadata(title=title, version=str(year), period=selection.period)), parameters=parameters)
    references = [{"reference_id": f"{family}_projection", "role": "schema", "path": mapping.name,
                   "reviewed_sha256": file_identity(mapping)["sha256"], "provenance_ids": [mid]}]
    for receipt in closure:
        record = store.read_record(receipt)
        references.append({"reference_id": "source_" + receipt[:10],
                           "role": "data_dictionary" if receipt in (dictionary, _STUD_2026["region"][2]) else "source_notes",
                           "title": record["source_metadata"]["title"], "url": record["requested_url"],
                           "reviewed_sha256": record["artifact"]["sha256"], "provenance_ids": [receipt]})
    config["data_sources"].setdefault(dataset, {})[str(year)] = {
        "path": f"provenance/objects/{digest}",
        "reader": {"encoding": "cp1252", "profiles": {"source": {"column_schema": mapping.name}}},
        "metadata": {"title": title, "publisher": "Texas Education Agency", "version": str(year),
                     "source_url": f"https://rptsvr1.tea.texas.gov/perfreport/tapr/tapr_dd_download.html?year={year}",
                     "period": period, "identifiers": selection.key_columns, "references": references,
                     "provenance_ids": [bound], "metrics": {
                         name: {"field": name, "unit": name.rsplit("_", 1)[1], "period": period} for name in fields}}}
    return replace(selection, acquisition=bound), projection.table, projection.recipe(), [*closure, mid, bound], digest


def _check_stud_exports(release: DataRelease, retained: ProvenanceStore, *,
                        include_grades: bool = False) -> list[EditionKey]:
    import io

    keys = _keys(release)
    _require(len(keys) == 3 and {k.scope for k in keys} == set(_STUD_CONTROLS), "Incomplete STUD candidate")
    for key in keys:
        view = release.table(key)
        _require(key.edition == "2026", "Unexpected STUD year")
        _stud_export_layout(key.scope, view.header_records(), include_grades=include_grades)
        output_csv = io.BytesIO()
        view.to_csv(output_csv, restore_original_headers=True)
        output_csv.seek(0)
        reader = csv.reader(io.TextIOWrapper(output_csv, encoding="utf-8-sig", newline=""), strict=True)
        digest = view.header_records()[0]["input_sha256"]
        with retained.verify_artifact(digest).open(encoding="cp1252", newline="") as stream:
            source = csv.reader(stream, strict=True)
            next(source)
            header = next(source)
            positions = [header.index(f["code"]) for f in view.header_records()]
            _require(positions == sorted(positions) and next(reader) == [header[i] for i in positions]
                     and all(next(reader, None) == [row[i] for i in positions] for row in source)
                     and next(reader, None) is None, f"STUD CSV round trip differs for {key.scope}")
    return keys


def prepare_stud_membership_2026(store: ProvenanceStore, output: Path, *, include_grades: bool = False) -> Path:
    """Build a private offline candidate. Never update a normal release or its verification registry."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent, prefix=".stud-") as temporary:
        stage = Path(temporary)
        retained = ProvenanceStore(stage / "provenance")
        for receipt in stud_membership_publisher_roots():
            retained.copy_record_from(store, receipt)
        audit_stud_membership_2026(retained, include_grades=include_grades)
        config: dict = {"data_sources": {}, "value_policies": {}}
        prepared = [_prepare_stud(stage, retained, scope, config, include_grades=include_grades)
                    for scope in _STUD_CONTROLS]
        manifest = _publish_student_tables(stage, retained, config, prepared)
        release = DataRelease(manifest, expected_sha256=file_identity(manifest)["sha256"], offline=True)
        release.verify()
        keys = _check_stud_exports(release, retained, include_grades=include_grades)
        tables = {selection.scope: table for selection, table, *_ in prepared}
        for key in keys:
            _check_stud_table(release.table(key).to_arrow(), tables[key.scope], key.scope)
        _install_candidate(stage, output)
    return output / "release.json"


def _check_stud_table(actual: pa.Table, expected: pa.Table, scope: str) -> None:
    # Column order in the leaf is immaterial. Source row and token order are exact.
    _require(len(actual.column_names) == len(expected.column_names)
             and set(actual.column_names) == set(expected.column_names)
             and actual.select(expected.column_names).equals(expected, check_metadata=False),
             f"STUD typed observations or source records differ for {scope}")


def qualify_stud_membership_2026(release: DataRelease, store: ProvenanceStore) -> dict[str, Any]:
    """Replay one exact reviewed child. Both projections use the same original publisher edition keys."""
    grades = release.manifest_sha256 == STUD_GRADES_2026_SHA256
    _require(release.offline and (grades or release.manifest_sha256 == STUD_MEMBERSHIP_2026_SHA256),
             "Select the reviewed offline TAPR 2026 membership release")
    release.verify()
    totals = audit_stud_membership_2026(store, include_grades=grades)
    keys = _check_stud_exports(release, store, include_grades=grades)
    rows = controls = 0
    for key in keys:
        scope = key.scope
        projection = _stud_projection(store, scope, include_grades=grades)
        _require(key == projection.key, f"Incorrect STUD edition for {scope}")
        view = release.table(key)
        metadata = view.source_metadata()
        bound, = release.catalog.acquisitions(key.dataset, edition=key)
        _check_stud_identity(bound["parameters"], grades)
        pid = view.provenance().to_dict()["artifact"]["processing_receipt"]
        closure = store.verify_record_closure([pid])
        roots = set(_stud_roots(scope))
        references = {r for ref in metadata.references for r in ref.provenance_ids}
        _require(roots <= references <= closure.keys()
                 and bound["record_id"] in closure and bound["artifact"]["sha256"] == projection.digest
                 and bound["parameters"]["original_publisher_receipt"] == projection.selection.acquisition
                 and closure[pid]["parameters"]["recipe"] == projection.recipe(),
                 f"Incorrect STUD evidence or column recipe for {scope}")
        fields = view.header_records()
        expected = {f["field"]: f for f in projection.fields}
        codes = _codes(scope, include_grades=grades)
        _require(set(metadata.metrics) == codes.keys() and metadata.period == projection.selection.period
                 and all(m.period == metadata.period and m.unit == name.rsplit("_", 1)[1]
                         for name, m in metadata.metrics.items())
                 and all(expected[f["field"]].items() <= f.items() for f in fields),
                 f"Incorrect STUD dictionary, period or unit for {scope}")
        actual = view.to_arrow()
        _check_stud_table(actual, projection.table, scope)
        if grades and scope == "campus":
            _check_grade_control(actual)
        rows += len(projection.table)
        controls += projection.independent_controls
    _require(rows == 10308 and controls == (358 if grades else 168), "Incomplete STUD control coverage")
    return {"status": "PASS_REVIEWED_NATIVE", "manifest_sha256": release.manifest_sha256,
            "build_id": release.build_id, "editions": len(keys), "original_header_csv": True,
            "rows": rows, "membership_cells": rows * len(_codes("state", include_grades=grades)),
            "independent_controls": controls,
            "state_membership": totals["PETALLC"],
            "qualification_scope": ("2025–26 TAPR state, district and campus membership including grade and PK bands"
                                    if grades else "2025–26 TAPR state, district and campus membership only")}


def _check_grade_control(table: pa.Table) -> None:
    # Direct STUD source sentinels. Single-age TPRS cells cannot attest to the two age bands.
    row = table["campus_number"].to_pylist().index("057829001")
    for group, count, percent in (
        ("pre_kindergarten", "126", "14.4"), ("pre_kindergarten_age_3_and_under", "44", "5"),
        ("pre_kindergarten_age_4_and_over", "82", "9.4"), ("grade_12", "0", "0"),
    ):
        for unit, token in (("count", count), ("percent", percent)):
            name = f"{group}_membership_{unit}"
            _require(table["tapr_raw_" + name][row].as_py() == token
                     and table["tapr_status_" + name][row].as_py() == "observed",
                     f"Direct STUD control differs for 057829001 {name}")
