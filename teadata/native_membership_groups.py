"""Extend the same TAPR membership tables, retaining each edition's publisher terms."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
from decimal import Decimal
from functools import lru_cache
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
    _COUNT, _FIELD, _PERCENT, _RECORD, _Selection, _column_support, _district, _publish_membership, _read_csv,
    _require, _retain,
)
from .native_witnesses import _Rows
from .provenance import ProvenanceStore
from .release import DataRelease, _install_candidate

if TYPE_CHECKING:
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


def _codes(scope: str) -> dict[str, str]:
    return {name: scope[0].upper() + "PET" + suffix
            for name, suffix in (_BASE if scope == "region" else _BASE | _FIELDS).items()}


def _selection(key: EditionKey, item: dict, acquisition: str, header: list[str]) -> _Selection:
    return _Selection(int(key.edition), key.scope, key.dataset, _FIELD, acquisition, item["header"],
                      header.index(_codes(key.scope)[_FIELD]) + 1, item["rows"], {})


def export_columns(release: DataRelease, artifact: ArtifactRef, headers: list[dict]) -> dict[str, str] | None:
    """Preserve legacy export checks unless the extended membership contract is present."""
    key = artifact.edition
    if key.table != "student_membership" or not set(_FIELDS).intersection(artifact.public_columns):
        return None
    item = _review().get(f"{key.scope}-{key.edition}")
    if item is None:
        raise ContractError("Unreviewed TAPR membership edition")
    _require(key.dataset == f"{key.scope}_tapr_student_membership"
             and key.revision_sha256 == EditionKey.source_revision((item["raw"],)),
             "Unknown TAPR membership subgroup source")
    codes = _codes(key.scope)
    expected = dict(codes)
    if key.scope != "state":
        expected[key.scope + "_number"] = key.scope.upper()
    acquisition, = release.catalog.acquisitions(key.dataset, edition=key)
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


def _dictionary(store: ProvenanceStore, key: EditionKey, item: dict) -> dict[str, dict]:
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


def _append_groups(table: pa.Table, scope: str, header: list[str], rows: list[list[str]]) -> pa.Table:
    import pyarrow as pa
    import pyarrow.compute as compute

    pc: Any = compute

    totals = table[_FIELD]
    partition = pa.repeat(pa.scalar(0, type=pa.int64()), len(rows))
    codes = _codes(scope)
    for code, (group, *_) in _GROUPS.items():
        for unit, dtype, pattern in (("count", pa.int64(), _COUNT), ("percent", pa.decimal128(4, 1), _PERCENT)):
            name = f"{group}_membership_{unit}"
            i = header.index(codes[name])
            tokens = pa.array([row[i] for row in rows], type=pa.string())
            _require(pc.all(pc.match_substring_regex(tokens, f"^({pattern.pattern})$")).as_py(),
                     f"Unexpected token or mask for {codes[name]}")
            values = pc.cast(tokens, dtype)
            table = (table.append_column(name, values).append_column("tapr_raw_" + name, tokens)
                     .append_column("tapr_status_" + name, pa.repeat(pa.scalar("observed"), len(rows))))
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
    fields.sort(key=lambda f: header.index(f["code"]))
    for position, field in enumerate(fields, 1):
        field["position"] = position
    mapping = stage / f"membership-{scope}-{year}.json"
    mapping.write_text(canonical_json({"schema_version": 2, "mapping_version": 1, "datasets": [{
        "dataset": key.dataset, "edition": key.edition, "source_only": True, "tables": [{
            "table": key.table, "metric_period": metadata["period"], "fields": fields, "input_sha256": digest,
            "source_schema_sha256": source_schema_fingerprint([f["label"] for f in fields], [f["code"] for f in fields]),
        }]}]}) + "\n", encoding="utf-8")
    mapping_id = store.record_acquisition(mapping, ResolvedDataset(
        f"reference:{key.dataset}:membership_projection", "reference", year, year, "",
        DatasetMetadata(title="Reviewed TAPR membership columns")))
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
        manifest = _publish_membership(stage, store, config, prepared)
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


# Independent STUD intake. These receipts do not extend the published edition registry.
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


def _check_rollup(expected: Mapping[str, tuple[int, ...]], actual: Mapping[str, tuple[int, ...]],
                  columns: tuple[str, ...]) -> None:
    _require(expected.keys() == actual.keys(), "TAPR membership rosters differ across reporting levels")
    for identifier, counts in expected.items():
        for code, published, summed in zip(columns, counts, actual[identifier], strict=True):
            _require(published == summed, f"TAPR membership mismatch for {identifier} {code}")


def audit_stud_membership_2026(store: ProvenanceStore) -> dict[str, int]:
    """Reconcile direct STUD membership counts offline. Never infer rates or admit an edition."""
    from .native_tapr_campus_enrollment import _source
    from .native_tapr_membership_history import _input
    from .tapr_dictionary import extract_tapr_dictionary

    campus = _source(2026)
    inputs = {**_STUD_2026, "campus": (campus.campuses, campus.csv_receipt, campus.dictionary_receipt)}
    columns = tuple(code[1:] for code in _codes("district").values() if code.endswith("C"))
    terms = {"ALL": ("All Students",), "SPE": ("Special Ed",), "ECO": ("Econ Disadv",),
             **{code: names[1:] for code, names in _GROUPS.items()}}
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
        positions = []
        for suffix in columns:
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
