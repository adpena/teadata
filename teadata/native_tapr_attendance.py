"""Seal the selected historical TAPR attendance leaves for later composition."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
from importlib.resources import files
import json
from pathlib import Path
import platform
import re
from shutil import copyfile, which
from subprocess import SubprocessError, check_output
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlsplit

from .column_schema import source_schema_fingerprint
from .dataset_metadata import (ArtifactRef, DatasetMetadata, EditionKey, ReferenceDocument, ResolvedDataset,
                               STATEWIDE_SINGLETON_GRAIN)
from .manifest import BuildRecorder, ContractError, canonical_json
from .native_witnesses import _Rows
from .provenance import ProvenanceStore
from .release import DataRelease, _install_candidate, publish_release
from .tapr_attendance import (ARCHIVE_EDITION_BY_YEAR, ARCHIVE_EDITIONS, HISTORICAL_LEP_EDITIONS,
                              CHRONIC_ARCHIVE_EDITION_BY_YEAR, _ESC_2023_RECEIPT, _ESC_2023_SHA,
                              _chronic_cohorts, _chronic_request, _attendance_fields, _chronic_fields,
                              _measurement_year, _reviewed_request, archival_download_selection,
                              attendance_batches, attendance_table_name, chronic_absence_batches,
                              attendance_scopes, chronic_archive_scopes, chronic_archive_table, is_archive_attendance,
                              is_archive_chronic_absence)
from .teadata_config import load_config, load_config_bytes
from .values import ValuePolicy

if TYPE_CHECKING:
    import pyarrow as pa


_LEGACY_MASKING = "d6e0ebd212d2ff9059be932b3d8e56d575b18608029affb2f12f24269cf6089d"
_REMOTE_GUIDANCE = "0a48b8e0eca0e5146cae8e1178ae653ce327bb48387598b7dbfb060aebf442c6"
_TEA_REPORTS = "https://rptsvr1.tea.texas.gov"
_BROKER = _TEA_REPORTS + "/cgi/sas/broker"
_CHRONIC_GROUPS = {(2024, "region"): "35ad6da4b406ab9f15e0dc4766c1dc9fae203c0f5e92eb2cba3bcee23d0b5f0c"}
_GROUP_WITNESSES = {
    (2024, "state"): "a2f3017c282715239d79f70ae99b63730e5bab6b8f9ac245472b50717d8cdd15",
    (2024, "region"): "d52128f7e33ef6506e92fa0a7b7c5f096e04e88d4e429b8d0fa03992c8971d06",
    (2025, "state"): "eaf7bfbefd3a72591a25e749bac770df2dd67d2a48c1246dabf903b57d6abaaf",
    (2025, "region"): "df53fed1cc8d13c602d472f91df4b7c2f6ce35096ab69a22ac825ed8cf512d30",
}
_GEOGRAPHY = {
    "state": ("S", "State", ()),
    "region": ("13", "Region 13", ("Region 13",)),
    "district": ("227901", "Austin Isd", ("Region 13", "District")),
    "campus": ("227901002", "Austin H S", ("District", "Campus")),
}
_NAMED_SUBGROUPS = {
    "AfricanAmerican": "african_american", "Hispanic": "hispanic", "White": "white",
    "AmericanIndian": "american_indian", "Asian": "asian", "PacificIslander": "pacific_islander",
    "TwoorMoreRaces": "two_or_more_races", "SpecialEd": "special_education",
    "EconDisadv": "economically_disadvantaged",
}
_WITNESSES = {
    (2026, "campus"): "c149e0f8cf62775bf521793644afaf054c2c053b3ed0d6e3452db5a8c0336215",
    (2021, "state"): "7962e62ceae0dbb16c3a115aff7adf8ff4d7b220ad41072e070749b8b2e4ab30",
    (2021, "region"): "a8bf1714e530561decd86eb67633d29d0759122ce5d2e99f7eedf6f02319f6ac",
    (2021, "district"): "93f3909887653ea08fd425b3dbebf48a28609be75db5c24db3e5d220f1cee48e",
    (2021, "campus"): "a290d5f4d89783cdb59f033528abaa880541f550e9c6aeeabf4594aeec97653b",
    (2023, "state"): "aedc4aa2803eae46a3b166b31d36856217ae54ef1af42e79cc61df4b5a6555ea",
    (2023, "region"): "f27eb1cc13bf0416da7ff7d5c55df202033d66699e7a00916cd780f7e52ec932",
    (2023, "district"): "950276eacae3364c65d76ef74059adf373c3739ec9a0665ab30ec0569f6c691f",
    (2023, "campus"): "246e63a10765acfaf1d3ab026921ee1086dc50dbb6145aa535f528f5ce2e0670",
    (2024, "state"): "30ae14e8584dfc31b1cabaf6f96f6b9f074dc6c5f51da3b71f60b91f5d942b3f",
    (2024, "region"): "244b95dc860a4f0e1137270f5d06e5e145bd14fd3bad9ebfa6f59fdebc7b4d18",
    (2024, "district"): "5cff192a0cdf45f56673d620e8ee25d5942c671101bf1607163687d1971407d7",
    (2024, "campus"): "de8ed8ce27bc2c9dfadfcfaa0c3d49cfae859b88d91e1721d4355551bf53d718",
    (2025, "state"): "d84d8dc891072a2e4fe306ea6398db097a58aef4b323e4e65bb9744625959d91",
    (2025, "region"): "0a2802c1a39b3953a20553e1a2aac2fd3c7976ad2f6d8971155084b006ef7f4a",
    (2025, "district"): "f54fd6cc11aed8cb4680fbb5c4591d2caa7fd26ea196c8ad324ca14bada6a61d",
    (2025, "campus"): "430eeb7690c90130c73eea9c49f296a578abad5ac0be0ebdd7ac665efe8bfd17",
}
_LOCAL = ((2025, "district"), (2025, "campus"))
_EXPANSION = tuple(pair for pair in _WITNESSES if pair not in _LOCAL and pair[0] in {2024, 2025})


def _archive_cohort(edition: int) -> tuple[tuple[int, str], ...]:
    return tuple((edition, scope) for scope in attendance_scopes(edition))


def _school_year_label(end: int) -> str:
    return f"{end - 1}-{end % 100:02d}"


@lru_cache(maxsize=1)
def _history_evidence() -> dict[str, Any]:
    return json.loads(files("teadata").joinpath("reference_cases/tapr_attendance_history.json").read_bytes())


def _witness_id(edition: int, scope: str) -> str:
    if edition in HISTORICAL_LEP_EDITIONS:
        return _history_evidence()["witnesses"][str(edition)][scope]
    return _WITNESSES[edition, scope]


def _historical_named_label(edition: int) -> str:
    return "EL" if edition == 2019 else "ELL"


def _archive_policy() -> dict[str, Any]:
    return {"reference_id": "masking", "tokens": {
        "-1": {"status": "suppressed", "reason": "publisher_small_membership_days"},
        "": {"status": "missing", "reason": "publisher_blank"},
        ".": {"status": "not_applicable", "reason": "publisher_no_membership_days"},
    }}


def _chronic_policy() -> dict[str, Any]:
    return {"reference_id": "masking", "tokens": {
        "-1": {"status": "suppressed", "reason": "publisher_small_population"},
        "-3": {"status": "suppressed", "reason": "publisher_secondary_masked_operand"},
        "": {"status": "missing", "reason": "source_cell_blank_meaning_unverified"},
        ".": {"status": "not_applicable", "reason": "publisher_zero_denominator"},
    }}


def _chronic_notes(year: int) -> str:
    notes = (f"Original TAPR chronic absence for {_school_year_label(year)}. The rate covers K–12 students enrolled "
            "for at least ten days who missed at least ten percent of enrolled days. TEA sometimes publishes "
            "the rate with both operands masked. A blank source token carries no assertion about the eligible population.")
    if year == 2021:
        notes += " TEA issued separate attendance collection guidance for remote instruction during this school year."
    return notes


def _unit(measure: str, chronic: bool) -> str:
    if measure == "percent":
        return "percent"
    return "count" if chronic else "student_days"


def _verify_campus_attendance_references(store: ProvenanceStore, references: dict[str, ReferenceDocument]) -> None:
    text = " ".join(_pdf_text(_reference_path(store, references["glossary"])).split())
    if ("Only students in grades 1-12 are included in the calculation." not in text
            or "students in grades 1-12 were present during the 2025-26 school year" not in text
            or "students in grades 1-12 were in membership during the 2025-26 school year" not in text):
        raise ContractError("TAPR attendance glossary differs from the reviewed grades or days in membership")
    rows = _Rows(_reference_path(store, references["masking"]).read_text(encoding="latin-1")).rows
    if not any(row[-3:] == ["*", "-1", "Denominator (days membership) is less than 900 (excluding 0)."]
               for row in rows):
        raise ContractError("TAPR attendance masking evidence differs from the reviewed membership threshold")


def _verify_chronic_references(store: ProvenanceStore, references: dict[str, ReferenceDocument]) -> None:
    text = " ".join(_pdf_text(_reference_path(store, references["glossary"])).split())
    if not re.search(r"Chronic Absenteeism: The unduplicated number of K[–-]12 students enrolled "
                     r"for at least 10 days and absent for 10 percent or more days\.", text):
        raise ContractError("TAPR chronic absence glossary differs from the reviewed population or threshold")
    rows = _Rows(_reference_path(store, references["masking"]).read_text(encoding="latin-1")).rows
    if (not any(row and row[0] == "-3" and "rate remains unmasked" in row[-1] for row in rows)
            or not any(row[-3:] == ["*", "-1", "Denominator is 1, 2, 3, or 4."] for row in rows)
            or not any(row[-3:] == ["–", "•", "Denominator is 0."] for row in rows)):
        raise ContractError("TAPR chronic absence masking evidence differs from the reviewed policy")


def _scope_notes(edition: int, year: int) -> str:
    notes = ("Grades 1–12. Original published rates and day operands. Uniform -1 triples are "
             "suppressed and blank triples are missing.")
    if edition not in ARCHIVE_EDITIONS:
        return notes + " Each denominator retains its literal Days Membership heading, including fields omitted from the publisher dictionary."
    notes += " Uniform dot triples mean no membership days. The original legacy export has a single code header."
    if edition in HISTORICAL_LEP_EDITIONS:
        return notes + (
            f" The {_school_year_label(year)} measure covers the full school year. The historical L0 subgroup is"
            f" labeled LEP in TEA's field dictionary and {_historical_named_label(edition)} in its named report."
        )
    if year == 2021:
        return notes + " The 2020–21 reporting rules included remote synchronous and asynchronous attendance."
    if year == 2020:
        return notes + " TEA calculated 2019–20 attendance through the fourth six-week period due to COVID-19."
    if year == 2019:
        return notes + " The 2018–19 attendance measure covers the full school year."
    return notes


def _pdf_text(path: Path) -> str:
    tool = which("pdftotext")
    if tool is None:
        raise ContractError("Historical TAPR attendance qualification requires Poppler pdftotext")
    try:
        return check_output([tool, "-layout", "-enc", "UTF-8", str(path), "-"], encoding="utf-8", timeout=30)
    except (OSError, SubprocessError, UnicodeError) as error:
        raise ContractError("Historical TAPR attendance PDF could not be read") from error


def _historical_request(url: str, *, edition: int, scope: str, identifier: str) -> None:
    parsed = urlsplit(url)
    pdf = archival_download_selection(edition) == "PERF"
    if pdf and scope in {"state", "region"}:
        path = "state.pdf" if scope == "state" else f"static/region/region{identifier}.pdf"
        if url != f"{_TEA_REPORTS}/perfreport/tapr/{edition}/{path}":
            raise ContractError(f"Unexpected historical TAPR attendance PDF request for {scope}")
        return
    expected = {"_debug": "0", "_program": "perfrept.perfmast.sas", "_service": "marykay",
                "level": scope, "namenum": "" if scope == "state" else identifier, "single": "N"}
    search = "campnum" if scope == "campus" else "distnum"
    if pdf:
        expected.update(prgopt=f"{edition}/tapr/tapr.sas", ptype="P", search=search, year4=str(edition),
                        year2=f"{edition % 100:02d}", title=f"{edition} Texas Academic Performance Reports")
    else:
        expected.update(prgopt=f"{edition}/tapr/attendgrad.sas", ptype="H", app="PUBLIC", batch="N")
        expected.update({"region": identifier} if scope == "region" else {"search": search})
    if (parsed._replace(query="").geturl() != _BROKER
            or parse_qs(parsed.query, keep_blank_values=True) != {key: [value] for key, value in expected.items()}):
        raise ContractError(f"Unexpected historical TAPR attendance broker request for {scope}")


def _historical_named_rows(
    path: Path, *, edition: int, scope: str, identifier: str, benchmarks: tuple[str, ...],
) -> list[list[str]]:
    report_year = _school_year_label(edition)
    heading_name = f"{report_year} {scope.title()} Attendance"
    geography = {
        "campus": f"Campus Number: {identifier}",
        "district": f"District Number: {identifier}",
        "region": f"REGION {identifier}: AUSTIN",
        "state": "Texas Academic Performance Report",
    }[scope]
    label = _historical_named_label(edition)
    if archival_download_selection(edition) == "PERF":
        pages = _pdf_text(path).split("\f")
        sections = [(page, i) for page in pages for i, line in enumerate(page.splitlines())
                    if line.strip() == "Attendance Rate"]
        if len(sections) != 1:
            raise ContractError("Historical TAPR named PDF needs one Attendance Rate section")
        page, section = sections[0]
        lines = page.splitlines()
        text = " ".join(page.split())
        header = [line.split() for line in lines[:section] if line.strip()][-2:]
        expected_upper = "African American Pacific Two or Special Econ".split()
        expected_lower = (
            " ".join(("State", *benchmarks))
            + f" American Hispanic White Indian Asian Islander More Races Ed Disadv {label}"
        ).split()
        if (f"{heading_name} and Postsecondary Readiness" not in text or geography not in text
                or header != [expected_upper, expected_lower]):
            raise ContractError(f"Historical TAPR named PDF geography or subgroup grid differs for {scope}")
        return [line.split() for line in lines[section + 1:section + 3]]

    rows = [row for row in _Rows(path.read_text(encoding="latin-1")).rows if row]
    sections = [i for i, row in enumerate(rows) if row == ["Attendance Rate"]]
    if len(sections) != 1 or sections[0] < 5:
        raise ContractError("Historical TAPR named HTML needs one Attendance Rate section")
    section = sections[0]
    prefix = ("Region",) if scope == "region" else benchmarks
    heading = ["", "State", *(value.replace(" ", "") for value in prefix), *_NAMED_SUBGROUPS, label]
    titles = {value for row in rows[:section - 1] for value in row}
    if (f"{heading_name}, Graduation, and Dropout Rates" not in titles or geography not in titles
            or [value.replace(" ", "") for value in rows[section - 1]] != heading):
        raise ContractError(f"Historical TAPR named HTML geography or subgroup grid differs for {scope}")
    return rows[section + 1:section + 3]


def _named_match(
    store: ProvenanceStore, scope: str, table: pa.Table, *, edition: int, measurement_year: int,
    chronic: bool = False,
) -> tuple[str, str, str, int]:
    import pyarrow.compute as pc

    identifier, name, benchmarks = _GEOGRAPHY[scope]
    receipt = _witness_id(edition, scope)
    record = store.read_record(receipt)
    if record["method"] != "download" or record["downloaded_at"] is None:
        raise ContractError(f"Unexpected TAPR named attendance witness for {scope}")
    raw = store.verify_artifact(record["artifact"]["sha256"])
    offset = 1 + len(benchmarks)
    headings = {**_NAMED_SUBGROUPS, "EB/EL": "eb_el"}
    if edition == 2026:
        headings["G/T"] = "gifted_talented"
    if edition in HISTORICAL_LEP_EDITIONS:
        _historical_request(record["requested_url"], edition=edition, scope=scope, identifier=identifier)
        rows = _historical_named_rows(raw, edition=edition, scope=scope, identifier=identifier, benchmarks=benchmarks)
        headings = {**_NAMED_SUBGROUPS, _historical_named_label(edition): "lep"}
        periods = {_school_year_label(year) for year, report in ARCHIVE_EDITION_BY_YEAR.items() if report == edition}
        if len(rows) != 2 or {row[0] for row in rows if row} != periods:
            raise ContractError(f"Historical TAPR named report periods differ for {scope}")
    else:
        rows = _current_named_rows(raw, record["requested_url"], edition=edition, scope=scope,
                                  identifier=identifier, name=name, benchmarks=benchmarks, headings=headings,
                                  title="Chronic Absenteeism" if chronic else "Attendance Rate")
    selected_period = [row for row in rows if row and row[0] == _school_year_label(measurement_year)]
    if len(selected_period) != 1 or len(selected_period[0]) != offset + 1 + len(headings):
        raise ContractError(f"TAPR named report measurement period or width differs for {scope}")
    rate_row, = selected_period
    selected = table if scope == "state" else table.filter(pc.call_function("equal", [table[f"{scope}_number"], identifier]))
    if selected.num_rows != 1:
        raise ContractError(f"TAPR named report rate row differs for {scope} {identifier}")
    prefix = "chronic_absence" if chronic else "attendance"
    for population, display in zip(("all_students", *headings.values()), rate_row[offset:], strict=True):
        status = selected[f"attendance_status_{prefix}_{population}_percent"][0].as_py()
        if status == "observed":
            expected_rate = f"{selected[f'{prefix}_{population}_percent'][0].as_py():.1f}%"
        else:
            markers = {"suppressed": "*", "not_applicable": "-"}
            if not chronic:
                markers["missing"] = "-"
            expected_rate = markers.get(status)
        if display != expected_rate:
            raise ContractError(f"Published attendance rate differs for {scope} {identifier} {population}")
    return receipt, identifier, rate_row[offset], 1 + len(headings)


def _current_named_rows(raw: Path, requested_url: str, *, edition: int, scope: str, identifier: str,
                        name: str, benchmarks: tuple[str, ...], headings: dict[str, str],
                        title: str = "Attendance Rate") -> list[list[str]]:
    url = urlsplit(requested_url)
    query = parse_qs(url.query)
    expected = {"ccyy": [str(edition)], "id": [identifier], "lev": [scope[0].upper()],
                "prgopt": ["reports/tapr/attendgrad.sas"]}
    if (url._replace(query="").geturl() != _BROKER
            or any(query.get(key) != value for key, value in expected.items())):
        raise ContractError(f"Unexpected TAPR named attendance witness for {scope}")
    rows = [row for row in _Rows(raw.read_text(encoding="latin-1")).rows if row]
    if ([f"{_school_year_label(edition)} Attendance, Graduation, and Dropout Rates"] not in rows
            or not any(len(row) == 1 and row[0].casefold().startswith(name.casefold()) for row in rows)):
        raise ContractError(f"TAPR named report heading or geography differs for {scope}")
    sections = [index for index, row in enumerate(rows) if row == [title]]
    if len(sections) != 1:
        raise ContractError(f"TAPR named report needs one {title} section")
    section, = sections
    heading = next((row for row in reversed(rows[:section]) if row[0] == ""), []) if title != "Attendance Rate" else rows[section - 1]
    expected_prefix = ["", "State", *benchmarks]
    offset = len(expected_prefix) - 1
    if (heading[:offset + 1] != expected_prefix
            or tuple(value.replace(" ", "") for value in heading[offset + 1:]) != tuple(headings)):
        raise ContractError(f"TAPR named report subgroup grid differs for {scope}")
    return rows[section + 1:section + 3]


def _group_match(store: ProvenanceStore, edition: int, scope: str, table: pa.Table,
                 fields: tuple[dict, ...], *, chronic: bool = False) -> int:
    receipt = (_CHRONIC_GROUPS if chronic else _GROUP_WITNESSES).get((edition, scope))
    if receipt is None:
        return 0
    record = store.read_record(receipt)
    parameters = record["parameters"]
    controls = parameters["form_controls"]
    selection = dict(controls)
    expected = {"ccyy": str(edition), "sumlev": scope[0].upper(), "dsname": "DROP_ATT",
                "key": f"{'CA' if chronic else 'AT'}{(edition - 1) % 100:02d}", "datafmt": "csv"}
    if (record["method"] != "download" or not record["downloaded_at"]
            or record["requested_url"] != "https://rptsvr1.tea.texas.gov/cgi/sas/broker/"
            or parameters["http_method"] != "POST"
            or any(selection.get(key) != value for key, value in expected.items())
            or [value for key, value in controls if key == "var_type"] != ["N", "D", "R"]):
        raise ContractError("Unexpected TAPR isolated attendance group request")
    with store.verify_artifact(record["artifact"]["sha256"]).open(encoding="latin-1", newline="") as stream:
        labels, codes, *rows = csv.reader(stream, strict=True)
    if not chronic and rows and rows[-1] and rows[-1][0].startswith("<HR><H1>This request completed with errors.</H1>"):
        # The exact receipt identifies this independent download and its trailing note.
        rows.pop()
    identity = ["REGION"] if scope == "region" else []
    if (len(codes) != len(set(codes)) or len(labels) != len(codes)
            or set(codes) != {*identity, *(field["code"] for field in fields)}
            or len(rows) != table.num_rows
            or any(len(row) != len(codes) for row in rows)):
        raise ContractError("TAPR isolated attendance group layout differs")
    for field in fields:
        position = codes.index(field["code"])
        if (labels[position] != field["label"]
                or [row[position] for row in rows] != table[f"attendance_raw_{field['field']}"].to_pylist()):
            raise ContractError(f"TAPR isolated group differs for {edition} {scope} {field['code']}")
    if identity and [row[codes.index("REGION")] for row in rows] != table["region_number"].to_pylist():
        raise ContractError("TAPR isolated attendance group ESC keys differ")
    return len(rows) * len(fields)


def _check_chronic_request(record: dict, *, edition: int, scope: str) -> None:
    params = record["parameters"]
    program = "perfrept.perfmast.sas"
    letter = scope[0].upper()
    if edition in ARCHIVE_EDITIONS:
        url = _BROKER
        controls = [
            ["_service", "marykay"], ["prgopt", f"{edition}/tapr/tapr_download.sas"],
            ["year4", str(edition)], ["year2", f"{edition % 100:02d}"], ["topic", "acct"],
            ["_debug", "0"], ["title", "Data Download"], ["_program", program], ["sumlev", letter],
            ["setpick", "GRAD"],
        ]
    else:
        url = _BROKER + "/"
        measurement = f"{(edition - 1) % 100:02d}"
        controls = [
            ["_service", "marykay"], ["_program", program], ["_debug", "0"], ["tapr", f"all_{letter.lower()}"],
            ["ccyy", str(edition)], ["dsname", "DROP_ATT"], ["sumlev", letter], ["level", scope.title()],
            ["id", ""], ["prgopt", "reports/tapr/dd/dd_tapr_step_7.sas"],
            *[["key", f"{group}{measurement}"] for group in ("AT", "0708DR", "CA", "0912DR")],
            ["var_type", "N"], ["var_type", "D"], ["var_type", "R"], ["datafmt", "csv"],
        ]
    if (record["requested_url"] != url or record["resolved_url"] != url
            or record["requested_year"] != edition or record["resolved_year"] != edition
            or params["http_method"] != "POST" or params["form_url"] != url or params["http_status"] != 200
            or params["form_content_type"] != "application/x-www-form-urlencoded"
            or params["form_controls"] != controls):
        raise ContractError(f"Historical TAPR chronic absence needs its exact reviewed {edition} {scope} POST")


def _raw_receipt(configured, request, store: ProvenanceStore, *, edition: int, scope: str,
                 chronic: bool = False) -> str:
    if edition in ARCHIVE_EDITIONS:
        reference, = [item for item in configured.metadata.references if item.reference_id == "csv_headers"]
        acquisition, = reference.provenance_ids
    else:
        acquisition, = configured.metadata.provenance_ids
    original = store.read_record(acquisition)
    raw_sha = original["artifact"]["sha256"]
    if original["method"] != "download" or original["downloaded_at"] is None or raw_sha != request.mapping["input_sha256"]:
        raise ContractError("TAPR attendance input differs from the reviewed acquisition")
    if chronic or edition == 2026:
        _check_chronic_request(original, edition=edition, scope=scope)
    elif edition in ARCHIVE_EDITIONS:
        params = original["parameters"]
        controls = params["form_controls"]
        selection = dict(controls)
        selector = archival_download_selection(edition)
        expected = {"prgopt": f"{edition}/tapr/tapr_download.sas", "year4": str(edition),
                    "year2": f"{edition % 100:02d}", "setpick": selector, "sumlev": scope[0].upper()}
        if edition in HISTORICAL_LEP_EDITIONS:
            expected.update(_service="marykay", topic="acct", _debug="0", title="Data Download",
                            _program="perfrept.perfmast.sas")
        if (original["requested_url"] != _BROKER
                or params["http_method"] != "POST" or len(selection) != len(controls)
                or (edition in HISTORICAL_LEP_EDITIONS and selection != expected)
                or any(selection.get(key) != value for key, value in expected.items())):
            raise ContractError(f"Legacy TAPR attendance requires the exact reviewed {selector} publisher request")
    return acquisition


def _reference_path(store: ProvenanceStore, reference: ReferenceDocument) -> Path:
    receipt, = reference.provenance_ids
    record = store.read_record(receipt)
    if (record["method"] != "download" or record["downloaded_at"] is None
            or record["requested_url"] != reference.url or record["artifact"]["sha256"] != reference.reviewed_sha256):
        raise ContractError(f"Historical TAPR attendance source reference differs for {reference.reference_id}")
    return store.verify_artifact(record["artifact"]["sha256"])


def _historical_context(store: ProvenanceStore, configured: ResolvedDataset, fields: tuple[dict, ...],
                        *, scope: str, year: int) -> tuple[ReferenceDocument, ...]:
    glossary, masking = tuple(ReferenceDocument.from_dict(item) for item in _history_evidence()["periods"][str(year)])
    glossary_text = _pdf_text(_reference_path(store, glossary)).replace("–", "-").replace("—", "-")
    attendance = list(re.finditer(r"^\s*Attendance Rate\s*:", glossary_text, flags=re.M))
    if len(attendance) != 1:
        raise ContractError("Historical TAPR glossary needs one Attendance Rate definition")
    definition = " ".join(glossary_text[attendance[0].end():].splitlines()[:6])
    definition = " ".join(definition.split())
    if (not all(term in definition for term in ("entire school year", _school_year_label(year),
                                               "present", "membership"))
            or not re.search(r"grades? 1\s*-\s*12", definition)):
        raise ContractError("Historical TAPR attendance glossary disagrees with the measurement year or population")
    masking_rows = _Rows(_reference_path(store, masking).read_text(encoding="latin-1")).rows
    threshold = [i for i, row in enumerate(masking_rows)
                 if row[-1:] == ["Denominator (days membership) is less than 900 (excluding 0)."]]
    if (len(threshold) != 1 or masking_rows[threshold[0]][-3:-1] != ["*", "-1"]
            or masking_rows[threshold[0] + 3][-3:] != ["–", "•", "Denominator is 0."]):
        raise ContractError("Historical TAPR attendance masking guide differs for the measurement year")

    references = {item.reference_id: item for item in configured.metadata.references}
    dictionary = _reference_path(store, references["dictionary"]).read_text(encoding="latin-1")
    master = _reference_path(store, references["master_reference"]).read_text(encoding="latin-1")
    letter = scope[0].upper()
    if scope in {"region", "state"} and not re.search(
            r"Replace the (?:first|1st) letter of the element name 'D' with 'R' for region and 'S' for state", master):
        raise ContractError("Historical TAPR master reference lacks the state and region dictionary prefix rule")
    by_code: dict[str, list[tuple[str, ...]]] = {}
    for row in _Rows(dictionary).rows:
        if len(row) == 4 and row[0]:
            by_code.setdefault(row[0], []).append(tuple(row[1:]))
    for field in fields:
        code = ("D" if scope in {"region", "state"} else letter) + field["code"][1:]
        definition = (field["publisher_type"], field["publisher_length"], field["publisher_description"])
        if by_code.get(code) != [definition]:
            raise ContractError(f"Historical TAPR dictionary differs for {field['code']}")
    return glossary, masking


def _projected_header(request, fields, *, edition: int, year: int, chronic: bool = False) -> tuple[tuple[dict, ...], dict]:
    identity = tuple(field for field in request.mapping["fields"] if field["field"] == request.key_field)
    if len(identity) != int(request.key_field is not None):
        raise ContractError("TAPR attendance input identity does not match its reviewed scope")
    ordered = (*identity, *fields)
    projected: list[dict[str, Any]] = [
        {k: v for k, v in field.items() if k not in ("population", "measure", "publisher_field")}
        | {"position": i} for i, field in enumerate(ordered, 1)
    ]
    period = {"kind": "school_year", "start_year": year - 1, "end_year": year}
    table = {"table": chronic_archive_table(year) if chronic else attendance_table_name(edition, year),
             "metric_period": period, "fields": projected,
             "input_sha256": request.mapping["input_sha256"],
             "source_schema_sha256": source_schema_fingerprint(
                 [field["label"] for field in projected], [field["code"] for field in projected])}
    if edition in ARCHIVE_EDITIONS:
        table["layout"] = request.mapping["layout"]
    return ordered, table


def archive_export_contract(release: DataRelease, artifact: ArtifactRef) -> tuple[dict[str, int], dict[str, str]]:
    """Bind a reviewed archive projection to its exact raw aliases and CSV positions."""
    key = artifact.edition
    chronic = is_archive_chronic_absence(key)
    if not chronic and not is_archive_attendance(key):
        raise ContractError("Original headers require a reviewed TAPR archive projection")
    edition = int(key.edition)
    year = int(key.table.rsplit("_", 1)[1])
    request = (_chronic_request(Path("."), key.scope, year) if chronic
               else _reviewed_request(Path("."), key.scope, edition=edition))
    fields = (_chronic_fields(request, scope=key.scope, year=year) if chronic
              else _attendance_fields(request, scope=key.scope, measurement_year=year))
    ordered, expected = _projected_header(request, fields, edition=edition, year=year, chronic=chronic)
    keys = [request.key_field] if request.key_field else []
    if (release.catalog._source_header_table(key) != expected
            or artifact.contract.get("column_support") != _support(fields, request.key_field)
            or artifact.contract["key_columns"] != keys
            or artifact.public_columns != tuple(field["field"] for field in ordered)):
        raise ContractError("TAPR archive header or raw column support differs from its source contract")
    return ({field["field"]: field["position"] for field in ordered},
            {field["field"]: f"attendance_raw_{field['field']}" for field in ordered})


def _scope_config(stage, target, store, witness_store, configured, request, scope, fields, *, edition, year,
                  chronic=False):
    acquisition = _raw_receipt(configured, request, store, edition=edition, scope=scope, chronic=chronic)
    receipt = _witness_id(edition, scope)
    named = witness_store.read_record(receipt)
    references = []
    source_references = configured.metadata.references
    if edition in HISTORICAL_LEP_EDITIONS:
        source_references += _historical_context(store, configured, fields, scope=scope, year=year)
    for item in source_references:
        reference = item.to_dict()
        if item.path:
            raw = files("teadata").joinpath(item.path).read_bytes()
            if sha256(raw).hexdigest() != item.reviewed_sha256:
                raise ContractError("The original TAPR source reference differs from its reviewed hash")
            path = stage / f"{edition}-{scope}-{item.reference_id}-{Path(item.path).name}"
            path.write_bytes(raw)
            reference["path"] = path.name
        if reference["role"] == "schema":
            reference["role"] = "source_notes"
        references.append(reference)
    witness_title = "Independent TEA named chronic absence report" if chronic else "Independent TEA named attendance report"
    if edition in HISTORICAL_LEP_EDITIONS:
        witness_title += f" ({_historical_named_label(edition)} subgroup)"
    references.append({"reference_id": "attendance_witness", "role": "source_notes", "status": "available",
                       "title": witness_title, "url": named["requested_url"],
                       "reviewed_sha256": named["artifact"]["sha256"], "provenance_ids": [receipt]})
    roots = {acquisition, *(r for item in references[:-1] for r in item["provenance_ids"])}
    for record in roots:
        target.copy_record_from(store, record)
    target.copy_record_from(witness_store, receipt)
    roots.add(receipt)
    group = (_CHRONIC_GROUPS if chronic else _GROUP_WITNESSES).get((edition, scope))
    method = []
    if not chronic and (edition, scope) in _LOCAL:
        method.append(("attendance_masking", "masking_methodology", "TAPR masking rules", _LEGACY_MASKING))
    if group:
        group_title = ("independent TAPR chronic absence group download" if chronic
                       else "independent TAPR attendance group download")
        method.append(("attendance_group_witness", "source_notes", group_title, group))
    if year == 2021:
        method.append(("remote_attendance_guidance", "methodology", "Texas remote attendance guidance", _REMOTE_GUIDANCE))
    for reference_id, role, title, record_id in method:
        record = witness_store.read_record(record_id)
        target.copy_record_from(witness_store, record_id)
        roots.add(record_id)
        references.append({"reference_id": reference_id, "role": role, "status": "available",
                           "title": f"{_school_year_label(year if record_id == _REMOTE_GUIDANCE else edition)} {title}",
                           "url": record["requested_url"], "reviewed_sha256": record["artifact"]["sha256"],
                           "provenance_ids": [record_id]})

    _, table = _projected_header(request, fields, edition=edition, year=year, chronic=chronic)
    crosswalk = {"schema_version": 2, "mapping_version": 1, "datasets": [
        {"dataset": configured.dataset, "edition": str(edition), "source_only": True,
         "tables": [table]}]}
    path = stage / f"{edition}-{scope}-attendance-crosswalk.json"
    path.write_text(canonical_json(crosswalk) + "\n", encoding="utf-8")
    schema_ref = target.record_acquisition(path, ResolvedDataset(
        f"reference:{configured.dataset}:attendance_projection", "reference", edition, edition, "",
        DatasetMetadata(title="Exact historical TAPR attendance field projection"),
    ))
    references.append({"reference_id": "attendance_projection", "role": "schema", "status": "available",
                       "path": path.name, "reviewed_sha256": sha256(path.read_bytes()).hexdigest(),
                       "provenance_ids": [schema_ref]})
    roots.add(schema_ref)
    metadata = configured.metadata.to_dict()
    measure = "chronic absence" if chronic else "attendance"
    metadata.update(period=table["metric_period"], title=f"{edition} TAPR published {_school_year_label(year)} {measure} by {scope}",
                    notes=_chronic_notes(year) if chronic else _scope_notes(edition, year),
                    identifiers=[request.key_field] if request.key_field else [], references=references,
                    value_policy=f"tapr_chronic_absence_{edition}" if chronic else f"tapr_attendance_{edition}",
                    metrics={field["field"]: {"field": field["field"],
                             "unit": _unit(field["measure"], chronic)} for field in fields})
    body = {"path": str(request.path), "metadata": metadata,
            "reader": {"profiles": {"source": {"column_schema": path.name}}}}
    return body, roots, acquisition



def _support(fields: tuple[dict, ...], key_field: str | None) -> dict:
    return {"fields": {
        field["field"]: {"raw": "attendance_raw_" + field["field"],
                         "status": "attendance_status_" + field["field"]} for field in fields},
        "context": ["attendance_source_record", *([f"attendance_raw_{key_field}"] if key_field else [])]}


def _source_revision(configured: ResolvedDataset, request) -> ResolvedDataset:
    if request.mapping["input_sha256"] != _ESC_2023_SHA:
        return configured
    receipt = (_ESC_2023_RECEIPT,)
    metadata = configured.metadata
    references = []
    for ref in metadata.references:
        if ref.reference_id == "csv_headers":
            ref = replace(ref, provenance_ids=receipt, reviewed_sha256=_ESC_2023_SHA)
        elif ref.reference_id == "columns_source":
            ref = replace(ref, title="Prior DROP_ATT layout with identical headers and a trailing SAS error")
        references.append(ref)
    return replace(configured, metadata=replace(metadata, references=tuple(references), provenance_ids=receipt))


def materialize_tapr_attendance(store: ProvenanceStore, *, witness_store: ProvenanceStore, output: Path,
                                expand_coverage: bool = False, archive_year: int | None = None,
                                chronic_year: int | None = None, region_only: bool = False) -> dict:
    """Stage one immutable candidate. Use region_only=True for the 2023 chronic supplement."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from .analytical import write_leaf_artifact

    chronic = chronic_year is not None
    if type(region_only) is not bool or (region_only and (type(chronic_year) is not int or chronic_year != 2023)):
        raise ContractError("Regional supplement requires chronic_year=2023 and region_only=True")
    if chronic:
        if archive_year is not None or expand_coverage:
            raise ContractError("Select a single historical TAPR measure")
        cohort = tuple((CHRONIC_ARCHIVE_EDITION_BY_YEAR[chronic_year], scope)
                       for scope in (("region",) if region_only else chronic_archive_scopes(chronic_year)))
    elif archive_year is not None:
        if type(archive_year) is not int or archive_year not in ARCHIVE_EDITION_BY_YEAR:
            raise ContractError("Select a reviewed archival TAPR attendance measurement year")
        if expand_coverage:
            raise ContractError("Select either an archival measurement year or expanded TAPR coverage")
        cohort = _archive_cohort(ARCHIVE_EDITION_BY_YEAR[archive_year])
    else:
        cohort = _EXPANSION if expand_coverage else _LOCAL
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".tapr-attendance-", dir=output.parent) as temporary:
        scratch = Path(temporary)
        stage = scratch / "bundle"
        stage.mkdir()
        target = ProvenanceStore(stage / "provenance")
        stages = {}
        authority = load_config()
        for edition, scope in cohort:
            request = (_chronic_request(scratch, scope, chronic_year) if chronic_year is not None
                       else _reviewed_request(scratch, scope, edition=edition))
            year = chronic_year if chronic_year is not None else _measurement_year(edition, archive_year)
            fields = (_chronic_fields(request, scope=scope, year=year) if chronic
                      else _attendance_fields(request, scope=scope, measurement_year=year))
            configured = authority.resolve_dataset(request.dataset, edition, reader_profile="source")
            configured = _source_revision(configured, request)
            if chronic:
                _verify_chronic_references(store, {ref.reference_id: ref for ref in configured.metadata.references})
            elif edition == 2026:
                _verify_campus_attendance_references(store, {ref.reference_id: ref for ref in configured.metadata.references})
            body, roots, acquisition = _scope_config(
                stage, target, store, witness_store, configured, request, scope, fields, edition=edition, year=year,
                chronic=chronic,
            )
            raw_sha = store.read_record(acquisition)["artifact"]["sha256"]
            copyfile(store.verify_artifact(raw_sha), request.path)
            stages[edition, scope] = request, fields, body, roots, acquisition

        configured_sources: dict[str, dict[str, Any]] = {}
        for (edition, _), (request, _, body, _, _) in stages.items():
            configured_sources.setdefault(request.dataset, {})[str(edition)] = body
        tokens = {
            "-1": {"status": "suppressed", "reason": "publisher_small_membership_days"},
            "": {"status": "missing", "reason": "publisher_blank"},
        }
        configuration = {"data_sources": configured_sources,
            "value_policies": {f"tapr_attendance_{edition}": _archive_policy() if archive_year is not None else {
                "reference_id": "masking" if expand_coverage else "attendance_masking",
                "tokens": tokens,
            } for edition in sorted({edition for edition, _ in cohort})}}
        if chronic:
            configuration["value_policies"] = {f"tapr_chronic_absence_{edition}": _chronic_policy()
                                               for edition, _ in cohort}
        config_bytes = (canonical_json(configuration) + "\n").encode()
        config = load_config_bytes(config_bytes, path=stage / "source-config.input")
        recorder = BuildRecorder(config, target)
        toolchain = {"python": platform.python_version(), "pyarrow": version("pyarrow"),
                     "platform": platform.platform(), "architecture": platform.machine()}
        coverage = {}
        for (edition, scope), (request, fields, _, roots, acquisition) in stages.items():
            year = chronic_year if chronic_year is not None else _measurement_year(edition, archive_year)
            source = config.resolve_dataset(request.dataset, edition, reader_profile="source")
            batches = (chronic_absence_batches(scratch, scope=scope, year=year) if chronic
                       else attendance_batches(scratch, scope=scope, edition=edition, measurement_year=year))
            table = pa.Table.from_batches(batches)
            witness, identifier, rate, compared = _named_match(witness_store, scope, table, edition=edition,
                                                               measurement_year=year, chronic=chronic)
            raw_sha = target.read_record(acquisition)["artifact"]["sha256"]
            grain = (f"one original publisher row per {request.key_field}"
                     if request.key_field else STATEWIDE_SINGLETON_GRAIN)
            key = EditionKey(request.dataset, str(edition), EditionKey.source_revision((raw_sha,)), scope,
                             chronic_archive_table(year) if chronic else attendance_table_name(edition, year), grain)
            keys = [request.key_field] if request.key_field else []
            recipe = {"operation": ("tapr_original_chronic_absence_projection" if chronic
                                    else "tapr_original_attendance_projection"), "measurement_school_year": year,
                      "source_columns": {field["field"]: field["position"] for field in fields}}
            contract = recorder.leaf_contract(key, source, native_schema=table.schema.serialize().to_pybytes(),
                columns=table.column_names, key_columns=keys, rows=table.num_rows,
                inputs=[raw_sha], recipe=recipe, toolchain=toolchain, column_support=_support(fields, request.key_field))
            encoded = canonical_json(contract)
            leaf = stage / (sha256(encoded.encode()).hexdigest() + ".parquet")
            physical = write_leaf_artifact(leaf, table.to_batches(), contract=contract, batch_bytes=8 * 1024**2)
            if not table.equals(pq.read_table(leaf).replace_schema_metadata(None)):
                raise ContractError("TAPR attendance leaf differs from the typed projection")
            statuses = Counter()
            for column in table.column_names:
                if column.startswith("attendance_status_") and column.endswith("_percent"):
                    statuses.update(table[column].to_pylist())
            label = f"{edition}/{scope}" if expand_coverage else scope
            coverage[label] = {"rows": table.num_rows, "triples": dict(statuses), "named_witness": witness,
                               "named_identifier": identifier, "named_rate": rate, "named_compared": compared}
            group_cells = _group_match(witness_store, edition, scope, table, fields, chronic=chronic)
            if group_cells:
                coverage[label]["isolated_group_cells"] = group_cells
            processing = target.record_processing(dataset=request.dataset, inputs=sorted(roots), outputs={"leaf": leaf},
                processor="teadata.native_tapr_attendance", code_version=recorder.processor_sha256,
                parameters={"recipe": recipe, "leaf_contract_sha256": leaf.stem, "toolchain": toolchain},
                validation=coverage[label])
            ref = ArtifactRef(key, physical["sha256"], physical["size_bytes"], leaf.name, encoded, processing, "leaf")
            recorder.record_edition(key, source, artifacts=[ref], acquisition_ids=[acquisition])
        manifest = publish_release(stage, recorder.catalog(schema_version=4), schema_version=4)
        release = DataRelease(manifest, offline=True)
        release.verify()
        periods = {"measurement_school_years": [2023, 2024]} if expand_coverage else {
            "measurement_school_year": chronic_year if chronic else 2024 if archive_year is None else archive_year}
        result = {"status": "TYPED_TAPR_ATTENDANCE_CANDIDATE", "manifest_sha256": release.manifest_sha256,
                  "build_id": release.build_id, **periods, "coverage": coverage}
        (stage / "MATERIALIZATION.json").write_text(canonical_json(result) + "\n", encoding="utf-8")
        _install_candidate(stage, output)
        return result


def retained_tapr_attendance_evidence(release: DataRelease, store: ProvenanceStore) -> list[str]:
    """Return the verified original receipts and processing evidence."""
    return sorted(store.verify_record_closure([
        release.catalog.artifact_ref(identifier).processing_id for identifier in release.catalog.to_dict()["artifacts"]
    ]))


def qualify_tapr_attendance(release: DataRelease, store: ProvenanceStore) -> dict:
    """Replay one complete reviewed set of publisher editions and reports."""
    import pyarrow as pa

    if not release.offline:
        raise ContractError("Historical TAPR qualification requires the selected offline release")
    refs = [release.catalog.artifact_ref(identifier) for identifier in release.catalog.to_dict()["artifacts"]]
    cohort = {(ref.edition.edition, ref.edition.scope) for ref in refs}
    expanded = cohort == {(str(edition), scope) for edition, scope in _EXPANSION}
    local = cohort == {(str(edition), scope) for edition, scope in _LOCAL}
    names = {ref.edition.table for ref in refs}
    archive_year = next((
        year for year, edition in ARCHIVE_EDITION_BY_YEAR.items()
        if cohort == {(str(report), scope) for report, scope in _archive_cohort(edition)}
        and names == {attendance_table_name(edition, year)}
    ), None)
    chronic_year = next((
        year for year, edition in CHRONIC_ARCHIVE_EDITION_BY_YEAR.items()
        for group in _chronic_cohorts(year)
        if cohort == {(str(edition), scope) for scope in group}
        and names == {chronic_archive_table(year)}
    ), None)
    chronic = chronic_year is not None
    if len(cohort) != len(refs) or not (expanded or local or archive_year is not None or chronic):
        raise ContractError("Historical TAPR attendance requires one complete reviewed edition and scope cohort")
    release.verify()
    coverage = {}
    with TemporaryDirectory(prefix="teadata-tapr-attendance-replay-") as directory:
        scratch = Path(directory)
        for ref in refs:
            key = ref.edition
            scope, edition = key.scope, int(key.edition)
            year = chronic_year if chronic_year is not None else _measurement_year(edition, archive_year)
            source = (_chronic_request(scratch, scope, chronic_year) if chronic_year is not None
                      else _reviewed_request(scratch, scope, edition=edition))
            table_name = chronic_archive_table(year) if chronic else attendance_table_name(edition, year)
            if ((key.dataset, key.table) != (source.dataset, table_name)
                    or ref.contract["inputs"] != [source.mapping["input_sha256"]]):
                raise ContractError("Historical TAPR attendance leaf differs from its reviewed raw inputs")
            fields = (_chronic_fields(source, scope=scope, year=year) if chronic
                      else _attendance_fields(source, scope=scope, measurement_year=year))
            names = tuple(field["field"] for field in fields)
            periods = release.catalog._field_periods(key, names)
            metadata = release.catalog.metadata(source.dataset, edition=key)
            records = store.verify_record_closure([ref.processing_id])
            processing = records[ref.processing_id]
            if (any((period.kind, period.start_year, period.end_year) != ("school_year", year - 1, year)
                    for period in periods.values())
                    or any(metadata.metrics[field["field"]].unit
                           != _unit(field["measure"], chronic) for field in fields)
                    or ref.contract["column_support"] != _support(fields, source.key_field)
                    or processing["processor"] != "teadata.native_tapr_attendance"
                    or processing["code_version"] != ref.contract["producer"]["code_sha256"]):
                raise ContractError("Historical TAPR field periods, units, support or processing lineage differ")
            if archive_year is not None or chronic:
                configured = load_config().resolve_dataset(source.dataset, edition, reader_profile="source")
                configured = _source_revision(configured, source)
                original = _raw_receipt(configured, source, store, edition=edition, scope=scope, chronic=chronic)
                acquired = release.catalog.acquisitions(source.dataset, edition=key)
                recipe = processing["parameters"]["recipe"]
                context = {reference.reference_id: reference for reference in metadata.references}
                source_references = configured.metadata.references
                if edition in HISTORICAL_LEP_EDITIONS:
                    source_references += _historical_context(store, configured, fields, scope=scope, year=year)
                expected_refs = {reference.reference_id: reference for reference in source_references}
                policy = ValuePolicy.from_dict(
                    {"policy_id": f"tapr_chronic_absence_{edition}", **_chronic_policy()} if chronic else
                    {"policy_id": f"tapr_attendance_{edition}", **_archive_policy()})
                witness = context.get("attendance_witness")
                witness_receipt = _witness_id(edition, scope)
                archive_export_contract(release, ref)
                if edition == 2026 and not chronic and recipe.get("operation") != "tapr_original_attendance_projection":
                    raise ContractError("Campus attendance requires the original TAPR attendance projection")
                if (chronic and (recipe.get("operation") != "tapr_original_chronic_absence_projection"
                                 or metadata.notes != _chronic_notes(year))):
                    raise ContractError("TAPR chronic absence interpretation differs from its reviewed recipe")
                if ([item["record_id"] for item in acquired] != [original] or original not in records
                        or recipe.get("measurement_school_year") != year
                        or recipe.get("source_columns") != {field["field"]: field["position"] for field in fields}
                        or release.catalog.policy(source.dataset, edition=key) != policy
                        or any(ref_id not in context or context[ref_id].provenance_ids != reference.provenance_ids
                               or context[ref_id].reviewed_sha256 != reference.reviewed_sha256
                               or context[ref_id].role != ("source_notes" if reference.role == "schema" else reference.role)
                               for ref_id, reference in expected_refs.items())
                        or witness is None or witness.role != "source_notes" or witness.provenance_ids != (witness_receipt,)
                        or (not chronic and edition in {2021, 2026, *HISTORICAL_LEP_EDITIONS}
                            and metadata.notes != _scope_notes(edition, year))
                        or (year == 2021) != ("remote_attendance_guidance" in context)
                        or (year == 2021 and (context["remote_attendance_guidance"].provenance_ids != (_REMOTE_GUIDANCE,)
                                             or context["remote_attendance_guidance"].role != "methodology"))
                        or any(identifier not in records for reference in context.values() for identifier in reference.provenance_ids)):
                    raise ContractError("Legacy TAPR attendance receipt, source coordinates or methodology differ")
                if chronic:
                    group = _CHRONIC_GROUPS.get((edition, scope))
                    if group:
                        group_ref = context.get("attendance_group_witness")
                        if (group_ref is None or group_ref.provenance_ids != (group,)
                                or group_ref.reviewed_sha256 != store.read_record(group)["artifact"]["sha256"]):
                            raise ContractError("Missing or inconsistent chronic absence group witness")
                    _verify_chronic_references(store, context)
                elif edition == 2026:
                    _verify_campus_attendance_references(store, context)
            copyfile(store.verify_artifact(source.mapping["input_sha256"]), source.path)
            batches = (chronic_absence_batches(scratch, scope=scope, year=year) if chronic
                       else attendance_batches(scratch, scope=scope, edition=edition, measurement_year=year))
            expected = pa.Table.from_batches(batches)
            actual = release.analytical_dataset(ref.identity).to_table().replace_schema_metadata(None)
            public = release.table(key).to_arrow().select(expected.column_names).replace_schema_metadata(None)
            if not actual.equals(expected) or not public.equals(expected):
                raise ContractError(f"Historical TAPR physical or public values, raw tokens or identities differ for {scope}")
            witness, identifier, rate, compared = _named_match(store, scope, actual, edition=edition,
                                                               measurement_year=year, chronic=chronic)
            label = f"{edition}/{scope}" if expanded else scope
            coverage[label] = {"rows": actual.num_rows, "literal_cells": actual.num_rows * len(fields),
                               "witness": witness, "identifier": identifier, "rate": rate, "named_compared": compared}
            group_cells = _group_match(store, edition, scope, actual, fields, chronic=chronic)
            if group_cells:
                coverage[label]["isolated_group_cells"] = group_cells
    periods = {"measurement_school_years": [2023, 2024]} if expanded else {
        "measurement_school_year": chronic_year if chronic else 2024 if archive_year is None else archive_year}
    return {"status": "PASS_REVIEWED_NATIVE", "manifest_sha256": release.manifest_sha256, **periods, "coverage": coverage}
