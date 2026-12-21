"""Replay the separately selected TEA reports for the reviewed profile supplement."""

from __future__ import annotations

import csv
from email.message import Message
from html.parser import HTMLParser
from importlib.resources import files
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode

from .dataset_metadata import ResolvedDataset
from .manifest import ContractError
from .peims_leaves import PRIMARY_DISABILITY, PRIMARY_DISABILITY_GEOGRAPHY
from .transfer_sources import (
    _DISTRICT_YEARS_WITHOUT_CHARTER,
    _FOOTNOTES,
    _HEADER_FIRST_DISTRICT_YEARS,
    _PARENTHESIZED_DISTRICT_ID_EDITIONS,
    _historical_district_masking_receipt,
    _historical_mask_token,
    transfer_columns,
)

if TYPE_CHECKING:
    from .dataset_metadata import ArtifactRef, EditionKey
    from .provenance import ProvenanceStore
    from .release import DataRelease


_PROGRAM = "peims_student_programs_and_special_populations"
_ETHNICITY = "peims_student_enrollment_by_ethnicity"
_TRANSFER = "district_transfer_reports"
_BROKER = "https://rptsvr1.tea.texas.gov/cgi/sas/broker"
_PROGRAM_FIELDS = {
    "allenrollment": "total_enrollment_count",
    "atrisk": "at_risk_count",
    "bilingual": "bilingual_program_count",
    "dyslexic": "dyslexia_identification_count",
    "economicallydisadvantaged": "economically_disadvantaged_count",
    "emergentbilingual": "emergent_bilingual_count",
    "esl": "english_as_a_second_language_program_count",
    "fostercare": "foster_care_count",
    "gifted&talented": "gifted_and_talented_program_count",
    "homeless": "homeless_count",
    "militaryconnected": "military_connected_count",
    "section504": "section_504_count",
    "specialeducation": "special_education_program_count",
    "titlei": "title_i_program_count",
}


class _Rows(HTMLParser):
    def __init__(self, content: str):
        super().__init__()
        self.rows: list[list[str]] = []
        self.row: list[str] | None = None
        self.cell: list[str] | None = None
        self.feed(content)

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        if tag in ("th", "td") and self.row is not None:
            self.cell = []

    def handle_endtag(self, tag):
        if tag in ("th", "td") and self.cell is not None and self.row is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        if tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)


def reviewed_native_references() -> dict[str, Any]:
    return json.loads(files("teadata").joinpath("reference_cases/native_peims_transfers.json").read_text())


def reviewed_source_additions(manifest_sha256: str) -> tuple[str, dict[str, Any]] | None:
    """Select an exact later source review without rebinding published history."""
    review = json.loads(files("teadata").joinpath("reference_cases/native_source_additions.json").read_text())
    if (not isinstance(review, dict) or set(review) != {"schema_version", "releases"}
            or type(review["schema_version"]) is not int or review["schema_version"] != 1
            or not isinstance(review["releases"], dict)):
        raise ContractError("Invalid reviewed source-addition registry")
    entry = review["releases"].get(manifest_sha256)
    if entry is None:
        return None
    if (not isinstance(entry, dict) or set(entry) != {"family", "references"}
            or entry["family"] not in {"sof_attendance", "sof_dpe", "chronic_absence", "tapr_attendance",
                                       "bound_transfers", "tprs_continuity", "geography_enrollment", "historical_enrollment",
                                       "enrollment_comparison", "longitudinal_enrollment", "named_district_attendance", "current_tprs_attendance",
                                       "campus_ethnicity", "campus_october_enrollment", "statewide_sof_final", "distinction_attendance"}
            or not isinstance(entry["references"], dict)
            or (entry["family"] != "bound_transfers" and entry["references"])
            or (entry["family"] == "bound_transfers" and not entry["references"])):
        raise ContractError("Invalid exact source-addition review")
    return entry["family"], entry["references"]


def _primary_disability_review() -> dict[str, Any]:
    return json.loads(files("teadata").joinpath("reference_cases/native_primary_disability.json").read_text())


def reviewed_primary_disability_references(manifest_sha256: str) -> dict[str, Any] | None:
    review = _primary_disability_review()
    if review["manifest_sha256"] == manifest_sha256:
        return review["editions"]
    historical = review.get("historical", {})
    return historical["editions"] if historical.get("manifest_sha256") == manifest_sha256 else None


def reviewed_composed_disability_references(manifest_sha256: str) -> dict[str, Any]:
    review = _primary_disability_review()
    return review["editions"] if review["profile_composition_manifest_sha256"] == manifest_sha256 else {}


def reviewed_historical_peims_references(manifest_sha256: str) -> dict[str, Any] | None:
    review = json.loads(files("teadata").joinpath("reference_cases/native_peims_historical.json").read_text())
    for plan in (review, review["enrollment_only"], review.get("programs_and_disability_geography", {})):
        if plan.get("manifest_sha256") == manifest_sha256:
            return plan["editions"]
    return None


def reviewed_peims_programs_and_geography(manifest_sha256: str) -> bool:
    review = json.loads(files("teadata").joinpath("reference_cases/native_peims_historical.json").read_text())
    return review.get("programs_and_disability_geography", {}).get("manifest_sha256") == manifest_sha256


def _enrollment_only_manifest(manifest_sha256: str) -> bool:
    review = json.loads(files("teadata").joinpath("reference_cases/native_peims_historical.json").read_text())
    return review["enrollment_only"]["manifest_sha256"] == manifest_sha256


def _label(value: str) -> str:
    return "".join(value.casefold().split())


def _count(token: str) -> tuple[int | None, str]:
    if token == "N/A" or re.fullmatch(r"<(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)", token):
        return None, "suppressed"
    if re.fullmatch(r"[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+", token):
        return int(token.replace(",", "")), "observed"
    raise ContractError(f"Unexpected TEA count token: {token!r}")


def _compare_count(native: dict[str, Any], field: str, token: str) -> None:
    if (native[field], native[f"peims_status_{field}"]) != _count(token):
        raise ContractError(f"Independent PEIMS count or status differs: {field}")
    if token.startswith("<") and native[f"peims_raw_{field}"].replace(",", "") != token.replace(",", ""):
        raise ContractError(f"Independent PEIMS suppression bound differs: {field}")


def _open_witness(store: ProvenanceStore, receipt: str, ref: ArtifactRef, entity: str) -> Path:
    record = store.read_record(receipt)
    key = ref.edition
    parameters = record.get("parameters", {})
    controls = parameters.get("form_controls", [])
    fields = dict(controls)
    artifact = record["artifact"]
    historical = key.dataset in (_PROGRAM, _ETHNICITY) and int(key.edition) < 2026
    student_witness = "reference:peims_student_historical_witness" if historical else "reference:peims_individual_witness"
    expected_method = "POST" if key.dataset in (_PROGRAM, PRIMARY_DISABILITY) and key.scope != "campus" else "GET"
    expected_url = _BROKER if expected_method == "POST" else f"{_BROKER}?{urlencode(fields)}"
    expected_media = "text/csv" if key.dataset == _TRANSFER else "text/html"
    if (record["kind"] != "acquisition" or record["method"] != "download"
            or record["section"] != "reference"
            or record["requested_year"] != record["resolved_year"] or record["resolved_year"] != int(key.edition)
            or record["requested_url"] != expected_url or record["resolved_url"] != expected_url
            or record["response_headers"].get("content-type", "").split(";")[0].strip().lower() != expected_media
            or parameters.get("form_url") != _BROKER or parameters.get("http_method") != expected_method
            or parameters.get("http_status") != 200 or len(controls) != len(fields)
            or artifact["sha256"] in ref.contract["inputs"]
            or not 0 < artifact["size_bytes"] <= 1024 * 1024):
        raise ContractError(f"Invalid independent publisher acquisition: {receipt}")
    if key.dataset == _TRANSFER:
        valid = (record["dataset"] == "reference:individual_district_transfer_report"
                 and fields.get("_program") == "adhoc.download_transfer_report.sas"
                 and fields.get("school_year") == key.edition and fields.get("scope") == "District"
                 and fields.get("agg_level") == "district" and fields.get("district") == entity)
    elif key.dataset in (_PROGRAM, PRIMARY_DISABILITY):
        disability = key.dataset == PRIMARY_DISABILITY
        valid = (record["dataset"] == ("reference:peims_primary_disability_witness" if disability else student_witness)
                 and fields.get("_program") == f"adhoc.std_driver{1 if key.scope == 'state' else 2}.sas"
                 and fields.get("RptClass") == ("SpecEd" if disability else "StudPgm")
                 and fields.get("SchoolYr") == key.edition[-2:]
                 and fields.get("report") == key.scope.title() * 2
                 and (not disability or (key.scope in ("state", "district") and fields.get("format") == "html"))
                 and (key.scope == "state" or fields.get(key.scope, "").startswith(f"{entity} ")))
    else:
        historical_state = historical and key.scope == "state"
        selected_key = entity
        if key.scope == "state":
            selected_key = "TYPE HERE" if historical_state else ""
        valid = (record["dataset"] == student_witness
                 and fields.get("_program") == "adhoc.addispatch.sas"
                 and fields.get("grouping") == ("e " if historical_state else "e")
                 and fields.get("endyear") == key.edition[-2:]
                 and fields.get("selsumm") == {"state": "ss", "district": "id", "campus": "nc"}[key.scope]
                 and fields.get("key", "") == selected_key)
    if not valid:
        raise ContractError(f"Publisher witness selection differs: {receipt}")
    path = store.verify_artifact(artifact["sha256"])
    if path.stat().st_size != artifact["size_bytes"]:
        raise ContractError(f"Publisher witness size differs: {receipt}")
    return path


def _program(rows: list[list[str]], native: list[dict[str, Any]], entity: str, *, year: int = 2026,
             historical_fields: set[str] | None = None) -> tuple[int, int]:
    index, = (index for index, row in enumerate(rows) if "All Enrollment" in row)
    if entity != "state" and not any(f"({entity})" in cell for row in rows[:index] for cell in row):
        raise ContractError("Program publisher report entity differs")
    record, = native
    fields = _PROGRAM_FIELDS
    if year < 2025:
        fields = {**fields, "emergentbilingual/englishlearner": fields["emergentbilingual"]}
        del fields["emergentbilingual"]
    expected = set(_PROGRAM_FIELDS.values())
    if historical_fields is not None:
        fields = {alias: name for alias, name in {**fields, "cte": "cte_program_count"}.items()
                  if name in historical_fields}
        expected = historical_fields
    facts = [(fields[_label(label)], token)
             for label, token in zip(rows[index], rows[index + 1], strict=True) if _label(label) in fields]
    if len(facts) != len(expected) or {field for field, _ in facts} != expected:
        raise ContractError("Program publisher report lacks its reviewed measures")
    for field, token in facts:
        _compare_count(record, field, token)
    total = record["total_enrollment_count"]
    if type(total) is not int:
        raise ContractError("Program publisher witness requires an observed enrollment total")
    return len(facts), total


def _primary_disability(rows: list[list[str]], native: list[dict[str, Any]], key: EditionKey, entity: str,
                        columns: dict[str, str], expected_unreported: list[str]) -> tuple[int, list[str]]:
    group, = (index for index, row in enumerate(rows) if "Primary Disability" in row)
    title = "Students Receiving Special Education Services By Primary Disability"
    period = f"PEIMS Data {int(key.edition) - 1}-{key.edition}"
    if not any(title in cell and period in cell for row in rows[:group] for cell in row):
        raise ContractError("Primary disability publisher title or period differs")
    codes, published = rows[group + 1:group + 3]
    omitted = sorted(set(columns) - set(codes))
    if (len(codes) != len(set(codes)) or not set(codes) <= set(columns)
            or not isinstance(expected_unreported, list) or omitted != expected_unreported):
        raise ContractError("Primary disability publisher report columns differ")
    record, = native
    if key.scope == "district":
        headings = rows[group]
        if headings == ["District Name (District Number)/Region", "Primary Disability"]:
            identity_width = 2
        elif headings == ["District Name (District Number)/Charter Status/Region", "Primary Disability"]:
            identity_width = 3
        else:
            raise ContractError("Primary disability publisher district identity header differs")
        if (not published or not re.search(rf"\({re.escape(entity)}\s*\)$", published[0])
                or not any("Districtwide for " in cell and published[0] in cell
                           for row in rows[:group] for cell in row)):
            raise ContractError("Primary disability publisher district differs")
        if (len(published) != len(codes) + identity_width or published[identity_width - 1] != record["region_number"]
                or (identity_width == 3 and published[1] != record["charter_status"])):
            raise ContractError("Primary disability publisher district identity cells differ")
        published = published[identity_width:]
    elif not any(row == ["Statewide"] for row in rows[:group]):
        raise ContractError("Primary disability publisher state scope differs")
    for code, token in zip(codes, published, strict=True):
        _compare_count(record, columns[code], token)
    return len(codes), omitted


def _ethnicity(rows: list[list[str]], native: list[dict[str, Any]], key: EditionKey, entity: str,
               total: int | None, *, enrollment_only: bool = False) -> int:
    if enrollment_only:
        if key.dataset != _ETHNICITY or not 2019 <= int(key.edition) <= 2022 or key.scope not in ("campus", "district"):
            raise ContractError("Enrollment-only HTML witness scope or edition differs")
    elif total is None:
        raise ContractError("Paired ethnicity witness requires its independent program total")
    header, = (index for index, row in enumerate(rows) if "Ethnicity" in row)
    data = {_label(row["ethnicity"]): row for row in native}
    if len(data) != len(native):
        raise ContractError("Duplicate ethnicity witness categories")
    report_rows = rows[header + 1:]
    if key.scope != "state":
        column = rows[header].index(key.scope.title())
        if report_rows[0][column] != entity or any(any(row[:-2]) for row in report_rows[1:]):
            raise ContractError("Ethnicity publisher report entity differs")
    has_total = report_rows[-1][-2] == f"{key.scope.title()} Total"
    # Historical individual campus tables omit the total. Programs publish it separately.
    if not has_total and (key.scope != "campus" or int(key.edition) >= 2026):
        raise ContractError("Ethnicity publisher total is missing")
    for row in report_rows[:-1] if has_total else report_rows:
        name, token = row[-2:]
        _compare_count(data.pop(_label(name)), "enrollment_by_ethnicity_count", token)
    if data or (has_total and (not enrollment_only and _count(report_rows[-1][-1]) != (total, "observed"))):
        raise ContractError("Ethnicity publisher categories or total differ")
    if has_total and enrollment_only and _count(report_rows[-1][-1])[1] != "observed":
        raise ContractError("Enrollment-only publisher total is not observed")
    # Without a separate program total, report only the checked category cells.
    return len(report_rows) - int(has_total and enrollment_only)


def _annual_enrollment_control(store: ProvenanceStore, witness: dict[str, Any], ref: ArtifactRef,
                               native: list[dict[str, Any]]) -> int:
    """Replay reviewed literal Table 1 controls, not an automatic PDF extraction."""
    key = ref.edition
    if (key.dataset != _ETHNICITY or key.scope != "state" or not 2019 <= int(key.edition) <= 2022
            or witness["entity"] != "state" or witness["table"] != "Table 1"
            or witness["physical_page"] != 16 or witness["measurement_year"] != int(key.edition)):
        raise ContractError("Annual enrollment control scope or period differs")
    record = store.read_record(witness["receipt"])
    artifact = record["artifact"]
    if (record["kind"] != "acquisition" or record["method"] != "download"
            or record["section"] != "reference" or record["dataset"] != "reference:peims_enrollment_research_state"
            or record["requested_year"] != int(key.edition) or record["resolved_year"] != int(key.edition)
            or record["requested_url"] != witness["requested_url"] or record["resolved_url"] != witness["resolved_url"]
            or record["response_headers"].get("content-type", "").split(";")[0].strip().lower() != "application/pdf"
            or record["parameters"].get("http_method") != "GET" or record["parameters"].get("http_status") != 200
            or artifact["sha256"] != witness["sha256"] or artifact["size_bytes"] != witness["size_bytes"]
            or artifact["sha256"] in ref.contract["inputs"]
            or store.verify_artifact(artifact["sha256"]).stat().st_size != artifact["size_bytes"]):
        raise ContractError("Invalid reviewed annual enrollment acquisition")
    data = {_label(row["ethnicity"]): row for row in native}
    controls = witness["counts"]
    source_labels = witness["source_labels"]
    if (len(data) != len(native) or len(data) != 7 or len(controls) != 7 or set(source_labels) != set(controls)
            or set(data) != {_label(label) for label in source_labels.values()}):
        raise ContractError("Annual enrollment categories differ")
    for label, count in controls.items():
        if type(count) is not int or count < 0:
            raise ContractError("Annual enrollment control must be an observed count")
        _compare_count(data[_label(source_labels[label])], "enrollment_by_ethnicity_count", str(count))
    return len(controls)


def _transfer(path: Path, ref: ArtifactRef, district: str, table: Any) -> int:
    from pyarrow.dataset import field

    with path.open(encoding="utf-8", newline="") as stream:
        rows = [tuple(row) for row in csv.reader(stream, strict=True)]
    year = int(ref.edition.edition)
    headings = transfer_columns("district", year=year)
    header, = (index for index, row in enumerate(rows) if row == headings)
    number = district.split(" ", 1)[0]
    period = f"{year - 1}-{year}"
    district_suffix = f" ({number})" if year in _PARENTHESIZED_DISTRICT_ID_EDITIONS else f"  -  {number}"
    body = rows[header + 1:]
    end = next((index for index, row in enumerate(body) if len(row) != len(headings)), len(body))
    source, footer = body[:end], body[end:]
    if (("District Level Transfer Report",) not in rows[:header] or not source
            or any(row[0] != period or not row[3].endswith(district_suffix) for row in source)
            or any(len(row) > 1 for row in footer)
            or tuple(row[0].strip() for row in footer if row) != _FOOTNOTES):
        raise ContractError("Independent transfer report edition, district or row width differs")
    columns = ["school_year", "REPORT_REGION", "reporting_region_name", headings[3],
               "reporting_charter_status", "report_number", "REPORT_TYPE", "line_group_number",
               headings[8], headings[-1]]
    selected = table.to_table(columns=columns, filter=field("reporting_district_number") == "'" + number)
    if source != [tuple(row[name] for name in columns) for row in selected.to_pylist()]:
        raise ContractError("Independent transfer report rows differ")
    return len(source)


def _historical_transfer(release: DataRelease, store: ProvenanceStore, ref: ArtifactRef, receipt: str, table: Any) -> int:
    from pyarrow.dataset import field

    key = ref.edition
    year = int(key.edition)
    metadata = release.catalog.metadata(key.dataset, edition=key)
    policy = release.catalog.policy(key.dataset, edition=key)
    source = ResolvedDataset(key.dataset, "data_sources", year, year, "", metadata)
    region_csv, = (item["record_id"] for item in release.catalog.acquisitions(key.dataset, edition=key)
                   if dict(item["parameters"]["form_controls"]).get("selected_id") == "13")
    if receipt != _historical_district_masking_receipt(source, policy, region_csv, store.read_record):
        raise ContractError("Historical transfer witness differs from the bound Region 13 report")
    record = store.read_record(receipt)
    artifact = record["artifact"]
    mime = Message()
    mime["content-type"] = record["response_headers"]["content-type"]
    charset = mime.get_content_charset()
    if not charset or not 0 < artifact["size_bytes"] <= 1024 * 1024:
        raise ContractError("Historical transfer HTML lacks bounded publisher bytes or charset")
    path = store.verify_artifact(artifact["sha256"])
    if path.stat().st_size != artifact["size_bytes"]:
        raise ContractError("Historical transfer HTML size differs from its receipt")
    rows = _Rows(path.read_text(encoding=charset)).rows
    short = year in _DISTRICT_YEARS_WITHOUT_CHARTER
    period = f"{year - 1}-{year % 100:02d}" if short else f"{year - 1}-{year}"
    title, = (index for index, row in enumerate(rows[:2]) if row == ["Texas Education Agency"])
    if rows[title:title + 4] != [["Texas Education Agency"], ["Student Transfers Report"], [period], ["Region XIII Austin"]]:
        raise ContractError("Historical transfer HTML period or region differs")
    legend = ('Certain values are masked with the value "n/a" to comply with FERPA.' if year == 2018 else
              'Counts less than 5 and greater than 0, and certain totals, are masked with the value "n/a" to comply with FERPA.')
    if [legend] not in rows:
        raise ContractError("Historical transfer HTML lacks the exact publisher masking legend")
    district_id = re.compile(r"^.+ \(([0-9]{6})\)$")
    directions = {"Transfers In From": "in", "Transfers Out To": "out"}
    totals = {"in": "Total Transfers In", "out": "Total Transfers Out"}
    owner = direction = None
    html: dict[tuple[str, str, str | None], str] = {}
    for row in rows:
        if len(row) == 1 and (match := district_id.fullmatch(row[0])):
            owner, direction = "'" + match[1], None
        elif len(row) == 3 and row[1] not in {"", "District Name (Number)"}:
            direction = directions[row[0]] if row[0] else direction
            if owner is None or direction is None:
                raise ContractError("Historical transfer HTML observation lacks its report district or direction")
            partner = None
            if row[1] != totals[direction]:
                match = district_id.fullmatch(row[1])
                if match is None:
                    raise ContractError("Historical transfer HTML partner lacks its full district identifier")
                partner = "'" + match[1]
            key_tuple = owner, direction, partner
            if key_tuple in html:
                raise ContractError("Historical transfer HTML repeats a directional observation")
            html[key_tuple] = row[2]
    native = table.to_table(columns=["reporting_district_number", "transfer_direction", "partner_district_number",
        "TRANSFERS_IN_OUT", "transfer_count_status", "student_transfer_count"],
        filter=(field("reporting_region") == "'13") & (field("transfer_row_kind") != "separator"))
    for row in native.to_pylist():
        key_tuple = row["reporting_district_number"], row["transfer_direction"], row["partner_district_number"]
        raw = row["TRANSFERS_IN_OUT"]
        masked = raw == _historical_mask_token(year)
        expected = "n/a" if masked else f"{int(raw):,}"
        if (html.pop(key_tuple, None) != expected
                or row["transfer_count_status"] != ("suppressed" if masked else "observed")
                or row["student_transfer_count"] != (None if masked else int(raw))):
            raise ContractError("Historical transfer HTML and native observations differ")
    if not native.num_rows or html:
        raise ContractError("Historical transfer HTML and native rosters differ")
    return native.num_rows



class _CountyRows(_Rows):
    """Apply explicit publisher row groups to county labels only."""

    def __init__(self, content: str):
        self._county = ""
        self._remaining = 0
        self._rowspan = 0
        super().__init__(content)
        if self._remaining or self._rowspan:
            raise ContractError("Incomplete primary disability county row group")

    def handle_starttag(self, tag, attrs):
        super().handle_starttag(tag, attrs)
        attributes = dict(attrs)
        if tag == "th" and attributes.get("scope") == "rowgroup":
            if self._remaining or self._rowspan or self.row:
                raise ContractError("Overlapping primary disability county row groups")
            self._rowspan = int(attributes.get("rowspan") or "0")
            if not 2 <= self._rowspan <= 20:
                raise ContractError("Invalid primary disability county row group")

    def handle_endtag(self, tag):
        super().handle_endtag(tag)
        if tag != "tr" or not self.rows:
            return
        if self._rowspan:
            self._county = self.rows[-1][0]
            self._remaining = self._rowspan - 1
            self._rowspan = 0
        elif self._remaining:
            self.rows[-1].insert(0, self._county)
            self._remaining -= 1


def _geographic_disability(store: ProvenanceStore, receipt: str, ref: ArtifactRef,
                           native: list[dict[str, Any]], columns: dict[str, str]) -> tuple[int, list[str]]:
    key = ref.edition
    record = store.read_record(receipt)
    transport = record["parameters"]
    county = key.scope == "county_region"
    expected = {
        "_service": "marykay", "_program": "adhoc.std_driver1.sas", "_debug": "0", "RptClass": "SpecEd",
        "SchoolYr": key.edition[-2:], "report": "StateCounty" if county else "StateRegion", "format": "html",
    }
    controls = transport.get("form_controls", [])
    artifact = record["artifact"]
    if (record["dataset"] != "reference:peims_primary_disability_geography_witness" or record["section"] != "reference"
            or record["kind"] != "acquisition" or record["method"] != "download"
            or record["requested_year"] != record["resolved_year"] or str(record["resolved_year"]) != key.edition
            or record["requested_url"] != _BROKER or record["resolved_url"] != _BROKER
            or transport.get("form_url") != _BROKER or transport.get("http_method") != "POST"
            or transport.get("http_status") != 200 or len(controls) != len(expected) or dict(controls) != expected
            or record["response_headers"].get("content-type", "").split(";")[0].strip().lower() != "text/html"
            or artifact["sha256"] in ref.contract["inputs"] or not 0 < artifact["size_bytes"] <= 2 * 1024**2):
        raise ContractError("Invalid independent primary disability geography acquisition")
    path = store.verify_artifact(artifact["sha256"])
    if path.stat().st_size != artifact["size_bytes"]:
        raise ContractError("Primary disability geography witness size differs")
    rows = (_CountyRows if county else _Rows)(path.read_text(encoding="cp1252")).rows
    title = f"Students Receiving Special Education Services By Primary DisabilityPEIMS Data {int(key.edition)-1}-{key.edition}"
    heading = ["County/Region" if county else "Region", "Primary Disability"]
    scope = "Statewide by County, by Region" if county else "Statewide by Region"
    if len(rows) < 5 or not rows[0][0].endswith(title) or rows[1:3] != [[scope], heading]:
        raise ContractError("Primary disability geography heading differs")
    codes = rows[3]
    omitted = sorted(set(columns) - set(codes))
    if (len(codes) != len(set(codes)) or not set(codes) <= set(columns)
            or omitted != (["DD"] if key.edition == "2013" else [])):
        raise ContractError("Primary disability geography publisher columns differ")
    axes = ("county_name", "region_number") if county else ("region_number",)
    by_key = {tuple(row[field] for field in axes): row for row in native}
    if len(by_key) != len(native):
        raise ContractError("Duplicate native primary disability geographic row")
    matched = 0
    for row in rows[4:]:
        physical = by_key.pop(tuple(row[:len(axes)]), None)
        if physical is None:
            raise ContractError("Primary disability geography publisher row differs")
        for code, token in zip(codes, row[len(axes):], strict=True):
            _compare_count(physical, columns[code], token)
            matched += 1
        for code in omitted:
            field = columns[code]
            if (physical[field], physical[f"peims_raw_{field}"], physical[f"peims_status_{field}"]) != (0, "0", "observed"):
                raise ContractError("Unreported primary disability column differs from its literal CSV zeros")
    if by_key or not matched:
        raise ContractError("Primary disability geography publisher coverage differs")
    return matched, omitted


def validate_native_witnesses(release: DataRelease, store: ProvenanceStore, references: dict[str, Any]) -> dict[str, Any]:
    """Check the exact reviewed artifacts against independent report bytes."""
    from pyarrow.dataset import field

    cases = []
    peims_values = transfer_rows = 0
    totals: dict[tuple[str, str, str], int] = {}
    enrollment_only = _enrollment_only_manifest(release.manifest_sha256)
    refs = [(release.catalog.artifact_ref(case["artifact"]), case) for case in references.values()]
    for ref, case in sorted(refs, key=lambda item: item[0].edition.dataset != _PROGRAM):
        key = ref.edition
        if not case["reports"]:
            raise ContractError("Each reviewed native edition requires independent publisher witnesses")
        table = release.analytical_dataset(ref.identity)
        columns = ({entry["code"]: entry["field"] for entry in release.catalog.variables(edition=key)
                    if entry["unit"] == "count"} if key.dataset in (PRIMARY_DISABILITY, PRIMARY_DISABILITY_GEOGRAPHY) else {})
        for witness in case["reports"]:
            entity, receipt = witness["entity"], witness["receipt"]
            total_key = (key.edition, key.scope, entity)
            omitted: list[str] = []
            try:
                kind = witness.get("kind")
                if kind not in (None, "enrollment_only_html", "reviewed_annual_report_table1"):
                    raise ContractError("Unknown reviewed publisher witness kind")
                if kind is not None and not enrollment_only:
                    raise ContractError("Enrollment-only witness requires its exact reviewed manifest")
                if kind == "enrollment_only_html" and key.dataset != _ETHNICITY:
                    raise ContractError("Enrollment-only HTML witness requires the ethnicity dataset")
                if "unreported_codes" in witness and key.dataset != PRIMARY_DISABILITY:
                    raise ContractError("Unreported codes require a primary disability witness")
                if key.dataset == PRIMARY_DISABILITY_GEOGRAPHY:
                    if entity != key.scope or len(case["reports"]) != 1:
                        raise ContractError("Primary disability geography requires the full publisher roster")
                    count, omitted = _geographic_disability(store, receipt, ref, table.to_table().to_pylist(), columns)
                    peims_values += count
                elif kind == "reviewed_annual_report_table1":
                    count = _annual_enrollment_control(store, witness, ref, table.to_table().to_pylist())
                    peims_values += count
                elif key.dataset == _TRANSFER and int(key.edition) in _HEADER_FIRST_DISTRICT_YEARS:
                    if entity != "Region 13":
                        raise ContractError("Historical transfer HTML witness must select Region 13")
                    count = _historical_transfer(release, store, ref, receipt, table)
                    transfer_rows += count
                elif key.dataset == _TRANSFER:
                    count = _transfer(_open_witness(store, receipt, ref, entity), ref, entity, table)
                    transfer_rows += count
                else:
                    path = _open_witness(store, receipt, ref, entity)
                    content = path.read_text(encoding="cp1252")
                    if f"{int(key.edition) - 1}-{key.edition}" not in content:
                        raise ContractError("PEIMS publisher report school year differs")
                    rows = _Rows(content).rows
                    selection = None if key.scope == "state" else field(f"{key.scope}_number") == entity
                    native = table.to_table(filter=selection).to_pylist()
                    if key.dataset == _PROGRAM:
                        year = int(key.edition)
                        fields = (set(release.catalog.metadata(key.dataset, edition=key).metrics) if year < 2023 else None)
                        count, totals[total_key] = _program(rows, native, entity, year=year, historical_fields=fields)
                    elif key.dataset == PRIMARY_DISABILITY:
                        count, omitted = _primary_disability(rows, native, key, entity, columns,
                                                            witness.get("unreported_codes", []))
                    else:
                        independent_total = None if kind == "enrollment_only_html" else totals[total_key]
                        count = _ethnicity(rows, native, key, entity, independent_total,
                                           enrollment_only=kind == "enrollment_only_html")
                    peims_values += count
            except (ValueError, KeyError, TypeError, IndexError, OSError, csv.Error, ContractError) as error:
                raise ContractError(f"Publisher witness {receipt} failed for {key.dataset} {entity}: {error}") from error
            cases.append({"edition_id": key.identity, "entity": entity, "receipt": receipt,
                          "rows" if key.dataset == _TRANSFER else "values": count,
                          **({"kind": kind, "physical_page": witness["physical_page"]}
                             if kind == "reviewed_annual_report_table1" else {"kind": kind} if kind else {}),
                          **({"unreported_codes": omitted} if omitted else {})})
    return {"reports": cases, "peims_values": peims_values, "transfer_rows": transfer_rows}
