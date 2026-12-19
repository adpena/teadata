"""Historical TAPR attendance preserves literal observations and masking states."""

from decimal import Decimal, localcontext
from types import SimpleNamespace
from typing import cast

import pytest

from teadata.dataset_metadata import ArtifactRef, EditionKey
from teadata.manifest import ContractError
from teadata.native_tapr_attendance import (
    _history_evidence, _historical_named_label, _historical_request, _named_match, _projected_header, _support,
    archive_export_contract,
)
from teadata.provenance import ProvenanceStore
from teadata.release import DataRelease
from teadata.tapr_attendance import (
    _attendance_fields, _parse, _reviewed_request, archival_download_selection, attendance_table_name,
)


def test_attendance_exact_rounding_and_distinct_nonobserved_states():
    assert _parse(("900.5", "1000.0", "90.1")) == ("observed", (Decimal("900.5"), Decimal("1000.0"), Decimal("90.1")))
    with localcontext(prec=3):
        assert _parse(("82927", "87343", "94.9"))[0] == "observed"
    assert _parse(("0", "900", "0")) == ("observed", (Decimal(0), Decimal(900), Decimal(0)))
    assert _parse(("-1", "-1", "-1")) == ("suppressed", (None, None, None))
    assert _parse(("", "", "")) == ("missing", (None, None, None))
    assert _parse((".", ".", "."), legacy_grad=True) == ("not_applicable", (None, None, None))
    assert _parse(("0", "900", "0"), legacy_grad=True)[0] == "observed"
    with pytest.raises(ContractError, match="mixed-status"):
        _parse((".", ".", "-1"), legacy_grad=True)


@pytest.mark.parametrize("source", [
    ("900.5", "1000.0", "90.0"), ("500", "899", "55.6"), ("1000.1", "1000", "100"),
    ("-1", "900", "-1"), ("", "-1", ""), ("-2", "-2", "-2"), ("0", "9e2", "0"), (".", ".", "."),
])
def test_unreviewed_attendance_tuple_is_rejected(source):
    with pytest.raises(ContractError):
        _parse(source)


@pytest.mark.parametrize(("edition", "scope", "key", "code"), [
    (2024, "state", None, "SA0AT23N"),
    (2025, "region", "region_number", "RA0AT24N"),
    (2024, "district", "district_number", "DA0AT23N"),
    (2024, "campus", "campus_number", "CA0AT23N"),
])
def test_attendance_fields_follow_the_measurement_period_and_original_geography(tmp_path, edition, scope, key, code):
    request = _reviewed_request(tmp_path, scope, edition=edition)
    fields = _attendance_fields(request, scope=scope)
    assert request.key_field == key
    assert fields[0]["field"] == "attendance_all_students_days_present"
    assert fields[0]["code"] == code
    assert len(fields) == len({field["code"] for field in fields}) == 42


def test_attendance_will_not_substitute_a_different_geography_or_edition(tmp_path):
    request = _reviewed_request(tmp_path, "region", edition=2025)
    with pytest.raises(ContractError, match="geography and report edition"):
        _attendance_fields(request, scope="district")
    with pytest.raises(ContractError, match="geography and report edition"):
        _reviewed_request(tmp_path, "state", edition=2026)


@pytest.mark.parametrize(("edition", "years", "scope", "raw_width", "rows"), [
    (2021, (2019, 2020), "state", 940, 1),
    (2021, (2019, 2020), "region", 941, 20),
    (2021, (2019, 2020), "district", 942, 1204),
    (2021, (2019, 2020), "campus", 944, 8840),
    (2023, (2021, 2022), "state", 940, 1),
    (2023, (2021, 2022), "region", 941, 20),
    (2023, (2021, 2022), "district", 942, 1209),
    (2023, (2021, 2022), "campus", 944, 9044),
])
def test_legacy_grad_requires_exact_measurement_year_and_code_only_layout(tmp_path, edition, years, scope, raw_width, rows):
    request = _reviewed_request(tmp_path, scope, edition=edition)
    assert len(request.mapping["fields"]) == raw_width
    assert request.mapping["layout"] == {"code_record": 1, "label_record": None, "first_data_record": 2,
        "last_data_record": rows + 1, "annotations": [], "code_only_export": True}
    for year in years:
        fields = _attendance_fields(request, scope=scope, measurement_year=year)
        assert len(fields) == 42
        assert fields[0]["code"] == f"{scope[0].upper()}A0AT{year % 100}N" == fields[0]["label"]
    with pytest.raises(ContractError, match="requires attendance measurement year"):
        _attendance_fields(request, scope=scope)
    with pytest.raises(ContractError, match="requires attendance measurement year"):
        _attendance_fields(request, scope=scope, measurement_year=years[-1] + 1)


def test_legacy_grad_normalizes_only_its_retained_esc_key_spelling():
    import pyarrow as pa

    from teadata.tapr import tapr_source_identifiers

    values = pa.array(["'01", "'20"])
    dataset = "region_tapr_dropout_attendance"
    assert tapr_source_identifiers(values, key_field="region_number", dataset=dataset, edition="2021").to_pylist() == ["01", "20"]
    assert tapr_source_identifiers(values, key_field="region_number", dataset=dataset, edition="2023").to_pylist() == ["01", "20"]
    with pytest.raises(ValueError, match="Invalid education service center code"):
        tapr_source_identifiers(values, key_field="region_number", dataset=dataset, edition="2024")


@pytest.mark.parametrize(("edition", "years", "selector", "label", "width", "rows"), [
    (2015, (2013, 2014), "PERF", "ELL", 2301, 8646),
    (2017, (2015, 2016), "PERF", "ELL", 3519, 8757),
    (2019, (2017, 2018), "GRAD", "EL", 869, 8838),
])
def test_earliest_archives_bind_literal_lep_and_two_distinct_periods(tmp_path, edition, years, selector, label, width, rows):
    request = _reviewed_request(tmp_path, "campus", edition=edition)
    assert len(request.mapping["fields"]) == width
    assert request.mapping["layout"]["last_data_record"] == rows + 1
    assert archival_download_selection(edition) == selector
    assert _historical_named_label(edition) == label
    for year in years:
        fields = _attendance_fields(request, scope="campus", measurement_year=year)
        _, header = _projected_header(request, fields, edition=edition, year=year)
        assert header["table"] == f"historical_attendance_rate_{year}"
        assert header["metric_period"] == {"kind": "school_year", "start_year": year - 1, "end_year": year}
        assert not any("_eb_el_" in field["field"] for field in fields)
        rate, = [field for field in fields if field["field"] == "attendance_lep_percent"]
        assert rate["code"] == f"CL0AT{year % 100:02d}R"
        assert rate["publisher_description"] == f"Campus {year} Attendance: LEP Rate"
        assert [item["url"].split("/")[-2] for item in _history_evidence()["periods"][str(year)]] == [str(year + 1)] * 2
    with pytest.raises(ContractError, match="requires attendance measurement year"):
        _attendance_fields(request, scope="campus", measurement_year=years[0] - 1)


def test_historical_named_requests_bind_geography_and_period():
    url = "https://rptsvr1.tea.texas.gov/perfreport/tapr/2017/static/region/region13.pdf"
    _historical_request(url, edition=2017, scope="region", identifier="13")
    with pytest.raises(ContractError, match="PDF request"):
        _historical_request(url, edition=2015, scope="region", identifier="13")
    with pytest.raises(ContractError, match="PDF request"):
        _historical_request(url, edition=2017, scope="region", identifier="12")

    url = (
        "https://rptsvr1.tea.texas.gov/cgi/sas/broker?_debug=0&_program=perfrept.perfmast.sas&_service=marykay"
        "&app=PUBLIC&batch=N&level=state&namenum=&prgopt=2019%2Ftapr%2Fattendgrad.sas&ptype=H&search=distnum&single=N"
    )
    _historical_request(url, edition=2019, scope="state", identifier="S")
    with pytest.raises(ContractError, match="broker request"):
        _historical_request(url.replace("namenum=", "namenum=13"), edition=2019, scope="state", identifier="S")


def test_modern_named_report_selects_the_matching_measurement_period(tmp_path):
    import pyarrow as pa

    columns = ["State", "AfricanAmerican", "Hispanic", "White", "AmericanIndian", "Asian",
               "PacificIslander", "TwoorMoreRaces", "SpecialEd", "EconDisadv", "EB/EL"]
    rows = [["2024-25 Attendance, Graduation, and Dropout Rates"], ["State"], ["", *columns],
            ["Attendance Rate"], ["2024-25", *(["94.9%"] * 11)], ["2023-24", *(["93.6%"] * 11)]]
    source = tmp_path / "named.html"
    source.write_text("<table>" + "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows
    ) + "</table>")
    url = "https://rptsvr1.tea.texas.gov/cgi/sas/broker?ccyy=2025&id=S&lev=S&prgopt=reports/tapr/attendgrad.sas"
    record = {"requested_url": url, "method": "download", "downloaded_at": "2026-10-01", "artifact": {"sha256": "witness"}}
    store = cast(ProvenanceStore, SimpleNamespace(read_record=lambda _: record, verify_artifact=lambda _: source))
    populations = ("all_students", "african_american", "hispanic", "white", "american_indian", "asian",
                   "pacific_islander", "two_or_more_races", "special_education", "economically_disadvantaged", "eb_el")
    values = {f"attendance_{population}_percent": [Decimal("93.6")] for population in populations}
    statuses = {f"attendance_status_{field}": ["observed"] for field in values}
    table = pa.Table.from_pydict(values | statuses)
    assert _named_match(store, "state", table, edition=2025, measurement_year=2024)[1:] == ("S", "93.6%", 11)


@pytest.mark.parametrize(("edition", "year"), [(2021, 2019), (2023, 2021)])
def test_legacy_export_binds_raw_columns_to_physical_positions_and_layout(tmp_path, edition, year):
    request = _reviewed_request(tmp_path, "district", edition=edition)
    fields = _attendance_fields(request, scope="district", measurement_year=year)
    ordered, projected = _projected_header(request, fields, edition=edition, year=year)
    key = EditionKey(request.dataset, str(edition), EditionKey.source_revision((request.mapping["input_sha256"],)),
                     "district", attendance_table_name(edition, year), "one original publisher row per district_number")
    artifact = cast(ArtifactRef, SimpleNamespace(
        edition=key, public_columns=tuple(field["field"] for field in ordered),
        contract={"key_columns": ["district_number"], "column_support": _support(fields, "district_number")},
    ))
    catalog = SimpleNamespace(_source_header_table=lambda _: projected)
    release = cast(DataRelease, SimpleNamespace(catalog=catalog))
    positions, aliases = archive_export_contract(release, artifact)
    assert positions["district_number"] == 1
    assert positions["attendance_all_students_days_present"] == 44
    assert aliases["district_number"] == "attendance_raw_district_number"
    assert aliases["attendance_asian_percent"] == "attendance_raw_attendance_asian_percent"
    catalog._source_header_table = lambda _: {**projected, "layout": {**projected["layout"], "code_only_export": False}}
    with pytest.raises(ContractError, match="differs from its source contract"):
        archive_export_contract(release, artifact)


def test_campus_2026_bulk_preserves_measurement_and_population_boundaries(tmp_path):
    from teadata.tapr_attendance import _chronic_fields, chronic_archive_scopes

    request = _reviewed_request(tmp_path, "campus", edition=2026)
    fields = _attendance_fields(request, scope="campus", measurement_year=2025)
    chronic = _chronic_fields(request, scope="campus", year=2025)
    assert len(fields) == 45 and len(chronic) == 39
    assert chronic_archive_scopes(2025) == ("campus",)
    columns = {f["field"]: f for f in (*fields, *chronic)}
    assert columns["attendance_gifted_talented_percent"]["code"] == "CT0AT25R"
    assert columns["chronic_absence_gifted_talented_percent"]["code"] == "CT0CA25R"
    assert columns["attendance_all_students_days_membership"]["dictionary_status"] == "not_documented"
    assert columns["attendance_all_students_days_membership"]["label"].endswith("Days Membership")
    with pytest.raises(ContractError, match="measurement year"):
        _attendance_fields(request, scope="campus", measurement_year=2026)
    with pytest.raises(ContractError, match="geography"):
        _reviewed_request(tmp_path, "district", edition=2026)
    with pytest.raises(ContractError, match="period"):
        _chronic_fields(request, scope="campus", year=2024)
