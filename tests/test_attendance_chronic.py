"""The retained 2025 campus report has distinct benchmark roles and actual periods.

Publisher cells below were frozen from receipt430eeb…8bfd17, original HTML
9d008bfd…a1634121, campus227901002. The short fixture isolates its source grid.
"""

from decimal import Decimal
from datetime import datetime, timezone
from hashlib import sha256

import pytest

from teadata.attendance_chronic import AttendanceReportUnavailable, compare_annual_reports, read_attendance_report
from teadata.manifest import ContractError
from teadata.tapr_attendance import _parse_chronic, chronic_archive_scopes


_URL = ("https://rptsvr1.tea.texas.gov/cgi/sas/broker?_service=marykay&_program=perfrept.perfmast.sas"
        "&ccyy=2025&id=227901002&lev=C&prgopt=reports/tapr/attendgrad.sas")
_HEADERS = ["", "State", "District", "Campus", "AfricanAmerican", "Hispanic", "White", "AmericanIndian",
            "Asian", "PacificIslander", "Two orMoreRaces", "SpecialEd", "EconDisadv", "EB/EL"]
_ROWS = [
    _HEADERS, ["Attendance Rate"],
    ["2024-25", "93.9%", "92.3%", "94.0%", "93.4%", "92.1%", "95.4%", "*", "95.3%", "*", "93.7%", "91.3%", "91.0%", "89.4%"],
    ["2023-24", "93.6%", "91.3%", "91.9%", "92.7%", "89.8%", "93.4%", "*", "93.6%", "*", "92.4%", "87.6%", "89.8%", "87.7%"],
    ["Chronic Absenteeism"],
    ["2024-25", "18.0%", "23.3%", "16.9%", "20.0%", "24.1%", "11.2%", "*", "16.0%", "*", "16.8%", "28.5%", "29.7%", "35.9%"],
    ["2023-24", "19.0%", "26.4%", "24.3%", "20.3%", "32.8%", "18.5%", "*", "16.7%", "*", "23.4%", "36.9%", "34.6%", "38.6%"],
    ["Indicates there are no students in the group."],
    ["Indicates results are masked due to small numbers to protect student confidentiality."],
    ["Indicates that the data for this item were statistically improbable or were reported outside a reasonable range."],
    ["2024-25 reporting now reflects Attendance and Chronic Absenteeism data from the 2024-25 and 2023-24 school years."],
]


def _report(rows):
    return ("<table>" + "".join("<tr>" + "".join("<td>" + cell + "</td>" for cell in row)
                               + "</tr>" for row in rows) + "</table>").encode("latin-1")


@pytest.mark.parametrize(("tokens", "statuses", "expected"), [
    (("-3", "-3", "0.0"), ("suppressed", "suppressed", "observed"), (None, None, Decimal("0.0"))),
    (("-3", "-3", "32.1"), ("suppressed", "suppressed", "observed"), (None, None, Decimal("32.1"))),
    (("-1", "-1", "-1"), ("suppressed",) * 3, (None,) * 3),
    ((".", ".", "."), ("not_applicable",) * 3, (None,) * 3),
    (("", "", ""), ("missing",) * 3, (None,) * 3),
    (("1", "16", "6.3"), ("observed",) * 3, (Decimal(1), Decimal(16), Decimal("6.3"))),
])
def test_tapr_chronic_absence_statuses_preserve_the_publisher_tokens(tokens, statuses, expected):
    assert _parse_chronic(tokens) == (statuses, expected)


@pytest.mark.parametrize("tokens", [
    ("-3", "16", "6.3"), ("1", "-3", "6.3"), ("-3", "-3", "100.1"),
    ("1", "16", "6.2"), ("1", "4", "25"), ("0", "0", "0"), ("1", "6", "-1"),
])
def test_tapr_chronic_absence_rejects_unreviewed_tuples(tokens):
    with pytest.raises(ContractError, match="chronic absence"):
        _parse_chronic(tokens)


def test_tapr_regional_revision_retains_original_cohort_and_rejects_old_file(tmp_path):
    from teadata.tapr_attendance import _chronic_cohorts, _chronic_fields, _chronic_request, _reviewed_request

    assert _chronic_cohorts(2023) == (chronic_archive_scopes(2023), ("region",))
    old = _reviewed_request(tmp_path, "region", edition=2024)
    clean = _chronic_request(tmp_path, "region", 2023)
    assert clean.mapping["input_sha256"] == "2623a125254674870c14f5e9be35b0ff1b63922d76ad64a1cfca9bff19880798"
    assert clean.mapping["layout"]["annotations"] == []
    assert old.mapping["layout"]["annotations"][0]["first_record"] == 23
    assert clean.mapping["fields"] == old.mapping["fields"]
    with pytest.raises(ContractError, match="reviewed source"):
        _chronic_fields(old, scope="region", year=2023)
    fields = _chronic_fields(clean, scope="region", year=2023)
    assert len(fields) == 36
    assert {f["code"]: f["field"] for f in fields if f["code"] in {"RE0CA23R", "RS0CA23R"}} == {
        "RE0CA23R": "chronic_absence_economically_disadvantaged_percent",
        "RS0CA23R": "chronic_absence_special_education_percent",
    }


@pytest.mark.parametrize(("year", "regional"), [(2024, True), (2023, "true"), (None, True), (2023.0, True)])
def test_tapr_regional_supplement_requires_exact_period_and_boolean(tmp_path, year, regional):
    from teadata.native_tapr_attendance import materialize_tapr_attendance
    from teadata.provenance import ProvenanceStore

    store = ProvenanceStore(tmp_path / "store")
    with pytest.raises(ContractError, match="Regional supplement"):
        materialize_tapr_attendance(store, witness_store=store, output=tmp_path / "out",
                                    chronic_year=year, region_only=regional)
    assert not (tmp_path / "out").exists()


def test_tapr_chronic_absence_does_not_admit_sas_error_footer():
    assert "region" not in chronic_archive_scopes(2023)
    assert "region" in chronic_archive_scopes(2022)


def test_tapr_2024_chronic_absence_preserves_the_existing_texas_and_esc_sources():
    assert set(chronic_archive_scopes(2024)) == {"campus", "district"}


def test_published_local_rates_keep_both_actual_periods_and_masks():
    result = read_attendance_report(_report(_ROWS), scope="campus", identifier="227901002", url=_URL)
    assert set(result) == {2024, 2025}
    assert result[2025]["chronic_absence_all_students_percent"] == Decimal("16.9")
    assert result[2024]["chronic_absence_all_students_percent"] == Decimal("24.3")
    assert result[2025]["attendance_all_students_percent"] == Decimal("94.0")
    assert result[2025]["chronic_absence_american_indian_percent"] is None
    assert result[2025]["attendance_raw_chronic_absence_american_indian_percent"] == "*"
    assert result[2025]["attendance_status_chronic_absence_american_indian_percent"] == "suppressed"
    assert result[2025]["attendance_column_chronic_absence_all_students_percent"] == 4
    assert len([field for field in result[2025] if field.startswith("chronic_absence_")]) == 11


@pytest.mark.parametrize("replacement", ["2025-26", "2023-24"])
def test_source_edition_cannot_replace_or_duplicate_the_actual_year(replacement):
    rows = [list(row) for row in _ROWS]
    rows[5][0] = replacement
    with pytest.raises(ContractError, match="measurement period"):
        read_attendance_report(_report(rows), scope="campus", identifier="227901002", url=_URL)


@pytest.mark.parametrize("token,status", [("0.0%", "observed"), ("-", "not_applicable"), ("?", "invalid")])
def test_named_legend_preserves_zero_absent_group_and_questionable_values(token, status):
    rows = [list(row) for row in _ROWS]
    rows[5][3] = token
    result = read_attendance_report(_report(rows), scope="campus", identifier="227901002", url=_URL)
    assert result[2025]["attendance_status_chronic_absence_all_students_percent"] == status
    assert result[2025]["attendance_raw_chronic_absence_all_students_percent"] == token
    assert result[2025]["chronic_absence_all_students_percent"] == (Decimal(0) if status == "observed" else None)


@pytest.mark.parametrize("token", ["", "**", "100.1%", "16.90%", "16.9"])
def test_unreviewed_token_or_representation_fails(token):
    rows = [list(row) for row in _ROWS]
    rows[5][3] = token
    with pytest.raises(ContractError):
        read_attendance_report(_report(rows), scope="campus", identifier="227901002", url=_URL)


def test_report_identity_and_population_column_change_fail():
    with pytest.raises(ContractError, match="scope, identifier or source edition"):
        read_attendance_report(_report(_ROWS), scope="campus", identifier="227901003", url=_URL)
    rows = [list(row) for row in _ROWS]
    rows[0][-1] = "Other"
    with pytest.raises(ContractError, match="population"):
        read_attendance_report(_report(rows), scope="campus", identifier="227901002", url=_URL)


def test_district_notice_survives_the_december_navigation_update_only():
    url = _URL.replace("ccyy=2025&id=227901002&lev=C", "ccyy=2026&id=111801&lev=D")
    title = ["2025-26 Attendance, Graduation, and Dropout Rates"]
    heading = ["", "Texas Education Agency", ""]
    district = ["LAKE GRANBURY ACADEMY CHARTER SCHOOL (111801) - HOOD COUNTY"]
    years = ["2018-19", "2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]
    updated = [*years, "2026-27"]
    notice = ["There is no data for this district."]
    footer = ["", "TEA | Analytics, Assessment, and Reporting | Performance Reporting", ""]
    for navigation in (years, updated):
        raw = _report([heading, title, district, navigation, notice, footer])
        with pytest.raises(AttendanceReportUnavailable) as missing:
            read_attendance_report(raw, scope="district", identifier="111801", url=url, edition="2026")
        assert (missing.value.source_row, missing.value.notice) == (5, notice[0])
    for body in ([district, [*years, "2027-28"], notice], [district, updated, notice, ["Attendance Rate"]],
                 [["OTHER (111802) - HOOD COUNTY"], updated, notice], [district, updated, notice, notice]):
        with pytest.raises(ContractError) as error:
            read_attendance_report(_report([heading, title, *body, footer]), scope="district",
                                   identifier="111801", url=url, edition="2026")
        assert not isinstance(error.value, AttendanceReportUnavailable)
    previous = _report([heading, ["2024-25 Attendance, Graduation, and Dropout Rates"], district, updated, notice, footer])
    with pytest.raises(ContractError, match="exclusion layout"):
        read_attendance_report(previous, scope="district", identifier="111801",
                               url=url.replace("ccyy=2026", "ccyy=2025"), edition="2025")


def _annual_pair(district=True, chronic=True):
    # Published all-student examples. Other populations are synthetic disclosure controls.
    subject = "NORTH EAST ISD (015910) - BEXAR COUNTY" if district else "State"
    prefix = ["", "State", "Region 20", "District"] if district else ["", "State"]
    navigation = [f"{year}-{year - 1999}" for year in range(2018, 2027)]
    header = _HEADERS[4:] + ["G/T"]
    heading = ["", "Texas Education Agency", ""]
    footer = ["", "TEA | Analytics, Assessment, and Reporting | Performance Reporting", ""]
    legend = [[token, *row] for token, row in zip(("-", "*", "?"), _ROWS[7:10], strict=True)]

    def row(year, tokens, width=11):
        return [year, *(tokens if district else tokens[:1]), *(["*", "?", "-", "0.0%"] * 4)[:width]]

    attendance = ["94.1%", "93.3%", "93.8%"]
    old = [heading, ["2025-26 Attendance, Graduation, and Dropout Rates"], [subject], navigation,
           prefix + header, ["Attendance Rate"], row("2025-26", attendance), row("2024-25", attendance),
           ["Chronic Absenteeism"], row("2025-26", ["17.1%", "21.0%", "18.5%"]),
           row("2024-25", ["18.0%", "21.8%", "17.7%"]), ["Annual Dropout Rate (Gr 7-8)"], *legend, footer]
    name = "Chronic Absenteeism" if chronic else "Attendance"
    new = [heading, [f"2026-27 {name}"], [subject], navigation]
    for labels in ([header, ["At Risk", "Not At Risk", "Accel InstrParticipant", "Not Accel InstrParticipant"],
                    ["KG", *map(str, range(1, 13))]] if chronic else [header]):
        if labels[0] == "KG":
            new.append(["", "Grade"])
        new.extend([prefix + labels, [f"{name} (Annual Rate)"], ["2026-27"] + ["***"] * (len(prefix + labels) - 1),
                    row("2025-26", ["16.6%", "20.5%", "18.3%"] if chronic else attendance, len(labels)),
                    [f"{name} (First, 6-Week Reporting Period)"], row("2026-27", ["12.8%", "12.2%", "*"], len(labels)),
                    row("2025-26", ["12.5%", "17.9%", "-"], len(labels))])
    new.extend([*legend, ["***", "Indicates that this data is not yet available."], footer])
    url = _URL.replace("2025", "2026").replace("227901002&lev=C", "015910&lev=D" if district else "S&lev=S")
    return old, new, dict(scope="district" if district else "state", identifier="015910" if district else "S",
                          measure="chronic_absence" if chronic else "attendance", earlier_url=url,
                          latest_url=url.replace("2026", "2027").replace("attendgrad", "chron_abs" if chronic else "attendgrad"))


@pytest.mark.parametrize(("district", "chronic", "before", "after"), [
    (True, True, "18.5%", "18.3%"), (False, True, "17.1%", "16.6%"),
    (True, False, "93.8%", "93.8%"), (False, False, "94.1%", "94.1%"),
])
def test_latest_annual_row_is_distinct_from_the_report_and_both_partial_years(district, chronic, before, after):
    old, new, args = _annual_pair(district, chronic)
    comparisons = compare_annual_reports(_report(old), _report(new), **args)
    assert len(comparisons) == 12
    first = comparisons[0]
    assert first.measurement_year == 2026 and first.field == args["measure"] + "_all_students_percent"
    assert first.identifier == args["identifier"] and first.scope == args["scope"]
    assert first.changed is chronic and first.latest.value == Decimal(after[:-1])
    assert (first.earlier.raw, first.latest.raw) == (before, after)
    for cell, source, edition, number in ((first.latest, new, "2027", 8), (first.earlier, old, "2026", 10 if chronic else 7)):
        assert (cell.edition, cell.row, cell.column) == (edition, number, 4 if district else 2)
        assert cell.sha256 == sha256(_report(source)).hexdigest()
        assert cell.raw == source[cell.row - 1][cell.column - 1]
    with pytest.raises(ContractError, match="reviewed TPRS report edition"):
        read_attendance_report(_report(new), scope=args["scope"], identifier=args["identifier"],
                               url=args["latest_url"], edition="2027")


@pytest.mark.parametrize(("token", "status"), [
    ("*", "suppressed"), ("?", "invalid"), ("-", "not_applicable"), ("***", "not_available"),
])
def test_newer_disclosure_cannot_resurrect_an_earlier_value(token, status):
    old, new, args = _annual_pair()
    for index in (7, 14, 22):
        new[index][3] = token
    item = compare_annual_reports(_report(old), _report(new), **args)[0]
    assert item.changed and item.earlier.value == Decimal("18.5")
    assert (item.latest.raw, item.latest.status, item.latest.value) == (token, status, None)


@pytest.mark.parametrize(("index", "column", "replacement"), [
    (1, 0, "2026-27 Attendance"), (2, 0, "EAST CENTRAL ISD (015911) - BEXAR COUNTY"),
    (4, 2, "Region 19"), (5, 0, "Chronic Absenteeism (First, 6-Week Reporting Period)"),
    (6, 3, "15.4%"), (7, 0, "2026-27"), (7, 4, "100.1%"), (10, 4, "**"),
    (14, 1, "17.1%"), (18, 1, "Age"), (22, 3, "18.4%"), (24, 2, "-"), (29, 1, "Masked"),
])
def test_annual_comparison_refuses_period_identity_benchmark_and_legend_drift(index, column, replacement):
    old, new, args = _annual_pair()
    new[index][column] = replacement
    with pytest.raises(ContractError):
        compare_annual_reports(_report(old), _report(new), **args)


def test_annual_comparison_refuses_unbound_edition_program_and_duplicate_period():
    old, new, args = _annual_pair()
    for url in (args["earlier_url"], args["latest_url"].replace("chron_abs", "attendgrad"),
                args["latest_url"].replace("015910", "015911")):
        with pytest.raises(ContractError):
            compare_annual_reports(_report(old), _report(new), **{**args, "latest_url": url})
    for position, extra in ((11, ["2025-26", "42.2%", *old[9][2:]]), (-4, ["**", "Different disclosure"]),
                            (-1, ["**", "Different disclosure"])):
        altered = old[:position] + [extra] + old[position:]
        with pytest.raises(ContractError):
            compare_annual_reports(_report(altered), _report(new), **args)
    for source, position in ((old, 7), (new, 8)):
        source.insert(position, source[position - 1])
        with pytest.raises(ContractError):
            compare_annual_reports(_report(old), _report(new), **args)
        source.pop(position)


def _campus_rows_2026():
    heading = [["", "Texas Education Agency", ""], ["2025-26 Attendance, Graduation, and Dropout Rates"],
               ["AUSTIN H S (227901002) - AUSTIN ISD - TRAVIS COUNTY"]]
    rates = [
        heading[0], heading[1], heading[2], [],
        _HEADERS + ["G/T"], ["Attendance Rate"],
        ["2025-26", "94.1%", "92.8%", "94.9%", "91.6%", "93.6%", "96.0%", "*", "96.8%", "*", "94.2%", "92.2%", "91.8%", "90.9%", "96.2%"],
        _ROWS[2] + ["95.8%"], ["Chronic Absenteeism"],
        ["2025-26", "16.5%", "21.5%", "14.7%", "23.1%", "21.0%", "9.7%", "40.0%", "5.6%", "*", "17.0%", "25.0%", "27.2%", "34.8%", "7.4%"],
        _ROWS[5] + ["8.5%"], *[[token, *row] for token, row in zip(("-", "*", "?"), _ROWS[7:10], strict=True)],
    ]
    return rates


def test_2026_report_binds_campus_both_years_and_its_expanded_grid():
    url = _URL.replace("ccyy=2025", "ccyy=2026")
    rates = _campus_rows_2026()
    heading = rates[:3]
    report = _report(rates)
    result = read_attendance_report(report, scope="campus", identifier="227901002", url=url, edition="2026")
    assert result[2026]["attendance_all_students_percent"] == Decimal("94.9")
    assert result[2025]["attendance_all_students_percent"] == Decimal("94.0")
    assert result[2026]["chronic_absence_all_students_percent"] == Decimal("14.7")
    assert result[2026]["attendance_gifted_talented_percent"] == Decimal("96.2")
    assert result[2026]["attendance_status_attendance_american_indian_percent"] == "suppressed"
    assert read_attendance_report(report, scope="campus", identifier="227901002",
                                  url=url + "&dds_report=D3", edition="2026") == result
    for extra in ("&dds_report=D2", "&dds_report=D3&dds_report=D3", "&_debug=0&_debug=0"):
        with pytest.raises(ContractError, match="scope, identifier or source edition"):
            read_attendance_report(report, scope="campus", identifier="227901002", url=url + extra, edition="2026")
    with pytest.raises(ContractError, match="different publisher edition or entity"):
        read_attendance_report(report, scope="campus", identifier="227901001",
                               url=url.replace("227901002", "227901001"), edition="2026")
    wrong_identity = report.replace(b"(227901002) - AUSTIN ISD", b"(227901001) - AUSTIN ISD (227901002)")
    with pytest.raises(ContractError, match="different publisher edition or entity"):
        read_attendance_report(wrong_identity, scope="campus", identifier="227901002", url=url, edition="2026")
    changed_symbol = report.replace(b"<td>*</td><td>Indicates", b"<td>?</td><td>Indicates")
    with pytest.raises(ContractError, match="different publisher disclosure legend"):
        read_attendance_report(changed_symbol, scope="campus", identifier="227901002", url=url, edition="2026")
    exclusion = ["This campus was not considered for Accountability for school year 2025-26."]
    excluded_rows = [*heading,
                     ["2018-19", "2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26"],
                     exclusion, ["", "TEA | Analytics, Assessment, and Reporting | Performance Reporting", ""]]
    missing = _report(excluded_rows)
    with pytest.raises(AttendanceReportUnavailable, match="2026 report edition"):
        read_attendance_report(missing, scope="campus", identifier="227901002", url=url, edition="2026")
    for conflicting in ([*rates, exclusion], [*excluded_rows, exclusion],
                        [*heading, [*excluded_rows[3], "2026-27"], exclusion, excluded_rows[-1]],
                        [*excluded_rows, ["Attendance Rate", "Unexpected"], ["2025-26", "94.9%"]]):
        with pytest.raises(ContractError, match="reviewed exclusion layout") as error:
            read_attendance_report(_report(conflicting), scope="campus", identifier="227901002", url=url, edition="2026")
        assert not isinstance(error.value, AttendanceReportUnavailable)
    wrong_scope = _report([*rates, ["There is no data for this district."]])
    with pytest.raises(ContractError) as error:
        read_attendance_report(wrong_scope, scope="campus", identifier="227901002", url=url, edition="2026")
    assert not isinstance(error.value, AttendanceReportUnavailable)


def _campus_notice(edition, *, updated=False, campus="227901002"):
    period = "2024-25" if edition == "2025" else "2025-26"
    years = ["2018-19", "2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]
    if updated:
        years.append("2026-27")
    return [["", "Texas Education Agency", ""], [f"{period} Attendance, Graduation, and Dropout Rates"],
            [f"TEST ({campus}) - TEST ISD"], years, ["There is no data for this campus."],
            ["", "TEA | Analytics, Assessment, and Reporting | Performance Reporting", ""]]


@pytest.mark.parametrize("edition,updated", [("2025", False), ("2026", False), ("2026", True)])
def test_campus_no_data_has_the_exact_notice_identity_and_source_row(edition, updated):
    rows = _campus_notice(edition, updated=updated)
    url = _URL.replace("ccyy=2025", f"ccyy={edition}")
    with pytest.raises(AttendanceReportUnavailable) as unavailable:
        read_attendance_report(_report(rows), scope="campus", identifier="227901002", url=url, edition=edition)
    assert (unavailable.value.notice, unavailable.value.source_row) == ("There is no data for this campus.", 5)
    rows[2][0] = rows[2][0].replace("227901002", "227901003")
    with pytest.raises(ContractError, match="different publisher edition or entity") as invalid:
        read_attendance_report(_report(rows), scope="campus", identifier="227901002", url=url, edition=edition)
    assert not isinstance(invalid.value, AttendanceReportUnavailable)


def test_updated_campus_notice_rejects_other_editions_and_partial_or_conflicting_layouts():
    with pytest.raises(ContractError, match="exclusion layout"):
        read_attendance_report(_report(_campus_notice("2025", updated=True)), scope="campus",
                               identifier="227901002", url=_URL)
    rows = _campus_notice("2026", updated=True)
    for invalid in ([*rows[:3], [*rows[3][:-1], "2027-28"], *rows[4:]],
                    [rows[0], ["2026-27 Attendance, Graduation, and Dropout Rates"], *rows[2:]],
                    [*rows[:-1], ["Other footer"]], [*rows, rows[4]], [*rows, ["Attendance Rate"]],
                    [*rows, ["*"]], [*rows[:4], ["There is no data for this district."], rows[-1]]):
        with pytest.raises(ContractError) as error:
            read_attendance_report(_report(invalid), scope="campus", identifier="227901002",
                                   url=_URL.replace("ccyy=2025", "ccyy=2026"), edition="2026")
        assert not isinstance(error.value, AttendanceReportUnavailable)


def test_generated_attendance_crosswalk_covers_every_source_only_field(tmp_path, monkeypatch):
    from teadata import attendance_chronic as source_module
    from teadata.dataset_metadata import DatasetMetadata, ResolvedDataset
    from teadata.manifest import BuildRecorder
    from teadata.provenance import ProvenanceStore
    from teadata.teadata_config import load_config_bytes

    store = ProvenanceStore(tmp_path / "provenance")
    reports = []
    for index in range(21):
        path = tmp_path / f"input-{index}.html"
        path.write_text(f"synthetic source {index}")
        identifier = store.record_acquisition(path, ResolvedDataset("fixture", "reference", 2025, 2025,
            "", DatasetMetadata(version="2025")), downloaded_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            requested_url=f"https://example.org/input-{index}.html")
        reports.append({"scope": "state" if index == 0 else "region", "identifier": "S" if index == 0 else f"{index:02}",
                        "receipt": identifier})
    grid = source_module.definition()
    grid["glossary_receipt"] = reports[0]["receipt"]
    grid["glossary_sha256"] = sha256((tmp_path / "input-0.html").read_bytes()).hexdigest()
    monkeypatch.setattr(source_module, "definition", lambda: grid)
    stage = tmp_path / "stage"
    stage.mkdir()
    raw_config = source_module._configuration(store, stage, {"reports": reports})
    path = stage / "source-config.input"
    path.write_bytes(raw_config)
    config = load_config_bytes(raw_config, path=path)
    selected = config.resolve_dataset(source_module.DATASET, 2025, exact=True, reader_profile="source")
    contract = config.column_contract(source_module.DATASET, 2025, reader_profile="source")
    assert contract is not None and BuildRecorder(config, store).processor_sha256
    closure = store.verify_record_closure(selected.metadata.provenance_ids)
    assert all(closure[identifier]["dataset"] == source_module.DATASET for identifier in selected.metadata.provenance_ids)
    assert all(closure[identifier]["method"] == "local_observation" for identifier in selected.metadata.provenance_ids)
    assert all(closure[identifier]["downloaded_at"] is None for identifier in selected.metadata.provenance_ids)
    originals = {identifier for reference in selected.metadata.references for identifier in reference.provenance_ids
                 if reference.reference_id.startswith("publisher_")}
    assert originals == {item["receipt"] for item in reports}


def test_district_overlap_selects_prior_measurement_and_preserves_explicit_absence():
    from teadata.attendance_chronic import _LEGEND, definition
    from teadata.named_district_attendance import _local_rate

    grid = definition()
    heading = ["2025-26 Attendance, Graduation, and Dropout Rates"]
    identity = ["Test district (227901)"]
    columns = ["", "State", "Region 13", "District", *_HEADERS[4:], "G/T"]
    newer = ["2025-26", "94.1%", "93.8%", "92.8%", *(["95.1%"] * 11)]
    older = ["2024-25", "93.9%", "93.5%", "92.3%", "*", "-", *(["0.0%"] * 8), "98.8%"]
    rows = [heading, identity, columns, ["Attendance Rate"], newer, older, *[[rule] for rule in _LEGEND]]
    tokens, source_row, benchmark = _local_rate(_report(rows), "227901", "13", grid)
    assert source_row == 6 and benchmark == ("93.9%", "93.5%")
    assert tokens == ["92.3%", "*", "-", *(["0.0%"] * 8)]
    absent = [heading, identity, ["There is no data for this district."]]
    tokens, source_row, benchmark = _local_rate(_report(absent), "227901", "13", grid)
    assert source_row == 3 and benchmark is None and set(tokens) == {"There is no data for this district."}
    with pytest.raises(ContractError, match="different district"):
        _local_rate(_report(rows), "227902", "13", grid)


def test_current_tprs_requires_one_complete_revision_of_the_direct_controls():
    import pyarrow as pa
    from teadata.current_tprs_attendance import _Projection, _check_controls

    previous = ("16.5%", "16.5%", "21.5%", "12.1%")
    current = ("17.1%", "17.0%", "22.0%", "12.6%")
    old_digest = "6669eaaf8ba0677afddb7611035a0b7b73d6b16027f624102d51bd981ef97991"
    new_digest = "b53eee6ead85731cd607800a54b114733131ce9d88467e52d21849bf77bd068e"

    def fixture(rates):
        def projection(ids, attendance, chronic):
            table = pa.table({**ids, "attendance_raw_attendance_all_students_percent": attendance,
                              "attendance_raw_chronic_absence_all_students_percent": chronic})
            return _Projection(table, (), frozenset())

        return {
            "state": projection({}, ["94.1%"], [rates[0]]),
            "region": projection({"region_number": ["04"]}, ["94.1%"], [rates[1]]),
            "district": projection({"district_number": ["057829", "227901"]},
                                   ["94.7%", "92.8%"], [rates[3], rates[2]]),
        }

    for digest, expected, other in ((old_digest, previous, current), ("0" * 64, previous, current),
                                    (new_digest, current, previous)):
        _check_controls(fixture(expected), digest)
        for i in range(4):
            mixed = (*expected[:i], other[i], *expected[i + 1:])
            with pytest.raises(ContractError, match="frozen direct publisher control"):
                _check_controls(fixture(mixed), digest)


def test_current_tprs_rejects_an_unverified_replacement_intake(tmp_path):
    from teadata.current_tprs_attendance import materialize_current_attendance
    from teadata.provenance import ProvenanceStore

    intake = tmp_path / "intake.json"
    intake.write_bytes(b"{}")
    with pytest.raises(ContractError, match="sealed identity"):
        materialize_current_attendance(ProvenanceStore(tmp_path / "store"), intake=intake,
            intake_sha256="b53eee6ead85731cd607800a54b114733131ce9d88467e52d21849bf77bd068e", output=tmp_path / "candidate")
    assert not (tmp_path / "candidate").exists()


def test_current_grid_is_edition_bound_and_cannot_mutate_historical_replays():
    from teadata.attendance_chronic import _read_attendance_report, definition

    earlier = definition()
    current = definition("2026")
    assert earlier["measurement_years"] == [2025, 2024]
    assert current["measurement_years"] == [2026, 2025]
    assert current["population_headers"] == [*earlier["population_headers"], "G/T"]
    assert current["populations"] == [*earlier["populations"], "gifted_talented"]
    assert current["glossary_sha256"] == "59f17241912f75415ff3e3bcda74b17fdef6f386ad8191d7546004ad27fd81fc"
    assert current["glossary_receipt"] != earlier["glossary_receipt"]
    current["tokens"]["*"] = "reported"
    assert definition("2026")["tokens"]["*"] == "suppressed"
    assert definition("2025") == earlier
    with pytest.raises(ContractError, match="grid differs"):
        _read_attendance_report(b"", scope="state", identifier="S", url="", edition="2026", grid=earlier)


def test_current_producer_rejects_stale_glossary_before_projecting(tmp_path, monkeypatch):
    from teadata.attendance_chronic import definition
    from teadata.current_tprs_attendance import materialize_current_attendance
    from teadata.provenance import ProvenanceStore

    store = ProvenanceStore(tmp_path / "store")
    intake = tmp_path / "intake.json"
    intake.write_bytes(b"{}")
    output = tmp_path / "candidate"

    def stale_glossary(receipt):
        assert receipt == definition("2026")["glossary_receipt"]
        return {"artifact": {"sha256": definition()["glossary_sha256"]}}

    monkeypatch.setattr(store, "read_record", stale_glossary)
    with pytest.raises(ContractError, match="glossary differs"):
        materialize_current_attendance(store, intake=intake, intake_sha256=sha256(b"{}").hexdigest(), output=output)
    assert not output.exists()


def test_december_native_review_is_specific_to_the_verified_revision(tmp_path):
    from functools import partial
    from unittest.mock import Mock

    from teadata.current_tprs_attendance import qualify_current_attendance
    from teadata.provenance import ProvenanceStore
    from teadata.release import DataRelease
    from teadata.native_witnesses import reviewed_source_additions
    from teadata.verification import _native_review

    pin = "0e6087f2c8387b3fa336fee9221df069c0fdd47894d018566d7ec65d855f1366"
    assert reviewed_source_additions(pin) == ("current_tprs_attendance", {})
    assert reviewed_source_additions("aaed66afc720e93f14c5f077bd3fc2cddc757b1a012bf39f7cd32eb2c7442e9a") is None
    for subdir in ("objects", "records"):
        (tmp_path / "provenance" / subdir).mkdir(parents=True)
    release = Mock(spec=DataRelease, manifest_sha256=pin, path=tmp_path / "release.json", offline=False)
    review = _native_review(release, ProvenanceStore(tmp_path / "provenance"))
    assert isinstance(review.qualify, partial) and review.qualify.func is qualify_current_attendance
    with pytest.raises(ContractError, match="offline evidence"):
        review.qualify()


def _attendance_journal(tmp_path, monkeypatch, *, district_controls=(), extra_campuses=()):
    import json
    from urllib.parse import urlencode

    from teadata import campus_attendance_audit as audit
    from teadata.dataset_metadata import DatasetMetadata, ResolvedDataset
    from teadata.named_district_attendance import _BROKER
    from teadata.provenance import ProvenanceStore

    tmp_path = tmp_path / "journal"
    tmp_path.mkdir()
    campus = "015910001"
    roster = tmp_path / "rosters.json"
    roster.write_text(json.dumps({"2026": [campus, "015910002", "015910003", *extra_campuses]}))
    roster_pin = sha256(roster.read_bytes()).hexdigest()
    monkeypatch.setattr(audit, "_ROSTER", roster_pin)
    store = ProvenanceStore(tmp_path / "provenance")

    def retain(level, identifier, rows):
        controls = {"_debug": "0", "_program": "perfrept.perfmast.sas", "_service": "marykay",
                    "ccyy": "2026", "id": identifier, "lev": level, "prgopt": "reports/tapr/attendgrad.sas"}
        if level == "C":
            controls["dds_report"] = "D3"
        url = _BROKER + "?" + urlencode(controls)
        path = tmp_path / f"{identifier}.html"
        path.write_bytes(rows if isinstance(rows, bytes) else _report(rows))
        source = ResolvedDataset(f"reference:tprs-campus-attendance:2026:{identifier}", "reference",
                                 2026, 2026, "", DatasetMetadata(title="Test", version="2026",
                                 notes=f"Campus roster SHA-256 {roster_pin}"))
        return store.record_acquisition(path, source, requested_url=url, resolved_url=url,
            downloaded_at=datetime(2026, 12, 9, tzinfo=timezone.utc),
            parameters={"form_controls": list(controls.items()), "form_url": _BROKER,
                        "http_method": "GET", "http_status": 200})

    rows = _campus_rows_2026()
    rows[2] = [f"TEST ({campus}) - TEST ISD"]
    district = _campus_rows_2026()
    district[2] = ["TEST ISD (015910) - BEXAR"]
    district[4][2:4] = ["Region 20", "District"]
    state = _campus_rows_2026()
    state[2] = ["State"]
    for i in (4, 6, 7, 9, 10):
        del state[i][2:4]
        if i != 4:
            district[i][3] = rows[i][2]
    state[9][1] = "17.1%"
    for position, token in district_controls:
        rows[position][2] = district[position][3] = token
    intake = tmp_path / "intake.json"
    intake.write_text(json.dumps({"direct": {"S": retain("S", "S", state)},
                                  "districts": {"015910": retain("D", "015910", district)}}))
    pin = sha256(intake.read_bytes()).hexdigest()
    monkeypatch.setattr(audit, "_DECEMBER_19_INTAKE", pin)
    outcomes = tmp_path / "outcomes"
    outcomes.mkdir()

    def outcome(cid, receipt):
        path = outcomes / f"2026-{cid}.json"
        path.write_text(json.dumps({"campus": cid, "edition": "2026", "roster_sha256": roster_pin,
                                    "status": "layout_hold" if receipt else "transport_hold", "receipt": receipt}))

    return store, rows, intake, pin, retain, outcome


def _printed_campus_report(rows):
    # Preserve the reviewed SAS markup around the first two measures only.
    header = "".join(f"<th>{label or '&nbsp;'}</th>" for label in rows[4]).replace("AfricanAmerican", "African<br/>American")
    body = "".join(
        '<tr><td colspan="15">' + row[0] + "</td></tr>" if len(row) == 1 else
        "<tr>" + "".join("<td>" + cell + "</td>" for cell in row) + "</tr>" for row in rows[5:11]
    )
    table = f"<table><colgroup></colgroup><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"
    return _report(rows[:4]) + table.encode("latin-1") + _report(rows[11:])


def test_printed_cells_preserve_disclosures_and_separate_benchmarks(tmp_path, monkeypatch):
    import json

    from teadata.scripts.refresh_attendance import main

    store, rows, intake, pin, retain, outcome = _attendance_journal(
        tmp_path, monkeypatch, district_controls=[(7, "*"), (9, "-")])
    rows[6][3:8] = ["0%", "0.0%", "*", "-", "?"]
    outcome("015910001", retain("C", "015910001", _printed_campus_report(rows)))
    outcome("015910002", None)
    args = ["--store", str(store.root), "--journal", str(intake.parent), "--intake", str(intake),
            "--intake-sha256", pin, "--output"]
    original, checked = tmp_path / "original.json", tmp_path / "checked.json"
    assert main(["audit-campus-tprs", *args, str(original)]) == 0
    assert main(["audit-campus-tprs", *args, str(checked), "--check-local-cells"]) == 0
    report = json.loads(checked.read_bytes())
    checks = report.pop("local_cell_checks")
    assert report == json.loads(original.read_bytes())
    assert report["summary"] == {"unattempted": 1, "transport_hold": 1, "benchmark_hold": 1}
    assert checks["2026/attendance"] == {"both_match": {
        "reports": 1, "observed": 8, "suppressed": 2, "invalid": 1, "not_applicable": 1}}
    assert set(checks["2025/attendance"]) == {"incomplete"}
    assert set(checks["2026/chronic_absence"]) == {"different"}
    assert set(checks["2025/chronic_absence"]) == {"both_match"}
    for cohorts in checks.values():
        bucket, = cohorts.values()
        assert bucket.pop("reports") == 1 and sum(bucket.values()) == 12
    with pytest.raises(SystemExit):
        main(["resume-campus-tprs", *args, str(tmp_path / "plan"), "--check-local-cells"])


@pytest.mark.parametrize("fault", ["integer", "value", "mask", "missing", "column", "row", "benchmark", "year",
                                   "extra_row", "span", "uppercase_span", "split", "detached", "role", "duplicate"])
def test_printed_cells_reject_binding_and_layout_drift(fault):
    from teadata import campus_attendance_audit as audit

    rows = _campus_rows_2026()
    rows[6][3:6] = ["0%", "0%", "*"]
    body = _printed_campus_report(rows)
    grid, benchmarks = audit.definition("2026"), {}
    values = audit._read_attendance_report(body, scope="campus", identifier="227901002", grid=grid,
                                           edition="2026", campus_benchmarks=benchmarks,
                                           url=_URL.replace("ccyy=2025", "ccyy=2026"))
    local = values[2026]
    if fault == "integer":
        local["attendance_all_students_percent"] = 0
    elif fault == "value":
        values[2025]["chronic_absence_gifted_talented_percent"] = Decimal("8.6")
    elif fault == "mask":
        local["attendance_status_attendance_hispanic_percent"] = "not_applicable"
    elif fault == "missing":
        del local["attendance_hispanic_percent"]
    elif fault == "column":
        local["attendance_column_attendance_all_students_percent"] = 5
    elif fault == "row":
        local["attendance_row_attendance_all_students_percent"] = 8
    elif fault == "benchmark":
        benchmarks[2025, "attendance"] = ("*", "-")
    elif fault == "year":
        body = body.replace(b"<td>2025-26</td>", b"<td>2024-25</td>")
    elif fault == "extra_row":
        body = b"<tr></tr>" + body
    elif fault == "span":
        body = body.replace(b"<td>0%", b'<td rowspan="2">0%', 1)
    elif fault == "uppercase_span":
        body = body.replace(b"<td>0%", b'<td COLSPAN="2">0%', 1)
    elif fault == "split":
        body = body.replace(b"<td>94.1%", b"<td>9<br/>4.1%", 1)
    elif fault == "detached":
        body = body.replace(b"</thead>", b"</thead></table><table>")
    elif fault == "role":
        body = body.replace(b"<th>Campus", b"<th>District")
    else:
        body += body
    with pytest.raises(ContractError, match="227901002"):
        audit._check_local_cells(body, "227901002", grid, values, benchmarks)


def test_offline_campus_benchmarks_do_not_certify_a_report_revision(tmp_path, monkeypatch):
    import json

    from teadata import campus_attendance_audit as audit
    from teadata.scripts.refresh_attendance import main

    store, rows, intake, pin, retain, outcome = _attendance_journal(tmp_path, monkeypatch, district_controls=[(7, "*")])
    tmp_path = intake.parent
    roster = tmp_path / "rosters.json"
    campus = "015910001"
    outcome(campus, retain("C", campus, rows))
    outcome("015910002", None)
    output = tmp_path.parent / "result.json"
    args = ["audit-campus-tprs", "--store", str(store.root), "--output", str(output), "--journal", str(tmp_path),
            "--intake", str(intake), "--intake-sha256", pin]
    assert main(args) == 0
    report = json.loads(output.read_bytes())
    assert report["summary"] == {"unattempted": 1, "transport_hold": 1, "benchmark_hold": 1}
    assert report["unattempted"] == ["015910003"]
    assert report["reports"][campus]["exceptions"] == {
        "2026/chronic_absence/state": {"campus_report": "16.5%", "direct": "17.1%", "status": "different"},
        "2025/attendance/district": {"campus_report": "*", "direct": "*", "status": "undisclosed"},
    }
    assert report["local_statuses"]["2026/attendance/american_indian/suppressed"] == 1
    assert report["comparisons"]["2026/attendance/district/equal"] == 1

    def replay():
        return audit.audit_campus_attendance(store, intake=intake, intake_sha256=pin, journal=tmp_path)

    assert main(args) == 0
    deltas = _campus_rows_2026()
    deltas[2] = ["TEST (015910001) - TEST ISD"]
    deltas[9][1] = "17.1%"
    outcome(campus, retain("C", campus, deltas))
    with pytest.raises(ValueError, match="Conflicting immutable"):
        main(args)
    assert json.loads(output.read_bytes()) == report
    assert replay()["reports"][campus]["exceptions"] == {
        "2025/attendance/district": {"campus_report": "92.3%", "direct": "*", "status": "undisclosed"}
    }

    rows[6][2] = "200%"
    outcome(campus, retain("C", campus, rows))
    assert replay()["summary"]["layout_hold"] == 1
    rows[2] = ["OTHER CAMPUS (015910002) - TEST ISD"]
    outcome(campus, retain("C", campus, rows))
    with pytest.raises(ContractError, match="different publisher edition or entity"):
        replay()
    outcome(campus, retain("C", "015910002", rows))
    with pytest.raises(ContractError, match="receipt"):
        replay()
    with pytest.raises(ContractError, match="December 19"):
        audit.audit_campus_attendance(store, intake=intake, intake_sha256="0" * 64, journal=tmp_path)
    roster.write_text("{}")
    with pytest.raises(ContractError, match="roster"):
        replay()


def test_direct_controls_cover_the_whole_roster_independently_of_selection(tmp_path, monkeypatch):
    import json

    from teadata import campus_attendance_audit as audit
    from teadata.scripts.resume_campus_attendance import resume_campus_attendance

    store, rows, intake, _, retain, outcome = _attendance_journal(
        tmp_path, monkeypatch, district_controls=[(6, "?"), (7, "*"), (9, "*"), (10, "-")],
        extra_campuses=["015911001", "111801001"])
    outcome("015910001", retain("C", "015910001", rows))
    outcome("015910002", None)
    notice = _campus_notice("2026", updated=True)
    notice[2] = ["LAKE GRANBURY ACADEMY CHARTER SCHOOL (111801) - HOOD COUNTY"]
    notice[4] = ["There is no data for this district."]
    direct = json.loads(intake.read_bytes())
    direct["districts"]["111801"] = retain("D", "111801", notice)
    intake.write_text(json.dumps(direct))
    pin = sha256(intake.read_bytes()).hexdigest()
    monkeypatch.setattr(audit, "_DECEMBER_19_INTAKE", pin)
    report = audit.audit_campus_attendance(store, intake=intake, intake_sha256=pin, journal=intake.parent)
    assert report["summary"] == {"benchmark_hold": 1, "transport_hold": 1, "unattempted": 3}
    assert report["unattempted"] == ["015910003", "015911001", "111801001"]
    assert report["district_reference_issues"] == {
        "015910": {"status": "undisclosed", "selected": 2, "unattempted": 1,
                   "receipt": direct["districts"]["015910"], "controls": {
                       "2026/attendance": {"token": "?", "status": "invalid"},
                       "2025/attendance": {"token": "*", "status": "suppressed"},
                       "2026/chronic_absence": {"token": "*", "status": "suppressed"},
                       "2025/chronic_absence": {"token": "-", "status": "not_applicable"}}},
        "015911": {"status": "missing_receipt", "selected": 0, "unattempted": 1},
        "111801": {"status": "publisher_notice", "selected": 0, "unattempted": 1,
                   "receipt": direct["districts"]["111801"], "notice": "There is no data for this district."},
    }
    plan = resume_campus_attendance(store, intake=intake, intake_sha256=pin, journal=intake.parent,
                                    cohort="unattempted", limit=2)["plan"]
    assert plan["unusable_reference"] == report["unattempted"]
    assert plan["request"] == []


def test_campus_journal_requires_a_successful_directory_scan(tmp_path, monkeypatch):
    from pathlib import Path
    from teadata.campus_attendance_audit import _journal

    def denied(path):
        raise PermissionError(path)

    monkeypatch.setattr(Path, "iterdir", denied)
    with pytest.raises(PermissionError):
        _journal(tmp_path, {"015910001"})


def test_campus_batch_requires_current_plan_and_respects_broker(tmp_path, monkeypatch):
    import json
    import time
    from urllib.error import HTTPError

    from teadata.scripts import resume_campus_attendance as recovery
    from teadata.scripts.refresh_attendance import main

    store, _, intake, pin, _, _ = _attendance_journal(tmp_path, monkeypatch)
    args = ["resume-campus-tprs", "--store", str(store.root), "--intake", str(intake), "--intake-sha256", pin,
            "--journal", str(intake.parent), "--limit", "2"]
    requests = []

    def refuse(client, url, source, *, filename, fields, method):
        client.before_open()
        requests.append(dict(fields))
        raise HTTPError(url, 403, "Forbidden", {}, None)

    monkeypatch.setattr(recovery, "acquire_form", refuse)
    plan = tmp_path / "plan.json"
    assert main([*args, "--output", str(plan)]) == 0
    reviewed = json.loads(plan.read_bytes())
    assert reviewed["plan"]["request"] == ["015910001", "015910002"]
    run = [*args, "--acquire", "--expected-plan-sha256", reviewed["plan_sha256"]]
    output = tmp_path / "result.json"
    with pytest.raises(SystemExit):
        main([*args, "--output", str(output), "--acquire"])
    with pytest.raises(SystemExit):
        main([*run, "--output", str(plan)])
    with pytest.raises(SystemExit):
        main([*run, "--output", str(intake.parent / "extra.json")])
    with recovery._broker_lock(store) as pace:
        with pytest.raises(ContractError, match="Cannot lock"):
            main([*run, "--output", str(output)])
    pace.write_text(json.dumps({"not_before": time.time() + 60}))
    assert main([*run, "--output", str(tmp_path / "paused.json")]) == 1
    assert not requests
    pace.write_text('{"not_before":0}')
    assert main([*run, "--output", str(output)]) == 1
    result = json.loads(output.read_bytes())
    assert result["batch"]["requested"] == 1
    assert result["batch"]["stop"] == "HTTP 403"
    assert [request["id"] for request in requests] == ["015910001"]
    assert requests[0]["dds_report"] == "D3"
    assert json.loads(pace.read_bytes())["not_before"] > time.time() + 290
    journal = intake.parent / "outcomes"
    assert json.loads((journal / "2026-015910001.json").read_bytes())["status"] == "transport_hold"
    assert not (journal / "2026-015910002.json").exists()
    with pytest.raises(ContractError, match="Stale"):
        main([*run, "--output", str(tmp_path / "stale.json")])
    assert len(requests) == 1


@pytest.mark.parametrize("first", ["no_data", "exclusion", "malformed", "identity", "mismatch", "retry", "timeout"])
def test_only_a_first_no_data_notice_allows_the_next_campus(tmp_path, monkeypatch, first):
    import json
    from urllib.error import URLError

    from teadata.acquisition import AcquiredSource
    from teadata.scripts import resume_campus_attendance as recovery

    store, rows, intake, pin, retain, outcome = _attendance_journal(tmp_path, monkeypatch)
    campuses = ["015910001", "015910002"]
    if first == "timeout":
        campuses.append("015910003")  # Leave a request slot after the transient retry.
    initial = _campus_notice("2026", updated=first != "exclusion", campus=campuses[0])
    selected = intake.parent / "outcomes" / "2026-015910001.json"
    cohort = "unattempted"
    if first == "exclusion":
        initial[4] = ["This campus was not considered for Accountability for school year 2025-26."]
    elif first == "malformed":
        initial.append(["Attendance Rate"])
    elif first == "identity":
        initial[2] = [f"OTHER ({campuses[1]}) - TEST ISD"]
    elif first == "mismatch":
        initial = rows
    elif first == "retry":
        cohort = "transport_hold"
        for campus in campuses:
            outcome(campus, None)
        previous = selected.read_bytes()
    calls = []

    def acquire(client, campus):
        client.before_open()
        calls.append(campus)
        if first == "timeout" and len(calls) == 1:
            raise URLError(TimeoutError())
        if campus == campuses[1]:
            rows[2] = [f"TEST ({campus}) - TEST ISD"]
            rows[9][1] = "17.1%"
        receipt = retain("C", campus, initial if campus == campuses[0] else rows)
        return AcquiredSource(receipt, intake.parent / f"{campus}.html")

    monkeypatch.setattr(recovery, "_request", acquire)
    monkeypatch.setattr(recovery, "MIN_INTERVAL", 0)

    def resume(group, expected_plan=None):
        return recovery.resume_campus_attendance(store, intake=intake, intake_sha256=pin, journal=intake.parent,
                                                 cohort=group, limit=len(campuses), expected_plan=expected_plan)

    plan = resume(cohort)
    assert plan["plan"]["request"] == campuses
    result = resume(cohort, plan["plan_sha256"])
    if first == "no_data":
        assert calls == campuses and result["batch"]["stop"] is None
        assert [attempt["status"] for attempt in result["batch"]["attempts"].values()] == [
            "publisher_notice", "benchmarks_match"]
        report = recovery.audit.audit_campus_attendance(store, intake=intake, intake_sha256=pin, journal=intake.parent)
        assert report["summary"] == {"publisher_notice": 1, "benchmarks_match": 1, "unattempted": 1}
        assert report["reports"][campuses[0]]["notice"] == "There is no data for this campus."
        assert report["district_reference_issues"] == {}
        for group in recovery.COHORTS:
            assert campuses[0] not in resume(group)["plan"]["request"]
        return
    assert result["batch"]["stop"] == "report_hold"
    assert calls == ([campuses[0]] * 2 if first == "timeout" else campuses[:1])
    if first == "retry":
        assert selected.read_bytes() == previous
        assert resume(cohort)["plan"]["review"] == campuses[:1]
    elif first == "identity":
        assert not selected.exists()
    else:
        expected = {"exclusion": "publisher_notice", "timeout": "publisher_notice",
                    "malformed": "layout_hold", "mismatch": "benchmark_hold"}
        assert json.loads(selected.read_bytes())["status"] == expected[first]


def test_campus_recovery_preflights_whole_batch_and_survives_interruption(tmp_path, monkeypatch):
    import json

    from teadata.scripts import resume_campus_attendance as recovery

    store, rows, intake, pin, retain, outcome = _attendance_journal(tmp_path, monkeypatch)
    journal = intake.parent
    kwargs = dict(intake=intake, intake_sha256=pin, journal=journal, cohort="transport_hold", limit=2)
    campuses = ("015910001", "015910002")
    for campus in campuses:
        outcome(campus, None)
    before = recovery.resume_campus_attendance(store, **kwargs)
    receipts = {}
    rows[9][1] = "17.1%"
    for campus in campuses:
        rows[2] = [f"TEST ({campus}) - TEST ISD"]
        receipts[campus] = retain("C", campus, rows)
    with pytest.raises(ContractError, match="Stale"):
        recovery.resume_campus_attendance(store, **kwargs, expected_plan=before["plan_sha256"])
    plan = recovery.resume_campus_attendance(store, **kwargs)
    assert plan["plan"]["recover"] == receipts
    assert plan["plan"]["request"] == []
    backup = journal / "superseded" / plan["plan"]["journal_sha256"]
    backup.mkdir(parents=True)
    first, second = (journal / "outcomes" / f"2026-{c}.json" for c in campuses)
    raw = first.read_bytes()
    conflict = backup / second.name
    conflict.write_text("conflict")
    kwargs["expected_plan"] = plan["plan_sha256"]
    with pytest.raises(ContractError, match="Conflicting attendance backup"):
        recovery.resume_campus_attendance(store, **kwargs)
    assert first.read_bytes() == raw
    conflict.unlink()

    def interrupt(*args, **kwargs):
        raise OSError("interrupted")

    with monkeypatch.context() as mp:
        mp.setattr(recovery, "_save", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            recovery.resume_campus_attendance(store, **kwargs)
    assert first.read_bytes() == (backup / first.name).read_bytes() == raw
    result = recovery.resume_campus_attendance(store, **kwargs)
    assert result["batch"]["requested"] == 0
    assert result["journal_sha256"] != plan["plan"]["journal_sha256"]
    assert (backup / first.name).read_bytes() == raw
    for path, receipt in zip((first, second), receipts.values(), strict=True):
        assert json.loads(path.read_bytes())["receipt"] == receipt
    with pytest.raises(ContractError, match="Stale"):
        recovery.resume_campus_attendance(store, **kwargs)


def test_failed_campus_replacement_never_erases_previous_evidence_or_blocks_recovery(tmp_path, monkeypatch):
    import json

    from teadata.acquisition import AcquiredSource
    from teadata.scripts import resume_campus_attendance as recovery

    store, rows, intake, pin, retain, outcome = _attendance_journal(tmp_path, monkeypatch)
    campus = "015910001"
    outcome(campus, retain("C", campus, rows))
    path = intake.parent / "outcomes" / f"2026-{campus}.json"
    prior = path.read_bytes()
    rows[9][1] = "17.1%"
    # The new state benchmark matches, but the earlier district attendance does not.
    expected = rows[7][2]
    rows[7][2] = "1.0%"
    calls = []

    def acquire(client, url, source, *, filename, method, fields):
        client.before_open()
        assert dict(fields)["id"] == campus
        assert method == "GET" and source.dataset == f"reference:tprs-campus-attendance:2026:{campus}"
        calls.append(retain("C", campus, rows))
        return AcquiredSource(calls[-1], intake.parent / f"{campus}.html")

    monkeypatch.setattr(recovery, "acquire_form", acquire)
    kwargs = dict(intake=intake, intake_sha256=pin, journal=intake.parent, cohort="benchmark_hold", limit=1)
    plan = recovery.resume_campus_attendance(store, **kwargs)
    result = recovery.resume_campus_attendance(store, **kwargs, expected_plan=plan["plan_sha256"])
    assert result["batch"]["stop"] == "report_hold"
    assert path.read_bytes() == prior
    assert "benchmark_hold" in result["holds"][campus]
    plan = recovery.resume_campus_attendance(store, **kwargs)
    assert plan["plan"]["retained"][campus] == {calls[0]: "benchmark_hold"}
    assert plan["plan"]["request"] == [campus]
    rows[7][2] = expected
    (store.root / "tprs-campus-broker-pace.json").write_text('{"not_before":0}')
    result = recovery.resume_campus_attendance(store, **kwargs, expected_plan=plan["plan_sha256"])
    assert result["batch"]["stop"] is None
    assert json.loads(path.read_bytes())["receipt"] == calls[1]
    assert list((intake.parent / "superseded").rglob(path.name))[0].read_bytes() == prior
    assert not recovery.resume_campus_attendance(store, **kwargs)["plan"]["request"]


def test_campus_recovery_rejects_ambiguous_receipts_and_skips_masked_references(tmp_path, monkeypatch):
    from teadata.scripts.resume_campus_attendance import resume_campus_attendance

    store, rows, intake, pin, retain, _ = _attendance_journal(tmp_path, monkeypatch)
    kwargs = dict(intake=intake, intake_sha256=pin, journal=intake.parent, cohort="unattempted", limit=1)
    rows[9][1] = "17.1%"
    retain("C", "015910001", rows)
    rows[6][3] = "77.1%"
    retain("C", "015910001", rows)
    with pytest.raises(ContractError, match="Conflicting retained"):
        resume_campus_attendance(store, **kwargs)
    assert not list((intake.parent / "outcomes").iterdir())

    masked = tmp_path / "masked"
    masked.mkdir()
    store, _, intake, pin, _, _ = _attendance_journal(masked, monkeypatch, district_controls=[(7, "*")])
    result = resume_campus_attendance(store, intake=intake, intake_sha256=pin, journal=intake.parent,
                                      cohort="unattempted", limit=1)
    assert not result["plan"]["request"]
    assert result["plan"]["unusable_reference"] == ["015910001", "015910002", "015910003"]


def test_interrupted_first_hold_requires_explicit_retry_and_prelaunch_failure_is_not_an_attempt(tmp_path, monkeypatch):
    import json

    from teadata.scripts import resume_campus_attendance as recovery

    store, rows, intake, pin, retain, _ = _attendance_journal(tmp_path, monkeypatch)
    kwargs = dict(intake=intake, intake_sha256=pin, journal=intake.parent, cohort="unattempted", limit=2)
    campus = "015910001"
    # Bytes arrived before a previous process could publish the first selection.
    receipt = retain("C", campus, rows)
    plan = recovery.resume_campus_attendance(store, **kwargs)
    assert plan["plan"]["recover"] == {campus: receipt}
    assert plan["plan"]["request"] == ["015910002"]

    def fail_before_open(client, identifier):
        assert identifier == "015910002"
        raise OSError("temporary directory unavailable")

    monkeypatch.setattr(recovery, "_request", fail_before_open)
    result = recovery.resume_campus_attendance(store, **kwargs, expected_plan=plan["plan_sha256"])
    assert result["batch"]["requested"] == 0
    assert result["batch"]["stop"]
    outcomes = intake.parent / "outcomes"
    first = json.loads((outcomes / f"2026-{campus}.json").read_bytes())
    assert first["receipt"] == receipt and first["status"] == "benchmark_hold"
    assert not (outcomes / "2026-015910002.json").exists()
    assert recovery.resume_campus_attendance(store, **kwargs)["plan"]["request"] == ["015910002", "015910003"]
    kwargs["cohort"] = "benchmark_hold"
    assert recovery.resume_campus_attendance(store, **kwargs)["plan"]["request"] == [campus]


def _campus_bulk(root, monkeypatch, campuses):
    import csv
    from dataclasses import replace

    from teadata import tapr_attendance as tapr

    root.mkdir()
    request = tapr._reviewed_request(root, "campus", edition=2026)
    mapping = request.mapping
    with request.path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[f["code"] for f in mapping["fields"]])
        writer.writerow({f["code"]: f["label"] for f in mapping["fields"]})
        writer.writeheader()
        for campus in campuses:
            writer.writerow({
                "CAMPUS": campus, "DISTRICT": campus[:6], "CA0AT25N": "940", "CA0AT25D": "1000", "CA0AT25R": "94",
                "CB0AT25N": "0", "CB0AT25D": "1000", "CB0AT25R": "0.0",
                "CH0AT25N": "-1", "CH0AT25D": "-1", "CH0AT25R": "-1",
                "CI0AT25N": "-1", "CI0AT25D": "-1", "CI0AT25R": "-1",
                "CA0CA25N": "-3", "CA0CA25D": "-3", "CA0CA25R": "16.9",
                "CT0CA25N": ".", "CT0CA25D": ".", "CT0CA25R": ".",
            })
    digest = sha256(request.path.read_bytes()).hexdigest()

    def fixture(path, scope, *, edition):
        assert (path, scope, edition) == (root, "campus", 2026)
        return replace(request, mapping={**mapping, "input_sha256": digest,
                                         "layout": {**mapping["layout"], "last_data_record": len(campuses) + 2}})

    monkeypatch.setattr(tapr, "_reviewed_request", fixture)
    return request.path, digest


def test_campus_cross_publication_controls_are_year_specific_and_do_not_admit(tmp_path, monkeypatch):
    import json

    from teadata import campus_attendance_audit as audit
    from teadata.scripts.refresh_attendance import main

    store, rows, intake, pin, retain, outcome = _attendance_journal(tmp_path, monkeypatch)
    campuses = ["015910001", "015910002", "015910003"]
    root = tmp_path / "bulk"
    source, digest = _campus_bulk(root, monkeypatch, campuses[::-1])
    rows[6][3] = "?"
    rows[7][4] = "0.0%"
    rows[10][-1] = "-"
    outcome(campuses[0], retain("C", campuses[0], rows))
    rows[2] = ["OTHER CAMPUS (015910002) - TEST ISD"]
    rows[9][1] = "17.1%"
    rows[7][4] = "0.1%"
    outcome(campuses[1], retain("C", campuses[1], rows))
    outcome(campuses[2], None)
    original = audit.audit_campus_attendance(store, intake=intake, intake_sha256=pin, journal=intake.parent)
    assert "campus_controls" not in original
    output = tmp_path / "audit.json"
    args = ["audit-campus-tprs", "--store", str(store.root), "--journal", str(intake.parent),
            "--intake", str(intake), "--intake-sha256", pin, "--tapr-input-root", str(root), "--output"]
    assert main([*args, str(output)]) == 0
    result = json.loads(output.read_bytes())
    controls = result.pop("campus_controls")
    assert controls["tapr_input_sha256"] == digest
    assert (controls["comparison_year"], controls["current_status_year"]) == (2025, 2026)
    cohorts = controls["cohorts"]
    assert set(cohorts) == {"benchmarks_match", "benchmark_hold"}
    for cohort in cohorts.values():
        assert cohort["campuses"] == 1 and sum(cohort["totals"].values()) == 24
        assert len(cohort["prior"]) == len(cohort["current_statuses"]) == 24
        assert sum(sum(counts.values()) for counts in cohort["current_statuses"].values()) == 24
        assert cohort["current_statuses"]["attendance_all_students_percent"] == {"invalid": 1}
        prior = cohort["prior"]
        assert prior["attendance_all_students_percent"]["comparisons"] == {"equal": 1}
        assert prior["chronic_absence_all_students_percent"]["comparisons"] == {"equal": 1}
        assert prior["chronic_absence_all_students_percent"]["tapr_operand_statuses"] == {"suppressed/suppressed": 1}
        assert prior["attendance_american_indian_percent"]["comparisons"] == {"incomplete": 1}
        assert prior["chronic_absence_gifted_talented_percent"]["tprs_tapr_statuses"] == {"not_applicable/not_applicable": 1}
        assert prior["attendance_hispanic_percent"]["comparisons"] == {"incomplete": 1}
    assert cohorts["benchmark_hold"]["totals"] == {"equal": 3, "incomplete": 21}
    assert cohorts["benchmarks_match"]["totals"] == {"equal": 2, "different": 1, "incomplete": 21}
    first, second = [result["reports"][c].pop("prior_campus_exceptions") for c in campuses[:2]]
    assert first["attendance_hispanic_percent"]["tapr"]["token"] == "-1"
    assert first["attendance_hispanic_percent"]["tprs"]["token"] == "92.1%"
    assert "attendance_african_american_percent" not in first
    assert second["attendance_african_american_percent"] == {
        "tprs": {"row": 8, "column": 5, "token": "0.1%", "status": "observed"},
        "tapr": {"record": 4, "code": "CB0AT25R", "token": "0.0", "status": "observed",
                 "operand_statuses": ["observed", "observed"]},
    }
    assert result == original
    for bad in ([*args, str(output)], [*args, str(root / "out")], ["resume-campus-tprs", *args[1:], str(tmp_path / "out")]):
        with pytest.raises(SystemExit):
            main(bad)
    source.write_bytes(source.read_bytes().replace(b"940", b"941").replace(b",94,", b",94.1,"))
    with pytest.raises(ValueError, match="input differs from the reviewed header crosswalk"):
        main([*args, str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_campus_bulk_must_match_the_whole_roster(tmp_path, monkeypatch):
    from teadata import campus_attendance_audit as audit

    store, _, intake, pin, _, _ = _attendance_journal(tmp_path, monkeypatch)
    root = tmp_path / "bulk"
    _campus_bulk(root, monkeypatch, ["015910002", "015910001", "015911003"])
    with pytest.raises(ContractError, match="roster"):
        audit.audit_campus_attendance(store, intake=intake, intake_sha256=pin, journal=intake.parent,
                                      tapr_input_root=root)
