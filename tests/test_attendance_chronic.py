"""The retained 2025 campus report has distinct benchmark roles and actual periods.

Publisher cells below were frozen from receipt430eeb…8bfd17, original HTML
9d008bfd…a1634121, campus227901002. The short fixture isolates its source grid.
"""

from decimal import Decimal
from datetime import datetime, timezone
from hashlib import sha256

import pytest

from teadata.attendance_chronic import AttendanceReportUnavailable, read_attendance_report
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


@pytest.mark.parametrize("edition", ["2025", "2026"])
def test_campus_no_data_has_the_exact_notice_identity_and_source_row(edition):
    period = "2024-25" if edition == "2025" else "2025-26"
    notice = "There is no data for this campus."
    rows = [["", "Texas Education Agency", ""], [f"{period} Attendance, Graduation, and Dropout Rates"],
            ["AUSTIN H S (227901002) - AUSTIN ISD - TRAVIS COUNTY"],
            ["2018-19", "2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26"],
            [notice], ["", "TEA | Analytics, Assessment, and Reporting | Performance Reporting", ""]]
    url = _URL.replace("ccyy=2025", f"ccyy={edition}")
    with pytest.raises(AttendanceReportUnavailable) as unavailable:
        read_attendance_report(_report(rows), scope="campus", identifier="227901002", url=url, edition=edition)
    assert (unavailable.value.notice, unavailable.value.source_row) == (notice, 5)
    rows[2][0] = rows[2][0].replace("227901002", "227901003")
    with pytest.raises(ContractError, match="different publisher edition or entity") as invalid:
        read_attendance_report(_report(rows), scope="campus", identifier="227901002", url=url, edition=edition)
    assert not isinstance(invalid.value, AttendanceReportUnavailable)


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


def test_offline_campus_benchmarks_do_not_certify_a_report_revision(tmp_path, monkeypatch):
    import json
    from urllib.parse import urlencode

    from teadata import campus_attendance_audit as audit
    from teadata.dataset_metadata import DatasetMetadata, ResolvedDataset
    from teadata.named_district_attendance import _BROKER
    from teadata.provenance import ProvenanceStore
    from teadata.scripts.refresh_attendance import main

    tmp_path = tmp_path / "journal"
    tmp_path.mkdir()
    campus = "015910001"
    roster = tmp_path / "rosters.json"
    roster.write_text(json.dumps({"2026": [campus, "015910002", "015910003"]}))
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
        path.write_bytes(_report(rows))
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
    rows[7][2] = district[7][3] = "*"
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


def test_campus_journal_requires_a_successful_directory_scan(tmp_path, monkeypatch):
    from pathlib import Path
    from teadata.campus_attendance_audit import _journal

    def denied(path):
        raise PermissionError(path)

    monkeypatch.setattr(Path, "iterdir", denied)
    with pytest.raises(PermissionError):
        _journal(tmp_path, {"015910001"})
