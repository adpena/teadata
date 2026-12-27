"""The TAPR student membership series uses original, independently reported percentages."""
from decimal import Decimal

import pyarrow as pa
import pytest

from teadata.manifest import ContractError
from teadata.native_membership_groups import _append_groups, _codes, _FIELD, _FIELDS, _review


def _group_inputs(scope, updates=None):
    # 1/16 is exactly halfway between two tenths. Retain both publisher rounding choices.
    row = {"INDC": "1", "INDP": "6.3", "ASIC": "1", "ASIP": "6.2", "PCIC": "0", "PCIP": "0",
           "TWOC": "0", "TWOP": "0.0", "BLAC": "4", "BLAP": "25", "HISC": "6", "HISP": "37.5",
           "WHIC": "4", "WHIP": "25.0", "LEPC": "8", "LEPP": "50"}
    row.update(updates or {})
    header = [scope[0].upper() + "PET" + code for code in reversed(row)]
    return header, [list(reversed(row.values()))]


def _row(scope, updates=None):
    return _append_groups(pa.table({_FIELD: [16]}), scope, *_group_inputs(scope, updates))


@pytest.mark.parametrize("scope", ["campus", "district", "state"])
def test_groups_preserve_zero_ties_and_overlapping_language_population(scope):
    data = _row(scope)
    assert data["american_indian_membership_percent"][0].as_py() == Decimal("6.3")
    assert data["asian_membership_percent"][0].as_py() == Decimal("6.2")
    assert data["eb_students_el_membership_count"][0].as_py() == 8
    assert data["tapr_raw_pacific_islander_membership_percent"][0].as_py() == "0"
    assert data["tapr_raw_two_or_more_races_membership_percent"][0].as_py() == "0.0"
    assert data["tapr_status_pacific_islander_membership_count"][0].as_py() == "observed"


@pytest.mark.parametrize("mutation", [
    {"PCIC": "-1"}, {"PCIP": "*"}, {"LEPP": ""}, {"INDP": "6.4"}, {"WHIC": "3", "WHIP": "18.8"},
    {"LEPC": "17"}, {"ASIP": "6.25"}, {"BLAC": "04"},
])
def test_unreviewed_mask_or_inconsistent_published_pair_does_not_become_zero(mutation):
    with pytest.raises(ContractError):
        _row("campus", mutation)


def test_group_projection_preserves_scope_and_only_revises_two_downloads():
    registry = _review()
    assert set(registry) == {f"{scope}-{year}" for scope in ("campus", "district", "state")
                             for year in range(2013, 2026)} | {"region-2013", "region-2014"}
    assert {k for k, v in registry.items() if "replacement" in v} == {"campus-2024", "campus-2025"}
    assert {k for k, v in registry.items() if "master" in v} == {f"state-{year}" for year in range(2013, 2024)}
    assert not _FIELDS.keys() & _codes("region").keys()
    assert _codes("district")["eb_students_el_membership_count"] == "DPETLEPC"
    assert _codes("state")["two_or_more_races_membership_percent"] == "SPETTWOP"


def test_rollup_rejects_offsetting_district_differences_and_missing_zero_rows():
    from teadata.native_membership_groups import _check_rollup

    columns = ("PETALLC", "PETSPEC")
    expected = {"015910": (10, 2), "015911": (10, 4), "001902": (0, 0)}
    _check_rollup(expected, dict(reversed(expected.items())), columns)
    with pytest.raises(ContractError, match="015910 PETSPEC"):
        _check_rollup(expected, {**expected, "015910": (10, 3), "015911": (10, 3)}, columns)
    with pytest.raises(ContractError, match="rosters"):
        _check_rollup(expected, {"015910": (10, 2), "015911": (10, 4)}, columns)


@pytest.mark.parametrize("scope", ["state", "district", "campus", "region"])
def test_stud_export_rejects_unbound_headers(scope):
    from teadata.native_membership_groups import _stud_export_layout

    with pytest.raises(ContractError, match="Unreviewed"):
        _stud_export_layout(scope, [{"code": scope[0].upper() + "PETALLC", "input_sha256": "a" * 64}])


def test_stud_report_requires_local_membership_and_exact_year(monkeypatch):
    from types import SimpleNamespace

    from teadata import tprs_students
    from teadata.native_membership_groups import _check_stud_report

    codes = _codes("district")
    values = {field: [5, 10] for field in codes}

    table = pa.table({**values, "district_number": ["015910", "015911"]})
    cells = [SimpleNamespace(geography_role="local", population="membership", period=SimpleNamespace(end_year=2026),
                             field="membership_total_students_count" if name == _FIELD else
                             "membership_" + name.replace("_membership_", "_"), hold=None,
                             raw="10.0%" if name.endswith("_percent") else "10") for name in codes]
    monkeypatch.setattr(tprs_students, "read_student_report",
                        lambda *a, **kw: SimpleNamespace(cells=cells, grid_sha256="0" * 64))
    from unittest.mock import Mock
    store = Mock()
    store.read_record.return_value = {"artifact": {"sha256": "a" * 64}}

    def verify():
        _check_stud_report(store, "district", "015911", "b" * 64, table)

    verify()
    cells.append(cells[0])
    with pytest.raises(ContractError, match="Duplicate"):
        verify()
    cells.pop()
    with pytest.raises(ContractError, match="grid"):
        _check_stud_report(store, "district", "015911", "b" * 64, table, include_grades=True)
    for attribute, invalid in (("raw", "5"), ("population", "enrollment"), ("geography_role", "state"),
                               ("period", SimpleNamespace(end_year=2025)), ("hold", "unverified")):
        with monkeypatch.context() as patch:
            patch.setattr(cells[0], attribute, invalid)
            with pytest.raises(ContractError, match="Student Information"):
                verify()


def test_stud_candidate_never_replaces_or_exposes_partial_output(tmp_path):
    from teadata.native_membership_groups import prepare_stud_membership_2026
    from teadata.provenance import ProvenanceStore

    store = ProvenanceStore(tmp_path / "empty")
    target = tmp_path / "candidate"
    with pytest.raises(FileNotFoundError):
        prepare_stud_membership_2026(store, target)
    assert not target.exists() and not list(tmp_path.glob(".stud-*"))
    target.mkdir()
    with pytest.raises(FileExistsError):
        prepare_stud_membership_2026(store, target)


@pytest.mark.parametrize("grades", [True, False])
def test_stud_review_is_offline_and_bound_to_one_child_and_its_retained_sources(tmp_path, monkeypatch, grades):
    from unittest.mock import Mock

    from teadata import native_membership_groups as stud, verification
    from teadata.provenance import ProvenanceStore
    from teadata.release import DataRelease

    release = Mock(spec=DataRelease, path=tmp_path / "release.json", offline=True,
                   manifest_sha256=stud.STUD_GRADES_2026_SHA256 if grades else stud.STUD_MEMBERSHIP_2026_SHA256)
    store = ProvenanceStore(tmp_path / "unrelated")
    with pytest.raises(verification.ReceiptError, match="retained provenance"):
        verification._native_review(release, store)
    for folder in ("records", "objects"):
        (tmp_path / "provenance" / folder).mkdir(parents=True)
    evidence = Mock(return_value={})
    monkeypatch.setattr(verification, "_native_record_evidence", evidence)
    plan = verification._native_review(release, store)
    assert ("grade bands" in plan.label) is grades
    plan.evidence()
    _, processing_store, publisher_store, receipts = evidence.call_args.args
    assert processing_store is publisher_store and processing_store is not store
    roots = set(receipts)
    assert len(roots) == 16
    assert roots == {root for _, *pair in stud._stud_inputs().values() for root in pair} | {
        root for reports in stud._STUD_CONTROLS.values() for root in reports.values()}
    assert set(stud._STUD_2026["region"][1:]) <= set(stud._stud_roots("state"))
    assert set(stud._STUD_CONTROLS) == {"state", "district", "campus"}
    with monkeypatch.context() as patch:
        patch.setattr(release, "offline", False)
        with pytest.raises(ContractError, match="reviewed offline"):
            plan.qualify()
    release.manifest_sha256 = "0" * 64
    with pytest.raises(ContractError, match="reviewed offline"):
        plan.qualify()


def test_stud_replay_preserves_physical_identity_decimal_type_tokens_and_status():
    from teadata.native_membership_groups import _check_stud_table

    expected = pa.table({
        "campus_number": ["015910001", "015911001"], "tapr_source_record": [3, 4],
        "special_education_membership_percent": [Decimal("3.0"), Decimal("0.0")],
        "tapr_raw_special_education_membership_percent": ["3.0", "0.0"],
        "tapr_status_special_education_membership_percent": ["observed"] * 2,
    })
    _check_stud_table(expected.select(list(reversed(expected.column_names))), expected, "campus")
    for index, values in enumerate((["15910001", "015911001"], [4, 3], [3.0, 0.0], ["3", "0.0"],
                                    ["observed", "suppressed"])):
        changed = expected.set_column(index, expected.column_names[index], pa.array(values))
        with pytest.raises(ContractError, match="source records differ"):
            _check_stud_table(changed, expected, "campus")


def _grade_row():
    from teadata.native_membership_groups import _GRADES

    # 1 out of 16 is halfway between 6.2 and 6.3. Only the printed grade series uses half-up.
    pairs = {code: ("0", "0.0") for code in _GRADES}
    pairs.update(GPK=("1", "6.3"), GP3=("1", "6.3"), G01=("15", "93.8"))
    return [v for pair in pairs.values() for v in pair], {k: (2 * i, 2 * i + 1) for i, k in enumerate(pairs)}


def test_grade_projection_retains_printed_zero_and_band_identity():
    from teadata.native_membership_groups import _check_grade_row, _GRADE_FIELDS

    row, positions = _grade_row()
    _check_grade_row("015910001", row, 16, positions)
    assert _GRADE_FIELDS.keys().isdisjoint(_codes("campus"))
    codes = _codes("campus", include_grades=True)
    assert len(codes) == len(set(codes.values())) == 55
    assert codes["pre_kindergarten_age_4_and_over_membership_count"] == "CPETGP4C"
    assert "pre_kindergarten_4_year_old_membership_count" not in codes
    base = _group_inputs("campus")
    header = ["CPET" + c + u for c in positions for u in ("C", "P")]
    t = _append_groups(pa.table({_FIELD: [16]}), "campus", base[0] + header, [base[1][0] + row], include_grades=True)
    assert t["grade_2_membership_count"][0].as_py() == 0
    assert t["tapr_raw_grade_2_membership_percent"][0].as_py() == "0.0"
    assert t["tapr_status_grade_2_membership_percent"][0].as_py() == "observed"
    assert t["grade_1_membership_percent"][0].as_py() == Decimal("93.8")


@pytest.mark.parametrize("key, pair", [
    ("GEE", ("", "")), ("GEE", ("*", "0")), ("GEE", ("0", "-")), ("GEE", ("0", "0.00")),
    ("G01", ("15", "93.7")), ("G01", ("14", "87.5")), ("GP4", ("1", "6.3")),
    ("GP3", ("1", "6.2")), ("G01", ("17", "106.3")),
])
def test_grade_row_rejects_partial_or_inconsistent_source(key, pair):
    from teadata.native_membership_groups import _check_grade_row

    row, positions = _grade_row()
    i, j = positions[key]
    row[i], row[j] = pair
    with pytest.raises(ContractError):
        _check_grade_row("015910001", row, 16, positions)
    with pytest.raises(ContractError, match="Nonpositive"):
        _check_grade_row("015910001", row, 0, positions)


def test_grade_dictionary_is_bound_to_membership_year_and_exact_headers():
    from types import SimpleNamespace
    from teadata.native_membership_groups import _grade_positions, _GRADES, _stud_export_layout

    header, labels, definitions = [], [], []
    for code, (_, term) in reversed(list(_GRADES.items())):
        for unit in ("Percent", "Count"):
            header.append("CPET" + code + unit[0])
            label = f"Campus 2026 Student Membership: {term} {unit}"
            labels.append(label)
            definitions.append(SimpleNamespace(code=header[-1], publisher_type="Number",
                                               publisher_description=label.replace(":", "")))
    assert _grade_positions("campus", header, labels, definitions)["G12"] == (1, 0)
    for wrong in (labels[0].replace("2026", "2025"), labels[0].replace("Membership", "Enrollment")):
        with pytest.raises(ContractError, match="definition"):
            _grade_positions("campus", header, [wrong, *labels[1:]], definitions)
    with pytest.raises(ContractError, match="definition"):
        _grade_positions("campus", header, labels, definitions[:-1])
    with pytest.raises(ContractError, match="layout"):
        _stud_export_layout("campus", [{"code": "CPETG01C"}], include_grades=True)


def test_direct_grade_controls_bind_bands_and_printed_zeros():
    from teadata.native_membership_groups import _check_grade_control

    columns = {"campus_number": ["057829001"]}
    for group, count, percent in (
        ("pre_kindergarten", "126", "14.4"), ("pre_kindergarten_age_3_and_under", "44", "5"),
        ("pre_kindergarten_age_4_and_over", "82", "9.4"), ("grade_12", "0", "0"),
    ):
        for unit, token in (("count", count), ("percent", percent)):
            columns[f"tapr_raw_{group}_membership_{unit}"] = [token]
            columns[f"tapr_status_{group}_membership_{unit}"] = ["observed"]
    _check_grade_control(pa.table(columns))
    for bad in ({"tapr_raw_pre_kindergarten_age_3_and_under_membership_count": ["82"]},
                {"tapr_status_grade_12_membership_count": ["missing"]},
                {"tapr_raw_grade_12_membership_percent": ["0.0"]}):
        with pytest.raises(ContractError, match="Direct STUD control"):
            _check_grade_control(pa.table(columns | bad))


def test_grade_projection_cannot_reuse_the_original_binding():
    from teadata.native_membership_groups import _check_stud_identity, _GRADE_PROJECTION

    _check_stud_identity({}, False)
    _check_stud_identity({"projection_id": _GRADE_PROJECTION}, True)
    for grades, params in ((True, {}), (True, {"projection_id": "other"}),
                           (False, {"projection_id": _GRADE_PROJECTION}), (False, {"projection_id": None})):
        with pytest.raises(ContractError, match="projection"):
            _check_stud_identity(params, grades)
