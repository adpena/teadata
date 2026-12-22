from dataclasses import replace
from decimal import Decimal

import pytest

from teadata import native_tapr_campus_enrollment as enrollment
from teadata.manifest import ContractError

_CODES = ("CPNTALLC CPNTDSLP CPNTDSLC CPNTRSKC CPNTRSKP CPNTFOSC CPNTFOSP CPNTGIFC "
          "CPNTGIFP CPNTHOMC CPNTHOMP CPNTMLCC CPNTMLCP CPNT504C CPNT504P CPNTTT1C CPNTTT1P").split()


def _fixture(tmp_path):
    source = replace(enrollment._source(2021), campuses=1)
    path = tmp_path / "stud.csv"
    path.write_text("CAMPUS," + ",".join(_CODES) + "\n'001902001,167,8.4,14" + ",0" * 14 + "\n")
    dictionary = "".join(
        f"<tr><td>{code}</td><td>Numeric</td><td>8</td><td>Campus 2020-21 "
        f"{'Students with Dyslexia' if code.startswith('CPNTDSL') else 'Students'} "
        f"{'Count' if code.endswith('C') else 'percent'}</td></tr>" for code in _CODES
    ).encode()
    return source, path, dictionary


def test_preserves_coordinates_labels_and_decimal_without_deriving_from_counts(tmp_path):
    screen = enrollment._screen(*_fixture(tmp_path))
    row, = screen.rows
    assert (row.campus, row.raw_campus, row.line) == ("001902001", "'001902001", 2)
    total, percent, count, zero, zero_percent = row.cells[:5]
    assert (total.value, count.value, zero.value) == (167, 14, 0)
    assert percent.field == enrollment.EnrollmentField(
        "CPNTDSLP", 3, "Campus 2020-21 Students with Dyslexia percent", None, "percent")
    assert (percent.raw, percent.value) == ("8.4", Decimal("8.4"))
    assert isinstance(zero_percent.value, Decimal) and zero_percent.value == 0 and zero_percent.raw == "0"


@pytest.mark.parametrize("old,new,error", [
    ("CPNTDSLP", "CPETDSLP", "header"), ("CPNTDSLP", "CPNTDSLC", "header"),
    ("8.4", "*", "CPNTDSLP"), ("8.4", "", "CPNTDSLP"), ("8.4", "100.1", "CPNTDSLP"),
    ("8.4", "8.40", "CPNTDSLP"), ("14", "14.0", "CPNTDSLC"),
    (",167,", ",", "Incomplete"), (",167,", ",0,", "Zero TAPR"),
    ("14", "168", "exceeds"), ("8.4", "8.3", "Inconsistent"),
])
def test_invalid_source_rejected_before_return(tmp_path, old, new, error):
    source, path, dictionary = _fixture(tmp_path)
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ContractError, match=error):
        enrollment._screen(source, path, dictionary)


def test_complete_unique_roster_required(tmp_path):
    source, path, dictionary = _fixture(tmp_path)
    source = replace(source, campuses=2)
    with pytest.raises(ContractError, match="campus count"):
        enrollment._screen(source, path, dictionary)
    path.write_text(path.read_text() + path.read_text().splitlines()[1].lstrip("'"))
    with pytest.raises(ContractError, match="duplicate"):
        enrollment._screen(source, path, dictionary)


@pytest.mark.parametrize("old,new", [
    (b"2020-21", b"2022-23"), (b"CPNTDSLP", b"CPNTFOSP"), (b"CPNTDSLP", b"CPETDSLP"),
    (b"Numeric", b"Character"), (b"percent", b"Count"),
])
def test_wrong_or_ambiguous_dictionary_rejected(tmp_path, old, new):
    source, path, dictionary = _fixture(tmp_path)
    with pytest.raises(ContractError, match="dictionary"):
        enrollment._screen(source, path, dictionary.replace(old, new))


@pytest.mark.parametrize("year", [2019, 2027, 2020.0, 2026.0])
def test_no_year_fallback(year):
    with pytest.raises(ContractError, match="school year"):
        enrollment._source(year)


def test_december_2026_enrollment_inventory():
    source = enrollment._source(2026)
    assert source.csv_sha256 == "9d31fcaf5b8453f977f177e0f05f592fa0595852920d804cdc326905e2533a79"
    assert source.dictionary_sha256 == "0c6428dc252ddf37a2b9c6ab6cec8f588465b01a0534a971894d0f66fb7185e0"
    fields = enrollment._inventory(2026)
    assert len(fields) == 83
    assert {"CPNTALLC", "CPNTBILC", "CPNTBILP", "CPNTFOSP"} <= fields
    assert not any(code.startswith("CPET") for code in fields)


def test_full_stud_downloads_and_dictionary_pins():
    assert [enrollment._source(y).campuses for y in range(2020, 2027)] == [8866, 8840, 8966, 9044, 9082, 9084, 9105]
    assert enrollment._source(2024).csv_sha256 == "8dc181ee75c5da8451a45c8f405f8cbc8fe9987efb198d9ded90d7d512f161a0"
    assert enrollment._source(2025).csv_sha256 == "27947f7ace1dba61aa81336302ebc39ca78d453b129a1f87d8448de1a21024fa"
    assert enrollment._source(2025).dictionary_sha256 == "d8a2f7228951f5ca4c01d780ba1bfe926131e83947f705681abe2cc12abc5e4e"


@pytest.mark.parametrize("wrong", ["csv_receipt", "dictionary_receipt"])
def test_wrong_retained_revision_rejected(tmp_path, monkeypatch, wrong):
    source = enrollment._source(2020)
    paths = {source.csv_receipt: tmp_path / source.csv_sha256,
             source.dictionary_receipt: tmp_path / source.dictionary_sha256}
    paths[getattr(source, wrong)] = tmp_path / ("0" * 64)
    monkeypatch.setattr(enrollment, "_input", lambda store, receipt, year: paths[receipt])
    store = enrollment.ProvenanceStore(tmp_path)
    with pytest.raises(ContractError, match="revision"):
        enrollment.screen_campus_enrollment(2020, data=store, dictionaries=store)


def test_arithmetic_half_up_preserves_the_publisher_token(tmp_path):
    source, path, dictionary = _fixture(tmp_path)
    path.write_text(path.read_text().replace("167,8.4,14", "16,6.3,1"))
    row, = enrollment._screen(source, path, dictionary).rows
    assert row.cells[1].raw == "6.3"
    path.write_text(path.read_text().replace("6.3", "6.2"))
    with pytest.raises(ContractError, match="Inconsistent"):
        enrollment._screen(source, path, dictionary)


def _audit(tmp_path, monkeypatch, *, edits=None, omit=None, extra=None, campuses=1):
    source = replace(enrollment._source(2020), campuses=campuses)
    # Independent publisher inventory, including the unpaired grades 9–12 count.
    groups = ("ALL GEE GPK GKN G01 G02 G03 G04 G05 G06 G07 G08 G09 G10 G11 G12 BLA HIS WHI "
              "IND ASI PCI TWO FEM MAL ECO NED 504 LEP DSL FOS HOM IMM MIG TT1 MLC RSK BIL VHS GIF SPE")
    values = {f"CPNT{g}{unit}": "0" for g in groups.split() for unit in "CP"}
    values.update(CPNTALLC="20", CPNTALLP="100", CPNTG9XC="0", CPNTVHSP=".")
    values.update(edits or {})
    if omit:
        del values[omit]
    if extra:
        values[extra] = "0"
    path = tmp_path / "campuses.csv"
    path.write_text("CAMPUS," + ",".join(values) + "\n'001902001," + ",".join(values.values()) + "\n")
    dictionary = "".join(
        f"<tr><td>{code}</td><td>Numeric</td><td>8</td><td>Campus 2020 {code[:-1]} "
        f"{'Count' if code.endswith('C') else 'Percent'}</td></tr>" for code in values
    ).encode()
    monkeypatch.setattr(enrollment, "_inputs", lambda *args: (source, path, dictionary))
    store = enrollment.ProvenanceStore(tmp_path)
    return enrollment.audit_campus_enrollment(2020, data=store, dictionaries=store)


def test_complete_audit_retains_field_even_when_every_rate_is_missing(tmp_path, monkeypatch):
    audit = _audit(tmp_path, monkeypatch)
    assert (len(audit.fields), audit.numeric_cells, audit.vhs_missing_dots) == (83, 82, 1)
    assert {"CPNTECOP", "CPNTSPEP", "CPNTVHSP"} <= {f.code for f in audit.fields}


def test_grade_denominator_is_the_published_subset(tmp_path, monkeypatch):
    audit = _audit(tmp_path, monkeypatch, edits=dict(
        CPNTG9XC="4", CPNTG09C="4", CPNTG09P="20", CPNTVHSC="1", CPNTVHSP="25"))
    assert (audit.numeric_cells, audit.vhs_missing_dots) == (83, 0)


@pytest.mark.parametrize("kwargs,error", [
    (dict(edits={"CPNTVHSP": "0"}), "missing CPNTVHSP"),
    (dict(edits={"CPNTVHSC": "1"}), "zero CPNTVHSC"),
    (dict(edits={"CPNTECOP": "."}), "CPNTECOP"),
    (dict(edits={"CPNTG9XC": "1"}), "grades"),
    (dict(edits={"CPNTG9XC": "1", "CPNTG12C": "1", "CPNTG12P": "5"}), "missing CPNTVHSP"),
    (dict(edits={"CPNTG9XC": "1", "CPNTG12C": "1", "CPNTG12P": "5",
                 "CPNTVHSC": "2", "CPNTVHSP": "10"}), "exceeds"),
    (dict(omit="CPNTSPEP"), "dictionary"),
    (dict(extra="CPNTNEWC"), "header"),
    (dict(campuses=2), "campus count"),
])
def test_no_partial_audit(tmp_path, monkeypatch, kwargs, error):
    with pytest.raises(ContractError, match=error):
        _audit(tmp_path, monkeypatch, **kwargs)


def test_cannot_swap_a_subgroup_label(tmp_path):
    source, path, dictionary = _fixture(tmp_path)
    with pytest.raises(ContractError, match="dictionary pair"):
        enrollment._screen(source, path, dictionary.replace(b"Dyslexia percent", b"Gifted percent"))
