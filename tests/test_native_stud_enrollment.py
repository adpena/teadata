"""TAPR enrollment triplets use the publisher's own year, scope and denominator."""
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from teadata import native_stud_enrollment as stud
from teadata.manifest import ContractError, canonical_json


def _read(tmp_path, rows, scope="district"):
    spec = replace(stud._source(scope, 2020), rows=len(rows) if scope == "district" else 1)
    codes = spec.codes
    if scope == "district":
        codes = {"district_number": "DISTRICT", **codes}
    path = tmp_path / "input.csv"
    with path.open("w") as out:
        print(*codes.values(), sep=",", file=out)
        for row in rows:
            values = {stud._TOTAL: "3000", "district_number": "'015910", **row}
            print(*(values.get(k, "0") for k in codes), sep=",", file=out)
    return stud._observations(spec, path, list(codes.values()), {k: i for i, k in enumerate(codes)})


def test_original_id_and_printed_zero_survive(tmp_path):
    row = _read(tmp_path, [{"enrollment_special_education_count": "1"}]).to_pylist()[0]
    assert row["district_number"] == "015910"
    assert row["tapr_raw_district_number"] == "'015910"
    assert row["tapr_source_record"] == 2
    assert row["enrollment_special_education_count"] == 1
    assert row["enrollment_special_education_percent"] == Decimal("0.0")
    assert row["tapr_raw_enrollment_special_education_percent"] == "0"
    assert row["tapr_status_enrollment_special_education_percent"] == "observed"


@pytest.mark.parametrize("scope,rows", [
    ("district", [{}, {"district_number": "015910"}]),
    ("state", [{}, {}]),
    ("state", [{stud._TOTAL: "0"}]),
    ("state", [{"enrollment_special_education_percent": "0.1"}]),
    ("district", [{"enrollment_special_education_count": "-999"}]),
    ("district", [{"enrollment_special_education_count": "*"}]),
    ("state", [{"enrollment_special_education_percent": "0.01"}]),
    ("state", [{"enrollment_special_education_percent": "."}]),
])
def test_bad_or_unreviewed_row_fails_closed(tmp_path, scope, rows):
    with pytest.raises(ContractError):
        _read(tmp_path, rows, scope)


@pytest.mark.parametrize("scope", ["district", "state"])
def test_export_binds_sources_and_layout_even_for_same_csv(scope, monkeypatch):
    spec = stud._source(scope, 2020)
    digest = "a" * 64
    selection = spec.selection(1)
    keys = selection.key_columns
    codes = {"district_number": "DISTRICT", **spec.codes} if keys else spec.codes
    headers = [dict(field=k, code=v, input_sha256=digest) for k, v in codes.items()]
    monkeypatch.setitem(stud._HEADERS, (scope, 2020), sha256(canonical_json(headers).encode()).hexdigest())
    parameters = {"original_publisher_receipt": spec.receipt, "projection_id": stud._VERSION}
    record = {"artifact": {"sha256": digest}, "parameters": parameters}
    refs = [SimpleNamespace(role="data_dictionary" if r == spec.dictionary else "source_notes",
                            provenance_ids=(r,)) for r in spec.closure]
    release = Mock(catalog=SimpleNamespace(acquisitions=lambda *a, **kw: [record],
        metadata=lambda *a, **kw: SimpleNamespace(references=refs)))
    contract = {"key_columns": keys, "column_support": stud._student_support(keys, tuple(spec.codes))}
    artifact = Mock(edition=selection.edition_key(digest), contract=contract, public_columns=list(codes))
    assert stud.export_columns(release, artifact, headers) == {k: "tapr_raw_" + k for k in codes}
    for changed in (headers[::-1], headers[:-1], [*headers[:-1], dict(headers[-1], code="DPETSPEP")]):
        with pytest.raises(ContractError):
            stud.export_columns(release, artifact, changed)
    for version in ("unknown", "private_stud_enrollment_18_v1", None):
        with monkeypatch.context() as m:
            if version:
                m.setitem(parameters, "projection_id", version)
            else:
                m.delitem(parameters, "projection_id")
            with pytest.raises(ContractError):
                stud.export_columns(release, artifact, headers)
    for mapping, key, wrong in [(parameters, "original_publisher_receipt", "b" * 64),
                                (record["artifact"], "sha256", "b" * 64),
                                (contract, "column_support", {}), (contract, "key_columns", ["campus_number"])]:
        with monkeypatch.context() as m:
            m.setitem(mapping, key, wrong)
            with pytest.raises(ContractError):
                stud.export_columns(release, artifact, headers)
    if scope == "state":
        master = refs.pop()
        with pytest.raises(ContractError):
            stud.export_columns(release, artifact, headers)
        refs.append(master)
    refs[1].provenance_ids = ("c" * 64,)
    with pytest.raises(ContractError):
        stud.export_columns(release, artifact, headers)


def test_publish_only_after_last_replay(tmp_path, monkeypatch):
    target = tmp_path / "release"
    link = tmp_path / "link"
    link.symlink_to(target)
    for occupied in (tmp_path, link):
        with pytest.raises(FileExistsError):
            stud.prepare_stud_enrollment(sources=[], output=occupied)
    with pytest.raises(ContractError):
        stud.prepare_stud_enrollment(sources=[], output=target)
    monkeypatch.setattr(stud, "_retain", lambda *args: None)
    monkeypatch.setattr(stud, "_project", lambda spec, store: spec)
    monkeypatch.setattr(stud, "_stage_stud", lambda *a, **kw: (None, None, {}))

    def publish(stage, *args):
        path = stage / "release.json"
        path.write_text("{}")
        return path

    seen = []

    def replay(release, spec, store):
        assert not target.exists()
        seen.append((spec.scope, spec.year))
        if len(seen) == 14:
            raise ContractError("late rejection")

    monkeypatch.setattr(stud, "_publish_student_tables", publish)
    monkeypatch.setattr(stud, "DataRelease", lambda *a, **kw: SimpleNamespace(verify=lambda: None))
    monkeypatch.setattr(stud, "_replay", replay)
    with pytest.raises(ContractError, match="late rejection"):
        stud.prepare_stud_enrollment(sources=[], output=target)
    assert len(set(seen)) == 14 and list(tmp_path.iterdir()) == [link]
