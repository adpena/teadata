from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
import subprocess
import sys
from types import SimpleNamespace
from uuid import uuid4

import pandas as pd
import pytest

from teadata import DataEngine
from teadata.dataset_metadata import MetricDefinition
from teadata.entities import District
from teadata.load_data import _add_reporting_entities
from teadata.manifest import ContractError, DatasetCatalog, FieldMeasurementError, canonical_json
from teadata.metric_bindings import parse_bindings
from teadata.values import Measurement, ValueStatus, measure


def revised(catalog, change):
    original = catalog.to_dict()
    document = deepcopy(original)
    change(document)
    # Metadata revisions need a matching synthetic local observation, just as a
    # real revised contract does. No production provenance files are modified.
    for name, source in document["datasets"].items():
        metadata = source["metadata"]
        if metadata == original["datasets"][name]["metadata"]:
            continue
        previous = document["provenance"][metadata["provenance_ids"][-1]]
        receipt = deepcopy(previous)
        receipt.update(
            method="local_observation",
            downloaded_at=None,
            requested_url=None,
            resolved_url=None,
            response_headers={},
        )
        receipt["source_metadata"] = {**deepcopy(metadata), "provenance_ids": []}
        identifier = sha256((canonical_json(receipt) + "\n").encode()).hexdigest()
        document["provenance"][identifier] = receipt
        metadata["provenance_ids"] = [identifier]
    document.pop("build_id", None)
    document["build_id"] = sha256(canonical_json(document).encode()).hexdigest()
    return DatasetCatalog(document)


def entity(catalog, value, *, metric="enrollment", bound=False):
    _, field = catalog.source_for_metric(metric, "campus")
    result = SimpleNamespace(
        campus_number="'123456001", meta={field: value}, is_private=False
    )
    if bound:
        result.source_build_id = catalog.build_id
    return result


def test_origin_attachment_preserves_all_measurement_fields(catalog):
    @dataclass(frozen=True)
    class ExtendedMeasurement(Measurement):
        annotation: str = "retained"

        def _with_source_json(self, source_json):
            pytest.fail("Catalog called the base-copy optimization on a subclass")

    dataset, field = catalog.source_for_metric("enrollment", "campus")
    protected = Measurement(
        None, ValueStatus.SUPPRESSED, raw="-1", reason="protected cell",
        policy_id="fixture", lower=1, upper=4, unit="count",
    )
    for raw in (protected, ExtendedMeasurement(**vars(protected), annotation="reviewed")):
        sourced = catalog._with_origin(raw, dataset, field, None)
        assert sourced.source["dataset"] == dataset
        assert sourced.source["field"] == field
        assert sourced is not raw and raw.source is None
        assert type(sourced) is type(raw)
        assert sourced == replace(raw, _source_json=sourced._source_json)


def test_v1_catalog_cannot_be_reinterpreted_by_v2_runtime(catalog):
    with pytest.raises(ContractError, match="Unsupported dataset catalog schema"):
        revised(catalog, lambda document: document.update(schema_version=1))


def test_catalog_requires_its_own_registry_and_has_no_runtime_defaults(catalog):
    with pytest.raises(ContractError, match="release-bound metric interpretation"):
        revised(catalog, lambda document: document.pop("metric_bindings"))


def test_registry_is_release_authority_and_defensive_copy(catalog):
    def change(document):
        document["metric_bindings"]["enrollment"] = {
            "dataset": "accountability",
            "field": "student_count",
            "field_mode": "metric",
            "unit": "count",
            "minimum": 0,
            "scopes": ["campus"],
        }

    different = revised(catalog, change)
    original_dataset, original_field = catalog.source_for_metric("enrollment", "campus")
    new_dataset, new_field = different.source_for_metric("enrollment", "campus")
    caller = SimpleNamespace(
        campus_number="123456001", meta={original_field: 11, new_field: 22}
    )
    assert original_dataset == "campus_tapr_student_staff_profile"
    assert new_dataset == "accountability"
    assert catalog.measurement(caller, "enrollment").numeric == 11
    assert different.measurement(caller, "enrollment").numeric == 22
    assert different.build_id != catalog.build_id
    copy = catalog.to_dict()
    copy["metric_bindings"]["enrollment"] = "rating"
    assert catalog.measurement(caller, "enrollment").numeric == 11


def test_aliases_and_wildcards_resolve_declared_release_fields(catalog):
    changed = revised(
        catalog,
        lambda document: document["metric_bindings"].update(
            {
                "students": "enrollment",
                "students_again": "students",
                "profile.*": "tapr.*",
            }
        ),
    )
    assert changed.source_for_metric(
        "students_again", "campus"
    ) == changed.source_for_metric("enrollment", "campus")
    assert changed.source_for_metric(
        "profile.student_enrollment_all_students_count", "campus"
    ) == changed.source_for_metric("enrollment", "campus")
    with pytest.raises(ContractError, match="not a declared field"):
        changed.source_for_metric("profile.nonexistent_source_field", "campus")
    with pytest.raises(ContractError, match="Unknown canonical metric"):
        changed.source_for_metric("unknown.no_field", "campus")


@pytest.mark.parametrize(
    "registry", [{"broken": "missing"}, {"first": "second", "second": "first"}]
)
def test_invalid_aliases_are_rejected(registry):
    with pytest.raises(ValueError, match="alias"):
        parse_bindings(registry)


def test_semantic_definition_cannot_invent_a_field_absent_from_release_reads(catalog):
    def change(document):
        document["datasets"]["campus_tapr_student_staff_profile"]["metadata"][
            "metrics"
        ]["ghost"] = {
            "field": "never_read_field",
            "unit": "count",
        }

    changed = revised(catalog, change)
    with pytest.raises(ContractError, match="not a declared field|not.*read"):
        changed.source_for_metric("tapr.ghost", "campus")


def test_foreign_release_entities_are_rejected_for_both_known_origin_forms(catalog):
    different = revised(
        catalog, lambda document: document.update(processor_sha256="f" * 64)
    )
    attached = entity(catalog, 12)
    attached._repo = SimpleNamespace(catalog=catalog)
    with pytest.raises(ContractError, match="another data release"):
        different.measurement(attached, "enrollment")
    persisted = entity(catalog, 12, bound=True)
    with pytest.raises(ContractError, match="another data release"):
        different.measurement(persisted, "enrollment")
    _, field = different.source_for_metric("enrollment", "campus")
    with pytest.raises(ContractError, match="another data release"):
        different.measure_field(12, field, entity=persisted)


def test_conflicting_explicit_and_attached_release_origins_fail_closed(catalog):
    different = revised(
        catalog, lambda document: document.update(processor_sha256="c" * 64)
    )
    conflicted = entity(catalog, 12, bound=True)
    conflicted._repo = SimpleNamespace(catalog=different)
    with pytest.raises(ContractError, match="another data release|conflicting|origin"):
        catalog.measurement(conflicted, "enrollment")


def test_foreign_release_or_field_bound_measurements_are_rejected(catalog):
    different = revised(
        catalog, lambda document: document.update(processor_sha256="e" * 64)
    )
    value = catalog.measurement(entity(catalog, 12), "enrollment")
    with pytest.raises(ContractError, match="another release or field"):
        different.measurement(entity(different, value), "enrollment")
    _, financial_field = catalog.source_for_metric(
        "financials.transportation_af_per_student", "campus"
    )
    with pytest.raises(ContractError, match="another release or field"):
        catalog.measure_field(value, financial_field)


def test_caller_supplied_values_have_explicit_origin_and_defensive_provenance(catalog):
    value = catalog.measurement(entity(catalog, 12), "enrollment")
    assert value.source["input_binding"] == "caller_supplied"
    assert value.source["build_id"] == catalog.build_id
    assert value.source["dataset"] == "campus_tapr_student_staff_profile"
    origin = value.source
    origin["build_id"] = "forged"
    assert value.to_dict()["source"]["build_id"] == catalog.build_id
    loaded = catalog.measurement(entity(catalog, 12, bound=True), "enrollment")
    assert loaded.source["input_binding"] == "release_entity"


@pytest.mark.parametrize(
    "raw,status", [(-1, ValueStatus.SUPPRESSED), (1.5, ValueStatus.INVALID)]
)
def test_unbound_interpreted_values_are_redecoded_under_the_release_policy(
    catalog, raw, status
):
    incoming = measure(raw)
    assert incoming.status == ValueStatus.OBSERVED
    result = catalog.measurement(entity(catalog, incoming, bound=True), "enrollment")
    assert result.status == status
    assert result.numeric is None
    assert (
        result.policy_id
        == catalog.policy("campus_tapr_student_staff_profile").policy_id
    )


def test_field_decoder_uses_source_suppression_without_masking_financial_negatives(
    catalog,
):
    _, enrollment_field = catalog.source_for_metric("enrollment", "campus")
    _, financial_field = catalog.source_for_metric(
        "financials.transportation_af_per_student", "campus"
    )
    suppressed = catalog.measure_field(-1, enrollment_field)
    negative = catalog.measure_field(-1, financial_field)
    assert suppressed.status == ValueStatus.SUPPRESSED
    assert suppressed.numeric is None
    assert suppressed.raw == -1
    assert negative.status == ValueStatus.OBSERVED
    assert negative.numeric == -1
    assert negative.unit == "currency"
    assert catalog.measure_field("123456001", "campus_number") is None
    assert catalog.measure_field(1, "not_a_release_field") is None


def test_field_decoder_honors_public_population_with_entity_context(catalog):
    _, field = catalog.source_for_metric("enrollment", "campus")
    private = SimpleNamespace(campus_number="P001", is_private=True, meta={field: 123})
    result = catalog.measure_field(123, field, entity=private)
    assert result.status == ValueStatus.NOT_APPLICABLE
    assert result.numeric is None
    assert result.reason == "outside_metric_population"


def test_status_frame_preserves_zero_missing_and_suppressed_raw_values(catalog):
    rows = [entity(catalog, raw) for raw in [0, None, -1]]
    frame = catalog.measurements_frame(rows, ["enrollment"])
    assert frame["status"].tolist() == ["observed", "missing", "suppressed"]
    assert frame.iloc[0]["value"] == 0
    assert pd.isna(frame.iloc[1]["value"]) and pd.isna(frame.iloc[2]["value"])
    assert frame.iloc[2]["raw"] == -1
    assert frame["input_binding"].tolist() == ["caller_supplied"] * 3
    assert set(frame["build_id"]) == {catalog.build_id}
    assert frame.attrs["teadata"]["build_id"] == catalog.build_id


def test_omitted_metric_period_inherits_but_explicit_unknown_does_not(catalog):
    dataset, _ = catalog.source_for_metric("enrollment", "campus")

    def omit(document):
        document["datasets"][dataset]["metadata"]["metrics"][
            "student_enrollment_all_students_count"
        ].pop("period", None)

    catalog = revised(catalog, omit)
    definition = catalog.metadata(dataset).metrics[
        "student_enrollment_all_students_count"
    ]
    assert definition.period is None
    assert catalog.metric_period("enrollment") == catalog.metadata(dataset).period

    def change(document):
        document["datasets"][dataset]["metadata"]["metrics"][
            "student_enrollment_all_students_count"
        ]["period"] = {"kind": "unknown"}

    unknown = revised(catalog, change)
    assert unknown.metric_period("enrollment").kind == "unknown"
    assert unknown.measurement(entity(unknown, 12), "enrollment").source["period"] == {
        "kind": "unknown"
    }
    assert (
        unknown.metric_label("enrollment", "Enrollment")
        == "Period not specified Enrollment"
    )
    assert MetricDefinition.from_dict({"field": "example"}).period is None


def test_same_field_semantic_metrics_keep_their_distinct_effective_periods(catalog):
    dataset, raw_field = catalog.source_for_metric("enrollment", "campus")

    def change(document):
        metadata = document["datasets"][dataset]["metadata"]
        for name, year in [("prior_definition", 2024), ("current_definition", 2025)]:
            metadata["metrics"][name] = {
                "field": raw_field,
                "unit": "count",
                "period": {"kind": "calendar_year", "year": year},
            }
            document["metric_bindings"][name] = {
                "dataset": dataset,
                "field": name,
                "field_mode": "metric",
                "unit": "count",
                "scopes": ["campus"],
            }

    changed = revised(catalog, change)
    caller = SimpleNamespace(campus_number="123456001", meta={raw_field: 12})
    prior = changed.measurement(caller, "prior_definition")
    current = changed.measurement(caller, "current_definition")
    assert prior.source["period"] == {"kind": "calendar_year", "year": 2024}
    assert current.source["period"] == {"kind": "calendar_year", "year": 2025}


def test_physical_field_contract_is_resolved_once_for_repeated_values(catalog, monkeypatch):
    _, field = catalog.source_for_metric("enrollment", "campus")
    original = catalog._metric_target
    calls = []

    def resolving(binding, dataset, scope, suffix):
        calls.append((binding, dataset, scope, suffix))
        return original(binding, dataset, scope, suffix)

    monkeypatch.setattr(catalog, "_metric_target", resolving)
    assert catalog.measure_field(12, field).numeric == 12
    first_calls = len(calls)
    assert first_calls > 0
    for raw in range(200):
        value = catalog.measure_field(raw, field)
        assert value.numeric == raw
        assert value.source["input_binding"] == "caller_supplied"
    assert len(calls) == first_calls
    assert catalog.measure_field(-1, field).status == ValueStatus.SUPPRESSED
    assert catalog.measure_field(None, field).status == ValueStatus.MISSING
    assert catalog.measure_field(1.5, field).status == ValueStatus.INVALID
    assert len(calls) == first_calls


@pytest.mark.parametrize("conflict", [False, True])
def test_exact_field_measurement_compares_effective_bindings_and_names_conflicts(catalog, conflict):
    def change(document):
        bindings = document["metric_bindings"]
        bindings["alternate_enrollment"] = {**bindings["enrollment"], "scopes": ["campus"]}
        if conflict:
            bindings["alternate_enrollment"]["population"] = "private"

    modified = revised(catalog, change)
    _, field = modified.source_for_metric("enrollment", "campus")
    campus = entity(modified, "150")
    observed = modified.measurement(campus, "enrollment")
    if conflict:
        with pytest.raises(FieldMeasurementError, match="Choose a named metric") as error:
            modified.field_measurement(campus, field)
        assert error.value.reason == "ambiguous_field"
        assert error.value.alternatives == ("alternate_enrollment", "enrollment")
        assert modified.measurement(campus, "alternate_enrollment").status == ValueStatus.NOT_APPLICABLE
    else:
        assert modified.field_measurement(campus, field) == observed


@pytest.mark.parametrize("shadow", [False, True])
def test_exact_field_measurement_follows_literal_wildcard_and_its_alias(catalog, shadow):
    field = "operating_payroll_gf"

    def change(document):
        metadata = document["datasets"]["campus_peims_financials"]["metadata"]
        metadata.setdefault("metrics", {})["a_named_definition"] = {"field": field, "unit": "currency"}
        if shadow:
            document["metric_bindings"].update({
                "alternate_financials.*": "financials.*",
                f"financials.{field}": "overall_rating",
            })

    modified = revised(catalog, change)
    prefix = "alternate_financials" if shadow else "financials"
    campus = entity(modified, "100", metric=f"{prefix}.{field}")
    exact = modified.field_measurement(campus, field)
    assert exact == modified.measurement(campus, f"{prefix}.{field}")
    assert exact.numeric == 100 and exact.source["field"] == field


def test_exact_field_measurement_explains_conflicting_definitions(catalog):
    field = "operating_payroll_gf"

    def change(document):
        metadata = document["datasets"]["campus_peims_financials"]["metadata"]
        metadata.setdefault("metrics", {}).update({
            "a_count_definition": {"field": field, "unit": "count"},
            "a_currency_definition": {"field": field, "unit": "currency"},
        })

    modified = revised(catalog, change)
    campus = entity(modified, "100", metric=f"financials.{field}")
    with pytest.raises(FieldMeasurementError, match="source definitions conflict") as error:
        modified.field_measurement(campus, field)
    assert error.value.alternatives == ()


def test_scalar_dto_measurements_need_neither_entity_imports_nor_hashable_types(catalog):
    code = """
import importlib.abc
import json
import sys

class ImportTrap(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {'teadata.entities', 'teadata.geometry'}:
            raise AssertionError(f'Unexpected import: {fullname}')

sys.meta_path.insert(0, ImportTrap())
from teadata import DatasetCatalog

class UnhashableType(type):
    __hash__ = None

class CampusRecord(metaclass=UnhashableType):
    campus_number = '123456001'
    is_private = False

catalog = DatasetCatalog(json.load(sys.stdin))
_, field = catalog.source_for_metric('enrollment', 'campus')
entity = CampusRecord()
entity.meta = {field: '12'}
assert catalog.measure_field('12', field, entity=entity).numeric == 12
assert catalog.measurement(entity, 'enrollment').numeric == 12
assert catalog.field_measurement(entity, field).numeric == 12
"""
    result = subprocess.run([sys.executable, "-B", "-c", code], input=canonical_json(catalog.to_dict()),
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_exact_field_suggestions_rank_past_unbound_spellings(catalog):
    field = "TRANSFERS_IN_OR_OUT"

    def change(document):
        columns = document["datasets"]["campus_transfer_reports"]["reads"][0]["columns"]
        if field not in columns:
            columns.append(field)
        columns.extend(f"{field}x{suffix}" for suffix in range(5))

    modified = revised(catalog, change)
    campus = SimpleNamespace(campus_number="123456001", meta={field: "12"})
    assert modified.field_measurement(campus, field).numeric == 12
    with pytest.raises(FieldMeasurementError, match="Did you mean") as typo:
        modified.field_measurement(campus, f"{field}x")
    assert typo.value.alternatives == (field,)


def test_exact_field_measurement_suggests_spelling_and_respects_entity_scope(catalog):
    _, field = catalog.source_for_metric("enrollment", "campus")
    _, district_field = catalog.source_for_metric("enrollment", "district")
    district = District(uuid4(), "District", meta={field: "150", district_field: "250",
                                                    "campus_number": "123456001", "source_build_id": "annotation",
                                                    "is_private": "False"})
    exact = catalog.field_measurement(district, district_field)
    assert exact.numeric == 250 and exact.source["input_binding"] == "caller_supplied"
    del district.meta[district_field]
    district.enrollment = 300
    assert catalog.field_measurement(district, district_field).status == ValueStatus.MISSING
    assert catalog.measurement(district, "enrollment").numeric == 300
    with pytest.raises(FieldMeasurementError, match="no reviewed binding") as unbound:
        catalog.field_measurement(district, field)
    assert unbound.value.reason == "unbound_field" and unbound.value.scope == "district"
    with pytest.raises(FieldMeasurementError, match="Use scope='district'"):
        catalog.field_measurement(district, field, scope="campus")
    with pytest.raises(FieldMeasurementError, match="Did you mean") as typo:
        catalog.field_measurement(district, district_field[:-1])
    assert typo.value.reason == "unknown_field" and district_field in typo.value.alternatives
    with pytest.raises(FieldMeasurementError, match=r"Use catalog\.measurement") as metric_name:
        catalog.field_measurement(district, "enrollment")
    assert metric_name.value.alternatives == ("enrollment",)
    campus = entity(catalog, "150")
    with pytest.raises(FieldMeasurementError, match=r"Use catalog\.measurement") as metric_name:
        catalog.field_measurement(campus, "financials.operating_payroll_gf")
    assert metric_name.value.alternatives == ("financials.operating_payroll_gf",)
    with pytest.raises(FieldMeasurementError) as wrong_scope_typo:
        catalog.field_measurement(campus, district_field[:-1])
    assert district_field not in wrong_scope_typo.value.alternatives

    class Proxy(SimpleNamespace):
        def __getattr__(self, attribute):
            if attribute == "source_build_id":
                return "f" * 64
            raise AttributeError(attribute)

    with pytest.raises(ContractError, match="another data release"):
        catalog.measurement(Proxy(**vars(campus)), "enrollment")

    class CampusProxy:
        def __getattr__(self, attribute):
            return getattr(campus, attribute)

    assert catalog.field_measurement(CampusProxy(), field).numeric == 150


def test_field_contract_reuse_does_not_cache_opaque_raw_values(catalog):
    _, field = catalog.source_for_metric("financials.operating_payroll_gf", "campus")
    assert catalog.measure_field("not numeric", field) is None
    assert catalog.measure_field(True, field) is None
    assert catalog.measure_field(0, field).numeric == 0
    assert catalog.measure_field(-1, field).numeric == -1
    assert catalog.measure_field(None, field).status == ValueStatus.MISSING


def test_warmed_field_contract_still_checks_every_entity_and_measurement(catalog):
    _, field = catalog.source_for_metric("enrollment", "campus")
    public = entity(catalog, 12, bound=True)
    private = SimpleNamespace(is_private=True, source_build_id=catalog.build_id)
    assert catalog.measure_field(12, field, entity=private).reason == "outside_metric_population"
    observed = catalog.measure_field(12, field, entity=public)
    assert observed.numeric == 12
    assert observed.source["input_binding"] == "caller_supplied"
    assert catalog.measure_field(0, field, entity=private).status == ValueStatus.NOT_APPLICABLE
    different = revised(catalog, lambda document: document.update(processor_sha256="9" * 64))
    foreign = entity(different, 12, bound=True)
    with pytest.raises(ContractError, match="another data release"):
        catalog.measure_field(12, field, entity=foreign)
    with pytest.raises(ContractError, match="another release or field"):
        catalog.measure_field(different.measurement(foreign, "enrollment"), field, entity=public)
    assert catalog.measure_field(13, field, entity=public).numeric == 13


def test_physical_field_resolution_is_isolated_by_scope(catalog):
    def change(document):
        document["datasets"]["accountability"]["reads"][0]["columns"].append("shared_scope_field")
        for scope, unit, maximum in [("campus", "count", None), ("district", "percent", 100)]:
            document["metric_bindings"][f"scope_{scope}"] = {
                "dataset": "accountability", "field": "shared_scope_field",
                "scopes": [scope], "unit": unit, "minimum": 0, "maximum": maximum,
            }

    changed = revised(catalog, change)
    assert changed.measure_field(150, "shared_scope_field", scope="campus").numeric == 150
    district = changed.measure_field(150, "shared_scope_field", scope="district")
    assert district.unit == "percent" and district.status == ValueStatus.INVALID
    assert changed.measure_field(12, "shared_scope_field", scope="district").numeric == 12
    assert changed.measure_field(150, "shared_scope_field", scope="campus").unit == "count"


def test_physical_field_lookup_ignores_unread_and_unrelated_bindings(catalog):
    dataset, observed = catalog.source_for_metric("enrollment", "campus")
    missing = "publisher_definition_without_column"

    def change(document):
        metrics = document["datasets"][dataset]["metadata"].setdefault("metrics", {})
        metrics["unread"] = {
            "field": missing, "unit": "count",
        }
        document["metric_bindings"]["a_unread"] = {
            "dataset": dataset, "field": missing, "scopes": ["campus"], "unit": "count",
        }

    partial = revised(catalog, change)
    assert partial.measure_field(7, observed).numeric == 7
    assert partial.measure_field(7, missing) is None
    with pytest.raises(ContractError, match="not a declared field"):
        partial.metric_metadata("a_unread")


def test_physical_field_lookup_skips_unrelated_binding_without_field_year(catalog):
    dataset, observed = "campus_transfer_reports", "TRANSFERS_IN_OR_OUT"

    def change(document):
        source = document["datasets"][dataset]
        source["metadata"].pop("field_year", None)
        if not any(observed in read["columns"] for read in source["reads"]):
            source["reads"][0]["columns"].append(observed)
        document["metric_bindings"]["unbound_location"] = {
            "dataset": dataset, "field": "not_in_publisher_definitions", "field_mode": "metric", "scopes": ["campus"],
        }

    partial = revised(catalog, change)
    assert partial.measure_field(7, observed).numeric == 7
    with pytest.raises(ContractError, match="has no declared field year"):
        partial.metric_metadata("unbound_location")


@pytest.mark.parametrize("override", ["scope", "dataset"])
def test_physical_field_lookup_preserves_wildcard_override_boundaries(catalog, override):
    dataset, _ = catalog.source_for_metric("enrollment", "campus")
    field = "discovery_probe"

    def change(document):
        document["datasets"][dataset]["reads"][0]["columns"].append(field)
        bindings = document["metric_bindings"]
        bindings["availability.*"] = {"dataset": dataset, "field": "{metric}", "scopes": ["campus"]}
        bindings[f"availability.{field}"] = {
            "dataset": "accountability" if override == "dataset" else dataset,
            "field": field, "scopes": ["district" if override == "scope" else "campus"], "unit": "count",
        }

    assert revised(catalog, change).measure_field(7, field) is None


def test_ambiguous_physical_field_remains_opaque_after_reuse(catalog):
    _, field = catalog.source_for_metric("enrollment", "campus")

    def change(document):
        document["datasets"]["accountability"]["reads"][0]["columns"].append(field)
        document["metric_bindings"]["other_source_count"] = {
            "dataset": "accountability", "field": field, "scopes": ["campus"], "unit": "count",
        }

    changed = revised(catalog, change)
    assert changed.measure_field(12, field) is None
    assert changed.measure_field(-1, field) is None
    assert changed.measurement(entity(changed, 12), "enrollment").numeric == 12
    assert catalog.measure_field(12, field).numeric == 12
    with pytest.raises(ContractError, match="Unknown field scope"):
        changed.measure_field(12, field, scope="school")


def test_warmed_field_contract_is_release_specific_and_defensive(catalog):
    dataset, field = catalog.source_for_metric("enrollment", "campus")
    original = catalog.measure_field(150, field)

    def change(document):
        definition = document["datasets"][dataset]["metadata"]["metrics"]["student_enrollment_all_students_count"]
        definition.update(unit="percent", period={"kind": "unknown"})
        document["metric_bindings"]["enrollment"]["maximum"] = 100

    changed = revised(catalog, change)
    percent = changed.measure_field(150, field)
    assert percent.status == ValueStatus.INVALID and percent.unit == "percent"
    assert percent.source["period"] == {"kind": "unknown"}
    public_metadata = catalog.metadata(dataset)
    public_metadata.metrics["student_enrollment_all_students_count"] = MetricDefinition(field=field, unit="text")
    public_document = catalog.to_dict()
    public_document["datasets"][dataset]["reads"][0]["columns"].clear()
    repeated = catalog.measure_field(151, field)
    assert repeated.numeric == 151 and repeated.unit == original.unit == "count"
    assert repeated.source["period"] == original.source["period"]
    assert repeated.source["build_id"] != percent.source["build_id"]


@pytest.mark.parametrize("status", ["unreviewed", "not_found"])
def test_suppression_requires_available_exact_reviewed_methodology(catalog, status):
    def change(document):
        references = document["datasets"]["campus_tapr_student_staff_profile"][
            "metadata"
        ]["references"]
        next(
            reference
            for reference in references
            if reference["reference_id"] == "masking"
        )["status"] = status

    with pytest.raises(
        ContractError, match="review.*methodology|methodology.*review|exact methodology"
    ):
        revised(catalog, change)


def test_changed_methodology_bytes_cannot_keep_an_old_review(catalog):
    def change(document):
        references = document["datasets"]["campus_tapr_student_staff_profile"][
            "metadata"
        ]["references"]
        next(
            reference
            for reference in references
            if reference["reference_id"] == "masking"
        )["reviewed_sha256"] = "d" * 64

    with pytest.raises(ContractError, match="reviewed methodology"):
        revised(catalog, change)


def roster_row(**overrides):
    return {
        "district_number": "123456",
        "district_name": "Example ISD",
        "campus_number": "123456001",
        "campus_name": "Example Campus",
        "charter_status": "No",
        "accountability_student_count": 12,
        **overrides,
    }


@pytest.mark.parametrize("campus_id", ["bad", "123456001.5", 123456001.5, True, 0])
def test_malformed_campus_roster_identifiers_cannot_become_district_totals(campus_id):
    repo = DataEngine()
    with pytest.raises(ContractError, match="invalid source identifier"):
        _add_reporting_entities(
            repo, pd.DataFrame([roster_row(campus_number=campus_id)])
        )
    assert not repo.districts


@pytest.mark.parametrize("charter", ["No", "Yes"])
def test_true_district_roster_summary_keeps_population_separate_from_enrollment(
    charter,
):
    repo = DataEngine()
    _add_reporting_entities(
        repo,
        pd.DataFrame(
            [
                roster_row(
                    campus_number=None,
                    campus_name=None,
                    charter_status=charter,
                    school_type="District",
                )
            ]
        ),
    )
    district = next(iter(repo.districts.values()))
    assert district.enrollment is None
    assert district.meta["accountability_student_count"] == 12
    assert not repo.campuses


@pytest.mark.parametrize("charter", ["No", "Yes"])
def test_reporting_campus_remains_available_without_spatial_or_enrollment_facts(
    charter,
):
    repo = DataEngine()
    added = _add_reporting_entities(
        repo, pd.DataFrame([roster_row(charter_status=charter)])
    )
    campus = next(iter(repo.campuses.values()))
    assert added == {"districts": 1, "campuses": 1}
    assert campus.campus_number == "'123456001"
    assert campus.is_charter == (charter == "Yes")
    assert campus.enrollment is None and campus.location is None
    assert campus.meta["accountability_student_count"] == 12


@pytest.mark.parametrize("missing", [None, "", float("nan"), pd.NA])
def test_named_campus_without_identifier_is_not_a_district_summary(missing):
    repo = DataEngine()
    with pytest.raises(ContractError, match="campus.*identifier|identifier.*campus"):
        _add_reporting_entities(repo, pd.DataFrame([roster_row(campus_number=missing)]))


# This is a deliberately small in-memory graph, not a source load or snapshot.
def _enrollment_scope_subject(catalog, scope, raw, *, private=False):
    import uuid
    from teadata.entities import Campus, District

    repo = DataEngine(indexes_enabled=False)
    repo.catalog = catalog
    district = District(id=uuid.uuid4(), name="Synthetic enrollment district", district_number="123456", enrollment=999)
    repo.add_district(district)
    if scope == "district":
        subject = district
    else:
        subject = Campus(id=uuid.uuid4(), district_id=None if private else district.id,
            name="Synthetic enrollment campus", charter_type="private" if private else "isd", is_charter=False,
            is_private=private, district_number=None if private else "123456",
            campus_number=None if private else "123456001", source_namespace="tefa" if private else None,
            source_id="synthetic-enrollment-fixture" if private else None, enrollment=999)
        repo.add_campus(subject)
    _, field = catalog.source_for_metric("enrollment", scope)
    subject.meta[field] = raw
    return repo, subject, field


@pytest.mark.parametrize("scope", ["campus", "district"])
def test_selected_tapr_total_wins_over_separate_masked_peims_component_without_unmasking(catalog, scope):
    from teadata.dataset_metadata import DatasetMetadata

    repo, subject, field = _enrollment_scope_subject(catalog, scope, "8")
    # A synthetic OTHER source declaration, not a real PEIMS policy/variable.
    # Keep its newer year and literal threshold independent of the TAPR total.
    peims = DatasetMetadata.from_dict({"version": "2026", "period": {
        "kind": "school_year", "start_year": 2025, "end_year": 2026}})
    component = {"raw": "<10", "source_metadata": peims.to_dict()}
    subject.meta["synthetic_peims_sex_ethnicity_component"] = deepcopy(component)
    before = deepcopy(subject.meta)
    selected = (repo >> (lambda value: value.id == subject.id)).first()
    assert selected is subject
    result = catalog.measurement(selected, "enrollment", scope=scope)
    assert result.status == ValueStatus.OBSERVED and result.numeric == 8 and result.raw == "8"
    assert result.source["dataset"] == f"{scope}_tapr_student_staff_profile"
    assert result.source["period"] == {"kind": "school_year", "start_year": 2024, "end_year": 2025}
    assert peims.period.to_dict() != result.source["period"]
    assert subject.enrollment == 999  # Compatibility attribute was not silently rewritten by a read.
    dto = subject.to_dict()
    assert dto[field] == "8" and dto["synthetic_peims_sex_ethnicity_component"] == component
    decoded = catalog.measure_field(dto[field], field, scope=scope, entity=subject)
    assert decoded is not None
    assert (decoded.value, decoded.status, decoded.raw, decoded.unit) == (result.value, result.status, result.raw, result.unit)
    assert decoded.source["period"] == result.source["period"]
    assert decoded.source["dataset"] == result.source["dataset"]
    assert decoded.source["input_binding"] == "caller_supplied"
    assert result.source["input_binding"] == "release_entity"
    assert subject.meta == before and component["raw"] == "<10"


@pytest.mark.parametrize("scope", ["campus", "district"])
def test_present_tapr_suppression_never_falls_back_to_stale_enrollment_attribute(catalog, scope):
    _, subject, field = _enrollment_scope_subject(catalog, scope, -1)
    result = catalog.measurement(subject, "enrollment", scope=scope)
    assert result.status == ValueStatus.SUPPRESSED and result.numeric is None
    assert result.raw == -1 and subject.meta[field] == -1 and subject.enrollment == 999
    assert result.source["dataset"] == f"{scope}_tapr_student_staff_profile"
    assert result.source["period"] == catalog.metric_period("enrollment", scope=scope).to_dict()


def test_private_campus_tapr_total_is_not_applicable_without_changing_raw_source(catalog):
    _, subject, field = _enrollment_scope_subject(catalog, "campus", "8", private=True)
    result = catalog.measurement(subject, "enrollment", scope="campus")
    assert result.status == ValueStatus.NOT_APPLICABLE and result.numeric is None
    assert result.reason == "outside_metric_population"
    assert subject.meta[field] == "8" and subject.enrollment == 999


@pytest.mark.parametrize(("charter", "label"), [
    ("No", "OPEN ENROLLMENT CHARTER SCHOOL"),
    ("Yes", "SPECIAL ASSIGNMENT SCHOOL"),
])
def test_enrollment_practice_is_independent_of_charter_status(charter, label):
    repo = DataEngine()
    frame = pd.DataFrame([roster_row(charter_status=charter, campus_enrollment_type=label)])
    _add_reporting_entities(repo, frame)
    campus = next(iter(repo.campuses.values()))
    assert campus.campus_enrollment_type == label
    assert campus.is_charter == (charter == "Yes")
    assert campus.charter_type == "" and campus.enrollment is None
    _add_reporting_entities(repo, frame.assign(campus_enrollment_type="COMBINED ENROLLMENT TYPE SCHOOL"))
    _add_reporting_entities(repo, frame.drop(columns="campus_enrollment_type"))
    assert campus.campus_enrollment_type == "COMBINED ENROLLMENT TYPE SCHOOL"
    assert campus.is_charter == (charter == "Yes")


@pytest.mark.parametrize("value", [None, " ", 4, False])
def test_selected_enrollment_type_cannot_be_empty_or_guessed(value):
    repo = DataEngine()
    with pytest.raises(ContractError, match="campus enrollment type"):
        _add_reporting_entities(repo, pd.DataFrame([roster_row(campus_enrollment_type=value)]))
    assert not repo.campuses and not repo.districts


def test_enrollment_type_cannot_be_assigned_to_a_district():
    repo = DataEngine()
    row = roster_row(campus_number=None, campus_name=None, school_type="District",
                     campus_enrollment_type="SPECIAL ASSIGNMENT SCHOOL")
    with pytest.raises(ContractError, match="District row has a campus enrollment type"):
        _add_reporting_entities(repo, pd.DataFrame([row]))
    assert not repo.districts
