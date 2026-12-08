"""Complete source-only outcome originals do not imply scientific activation."""

from copy import deepcopy
import csv
from hashlib import sha256
from pathlib import Path
import socket

import pyarrow.parquet as pq
import pytest

from teadata.column_schema import parse_column_schema
from teadata.dataset_metadata import DatasetMetadata, ResolvedDataset
from teadata.enrichment import _registry
from teadata.manifest import ContractError, canonical_json
from teadata.provenance import ProvenanceStore, validate_record_graph
from teadata.scripts.build_tapr_profiles import prepare_profiles
from teadata.scripts.rename_tapr_campus_headers import sanitize_header
from teadata.teadata_config import Config, load_config


ROOT = Path(__file__).resolve().parents[1]
UNKNOWN = {'kind': 'unknown'}
CCMR_RATE_PERIOD = {'kind': 'school_year', 'start_year': 2023, 'end_year': 2024}
COMP4_RATE_PERIOD = {'kind': 'as_of', 'as_of': '2024-08-31'}
QUALIFIED_RATES = {
    'four_year_longitudinal_rate': {
        'four_year_longitudinal_graduation_rate_all_students': 'DAGC4X24R',
        'four_year_federal_graduation_rate_without_exclusions_all_students': 'DAGC424R',
    },
    'college_career_military_readiness': {
        'ccmr_annual_graduates_all_students_rate': 'DA0GP24R',
    },
    'college_readiness_components': {
        'ccmr_annual_graduates_ap_ib_all_students_rate': 'DA0GY24R',
        'ccmr_annual_graduates_ap_ib_economically_disadvantaged_rate': 'DE0GY24R',
        'ccmr_annual_graduates_dual_credit_all_students_rate': 'DA0GUA24R',
        'ccmr_annual_graduates_dual_credit_economically_disadvantaged_rate': 'DE0GUA24R',
    },
}
SOURCES = [
    ('four_year_longitudinal_rate', 226, 224,
     '08ef046dbc4b2e3b6b0cb7705882851ec42035891ba98fe3a5ebc441e0eb13da',
     '00dea0bd885ab09780eb3a4df987bdc2252a837527639726883f9bfa3a60142e'),
    ('college_career_military_readiness', 277, 396,
     '7ae8e10c3c64ccba8723411334bf0ab069959ae40856a0388b27d123eb87cf49',
     '37e230f48bca38eb35763ce13201203ecd14a9bfc1173b45ce78d6e188147423'),
    ('college_readiness_components', 123, 165,
     '6a2df8bf0781ca7e8ed365f4d64cd9a925a73d05197b0bef7e6cf518af898735',
     '17bf30bf3b30b1b8e7d5bb165eb972f79c26bb54dfd83bfc418df9a6a7ca0c47'),
]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail('Source contract/preparation tests must not connect to a service')
    monkeypatch.setattr(socket.socket, 'connect', reject)
    monkeypatch.setattr(socket, 'create_connection', reject)


def source_table(cfg, family, scope='district'):
    dataset = f'{scope}_tapr_{family}'
    contract = cfg.column_contract(dataset, 2025, reader_profile='source')
    assert contract is not None
    branch, = (item for item in parse_column_schema(contract['text'].encode())['datasets']
               if item['dataset'] == dataset and item['edition'] == '2025')
    assert branch['source_only'] is True
    table, = branch['tables']
    return table


@pytest.mark.parametrize('family,width,occurrences,raw_sha,receipt', SOURCES)
def test_complete_outcome_discovery_stays_source_only(family, width, occurrences, raw_sha, receipt, monkeypatch):
    cfg = load_config()
    dataset = 'district_tapr_' + family
    table = source_table(cfg, family)
    metadata = cfg.resolve_dataset(dataset, 2025, reader_profile='source').metadata
    assert metadata.version == '2025' and metadata.period.to_dict() == UNKNOWN
    assert metadata.value_policy is None and metadata.estimation is None
    assert metadata.field_year is None and metadata.provenance_ids == ()
    qualified = QUALIFIED_RATES[family]
    is_comp4 = family == 'four_year_longitudinal_rate'
    period = COMP4_RATE_PERIOD if is_comp4 else CCMR_RATE_PERIOD
    reference_id = 'austin_isd_attendance_graduation_report' if is_comp4 else 'austin_isd_ccmr_report'
    fields_by_code = {field['code']: field['field'] for field in table['fields']}
    assert {name: metric.to_dict() for name, metric in metadata.metrics.items()} == {
        name: {'field': fields_by_code[code], 'period': period, 'unit': 'percent'}
        for name, code in qualified.items()
    }
    witness, = [ref for ref in metadata.references if ref.reference_id == reference_id]
    record_id, = witness.provenance_ids
    store = ProvenanceStore(ROOT / 'provenance')
    graph = validate_record_graph(store.read_record, [record_id])
    record = graph[record_id]
    assert witness.role == 'source_notes' and witness.status == 'available'
    assert record['method'] == 'download' and record['source_metadata']['version'] == '2025'
    assert witness.url and witness.url == record['requested_url']
    assert 'ccyy=2025&id=227901&lev=D' in witness.url
    assert witness.url.endswith('/attendgrad.sas' if is_comp4 else '%2Fccmr.sas')
    assert witness.reviewed_sha256 == record['artifact']['sha256']
    original, = [ref for ref in metadata.references if ref.reference_id == 'csv_headers']
    assert original.role == 'source_notes' and original.provenance_ids == (receipt,)
    assert original.reviewed_sha256 == table['input_sha256'] == raw_sha
    assert len(table['fields']) == width and len(table['dictionary_records']) == occurrences
    assert table['layout'] == {'label_record': 1, 'code_record': 2, 'first_data_record': 3,
                               'last_data_record': 1210, 'annotations': []}
    assert [row['ordinal'] for row in table['dictionary_records']] == list(range(1, occurrences + 1))
    assert len({row['field'] for row in table['fields']}) == width
    assert len({row['code'] for row in table['fields']}) == width
    records = cfg.header_records(dataset, edition='2025', reader_profile='source')
    assert len(records) == width
    assert {row['code']: row['period'] for row in records if row['period'] != UNKNOWN} == {
        code: period for code in qualified.values()
    }
    for record in records:
        assert record['dictionary_occurrences'] == [row for row in table['dictionary_records']
                                                   if row['code'] == record['code']]
    assert cfg.is_source_only(dataset, 2025) and cfg.column_schema(dataset, 2025) is None
    assert dataset not in _registry
    # Default loading must refuse the opt-in before opening any publisher CSV.
    original_open = Path.open
    def no_source_open(path, *args, **kwargs):
        if path.suffix == '.csv':
            pytest.fail('Default reader attempted to open a source-only CSV')
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', no_source_open)
    with pytest.raises(ContractError, match='Reader profile is required'):
        cfg.load_df(dataset, 2025)


def test_campus_comp4_preserves_scope_and_qualifies_only_two_rates():
    cfg = load_config()
    family = 'four_year_longitudinal_rate'
    dataset = 'campus_tapr_' + family
    table = source_table(cfg, family, 'campus')
    assert table['layout'] == {'label_record': 1, 'code_record': 2, 'first_data_record': 3,
                               'last_data_record': 9086, 'annotations': []}
    assert len(table['fields']) == 228 and len(table['dictionary_records']) == 224
    assert [(row['code'], row['field']) for row in table['fields'][:4]] == [
        ('CAMPUS', 'campus_number'), ('CAMPNAME', 'campus_name'),
        ('DISTRICT', 'district_number'), ('DISTNAME', 'district_name'),
    ]
    assert all(row['disposition'] == 'identity' for row in table['fields'][:4])
    records = cfg.header_records(dataset, edition='2025', reader_profile='source')
    by_code = {row['code']: row for row in records}
    ordinary, federal = by_code['CAGC4X24R'], by_code['CAGC424R']
    assert ordinary['label'] == federal['label']
    assert ordinary['field'] != federal['field']
    assert ordinary['dictionary_occurrences'][0]['publisher_context']['heading'] == '4-Year Longitudinal Rate (Gr 9-12)'
    assert federal['dictionary_occurrences'][0]['publisher_context']['heading'] == '4-Year Federal Graduation Rate Without Exclusions (Gr 9-12)'
    assert {row['code']: row['period'] for row in records if row['period'] != UNKNOWN} == {
        'CAGC4X24R': COMP4_RATE_PERIOD, 'CAGC424R': COMP4_RATE_PERIOD,
    }

    metadata = cfg.resolve_dataset(dataset, 2025, reader_profile='source').metadata
    assert metadata.period.to_dict() == UNKNOWN
    assert metadata.value_policy is None and metadata.estimation is None
    assert {name: metric.to_dict() for name, metric in metadata.metrics.items()} == {
        name: {'field': by_code['C' + district_code[1:]]['field'], 'period': COMP4_RATE_PERIOD, 'unit': 'percent'}
        for name, district_code in QUALIFIED_RATES[family].items()
    }
    references = {ref.reference_id: ref for ref in metadata.references}
    original = references['csv_headers']
    assert original.reviewed_sha256 == table['input_sha256']
    store = ProvenanceStore(ROOT / 'provenance')
    graph = validate_record_graph(store.read_record, [
        receipt for ref in metadata.references for receipt in ref.provenance_ids])
    raw, = (graph[receipt] for receipt in original.provenance_ids)
    assert raw['artifact']['sha256'] == table['input_sha256']
    assert ('sumlev', 'C') in map(tuple, raw['parameters']['form_controls'])
    assert ('dsname', 'COMP4') in map(tuple, raw['parameters']['form_controls'])
    for name, campus in (('garland_high', '057909002'), ('marathon', '022902001'),
                         ('garland_middle', '057909043')):
        witness = references[f'{name}_attendance_graduation_report']
        report, = (graph[receipt] for receipt in witness.provenance_ids)
        assert report['requested_url'] == witness.url
        assert f'ccyy=2025&id={campus}&lev=C' in report['requested_url']
        assert report['artifact']['sha256'] == witness.reviewed_sha256

    assert cfg.is_source_only(dataset, 2025) and cfg.column_schema(dataset, 2025) is None
    assert dataset not in _registry
    with pytest.raises(ContractError, match='Reader profile is required'):
        cfg.load_df(dataset, 2025)


@pytest.mark.parametrize('family,selector,width,occurrences,receipt,qualified', [
    ('college_career_military_readiness', 'GRAD1', 279, 396,
     '3d5a8dd95e12162523acd5d5353aa51ce3d0fa94e68f604041f8bdcd2fdc181e', {
         'ccmr_annual_graduates_all_students_rate': 'CA0GP24R',
         'ccmr_annual_graduates_economically_disadvantaged_rate': 'CE0GP24R',
     }),
    ('college_readiness_components', 'GRAD2', 125, 165,
     '974bc49fd2a56647ea7c915063744b11bf3c994666f1cc9507fa5076741bbb88', {
         'ccmr_annual_graduates_ap_ib_all_students_rate': 'CA0GY24R',
         'ccmr_annual_graduates_ap_ib_economically_disadvantaged_rate': 'CE0GY24R',
         'ccmr_annual_graduates_dual_credit_all_students_rate': 'CA0GUA24R',
         'ccmr_annual_graduates_dual_credit_economically_disadvantaged_rate': 'CE0GUA24R',
     }),
])
def test_campus_annual_graduate_sources_keep_scope_and_rate_only_bindings(
        family, selector, width, occurrences, receipt, qualified):
    cfg = load_config()
    dataset = 'campus_tapr_' + family
    table = source_table(cfg, family, 'campus')
    metadata = cfg.resolve_dataset(dataset, 2025, reader_profile='source').metadata
    assert metadata.version == '2025' and metadata.period.to_dict() == UNKNOWN
    assert metadata.value_policy is None and metadata.estimation is None
    assert metadata.field_year is None and metadata.provenance_ids == ()
    assert table['metric_period'] == UNKNOWN
    assert table['layout'] == {'label_record': 1, 'code_record': 2, 'first_data_record': 3,
                               'last_data_record': 9086, 'annotations': []}
    assert len(table['fields']) == width and len(table['dictionary_records']) == occurrences
    assert [row['ordinal'] for row in table['dictionary_records']] == list(range(1, occurrences + 1))
    assert [(row['code'], row['field']) for row in table['fields'][:4]] == [
        ('CAMPUS', 'campus_number'), ('CAMPNAME', 'campus_name'),
        ('DISTRICT', 'district_number'), ('DISTNAME', 'district_name'),
    ]
    assert all(row['disposition'] == 'identity' for row in table['fields'][:4])
    records = cfg.header_records(dataset, edition='2025', reader_profile='source')
    by_code = {row['code']: row for row in records}
    assert len(records) == len(by_code) == width
    assert {row['code']: row['period'] for row in records if row['period'] != UNKNOWN} == {
        code: CCMR_RATE_PERIOD for code in qualified.values()
    }
    assert {name: metric.to_dict() for name, metric in metadata.metrics.items()} == {
        name: {'field': by_code[code]['field'], 'period': CCMR_RATE_PERIOD, 'unit': 'percent'}
        for name, code in qualified.items()
    }
    assert len(by_code['CA0GP24D']['dictionary_occurrences']) == (12 if selector == 'GRAD1' else 5)
    district = {row['code']: row for row in source_table(cfg, family)['fields']}
    for row in table['fields'][4:]:
        peer = district['D' + row['code'][1:]]
        assert row['label'] == peer['label'].replace('District ', 'Campus ', 1)
        assert row['field'] == peer['field'].replace('district_', 'campus_', 1)

    references = {ref.reference_id: ref for ref in metadata.references}
    original = references['csv_headers']
    assert original.provenance_ids == (receipt,)
    store = ProvenanceStore(ROOT / 'provenance')
    graph = validate_record_graph(store.read_record, [
        identifier for ref in references.values() for identifier in ref.provenance_ids
    ])
    for ref in references.values():
        for identifier in ref.provenance_ids:
            record = graph[identifier]
            assert record['requested_url'] == ref.url
            assert record['artifact']['sha256'] == ref.reviewed_sha256
    raw = graph[receipt]
    assert raw['artifact']['sha256'] == table['input_sha256']
    assert ('sumlev', 'C') in map(tuple, raw['parameters']['form_controls'])
    assert ('dsname', selector) in map(tuple, raw['parameters']['form_controls'])
    dictionary, = references['dictionary'].provenance_ids
    assert {item['source_sha256'] for item in table['dictionary_records']} == {
        graph[dictionary]['artifact']['sha256']
    }
    for campus in ('057909002', '105906001', '227904001'):
        report = references[f'campus_{campus}_ccmr_report']
        assert report.url and f'ccyy=2025&id={campus}&lev=C' in report.url
        assert report.url.endswith('/ccmr.sas')

    assert cfg.is_source_only(dataset, 2025) and cfg.column_schema(dataset, 2025) is None
    assert dataset not in _registry
    with pytest.raises(ContractError, match='Reader profile is required'):
        cfg.load_df(dataset, 2025)


def test_literal_class_and_annual_graduate_contexts_do_not_become_other_populations():
    cfg = load_config()
    comp = cfg.header_records('district_tapr_four_year_longitudinal_rate', edition='2025', reader_profile='source')
    by_code = {row['code']: row for row in comp}
    ordinary, federal = by_code['DAGC4X24R'], by_code['DAGC424R']
    assert ordinary['label'] == federal['label'] == 'Longitudinal, 4-Year, Class of 2024, Graduates, All Students, Rate'
    assert ordinary['field'] != federal['field']
    assert ordinary['dictionary_occurrences'][0]['publisher_context']['heading'] == '4-Year Longitudinal Rate (Gr 9-12)'
    federal_heading = '4-Year Federal Graduation Rate Without Exclusions (Gr 9-12)'
    assert federal['dictionary_occurrences'][0]['publisher_context']['heading'] == federal_heading
    for row in comp:
        if row['disposition'] == 'identity':
            continue
        expected = sanitize_header(row['label']).replace('longitudinal_4_year_class_of_2024_',
                                                         'district_2024_4_year_longitudinal_', 1)
        if row['dictionary_occurrences'][0]['publisher_context']['heading'] == federal_heading:
            expected = expected.replace('district_2024_4_year_longitudinal_',
                                        'district_2024_' + sanitize_header(federal_heading) + '_', 1)
        assert row['field'] == expected
    ccmr = {row['code']: row for row in cfg.header_records('district_tapr_college_career_military_readiness',
                                                        edition='2025', reader_profile='source')}
    denominator = ccmr['DA0GP24D']
    assert len(denominator['dictionary_occurrences']) == 12
    assert denominator['label'] == 'District 2024 College, Career, & Military Ready Graduates: All Students Denominator'
    assert ccmr['DA0GP24R']['dictionary_occurrences'][0]['publisher_context']['heading'] == 'College, Career, and Military Ready Graduates (Student Achievement)'
    components = {row['code']: row for row in cfg.header_records('district_tapr_college_readiness_components',
                                                              edition='2025', reader_profile='source')}
    assert components['DA0GY24R']['label'] == 'District 2024 AP/IB Met Criteria in Any Subject Graduates: All Students Rate'
    assert components['DA0GUA24R']['label'] == 'District 2024 Dual Credit Graduates: 3 Hrs ELA or Math, or 9 Hrs Any Subject: All Students Rate'
    assert len(components['DA0GP24D']['dictionary_occurrences']) == 5
    for family in ('college_career_military_readiness', 'college_readiness_components'):
        assert all(row['field'] == sanitize_header(row['label']) for row in source_table(cfg, family)['fields']
                   if row['disposition'] == 'fact')
        metadata = cfg.resolve_dataset('district_tapr_' + family, 2025, reader_profile='source').metadata
        assert metadata.notes is not None
        assert 'Annual-graduate' in metadata.notes and 'Bonus' in metadata.notes and 'ERC' in metadata.notes


def test_state_student_profile_binds_corrected_race_labels_and_explicit_population_periods():
    cfg = load_config()
    dataset = 'state_tapr_student_profile'
    table = source_table(cfg, 'student_profile', 'state')
    metadata = cfg.resolve_dataset(dataset, 2025, exact=True, reader_profile='source').metadata
    fields = {row['code']: row for row in table['fields']}
    assert len(fields) == 228 and len(table['dictionary_records']) == 241
    assert table['metric_period'] == metadata.period.to_dict() == UNKNOWN
    assert len(metadata.metrics) == 80
    assert fields['SPNTINDC']['label'] == 'State 2025 Student Enrollment: American Indian Count'
    state_codes = {row['field']: code for code, row in fields.items()}
    for scope in ('district', 'campus'):
        local_dataset = f'{scope}_tapr_student_profile'
        local = cfg.resolve_dataset(local_dataset, 2025, exact=True, reader_profile='source').metadata
        local_codes = {row['field']: row['code'] for row in source_table(cfg, 'student_profile', scope)['fields']}
        for name, state_metric in metadata.metrics.items():
            local_metric = local.metrics[name]
            assert (local_metric.period, local_metric.unit) == (state_metric.period, state_metric.unit)
            assert local_codes[local_metric.field][1:] == state_codes[state_metric.field][1:]
    for name, code, unit, year in (
        ('student_membership_economically_disadvantaged_count', 'SPETECOC', 'count', 2025),
        ('student_membership_economically_disadvantaged_percent', 'SPETECOP', 'percent', 2025),
        ('student_enrollment_economically_disadvantaged_count', 'SPNTECOC', 'count', 2025),
        ('student_enrollment_economically_disadvantaged_percent', 'SPNTECOP', 'percent', 2025),
        ('student_membership_special_ed_count', 'SPETSPEC', 'count', 2025),
        ('student_enrollment_special_ed_percent', 'SPNTSPEP', 'percent', 2025),
        ('student_enrollment_asian_count', 'SPNTASIC', 'count', 2025),
        ('student_enrollment_american_indian_count', 'SPNTINDC', 'count', 2025),
        ('student_membership_mobility_all_students_percent', 'SPEMALLP', 'percent', 2024),
        ('student_membership_attrition_all_students_count', 'SPETATTC', 'count', 2024),
        ('student_membership_attrition_all_students_percent', 'SPETATTP', 'percent', 2024),
        ('daep_count', 'SPETDISC', 'count', 2024),
    ):
        metric = metadata.metrics[name]
        assert metric.field == fields[code]['field'] and metric.unit == unit
        assert metric.period.to_dict() == {'kind': 'school_year', 'start_year': year - 1, 'end_year': year}
    assert cfg.is_source_only(dataset, 2025)


def test_state_comp4_binds_only_the_witnessed_federal_rate():
    cfg = load_config()
    family = 'four_year_longitudinal_rate'
    dataset = 'state_tapr_' + family
    table = source_table(cfg, family, 'state')
    source = cfg.resolve_dataset(dataset, 2025, exact=True, reader_profile='source')
    fields = {row['code']: row['field'] for row in table['fields']}
    assert len(fields) == 182 and len(table['dictionary_records']) == 224
    assert table['layout']['first_data_record'] == table['layout']['last_data_record'] == 3
    assert table['metric_period'] == source.metadata.period.to_dict() == {'kind': 'unknown'}
    assert 'SAGC4X24R' not in fields
    assert fields['SAGC424R'] == 'state_longitudinal_4_year_class_of_2024_graduates_all_students_rate'
    assert {row['publisher_context']['heading'] for row in table['dictionary_records']
            if row['code'] == 'SAGC424R'} == {
        '4-Year Longitudinal Rate (Gr 9-12)', '4-Year Federal Graduation Rate Without Exclusions (Gr 9-12)',
    }
    assert {name: metric.to_dict() for name, metric in source.metadata.metrics.items()} == {
        'four_year_federal_graduation_rate_without_exclusions_all_students': {
            'field': fields['SAGC424R'], 'unit': 'percent', 'period': COMP4_RATE_PERIOD,
        },
    }
    store = ProvenanceStore(ROOT / 'provenance')
    for ref in source.metadata.references:
        receipt, = ref.provenance_ids
        raw = store.read_record(receipt)
        assert raw['artifact']['sha256'] == ref.reviewed_sha256
        if ref.reference_id == 'csv_headers':
            assert ref.reviewed_sha256 == table['input_sha256']
            assert ['dsname', 'COMP4'] in raw['parameters']['form_controls']
    assert cfg.is_source_only(dataset, 2025)


def test_state_overall_ccmr_is_a_separate_successful_publisher_selection():
    cfg = load_config()
    dataset = 'state_tapr_college_career_military_readiness'
    table = source_table(cfg, 'college_career_military_readiness', 'state')
    source = cfg.resolve_dataset(dataset, 2025, exact=True, reader_profile='source')
    fields = {row['code']: row['field'] for row in table['fields']}
    assert len(fields) == 33 and len(table['dictionary_records']) == 396
    assert table['layout']['first_data_record'] == table['layout']['last_data_record'] == 3
    assert table['metric_period'] == source.metadata.period.to_dict() == CCMR_RATE_PERIOD
    assert {name: definition.field for name, definition in source.metadata.metrics.items()} == {
        'ccmr_annual_graduates_all_students_rate': fields['SA0GP24R'],
        'ccmr_annual_graduates_economically_disadvantaged_rate': fields['SE0GP24R'],
    }
    raw_ref, = [ref for ref in source.metadata.references if ref.reference_id == 'csv_headers']
    receipt, = raw_ref.provenance_ids
    raw = ProvenanceStore(ROOT / 'provenance').read_record(receipt)
    assert raw['artifact']['sha256'] == table['input_sha256']
    assert [pair for pair in raw['parameters']['form_controls'] if pair[0] == 'key'] == [['key', '0GP24']]
    assert cfg.is_source_only(dataset, 2025)


def test_state_graduate_components_are_one_independent_source_observation():
    cfg = load_config()
    family = 'college_readiness_components'
    dataset = 'state_tapr_' + family
    table = source_table(cfg, family, 'state')
    source = cfg.resolve_dataset(dataset, 2025, exact=True, reader_profile='source')
    metadata = source.metadata
    fields = {row['code']: row for row in table['fields']}
    assert len(fields) == 121 and len(table['dictionary_records']) == 165
    assert table['layout']['first_data_record'] == table['layout']['last_data_record'] == 3
    assert all(row['disposition'] == 'fact' and row['field'] == sanitize_header(row['label'])
               for row in fields.values())
    assert metadata.period.to_dict() == table['metric_period'] == CCMR_RATE_PERIOD
    assert metadata.value_policy is None and metadata.estimation is None
    assert len(metadata.metrics) == 22
    for name, code, unit in (
        ('economically_disadvantaged_denominator', 'SE0GP24D', 'count'),
        ('dual_credit_economically_disadvantaged_numerator', 'SE0GUA24N', 'count'),
        ('onramps_economically_disadvantaged_rate', 'SE0GZ24R', 'percent'),
        ('dual_credit_or_onramps_all_students_rate', 'SADGG24R', 'percent'),
    ):
        metric = metadata.metrics['ccmr_annual_graduates_' + name]
        assert metric.field == fields[code]['field'] and metric.unit == unit
    request, = cfg.tapr_source_requests(dataset, 2025)
    assert request.key_field is None
    store = ProvenanceStore(ROOT / 'provenance')
    references = {ref.reference_id: ref for ref in metadata.references}
    graph = validate_record_graph(store.read_record, [
        identifier for ref in references.values() for identifier in ref.provenance_ids
    ])
    original, = (graph[identifier] for identifier in references['csv_headers'].provenance_ids)
    assert original['artifact']['sha256'] == table['input_sha256']
    assert ['sumlev', 'S'] in original['parameters']['form_controls']
    assert ['dsname', 'GRAD2'] in original['parameters']['form_controls']
    assert 'ccyy=2025&id=S&lev=S' in (references['state_ccmr_report'].url or '')
    assert cfg.is_source_only(dataset, 2025) and dataset not in _registry
    with pytest.raises(ContractError, match='Reader profile is required'):
        cfg.load_df(dataset, 2025)


@pytest.mark.parametrize('family,width,occurrences,raw_sha,receipt', SOURCES)
def test_ordinary_native_preparation_preserves_every_raw_field_and_original_receipt(tmp_path, family, width, occurrences, raw_sha, receipt):
    dataset = 'district_tapr_' + family
    mapping = deepcopy(source_table(load_config(), family))
    row = ['-3'] * width
    by_code = {field['code']: field for field in mapping['fields']}
    row[by_code['DISTRICT']['position'] - 1] = '001902'
    row[by_code['DISTNAME']['position'] - 1] = 'Literal district'
    tokens = ['', '0', '-1', '-2', '<2,790', '9007199254740993.0', '0012', 'N/A', '.']
    facts = [field for field in mapping['fields'] if field['disposition'] == 'fact']
    for field, token in zip(facts, tokens, strict=False):
        row[field['position'] - 1] = token
    source = tmp_path / 'input.csv'
    with source.open('w', newline='') as stream:
        csv.writer(stream).writerows([[field['label'] for field in mapping['fields']],
                                     [field['code'] for field in mapping['fields']], row])
    mapping['input_sha256'] = sha256(source.read_bytes()).hexdigest()
    mapping['layout']['last_data_record'] = 3
    schema = tmp_path / 'schema.json'
    schema.write_text(canonical_json({'schema_version': 2, 'mapping_version': 1, 'datasets': [
        {'dataset': dataset, 'edition': '2025', 'source_only': True, 'tables': [mapping]}]}) + '\n')
    original_store = ProvenanceStore(tmp_path / 'original')
    # The original observation is not relabelled as the later canonical family.
    original_id = original_store.record_acquisition(source, ResolvedDataset('reference:original_selector',
        'reference', 2025, 2025, str(source), DatasetMetadata(version='2025')))
    cfg = Config.from_dict({'data_sources': {dataset: {2025: {'path': str(source),
        'metadata': {'version': '2025', 'period': UNKNOWN, 'references': [
            {'reference_id': 'csv_headers', 'role': 'source_notes', 'path': source.name,
             'status': 'available', 'reviewed_sha256': mapping['input_sha256'], 'provenance_ids': [original_id]},
            {'reference_id': 'columns', 'role': 'schema', 'path': schema.name,
             'status': 'available', 'reviewed_sha256': sha256(schema.read_bytes()).hexdigest()}]},
        'reader': {'profiles': {'source': {'column_schema': schema.name,
            'tapr_source': {'scope': 'district', 'tables': {family: str(source)}}}}}}}}})
    cfg.base_dir = tmp_path
    output = tmp_path / 'prepared'
    result = prepare_profiles(cfg, edition='2025', family=family, scopes=['district'], input_dir=tmp_path,
                              output_dir=output, reference_store=original_store)
    prepared = result['scopes']['district']
    assert prepared['rows'] == 1 and prepared['fields'] == width and prepared['qualified_metrics'] == {}
    assert pq.read_table(output / 'district.parquet').to_pylist() == [
        dict(zip([field['field'] for field in mapping['fields']], row, strict=True))]
    store = ProvenanceStore(output / 'provenance')
    closure = store.verify_record_closure([prepared['processing_record_id']])
    assert closure[original_id] == original_store.read_record(original_id)
    assert closure[original_id]['dataset'] == 'reference:original_selector'
