# PEIMS student reports

The normal release includes PEIMS enrollment by ethnicity for 2018–19 through
2025–26 and Student Programs and Special Populations for 2014–15 through
2025–26. The Programs reports include the published total enrollment for each
year. Both families have independent state, district and campus scopes. Each scope has its own
exact source acquisition, publisher header crosswalk, and native Parquet leaf.
These are October PEIMS Enrollment observations. TPRS Membership is a separate
population.

| Dataset key | Publisher release | State rows | District rows | Campus rows |
| --- | --- | ---: | ---: | ---: |
| `peims_student_enrollment_by_ethnicity` | [Student Enrollment Reports, ethnicity grouping](https://rptsvr1.tea.texas.gov/adhocrpt/adste.html), March 6, 2026 | 7 | 6,873 | 48,971 |
| `peims_student_programs_and_special_populations` | [Student Program and Special Populations Reports](https://rptsvr1.tea.texas.gov/adhocrpt/adspr.html), March 13, 2026 | 1 | 1,202 | 9,113 |

The [PEIMS Standard Reports listing](https://tea.texas.gov/data-reports/student-data/standard-reports/peims-standard-reports)
gives the most recent publication dates and leaves finality unspecified. The
historical extracts retain their acquisition timestamps and exact edition.
The program reports for 2022–23 and 2023–24 label the emergent bilingual count
`EMERGENT BILINGUAL/ENGLISH LEARNER`. That literal heading remains visible in
the crosswalk for each year. The population and
masking documents are in `Config.reader_references` and in the built catalog.
The checked-in `source` profile lists exact scope receipt IDs. Each receipt
preserves its request method, controls, filename, and download time. A replay
receipt links to the earlier observation when available.

The ethnicity report contains one row per published ethnicity and geography.
Use `total_enrollment_count` from the Programs report for the same school year
and reporting geography for a direct total. Compare the reported populations
before deriving shares. The qualified ethnicity series starts in 2018–19.
For 2018–19 through 2021–22 the enrollment profiles link the independent
TEA annual report, whose Table 1 gives the direct Texas total. The four
historical statewide ethnicity CSVs have seven observed categories. The
matching district and campus CSVs retain their original FERPA range tokens
and exact headers, including the changed column order in 2019–20.
One Austin ISD and one A+ Academy Elementary report per year checked 49
individual cells. The 28 direct Texas ethnicity counts separately matched
the annual reports. Earlier statewide ethnicity CSVs remain outside the
qualified ethnicity series.
Program counts can overlap. The native leaves retain literal six-digit district
and nine-digit campus IDs, including leading zeros. Count fields carry their
publisher token, normalized value, status, and source record locator. The
per-report policy preserves true zero and tokens such as `<2,790` and `-999`.
Suppression produces a null value with status `suppressed`.

## Normal release and lazy access

The [v0.0.153 normal parent](source-integration-status.md) attaches ethnicity
enrollment for 2018–19 through 2025–26 and programs for 2022–23 through
2025–26, statewide by district and campus with separate direct Texas
observations. The older ethnicity source remains independently pinned to its
v0.0.143 published manifest. Its reviewed native gate replays all 217,122 rows
against the retained CSVs, 49 local HTML category cells and 28 annual-report
Table 1 controls. The composed parent passed eight-year access and export
acceptance; source publication and application activation remain separate.
The [v0.0.184 Programs backfill](data-releases.md#prior-normal-data-release-00184)
adds 2014–15 through 2021–22 at Texas, district and campus scope.

Use the same catalog-bound namespace and observation/series planner as other
attached sources. This opens selected artifacts lazily; it does not put another
copy of all observations in each entity's metadata.

```python
programs = district.peims_student_programs_and_special_populations
programs.variables(r"special_education|total_enrollment")
programs.years("special_education_program_count")
selected = programs.at(26).select(
    "total_enrollment_count", "special_education_program_count",
)
frame = selected.to_df()  # Includes publisher tokens, statuses and provenance.

trend = release.series(
    "peims_student_programs_and_special_populations",
    "total_enrollment_count", "special_education_program_count",
    scope="district", years=[23, 24, 25, 26], ids=[101902],
)
trend.to_excel("district-programs.xlsx")  # Includes the provenance worksheet.
# Obtain the matching published Texas observations separately; do not sum masks.
texas = release.series(
    "peims_student_programs_and_special_populations",
    "total_enrollment_count", "special_education_program_count",
    scope="state", years=[23, 24, 25, 26],
)

# Ethnicity enrollment spans eight years; keep the ethnicity row dimension.
ethnicity = district.peims_student_enrollment_by_ethnicity
ethnicity.years("enrollment_by_ethnicity_count")  # 2019 through 2026
ethnicity_trend = release.series(
    "peims_student_enrollment_by_ethnicity", "enrollment_by_ethnicity_count",
    scope="district", years=list(range(2019, 2027)), ids=[101902],
)
```

`district` and `release` above must refer to that same explicitly selected parent.
No year means the latest eligible measurement year for the selected source and
scope. An unavailable explicit year fails with available choices. Ethnicity has
multiple rows: select/filter the source's ethnicity dimension before scalar access.
Older individual campus reports may omit a total, and the selected A+ Academy
reports list five categories rather than seven; absent categories are not zeros.
The native ethnicity tables contain only category rows. The earlier annual
reports provide an independent Texas total for 2018–19 through 2021–22. The
matching Programs edition supplies the published denominator. Keep missing
categories and masked counts distinct. The annual-report
controls preserve the literal CSV category labels, including truncated labels,
through an explicit reviewed label map; the source rows remain unchanged.
All source dates, masks and denominator limits
remain attached to the selected edition. See [multi-year exports](enrichment.md#observations-across-school-years)
for CSV sidecars, per-year metadata and original-header limitations.

## Build and read a candidate

Materialization is offline. `TEADATA_PROVENANCE_DIR` must contain the Config's
complete acquisition closure and exact source bytes. The output must be a new
directory. This workflow leaves the packaged source-only discovery profiles
available and builds a separate bundle for explicit catalog reads.

```sh
PEIMS_CONFIG=teadata/teadata_sources.yaml
uv run --locked --offline python -m teadata.scripts.refresh_peims \
  --store "$TEADATA_PROVENANCE_DIR" \
  --config "$PEIMS_CONFIG" \
  --config-sha256 "$(shasum -a 256 "$PEIMS_CONFIG" | cut -d ' ' -f1)" \
  --source peims_student_enrollment_by_ethnicity 2026 \
  --source peims_student_programs_and_special_populations 2026 \
  --output "$PEIMS_CANDIDATE_DIR"
```

```python
from teadata.dataset_metadata import EditionKey
from teadata.release import DataRelease

release = DataRelease("path/to/candidate/release.json", offline=True)
dataset = "peims_student_programs_and_special_populations"
entry, = (row for row in release.catalog.editions(dataset=dataset)
          if row["edition"] == "2026" and row["scope"] == "state")
edition = EditionKey(entry["dataset"], entry["edition"], entry["revision_sha256"],
                     entry["scope"], entry["table"], entry["grain"])
selection, = release.catalog.resolve_artifacts([(edition, "gifted_and_talented_program_count")])
table = release.analytical_dataset(selection["artifact"].identity).to_table(
    columns=list(selection["columns"]))
acquisitions = release.catalog.acquisitions(dataset, edition=edition)
```

The reader verifies the entire bounded source file and its reviewed preamble,
header, footer, edition, scope and row keys. Arrow reads a bounded CSV body and
converts each count column in native code. Only distinct special tokens require
Python policy interpretation. Parquet row groups are limited to 4,096 rows and
8 MiB of Arrow data. Each original is limited to 8 MiB and 60,000 physical
records. The producer checks each written row group against its projection.

## Publisher comparisons

The six public files were downloaded again on November 4, 2026 and matched the
earlier reviewed bytes. Independent CSV decoding matched all 66,167 rows and
797,799 original cells, including 48,465 suppressed count values. Independent
checks of seven TEA HTML report selections matched 78 values across both
families. Three examples establish the exact population, a leading-zero key,
and the difference between a true zero and suppression.

| Publisher witness | 2025–26 PEIMS observation |
| --- | --- |
| [Austin ISD ethnicity report](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/provenance/records/03288b78e7ef6ed8faf33cdc710669d07e05611467ad17bc6b5f09ab54809293.json) | Asian 3,446 and American Indian or Alaska Native 123 |
| [Del Valle ISD program report](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/provenance/records/d57f7ea3daa2d3df48a9acdbc1200e10857acbb525feeeab51eeafca234a70c7.json) and [Texas program report](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/provenance/records/8678c92b4c16e804a20d2a26d4dbd5d9a7ec78204186148540a6d343be9243fc.json) | G/T 557 of 11,811 Enrollment in Del Valle and 489,027 of 5,467,642 Enrollment statewide |
| [A+ Academy EL ethnicity report](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/provenance/records/ec75b056b4c3538f0ed415427e3d71bd0d29ff337f582efebf6d3cc0a79ad07c.json) and [program report](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/provenance/records/1007442d96b05eb9839f36a7b23fcb7b4bfa055c27a5eebaddf76efe2db0bcf3.json) | Campus `057829001`, district `057829`, Asian count `<10`, and an observed military-connected count of zero |

The 18 historical leaves cover 197,674 rows across the two families and
three scopes. The offline qualification gate compares their typed and raw
cells with the retained bulk files and checks 189 published counts against
18 separately selected Texas, Austin ISD and A+ Academy EL reports. Historical
campus ethnicity reports omit the overall count. Use the program report for
that count and retain suppressed categories without summing them.

Use the historical manifest pinned in
[`native_peims_historical.json`](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/teadata/reference_cases/native_peims_historical.json)
with the [native release gate](data-releases.md#qualifying-reviewed-native-bundles).
The manifest's adjacent `provenance` directory supplies raw parity evidence.
The separate source store passed with `--source-store` supplies the individual
publisher reports.

## Teacher FTE and course enrollment source review

TEA's [standard report listing](https://tea.texas.gov/data-reports/student-data/standard-reports/peims-standard-reports)
records March 16, 2026 for the latest edition. The 2025–26 report footer also
records the July 20 addition of Engineering courses. The September 16
[report criteria](https://rptsvr1.tea.texas.gov/adhocrpt/Standard_Reports/About/About_TeacherFTE_Enroll.html)
document a separate September recreation of the 2012–13 through 2025–26
reports to eliminate duplicate student counts associated with assistant or
support teachers. Pin the dated acquisition when comparing extracts from
before and after that revision. TEA does not specify a finality status here.

Each statewide edition has one observation per published course code, with
the subject and intended grade range attached. The student count measures
course membership at the PEIMS reporting date. Course membership differs
from full-year completion and does not measure eligibility or exam taking.
A student can appear in multiple courses. Teacher FTE includes charter partner
teachers starting in 2023–24, so comparisons with earlier years need that
definition change. The publisher uses `-999` in CSV and `N/A` in HTML for
masked cells, including some larger values masked to prevent imputation.

The November 4, 2026 acquisition retains the
[selector](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/provenance/records/67a39bd274e492426111703a32278ad84a63cb5db037963779e18d5147da80a1.json)
and [criteria](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/provenance/records/3f0a9a11c39e00dbada1e7017aba382afe7b859bd142a00c0d3b2125752f6b10.json)
with the exact request controls, hashes and retrieval times. The following
offline comparison requires the archived objects under the provenance store's
`objects/` directory. To replay from another checkout, use the archive or
reissue each receipt's recorded form request and verify the returned byte hash
and size before reusing the receipt. Changed bytes need a new acquisition
record. The command compares 5,658 statewide rows and 28,290 measure cells,
including 306 masked cells, across two presentations from TEA. It also checks
the reviewed masking, grade and revision notes in each edition's footer.

```sh
uv run --locked --offline python -m teadata.scripts.verify_peims_courses --store provenance \
  --pair 2023 4619f15fd40e8a6ae875d9a1c548542a46a7a2f550152f825b5861b22b273164 0b982beddda26f2d4515264bca782d4bff3c408ed246c6cfbff8c7fb894c189e \
  --pair 2024 0f4645a4f6919b48ed9653ad6ae8fa07abb500cb74891edc0fe45faa49b0f683 1ff4dbd6bcd81695d36dbb129b35d83b19571f4f22d7c1952af53633c9f21e1a \
  --pair 2025 dbe04d144f99c9d54f6f98b01b89a85b2b04f2ac46c9d58b5621d2d9f6ad3a2c 6e3333bc9663abf5d33685838a6ecc77207c1b7159c399b67ca2af60250e3669 \
  --pair 2026 b83eb582021312eaf322d97e0ea081085258d9f89e26e11cbdd9c2efa8b82cc1 cea5fd8baa3c740914856de275dc29a33508b3dafbcf51d9bf4b7370b84cc99c
```

An [individual campus extract](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/provenance/records/50bdbb47f990375b35b64c5fa2e92c92edff30d4c267a5388b814854a78c97b6.json)
returned 59 course rows for A+ Academy Elementary (`057829001`) in 2023–24.
The [selection receipt](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/provenance/records/a5d05dd3d90060f054d41962f18d8df08e73ff37ee0f1477469102597256632e.json)
records how TEA resolved that campus number.

### 2012–13 through 2017–18 archive

The early source contracts retain direct Texas and statewide district
editions. Their CSV footers print `-9999999`, while the course enrollment
cells use `-999` and the matching direct Texas HTML displays `N/A`.
The parser preserves the literal source token and physical row. The
2012–13 grade label `PRE-KINDERGARTEN/KINDERGARTEN` is preserved as printed.

In the 2015–16 district extract, nine teacher FTE cells contain `ERROR`.
All nine values also appear in the individual TEA district reports. The
numeric field is null, the status is `invalid`, and the raw field retains
`ERROR`. The exception is bound to the exact district extract and physical
row positions. Suppressed course enrollment and observed zero remain
distinct. Release 0.0.178 opens all 14 years at Texas and district scopes.
The early archive contains 1,164,360 published rows, and independent named
reports reproduce 52,335 measure cells. Campus course affiliation remains
under review.

### Build and verify a course candidate

The 2018–19 through 2021–22 archive registers publisher source layouts for
Texas, districts and campuses. The exact reviewed Texas and district child
contains eight editions and 811,419 source rows. It retains 201,796 masked
course enrollment cells. Independent Texas, Hays CISD and A+ Academy HTML
reports reproduced 38,015 measure cells. Earlier editions remain outside
this child. The corresponding historical campus files retain literal source
district IDs and remain on hold for campus-level interpretation.

To recheck a retained historical child, run `scripts/check --native-release`
with its manifest, the exact pin
`dd77af2bda817efb97341685afc2683b0c1fd0ea17ebd1f1d5dffb06f1de9866`, and
`--source-store` pointing at the original publisher witnesses. The same
check accepts the separately reviewed 2022–23 through 2025–26 Texas and
district child, which contains eight editions and 820,454 source rows,
pinned to
`8f0448c7f85db9b8afc0897951e2850d35c8a5cdd31abeed7c323bd348a5507f`.
The [current release inventory](source-integration-status.md) identifies
which data are available through the normal library selection.

The source profile admits separate state, district and campus leaves. It preserves the
publisher course code, leading-zero district number, raw measure tokens and
physical source row. Head counts and course membership use integers, and FTE
uses fixed-precision decimals. The reviewed `-999` course-membership token has
a null value and `suppressed` status. Recorded zeros remain observed.
TEA defines the measures in its criteria page. The crosswalk's native storage
types reflect the reviewed CSV tokens because TEA does not publish formal
types for this export.

| School year | State course rows | District course rows | District IDs | Campus course rows |
| --- | ---: | ---: | ---: | ---: |
| 2022–23 | 1,386 | [200,743](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/provenance/records/ee41014dd9408af8f32371848f14138583af7ced5c8bf48ee7e896e1c5e0f1ff.json) | 1,211 | [504,825](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/provenance/records/c07f85fa1df8bd2ef952d76e288f00a143f40325685f4cc41e6a06cf6582ab1e.json) |
| 2023–24 | 1,397 | [201,999](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/provenance/records/93c96e9c71b2201e09ba1abde6b0c8f3fb1da2c4befa71d662c1766ff2dda0d2.json) | 1,209 | [511,268](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/provenance/records/ae2d4079fcd7647b1645c63848c87cb9a4278877ee896ebfb8e43795c5fbf086.json) |
| 2024–25 | 1,422 | [204,303](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/provenance/records/7963ec85cdfdce4e02849ec53520caed1df31588fd3c0c2b26161cc061c5773c.json) | 1,207 | [519,697](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/provenance/records/0ca396d94c1bf6bb871a6bea4c31e73da726af62246ffd2b8acb9c68702b59af.json) |
| 2025–26 | 1,453 | [207,751](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/provenance/records/c54740974d39fdbc3c461120aba68db87b3af07fa3615eb91c868bd2d1c0ae81.json) | 1,203 | [533,161](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/provenance/records/b167d12d5376336b863e7553b604247e184f6df389d85f24f64114089e418293.json) |

`TEADATA_PROVENANCE_DIR` must contain the selected acquisition and reference
closures. Build into a new directory and pin its manifest before verification.

```sh
PEIMS_CONFIG=teadata/teadata_sources.yaml
uv run --locked --offline python -m teadata.scripts.refresh_peims_courses \
  --store "$TEADATA_PROVENANCE_DIR" \
  --config "$PEIMS_CONFIG" \
  --config-sha256 "$(shasum -a 256 "$PEIMS_CONFIG" | cut -d ' ' -f1)" \
  --edition 2023 state --edition 2023 district --edition 2024 state --edition 2024 district \
  --edition 2025 state --edition 2025 district --edition 2026 state --edition 2026 district \
  --output "$PEIMS_CANDIDATE_DIR"

scripts/check --course-controls --native-release "$PEIMS_CANDIDATE_DIR/release.json" \
  --native-pin "$PEIMS_MANIFEST_SHA256" --source-store "$TEADATA_PROVENANCE_DIR"
```

The course check independently decodes the retained CSV and compares all raw
fields, physical row locators, typed measures and statuses with the candidate.
It also compares the four state leaves with separately requested TEA HTML
reports and checks individual district reports for Hays CISD across all four
district years and A+ Academy in 2025–26. The [publisher witness inventory](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/teadata/reference_cases/native_peims_courses.json)
identifies the exact HTML receipts. District publisher agreement is scoped to
those selections. These checks support explicit catalog reads from the
unpublished candidate. Dataset activation and release publication are separate.

### Bounded course preview and export

`teadata.peims_course_index.build_course_index(release, path)` compiles a
SQLite projection from the district and direct Texas course enrollment releases
already available to `release`. It reads and verifies the pinned source leaves
during preparation. Store the checksum of the completed SQLite file alongside
the selected release manifest pin.

`select_course_enrollment(release, path, expected_sha256=..., scope="district",
years=[2026], course="03100500", districts=["227901"])` reads one course across
up to two years and 40 districts. `scope="state"` reads the publisher's direct
Texas observation and takes no district IDs. The same result supplies rows for
preview and supports `to_csv_bundle()` and `to_excel()`. These use the standard
series provenance scheme and retain source row order, leading zeroes, suppressed
tokens and observed zeroes. Absent publisher rows remain absent. The read and
the two exports do not load Arrow.

Treat the index as a derived immutable artifact. Use an application-owned,
versioned directory and a new file for each build. The reader checks the exact
file digest, the format and the release identity. On systems that support
discard-behind advice, the checksum scan asks the operating system to release
pages it has already read. The ordinary release and its publisher receipts
remain the research evidence for the data.

### Campus source rows and geography hold

To include the campus source rows, add `--edition 2023 campus`,
`--edition 2024 campus`, `--edition 2025 campus` and `--edition 2026 campus`
to the build.
The campus grain is school year, `source_district_number`,
`campus_number` and `course_code`. The district field preserves the value
printed in TEA's bulk CSV. Campus ownership and the administrative meaning
of that field require separate evidence. A campus may appear under more
than one source district. Keep those facts separate when analyzing them.
The district scope can include education service centers. The campus CSV
can include units labelled district administration or shared service
arrangement. Preserve those rows as source observations when joining to
instructional campus entities.

Five separately selected TEA HTML reports reproduce the course values of
two distinct bulk district groups while printing the same district heading
over both. In 2022–23, TEA's [Kyle Elementary HTML](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/provenance/records/ed32e23d00ddf4737b5b48bb62f4f7ace2ce7752a75dc3693adb4f71a84fa4ed.json)
shows McAllen ISD over both the 42-row Hays CISD group and the one-row
McAllen ISD group. The [campus selector receipt](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/provenance/records/2010d278de7ae385d1d8566f197ca1df51b5ae6344c35613d458c9cb77616277.json)
binds that report to Kyle Elementary. DeKalb Elementary's 2025–26 bulk CSV contains two
`SE000001` records. One has suppressed enrollment and the other has an
observed zero. TEA's [monitoring report](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/provenance/records/03192c1d0591443eeace54456d8162f0f589f1562630cb533a0743d197f3d4e3.json)
identifies a fiscal agent for 2023–24, and its [staff assignment rules](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/provenance/records/0cd44065979f6b8dd860402840ce9ca545d3170a8aecf508edd0c1940a559d84.json)
anticipate assignments across districts. These references provide context
for the rows while the report's repeated heading remains unresolved.

`--course-controls` checks the complete campus leaf against the retained
bulk CSV, including the source district and campus IDs, raw tokens and
physical locators.
It also matches the detailed values in the selected HTML blocks and reports
heading conflicts separately. A candidate containing campus rows returns
`HOLD_PEIMS_CAMPUS_GEOGRAPHY` and exits with status 2 after successful raw
parity. Use these opt-in leaves as source observations. Campus totals,
canonical affiliations and dataset activation remain outside the verified
contract. Preserve earlier manifest bytes and use the corresponding
checkout when replaying a candidate tied to an earlier crosswalk revision.

The [publisher witness inventory](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/teadata/reference_cases/native_peims_courses.json)
also pins nine separately requested Selected Districtwide Campus Totals
CSVs. Across the four school years, these reports reproduced 3,602 rows
and 46,826 shared cells from their complete statewide district slices,
including off-prefix campus IDs. The report's request, attachment name and
preamble independently identify the selected district. The verifier reports
these CSV comparisons separately from the HTML measure comparisons.
This establishes the district selection used by TEA for the checked slices.
The submitting organization, campus affiliation and valid aggregation rules
still require separate evidence.

## PEIMS College Credit

The source profile registers five school years, 2021–22 through 2025–26, for
Texas, education service center regions and reporting districts, including
reporting charters. TEA does not offer a campus report in this family. The
offline producer builds a native source bundle. Normal data release 0.0.157
attaches the exact qualified 15-table family alongside every prior native source.
Use the [explicit pinned normal-release selection](data-releases.md#normal-release-00157-select-the-data-explicitly)
to access it through the normal engine and DSL. Installing software alone does
not select that release; data release 155 and the unconfigured source fixture do
not contain this attachment. The reusable offline `native_college_credit` gate
compares every CSV row and five independently requested Texas HTML reports.
Source qualification, normal composition, publication and app adoption remain
separate claims.

The [TEA College Credit criteria](https://rptsvr1.tea.texas.gov/adhocrpt/Standard_Reports/About/abt_cte_college_credit_reports.html)
describe public school course completion reported in the summer PEIMS
submission. Each geography has service-code rows and a published Total row.
A student earning credit in multiple courses can appear multiple times in
that Total. Use it as a publisher-reported total of course-level counts.
It is unsuitable as a count of unique students, a participation rate, or an
annual-graduate readiness measure. Texas totals come from the Texas report.

| School years | CTE group | Field prefix |
| --- | --- | --- |
| 2021–22 | Explorers, Concentrators and Completers | `cte_excluding_participants_` |
| 2022–23 to 2024–25 | All four CTE program groups | `cte_all_program_groups_` |
| 2025–26 | Participants, Concentrators and Completers | `cte_excluding_explorers_` |

The all-student fields include the reported CTE group. They use the same names
across editions. This is a source mapping, and longitudinal comparisons still
require review of submission rules and eligibility. The 2025–26 TEDS reporting
changes warrant care when interpreting changes in course credit. The reports
do not independently identify the affected OnRamps records.

The qualified tables retain zero, masked tokens, decimal precision, the literal
publisher columns and the physical CSV record number. Use the data frame,
CSV or Excel export with `restore_original_headers=True` for the publisher
column names and tokens. The output is a table projection without the report
preamble, footer or blank separator rows. The empty publisher header is
retained, and a field subset retains Service and Service Description so course
and Total rows stay distinguishable.

With the pinned normal release selected, use the same lazy dataset namespace
as other sources. Discovery reads metadata rather
than observations; selecting a field does not copy it into the entity's meta.
Multi-row scalar access requires an explicit course or Total filter:

```python
district.peims_college_credit.variables()
district.peims_college_credit.years("college_credit_hours")
totals = district.peims_college_credit.at("2025-26").select(
    "students_earning_college_credit_count", "college_credit_hours"
).query("college_credit_service_key == @service", params={"service": "Total"}, record=True)
frame = totals.to_df(restore_original_headers=True)
totals.to_excel("college-credit.xlsx", restore_original_headers=True)

series = release.series(
    "peims_college_credit", "college_credit_hours", scope="district",
    years=[22, 23, 24, 25, 26], ids=[1902, "'057829"],
)
# Service rows remain separate in the structured multi-year result.
table = series.to_arrow()
provenance = series.provenance()
```

The latest admitted measurement year is the default. Explicit unavailable years,
campus scope or a CTE population absent in a requested year raise helpful errors;
they do not substitute another population/year. All-student fields are selectable
across these years, but cross-year comparability remains unassessed. Keep source
download dates, measurement periods and release identities with exported values.
The original raw acquisition receipts have an unknown period; the qualified
edition metadata and publisher report headings establish the school year. Those
original receipts are preserved rather than retroactively rewritten.
DataFrames carry `attrs["teadata_provenance"]`; Excel has a canonical Provenance
worksheet. CSV needs a separate JSON sidecar containing the same descriptor.
Existing series SQL exports retain raw/status columns and pinned import receipts;
store Decimal columns as exact text or a compatible exact numeric type.

The [reviewed publisher cases](https://github.com/adpena/teadata/blob/6022993a701333cf5ddeda67a8c70705d4db77f8/teadata/reference_cases/native_college_credit.json)
include direct Texas totals, leading-zero ISD and charter IDs, observed zero,
partially suppressed rows and historical HIGH POINT ACADEMY (220819) observations.
That ID appears in the 2021–22/2022–23 source reports but is absent from the
specific release 155 current district roster. No closure explanation is inferred;
source rows remain accessible without a join to today's entity list. Texas 2025–26
reports 711,356 course-level student counts and 2,905,389 credit hours. These are
not counts of distinct people. The qualifier never reconstructs suppressed
values or creates a Texas total by summing district/ESC reports.

The normal-parent publisher golden test is opt-in with both
`TEADATA_NORMAL_SOURCE_GOLDEN_MANIFEST` and
`TEADATA_NORMAL_SOURCE_GOLDEN_SHA256`. It exercises the unchanged attachment
through entity dot access, DSL cohorts, multi-year selection and DataFrame,
CSV, Excel and SQL exports. The standalone full source gate separately requires
`TEADATA_COLLEGE_CREDIT_MANIFEST` and
`TEADATA_COLLEGE_CREDIT_WITNESS_STORE`; processing evidence comes from the
child's adjacent provenance store and all five HTML witness closures from that
supplied retained publisher store. Neither a successful import nor metadata
registration confers semantic qualification or publication approval.

Before attaching the unchanged child to a normal release, the release preparer
must retain all five independent HTML closures in the child's adjacent
`provenance` store. Normal verification and receipt reuse deliberately open that
adjacent store; a standalone qualifier supplied with a separate witness store
does not prove this handoff. Use the existing immutable closure copy API against
the owned publication staging directory, preserving the child manifest and
Parquet bytes:

```python
from teadata.native_college_credit import reviewed_college_credit
from teadata.provenance import ProvenanceStore

review = reviewed_college_credit(child.manifest_sha256)
assert review is not None  # Explicitly refuse an unreviewed child.
adjacent = ProvenanceStore(child.path.parent / "provenance")
publisher = ProvenanceStore(retained_publisher_store)
for witness in review["publisher_witnesses"]:
    adjacent.copy_record_from(publisher, witness["receipt"])
```

This copies verified source records/objects, not another data projection, and
does not rewrite original acquisitions. The opt-in normal test checks the actual
parent opener and every witness closure. When both test input pairs are supplied,
the full raw/HTML replay uses that normal parent route once instead of repeating
the standalone replay.

```sh
PEIMS_CONFIG=teadata/teadata_sources.yaml
uv run --locked --offline python -m teadata.scripts.refresh_peims_college_credit \
  --store "$TEADATA_PROVENANCE_DIR" \
  --config "$PEIMS_CONFIG" \
  --config-sha256 "$(shasum -a 256 "$PEIMS_CONFIG" | cut -d ' ' -f1)" \
  --edition 2026 state --edition 2026 district \
  --output "$PEIMS_CANDIDATE_DIR"
```

The store must already contain the reviewed acquisition and reference
receipts and their original bytes. Choose each desired year and scope with a
separate `--edition`. Earlier layouts and the unresolved HTML/CSV token
differences from 2018–19 through 2020–21 are outside this producer's contract.
