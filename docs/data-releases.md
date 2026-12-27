# Dataset contracts and data releases

TEA Data keeps one source contract in `teadata/teadata_sources.yaml`. Each version has a path, declared reference period, reader settings, an ordered column schema, a value policy, and documentation references. Reviewed, column-only JSON resources under `teadata/schemas/` define the expected headers; their hashes bind the reviewed documentation bytes. A catalog year selects a version; it does not establish its reference period. TAPR fields such as attrition and mobility can refer to an earlier period than the report. Their field definitions carry explicit overrides.

A build records the files it actually reads. The runtime catalog is embedded in the snapshot and SQLite sidecars. `release.json` selects the source and analytical artifacts by content hash and one build identity. Runtime consumers use the embedded catalog to interpret the snapshot. The default engine takes one manifest for the entity snapshot and its sidecars. Stand-alone data releases can be selected by their own pinned manifests.

### Map storage and archived methods

The normal map writer stores a campus payload and its district boundary
separately when the boundary is a nonempty JSON object. Shared boundaries
are identified by the SHA-256 of their exact encoded bytes. The reader
reconstructs the campus response and also accepts the older inline map
layout. A broken boundary reference is a data contract error. Campus
lookup preserves absent, null, and empty boundary values.

The three [archived reader schemas](references/historical-schema/) retain the exact column
lists used by the 2025–26 accountability ratings reader, accountability
roster reader, and campus transfer reader in the historical entity core
`31038e45f324b824e1d7f27dee4e1c6e001d5d770013bd710c1e9eda7ca0d368`.
Use them for historical citations. The active source configuration
selects the schemas for new acquisitions.

<a id="current-normal-release-00163"></a>
<a id="current-normal-release-00164"></a>

## Which release am I using?

The [packaged selector](../teadata/default_release.json) gives the default
manifest URL and SHA-256. A project can select a different release. Check
the active manifest before citing a result.

```python
from teadata.release import current_release

release = current_release()
print(release.source, release.manifest_sha256)
print(release.core_manifest_sha256, release.build_id)
```

The [source inventory](source-integration-status.md) describes the editions
available in the documented release. The manifest identifies the complete
selection, including analytical tables. Two different selections can use
the same serialized district and campus records.

## Data release 0.0.223

The [0.0.223 inventory](source-integration-status-0.0.223.json) selects
[2025–26 TAPR membership by grade](source-coverage.md#grade-membership-in-the-202526-tapr-bulk-files).
This release replaces one analytical attachment on the 0.0.221 core.
It preserves the original entity build and processor record. The software
version identifies the package that selects this composition. Version
0.0.222 of the package selected data release 0.0.221.

## Data release 0.0.221

The [0.0.221 inventory](source-integration-status-0.0.221.json) selects
TEA's final 2026 academic ratings for 1,202 districts and 9,105 campuses.
The new entity core includes the campus enrollment type. Keep an older
release pin to reproduce a preliminary result. The core declares one
analytical attachment and the parent declares 130. Together they resolve
to the same ordered editions and sources as 0.0.220.

## Data release 0.0.220

The [0.0.220 inventory](source-integration-status-0.0.220.json) adds 2025–26
TAPR Student Profile membership for Texas, districts and campuses. All 21
[reviewed membership measures](source-coverage.md#202526-membership-and-enrollment-reconciliation)
match the corresponding TPRS observations. Their source records differ.
October enrollment and attendance remain separate measures. Releases
0.0.219 and 0.0.220 share the same entity core and build.

## Data release 0.0.219

The [0.0.219 inventory](source-integration-status-0.0.219.json) includes
revised 2025–26 attendance and chronic absence for Texas, regions and
reporting districts. The campus measures in the 2026 TAPR bulk files cover
**2024–25**. Check the measurement period before comparing places.

## Data release 0.0.218

The [0.0.218 inventory](source-integration-status-0.0.218.json) adds Texas
Line 1 refined average daily attendance for 2012–13 through 2024–25 from
the Final Statewide Summary of Finances. TEA reports this funding measure
to three decimal places. Attendance rates use percentages.

## Data release 0.0.217

The [0.0.217 inventory](source-integration-status-0.0.217.json) extends
eight membership groups across 39 historical TAPR editions. The replacement
attachment preserves all 41 editions from its four predecessors.

<a id="current-normal-data-release-00216"></a>

## Data release 0.0.216

TEA Data adds seven October enrollment counts by ethnicity at the campus level
for 2012–13 through 2017–18. Query the six editions together with
`release.series("campus_peims_historical_ethnicity", "hispanic_count", "asian_count", scope="campus", ids=["108902006"], years=tuple(range(2013, 2019)))`.
An omitted category and a masked count have different statuses. Neither means zero.

[Release](https://github.com/adpena/teadata/releases/tag/v0.0.216) ·
[Inventory](source-integration-status-0.0.216.json) · [Source checks](source-coverage.md)

## Data release 0.0.215

TEA Data 0.0.215 adds the published special education membership percentages for 2012–13 and 2013–14 in Texas, all 20 education service center regions, districts and campuses. The eight early TAPR files cover 19,626 observations. The established TAPR series for Texas, districts and campuses now includes published percentages from 2012–13 through 2024–25. TPRS supplies separate 2025–26 measures.

Select `special_education_membership_percent` on the corresponding TAPR student membership table. Original-header exports preserve TEA's exact tokens. The existing counts, economic disadvantage percentages and acquisition records are unchanged.

[Source checks](https://github.com/adpena/teadata/blob/v0.0.215/docs/source-coverage.md) · [2012–13 TAPR](https://rptsvr1.tea.texas.gov/perfreport/tapr/2013/download/DownloadData.html) · [2013–14 TAPR](https://rptsvr1.tea.texas.gov/perfreport/tapr/2014/download/DownloadData.html)

[Release](https://github.com/adpena/teadata/releases/tag/v0.0.215) ·
[Inventory](source-integration-status-0.0.215.json)

## Normal data release 0.0.214

The ten campus TAPR editions for 2014–15 through 2023–24 contain 88,471
campus records. Each now includes TEA's special education membership count
(`CPETSPEC`) and percentage (`CPETSPEP`). The separate 2024–25 edition
already has both fields. Use `campus_tapr_student_membership` with
`special_education_membership_count` and `special_education_membership_percent`.
The latter is the published value, including TEA's rounding. Keep the
release pin when reproducing an earlier export with fewer columns.

[Release](https://github.com/adpena/teadata/releases/tag/v0.0.214) ·
[Coverage inventory](source-integration-status-0.0.214.json) ·
[Publisher checks](source-coverage.md)

## Normal data release 0.0.213

Adds the campus attendance fields from the 2026 TEA Distinction Designations
publication, which measures school year 2024–25. The release preserves all
9,105 campus records, including 7,828 reported rates and 1,277 blank triples.
The published rate, day counts, and provenance are available through
`campus_distinction_designations_attendance`. General campus attendance
continues to use TAPR or TPRS.

[Release](https://github.com/adpena/teadata/releases/tag/v0.0.213) ·
[Coverage inventory](source-integration-status-0.0.213.json) ·
[Publisher methodology and limitations](attendance-sources.md#campus-attendance-for-202425-and-202526)

## Normal data release 0.0.212

Adds published TAPR special education membership counts and percentages for
Texas and districts for 2014–15 through 2024–25. The original count and
percentage tokens, publisher row coordinates and receipts remain available. Each of the
22 state and district reporting editions was checked against a separate
publisher source for the percentage. The entity core and other native
attachments retain their identities.

[Release and replay archive](https://github.com/adpena/teadata/releases/tag/v0.0.212) ·
[Coverage inventory](source-integration-status-0.0.212.json)

## Normal data release 0.0.200

Adds October public school enrollment for 253 reporting counties and all 20
education service center regions. County counts cover 2018–19 through 2025–26.
ESC counts cover 2002–03 through 2025–26. The core and existing finance and
participation editions retain their exact revisions.
[Coverage and provenance](source-coverage.md#county-and-esc-october-enrollment)

## Normal data release 0.0.199

This release adds 2026–27 Preliminary Summary of Finances Line 1 refined ADA
from the two bulk estimate worksheets in run 47562. It preserves the original
2025–26 inputs, the entity core and all existing native attachments. The
normal manifest SHA-256 is
`9d0247d602d776ff5d24e442b9a5fb62ed059d7fb8551ea8c88e626cc2aabbf0`.
[Source inventory](source-integration-status-0.0.199.json) ·
[Definitions and reconciliation](attendance-sources.md#refined-ada-on-summary-of-finances-line-1)

## Normal data release 0.0.198

This release adds two Census ACS school participation periods for all 254 Texas
counties. [Source inventory](source-integration-status-0.0.198.json) ·
[Definitions and replay](source-coverage.md#texas-county-participation)

## Normal data release 0.0.197

This release adds the Texas ACS calendar-year school participation source for
2012–2019 and 2021–2025. It preserves the earlier entity core and every existing
native source attachment. The normal manifest SHA-256 is
`db074354fc8ebee9b2545207050a21540cc7c02d711d22182925e774f5c54c49`.
[Source inventory](source-integration-status-0.0.197.json) ·
[Definitions and offline replay](source-coverage.md#texas-public-school-participation)

## Normal data release 0.0.196

The selected release adds district and statewide TAPR all-student membership
for 2014–15 through 2024–25. Together with the earlier two editions, that
covers 2012–13 through 2024–25. The district and Texas counts retain the
publisher literal, period, record, and acquisition. Other populations retain
their edition-specific coverage. [Source inventory](source-integration-status-0.0.196.json)

## Normal data release 0.0.195

Adds TAPR attendance for 2012–13 through 2017–18 and TAPR student
membership for 2012–13 and 2013–14 at Texas, education service center,
district and campus scope. Attendance retains the published days present,
days in membership and reported rates. The membership sources cover total,
economically disadvantaged and special education student counts. The release
retains the existing entity core and 100 earlier native attachments.

[Pinned release](https://github.com/adpena/teadata/releases/download/v0.0.195/release.json) ·
[Coverage inventory](source-integration-status-0.0.195.json) ·
[Historical attendance methods](attendance-sources.md#201213-through-201718-tapr-attendance)

## Prior normal data release 0.0.194

Adds 93 published counts across three statewide October enrollment series.
Texas public school enrollment begins in 1987–88, state-authorized charter
school enrollment in 1996–97, and district-authorized charter campus
enrollment in 2002–03. All three extend through 2025–26. The statewide
total includes both charter populations. Exports retain the publisher's
verified original download date alongside the source and processing identities.

[Pinned release](https://github.com/adpena/teadata/releases/download/v0.0.194/release.json) ·
[Coverage inventory](source-integration-status-0.0.194.json) ·
[Enrollment definitions and query](source-integration-status.md#statewide-enrollment-by-school-sector)

## Prior normal data release 0.0.193

Adds 2018–19 and 2019–20 TAPR attendance for Texas, all 20 education service
centers, 1,204 districts and 8,840 campuses. TEA calculated the 2019–20 rate
through the fourth six-week period during COVID-19. The 2018–19 rate covers
the full school year. The two new attachments retain the published day
values, rates, suppression tokens and no-membership tokens. The immutable
entity core and all 97 earlier attachments keep their identities.

[Pinned release](https://github.com/adpena/teadata/releases/download/v0.0.193/release.json) ·
[Coverage inventory](source-integration-status-0.0.193.json) ·
[Attendance methods](attendance-sources.md#201819-and-201920-legacy-tapr-attendance)

## Prior normal data release 0.0.192

Adds 2020–21 and 2021–22 TAPR attendance at Texas, ESC, district and campus
scope from the 2022–23 edition. The 2020–21 source notes record the remote
attendance reporting rules.

[Pinned release](https://github.com/adpena/teadata/releases/download/v0.0.192/release.json) ·
[Coverage inventory](source-integration-status-0.0.192.json)

## Prior normal data release 0.0.191

Adds 2022–23 annual attendance for Texas, all 20 education service centers,
1,207 districts and 9,082 campuses from the 2023–24 TAPR edition. It adds
Texas and all 20 education service centers for 2023–24 from the 2024–25
edition, alongside the district and campus tables retained from 0.0.190.
Both years include published rates and student days for 14 groups.

[Pinned release](https://github.com/adpena/teadata/releases/download/v0.0.191/release.json) ·
[Coverage inventory](source-integration-status.md)

## Prior normal data release 0.0.190

Adds 2023–24 annual attendance from the 2024–25 TAPR report edition for
1,208 districts and 9,084 campuses. The attachment preserves student days
present, student days in membership, and the publisher's attendance rate for
each of 14 groups. It retains suppressed and missing values as distinct
states. The entity core and earlier attachments keep their original identities.

[Pinned release](https://github.com/adpena/teadata/releases/download/v0.0.190/release.json) ·
[Coverage inventory](source-integration-status.md)

## Prior normal data release 0.0.188

TEA Data software 0.0.189 keeps the 0.0.188 default data manifest. It reads
the optional Comptroller county roster in the geography store. The roster
describes the property value study reporting scope. Its source and artifact
identity are separate from the normal entity release. See [spatial data](spatial.md).

Shares district boundaries within the campus map store. The rebuilt store is
159 MiB, about 62% smaller than the 420 MiB prior store. Campus and district
closure payloads retain their values and source receipts, with a new build
identifier. Edition and scope coverage is unchanged.
[Pinned release](https://github.com/adpena/teadata/releases/download/v0.0.188/release.json) ·
[Coverage inventory](source-integration-status.md)

## Prior normal data release 0.0.187

Historical TAPR STAAR End-of-Course rates cover 2012–13 through 2016–17 at
Texas, ESC, district and campus scope. The selected fields use each year's
published performance threshold. The 2012–13 English measures remain
outside qualification. The entity core and earlier attachments retain their
identities.
[Pinned release](https://github.com/adpena/teadata/releases/download/v0.0.187/release.json) ·
[Coverage and methods](source-coverage.md#accountability-assessment-readiness-and-special-education)

## Prior normal data release 0.0.186

The direct Texas CCMR report covers accountability editions 2018, 2019, and
2021–26. Select the graduation school year ending in 2017, 2018, or 2020–25.
The published statewide count, credit, and percentage retain the display
precision of each edition. The entity core and existing source editions retain
their content identities. [Pinned release](https://github.com/adpena/teadata/releases/download/v0.0.186/release.json)

## Prior normal data release 0.0.185

The [pinned release](https://github.com/adpena/teadata/releases/download/v0.0.185/release.json)
adds 139 edition and scope combinations across historical STAAR, annual
graduate accountability CCMR, preliminary 2026 accountability detail and
TEA CTE workbooks. The entity core and all 40 earlier attachments retain
their identities. Use the [coverage, period and hold notes](source-coverage.md#source-editions-periods-and-exceptions)
with the [release inventory](source-integration-status.md).

## Prior normal data release 0.0.184

The [pinned release](https://github.com/adpena/teadata/releases/download/v0.0.184/release.json)
adds 2014–15 through 2021–22 PEIMS Student Programs at Texas, district and
campus scope, and 2012–13 through 2025–26 primary disability counts at ESC
and county-by-ESC scope. All 39 earlier attachments and the entity core
retain their identities. The inspection covered 1,985,368 original cells
and 52,239 separate HTML report values. See the
[scope, masking and classification notes](source-coverage.md#accountability-assessment-readiness-and-special-education).

## Prior normal data release 0.0.183

The [pinned release](https://github.com/adpena/teadata/releases/download/v0.0.183/release.json)
adds 2023–24 TAPR STAAR All Grades at campus, district, ESC region and direct
Texas scope. The entity core and all 38 earlier native attachments retain
their identities, including the separate 2023–24 End-of-Course editions.
Source and export replay covered 9,420,862 raw cells. Four independent
publisher reports supplied 840 rate checks. The default All Grades year
remains 2025–26.

## Prior normal data release 0.0.182

The [pinned release](https://github.com/adpena/teadata/releases/download/v0.0.182/release.json)
adds 2025–26 TPRS CTE Membership for 1,202 districts and the direct Texas
report. It also adds 2024–25 TAPR STAAR All Grades for campus, district, ESC
region and direct Texas. The entity core and all 36 earlier native attachments
retain their identities. See the [source coverage and limits](source-coverage.md#accountability-assessment-readiness-and-special-education).

## Prior normal release 0.0.178

The [pinned data release](https://github.com/adpena/teadata/releases/download/v0.0.178/release.json)
extends PEIMS Teacher FTE and Course Enrollment to 2012–13 for districts and
Texas. Earlier Staff FTE and Salary editions extend the direct Texas series to
2012–13. The early district staffing reports remain under review. See the
[current source integration inventory](source-integration-status.md) for
exact report coverage and qualifications.

TEA Data software 0.0.179 uses the same 0.0.178 data manifest and adds recorded
filters for multi-year source selections. See the [series query example](querying.md#filter-a-multidimensional-series).

TEA Data software 0.0.180 also selects the 0.0.178 data manifest. It adds
the [bounded SQLite course reader](peims-sources.md#bounded-course-preview-and-export)
for district and direct Texas previews, CSV bundles and Excel exports.
The 2025–26 CTE reconciliation reader is available for retained final reports.
The normal catalog has the same qualified data editions as 0.0.179.

TEA Data software 0.0.181 keeps the 0.0.178 data manifest. On supported
systems, the SQLite course reader asks the operating system to release file
pages as it verifies the index. The reader still checks the complete SHA-256
and the pinned release identity.

## Prior normal release 0.0.177

The [pinned normal release](https://github.com/adpena/teadata/releases/download/v0.0.177/release.json) adds
PEIMS Teacher FTE and Course Enrollment reports for Texas and districts from
2018–19 through 2025–26. The two course attachments contain 1,631,873 report
rows across 16 edition and scope combinations. Campus course data remain
under review. This release composes the same 0.0.175 entity core and preserves
its 32 native attachments. TEA Data 0.0.177 selects this manifest by default.
See the [course source notes](peims-sources.md#build-and-verify-a-course-candidate).

<a id="current-normal-release-00175"></a>

## Prior normal release 0.0.175

TEA Data software 0.0.176 keeps this data selection. It can explicitly open
a composed release that adds qualified native editions to a pinned entity
core. The composed manifest and the core manifest each retain their own
identity. See [how to compose a release](#add-native-editions-without-rebuilding-the-entity-artifacts).

The [pinned normal release](https://github.com/adpena/teadata/releases/download/v0.0.175/release.json) adds the 2018–19 through 2021–22 PEIMS
Staff FTE and Salary reports for districts and Texas. All 31 earlier native
attachments retain their identities. Staff FTE, reported total base pay
and reported average base pay now have eight school years in these scopes.
The [staff source notes](peims-staff.md) document the population, units,
source variants and withheld earlier editions.

## Prior normal release 0.0.173

The [pinned normal release](https://github.com/adpena/teadata/releases/download/v0.0.173/release.json) exposes 2025–26 STAAR All Grades and
2023–24 through 2025–26 STAAR End-of-Course at campus, district, ESC region
and Texas scope. The 29 earlier attachments retain their identities.
Use the [statewide comparison API](querying.md#compare-a-published-measure-with-texas)
for reviewed accountability-subset results. Consult the
[coverage inventory](source-integration-status.md) for report and field periods.

## Prior normal release 0.0.172

The [pinned normal release](https://github.com/adpena/teadata/releases/download/v0.0.172/release.json)
adds 2022–23 and 2023–24 statewide campus transfer reports, completing
continuous directional coverage from 2020–21 through 2025–26. Each row keeps
its reported direction and masking status. The two new editions are released
as directional source rows. Their separately reconciled edge series remains
on hold after four reciprocal pairs in each edition showed differing masks.
The 27 preceding native attachments keep their identities. See the
[coverage inventory](source-integration-status.md)
and [transfer guide](transfer-sources.md).

## Prior normal release 0.0.171

The [pinned normal release](https://github.com/adpena/teadata/releases/download/v0.0.171/release.json)
adds the 2020–21 and 2021–22 statewide campus transfer reports to the normal
catalog. Query by the reporting campus, including IDs documented in archived
AskTED records and absent from the current entity snapshot. The reports
preserve the publisher's direction, original count token, value status and
source row. The 25 previously published native attachments retain their
identities. The latest campus edition remains 2025–26. See the
[coverage inventory](source-integration-status.md) and [transfer guide](transfer-sources.md).

## Prior normal release 0.0.170

The [pinned normal release](https://github.com/adpena/teadata/releases/download/v0.0.170/release.json)
adds 2024–25 and 2025–26 campus transfer report rows to lazy campus queries
and exports. The reporting campus owns each record. The partner, direction,
original count token, status and publisher row remain available. All 23
previous native attachments retain their identities. See the
[coverage inventory](source-integration-status.md) and [transfer guide](transfer-sources.md).

## Prior normal release 0.0.169

The [pinned normal release](https://github.com/adpena/teadata/releases/download/v0.0.169/release.json)
adds reporter-bound district transfer reports for school years 2012–13 through
2022–23. Together with the three newer editions, the standard district
namespace covers 14 years through 2025–26. It preserves directional detail,
publisher totals, masking, and missing rows. See the [coverage inventory](source-integration-status.md)
and [transfer guide](transfer-sources.md) for the source checks and limitations.


## Prior normal release 0.0.168

This revision corrects SOF DPE publisher URLs and binds its citation to the
original November 17, 2026 download. Source values and measurement definitions
are unchanged from 0.0.167. The 21 unchanged native sources reference their
existing immutable published files; strict offline access needs verified cache
entries. See the [citation qualification and historical limits](sof-dpe-sources.md).

Software 0.0.168 selects 22 native attachments, 33 dataset IDs and 306
edition/scope keys. Its TPRS Student projection includes six disability Membership
counts and five composition percentages, for 179 qualified fields in 2025–26 across 9,105 reporting campuses,
1,202 reporting districts and Texas. All 21 preexisting native attachments remain
unchanged from release 0.0.166,
including statewide continuous retention cohorts and direct initial
certification totals. Historical Student contracts retain their original
168- or 174-field interpretation; mixed or unknown contracts fail explicitly.
The five percentages explicitly use disability Membership denominators.
Definitions, holds and original source identities remain available.
Entity name/variable discovery reads keys
without loading full metadata values; temporary catalog and receipt validation
traversals avoid self-retaining recursive closures. These correctness changes
do not establish a production memory reduction.

In software 0.0.168, `DataEngine.load_default()` selects the immutable normal168
manifest unless an explicit release or scoped context overrides it. Installation keeps
source payloads external; discovery reads catalog metadata and observations
remain lazy. Strict offline mode never fetches or substitutes another release.
See the [current coverage and qualification inventory](source-integration-status.md).

The 0.0.168 parent also retains the 2024–25 baseline continuity measures from
the 2026 TPRS report and adds 486 reviewed SOF DPE fields. The latter preserve
exact numerical values, codes, field-specific periods and publication/row runs;
104 other facts remain explicitly held. The publisher's 1,243 LEA recipients
include education service centers and Bowie County, not only school districts.
See [continuity](tprs-continuity-sources.md) and [DPE definitions and limitations](sof-dpe-sources.md).
These additions use the same lazy catalog and dataset namespaces; none changes
a historical selection or certifies a publisher funding formula.

The two retained educator attachments contain 151 retention rows across 35
first teaching cohort/group editions and 33 direct certification role/year rows.
The 2017–18 preparation-route retention cohort and all certification detail stay
held. Certification academic-year finality is unknown. Use state observations
through the normal release, not district/campus entity scalars. See the
[workforce contracts](educator-workforce-sources.md).

Retained 2024–25 TAPR regional Student / Staff and direct Texas Staff keep their
reviewed 38 Student and five Staff bindings. Mobility and attrition still
describe 2023–24. Remaining raw columns are preserved without invented units or
measurement periods.

Supported statewide comparisons resolve exact source editions through the
normal parent, even when local and Texas values are in different attachments.
Five Staff metrics support district and ESC comparisons: teacher FTE, average
professional experience, regular-duty average salary, students per teacher FTE
and teacher turnover. The ratio is not class size; turnover can include teachers
who stayed in a non-teaching role. Staff values retain exact Decimal precision.
Unknown tokens remain visible as uninterpreted. Parent results include both
source manifest and artifact identities alongside the entity manifest.

Entity-scoped native Parquet reads validate the complete identifier column
before returning observations, then decode data columns only in row groups
containing the selected entities. Batches stay bounded and retain source order,
raw values, suppression states and provenance. A file with one row group may
not benefit. This is local row-group pruning: initial acquisition and integrity
verification can still require the whole immutable artifact. Analytical-file
admission uses best-effort operating-system advice to discard pages read only
for hashing; unsupported systems retain the same full integrity checks.

Use exact EditionKeys from `release.catalog_inventory()` or the native-source
index. An explicit unavailable year or unsupported metric fails instead of
substituting older values. Texas Staff is a direct publisher aggregate, not a
sum or average of local reports. The historical examples below remain pinned
to their stated releases.

## Normal release 0.0.158: select the data explicitly

This historical example preserves the original section link. The current
packaged default and qualified coverage are described above.


The selected normal data release preserves all 14 prior native sources and adds
**45 educator hiring tables**. It has **15 native attachments, 19 dataset IDs and
202 edition/scope keys**, alongside the same 13 base inputs, 1,229 district
entities and 12,593 campus entities. The new district hiring and reported EPP
assignment products cover **2009–10 through 2025–26**; the direct Texas product
covers **2015–16 through 2025–26**. There is no campus hiring product. This is the
retrospective version 5 district series, not a reconstruction of every original
historical report. See the [coverage inventory](source-integration-status.md)
and [workforce definitions and limits](educator-workforce-sources.md).

Installing software does not select data. Wheels contain no data, and the
unconfigured source checkout retains its unchanged fixture without native
attachments. Select one immutable root for the engine, entity namespaces, DSL
and exports:

```sh
export TEADATA_RELEASE_URL=https://github.com/adpena/teadata/releases/download/v0.0.158/release.json
export TEADATA_RELEASE_SHA256=be9803cf7c27cff1020b5ec958bf1158d960a9ad574750d7242959ee051092f7
export TEADATA_RELEASE_OFFLINE=0
```

Unset `TEADATA_RELEASE` when using this URL; a local manifest takes precedence.
Populate only the verified artifacts your workflow needs. Reuse the same URL,
pin and cache with `TEADATA_RELEASE_OFFLINE=1` for offline work; absent or corrupt
bytes fail without downloading or substituting another year. An explicit
`DataRelease(..., expected_sha256=..., offline=...)` and `using_release()` can
select the same bundle within a scoped analysis.

```python
from teadata import DataEngine

engine = DataEngine.load_default(indexes_enabled=False)
district = (engine >> ("district", 1902)).first()
assert district is not None, "District 001902 is absent from the selected snapshot."
hiring = district.educator_district_new_hires
hiring.variables()  # Metadata discovery; no observation leaf is opened.
hiring.years("new_hires_count")
selected = hiring.at("2025-26").select("new_hires_count").query(
    "certification_at_hire_category == @category",
    params={"category": "Standard Certified, Direct Entry"},
    record=True,
)
frame = selected.to_df()
trend = hiring.series("new_hires_count", years=[13, 26])
```

Category and reported EPP rows remain distinct. Scalar access refuses multiple
published rows; select their dimensions explicitly. Counts and ratios retain
full precision, raw/status support and source receipts. A reported EPP label is
not an institution ID or a preparation-route assignment. Historical source IDs
absent from today's entity roster remain accessible through
`release.series(..., scope="district", ids=[...], years=[...])`; current names,
geometry and entity attributes do not become historical facts. Cross-year
comparability remains explicitly unassessed until supported by source evidence.

This data's unchanged manifest is
`be9803cf7c27cff1020b5ec958bf1158d960a9ad574750d7242959ee051092f7`,
with build `6d80cc6c538fa65983490218865aee881d8b4297e0924b44744a0ba76f571649`.
Its actual producer is software **0.0.157**, source
`f0b25ec83d90963a14ea6a0589193e8e7579d78e`; software **0.0.158** is a
subsequent consumer. Distribution under the 158 URL preserves that producer
identity. Retained producer qualification and consumer code/wheel checks have
separate scopes; they do not establish fresh independent verification against
all live TEA reports. Source years, report editions, populations and download
dates remain specific to each field. Retention and certification holds remain
outside this composition. Publication does not change the app's selected data
or rebuild its profiles automatically.

## Normal release 0.0.157: select the data explicitly

Software 0.0.157 includes lazy entity dataset namespaces and their `series()`
facade. The separately selected normal data release adds qualified PEIMS College
Credit for 2021–22 through 2025–26 while preserving all 13 prior native sources.
It has 14 native attachments, 16 dataset IDs and 157 edition/scope keys. College
Credit has district, 20 ESC region and direct Texas reports; no campus report.
See the [selected-release inventory](source-integration-status.md) and
[College Credit definitions and limitations](peims-sources.md#peims-college-credit).

Installing this software does not select a data release. An unconfigured source
checkout retains its existing fixture, build `973bfac9a388ccf22670ffe64ced1b29adeea6060991c214f84885f3c8d8f8b7`,
which has no native attachments. Wheels contain no data. Select one pinned root
for the normal engine, entity namespaces, DSL and exports:

```sh
export TEADATA_RELEASE_URL=https://github.com/adpena/teadata/releases/download/v0.0.157/release.json
export TEADATA_RELEASE_SHA256=17c65e26ef44c64ddb2ef63ce060fe389320776447e1716f88c1b355ca6e91bb
export TEADATA_RELEASE_OFFLINE=0
```

Unset `TEADATA_RELEASE` when selecting a remote URL; a local manifest takes
precedence. Online access fetches needed verified artifacts into the configured
cache. Reuse the same URL, pin and cache with `TEADATA_RELEASE_OFFLINE=1` after
population; missing cached bytes fail rather than falling back or downloading.
A complete downloaded bundle can instead be selected with `TEADATA_RELEASE`.
Explicit `DataRelease(..., expected_sha256=..., offline=...)` with
`using_release()` supports scoped selection without changing process defaults.

```python
from teadata import DataEngine, current_release

release = current_release()
engine = DataEngine.load_default(indexes_enabled=False)
district = (engine >> ("district", "057829")).first()
assert district is not None, "District 057829 is absent from the selected entity snapshot."
district.peims_college_credit.variables()  # Metadata discovery, not all values.
trend = district.peims_college_credit.series(
    "college_credit_hours", years=[22, 23, 24, 25, 26],
)
frame = trend.to_df()
provenance = trend.provenance()
```

Course-service rows remain distinct. A reported Total is a sum of course-level
counts, not unique students or an annual-graduate readiness rate. Keep each
field's actual period, population, raw token, status and source download date;
matching names across years do not prove comparability. Explicit unavailable
years/scopes raise helpful errors and never substitute another year.

The unchanged data manifest SHA-256 is
`17c65e26ef44c64ddb2ef63ce060fe389320776447e1716f88c1b355ca6e91bb`;
build ID is `995f23aef51106ff225b41d2ccee294fab151ab0a303d686038e5c706af97b52`.
Its actual producer was software 0.0.156 at source
`5c792f3a5f378e0ae06fb6b9aa96c4f4de756e08`. Software 0.0.157 is its
consumer; distribution under the 157 URL does not rewrite the producer history.
Cite the installed software and selected data build separately as described
below. App cache adoption and deployment are separate from publication.

## Researcher API

```python
from teadata import current_release, DataEngine

release = current_release()
catalog = release.catalog
catalog.metadata("campus_tapr_student_staff_profile").period.label
catalog.metadata("campus_peims_financials").period.label
catalog.metric_period("tapr.student_membership_attrition_all_students_percent")
catalog.acquisitions("campus_transfer_reports")
catalog.source_downloads("campus_transfer_reports")
release.processing["record"]["validation"]

engine = DataEngine.load_default(indexes_enabled=False)
campus = engine.campus_by_number("101902001")
campus.metric("tapr.student_enrollment_special_ed_percent").to_dict()
campus.metric("financials.students_w_disabilities_af_per_student").to_dict()
catalog.charter_transfer_summary(campus)
catalog.measurements_frame([campus], ["enrollment", "accountability.student_count"])
```

`acquisitions()` identifies the direct inputs of the selected dataset.
`source_downloads()` also follows recorded preparation lineage to find
same-edition downloads. For example, it can show the publisher's download date
for a CSV that the entity build consumed as prepared Parquet. It keeps reference
documents separate and preserves unknown dates. Select an exact `EditionKey`
for a native catalog with multiple editions.

Values carry `observed`, `suppressed`, `missing`, `not_applicable`, or `invalid` status, the raw token, reason, policy identifier, and any documented bounds. Bound measurements also identify their release, dataset, physical field, period, and input receipts. Detached caller values are explicitly marked `caller_supplied`; attaching metadata does not prove their input bytes came from a released entity. Known entities and bound measurements from another release are rejected. Zero is observed. A negative financial adjustment can be observed. A period has a meaning only under its source policy. Missing and invalid values do not become suppressed values or zeros. Public percentages are not used to reconstruct protected counts.

Catalog schema 2 stores `metric_bindings` with the release: canonical names and aliases resolve to source fields, populations, units, and bounds without consulting current configuration. Old schema-1 bundles require a producer rebuild; they are never relabeled under new rules. `measure_field(raw, physical_field, scope="campus", entity=campus)` applies the same source rules and population check to a governed metadata field, returning `None` for opaque or ambiguous fields. `measurements_frame()` retains value, status, raw token, reason, unit, period, source, and build identity in separate columns.

Canonical public enrollment uses the TAPR student enrollment field for both campuses and districts. The accountability report's Number of Students is a separate `accountability.student_count` population and must not replace enrollment. Public-source metrics are not applicable to private schools. A metric without its own period inherits the dataset period; an explicitly unknown period stays unknown.

### Citing TEA Data

Copy this plain-text citation when referring to the software project as a whole.

```text
Alejandro Peña. TEA Data [Computer software].
https://github.com/adpena/teadata
```

For a reproducible analysis, cite the software version and the exact data build
as separate entries. Pass the same release used for the analysis to `citation`.

```python
from teadata import citation, current_release

reference = citation(current_release())
print(reference.text)
print(reference.bibtex)
```

`citation()` by itself uses the installed software metadata and opens no data.
A selected release adds its catalog build ID and includes the manifest URL when
it comes from a versioned GitHub release of this project. Keep that build ID with
the analysis and cite the original publisher datasets using the catalog's source
and methodology references.

### TAPR and TPRS supplements

The [2025–26 TPRS class-size manifest](https://github.com/adpena/teadata/releases/download/v0.0.147/tprs-class-size-2026.release.json)
has SHA-256 `1512f0ef1a8b1df41f969c683c3ec1dab0d607499dddb589127c6f5a41b9af4e`.
It provides 23 campus partitions, a district table and TEA's direct Texas
report. It retains all 9,105 campus report rows, including 612 whose
reports omit the class-size table, and 1,202 district report rows. The
manifest leaves the default entity snapshot unchanged. Use the exact
[Student Information campus index](#2026-entity-snapshot-and-tprs-student-data)
to find the partition for a single campus. See the [query example](querying.md#campus-class-size-observations)
and [source notes](source-coverage.md#202526-tprs-class-size).

The [0.0.132 release assets](https://github.com/adpena/teadata/releases/tag/v0.0.132)
provide three independently pinned manifests. Download a named manifest with
its adjacent assets or open its versioned URL with `DataRelease` and the
manifest SHA-256. Use `release.catalog.editions()` to discover the exact
edition, geography, and source revision before selecting fields.

| Manifest | Coverage | Manifest SHA-256 |
| --- | --- | --- |
| `tapr-staar-end-of-course-2024-2026.release.json` | 2023–24 through 2025–26, campus, district, ESC region, and Texas. TAPR/TPRS assessment populations. | `2e62fb58db2c8afb9510c66feb6f385be8dd4439f6d5b71befa8c2bd4b317fc3` |
| `tapr-dropout-attendance-2024-2025.release.json` | 2023–24 and 2024–25 TAPR editions, campus, district, ESC region, and Texas. Check each source field's measurement period. | `44ef31be36985e4c2a7eb3be303288e1b658e4a09a74463f85e43c613d356257` |
| `tprs-student-profile-2026.release.json` | Preliminary 2025–26 student profile with selected fields for 14 districts, six campuses, and Texas. Supports the reviewed `Query.compare_statewide` student-profile comparisons. | `6665755760ed8ef59faebb9ded4d335207778336fc2112b27a81723cccc1df61` |

The two TAPR families expose publisher tokens, exact headers, and dictionary
references. Their raw fields require source-specific interpretation before use
as typed or longitudinal measures. The supplements use their own data-build
identities. The default engine continues to use its separately configured
snapshot.

### Historical PEIMS enrollment by ethnicity in v0.0.143

The [stand-alone historical enrollment manifest](https://github.com/adpena/teadata/releases/download/v0.0.143/peims-enrollment-2019-2022.json)
has SHA-256 `fdd86b5bf8e5c4b1e2a97523e3f651cf41281cf0f94cae5cfc7e0a97f0300791`.
Open it explicitly with `DataRelease` and `expected_sha256`. It covers
2018–19 through 2021–22 with 12 tables for campuses, districts and direct
Texas counts. Each edition links TEA's criteria and annual report. The
October PEIMS enrollment population is separate from TPRS Membership.

All 217,122 rows passed replay against the retained CSVs. TEA's annual
reports separately match 28 Texas ethnicity counts. Eight selected district
and campus HTML reports match 49 cells, including suppression tokens. Use
the direct Texas tables for Texas ethnicity counts. The linked annual
reports provide the statewide totals. See the
[PEIMS source notes](peims-sources.md) for scope and masking details.

The reviewed native gate admits this exact manifest separately from the newer
programs/enrollment bundle. Its state witnesses are reviewed literal Table 1
controls bound to four original annual-report PDF hashes and acquisition
receipts, not an automatic PDF extraction or a sum of local counts. Local HTML
witnesses check category cells without requiring an unavailable program total;
the newer paired-family total checks remain strict. This source qualification
does not by itself attach the historical years to an older normal parent.
The built v0.0.153 normal parent attaches this exact source alongside the newer
editions, exposing all 24 year/scope keys for 2018–19 through 2025–26. Its
manifest SHA-256 is `7d580b06a708167f692f6457342eb3c5e5c5eec22b6f97ec7351a4e9001c3c2c`;
build ID is `3469016dad7684b0cdc489ec11637cb830cdd34d85ee6faceaae5a4f0c9d58b2`.
Normal-parent acceptance checked eight-year campus/district/direct Texas access,
latest-year resolution, explicit unavailable-year errors and DataFrame, CSV,
Excel and SQL exports. The earlier v0.0.152 parent remains unchanged.

### PEIMS College Credit in v0.0.142

The [stand-alone College Credit manifest](https://github.com/adpena/teadata/releases/download/v0.0.142/peims-college-credit-2022-2026.json)
has SHA-256 `19fffe1f8d481d3c08bb01fe7cb4f73ae9ca8393d523a0d973411500cc33e3b8`.
It covers 2021–22 through 2025–26 with separate Texas, ESC region and
district tables, including reporting charter schools. Open it explicitly
with `DataRelease` and `expected_sha256`. The existing Student Information
parent remains the app's separate data release.

All 15 College Credit tables were compared with the corresponding publisher
CSV rows, and the five Texas tables were also compared with TEA's separate
HTML reports. The district and ESC comparisons use their publisher CSVs.
The [College Credit source notes](peims-sources.md#peims-college-credit)
describe the three CTE populations, report grain, and original-header exports.

### Historical district transfers and TAPR aggregates in v0.0.141

The [v0.0.141 assets](https://github.com/adpena/teadata/releases/tag/v0.0.141)
provide three stand-alone native data releases.

| Manifest | Coverage | Manifest SHA-256 |
| --- | --- | --- |
| [`district-transfers-2013-2026.json`](https://github.com/adpena/teadata/releases/download/v0.0.141/district-transfers-2013-2026.json) | 14 district report editions, 2012–13 through 2025–26 | `61a6ef3075c33fb12b89c81985808e38a68dc1ab92ee27dc36d8c4cbbe224e63` |
| [`tapr-region-staff-student-2025.json`](https://github.com/adpena/teadata/releases/download/v0.0.141/tapr-region-staff-student-2025.json) | 2024–25 TAPR regional Student and Staff, plus direct Texas Staff | `9c4e189a85b1a12130207e4a3546d437a0704f4833c45225c401b8f88ea1a50c` |
| [`tapr-texas-student-2024-2025.json`](https://github.com/adpena/teadata/releases/download/v0.0.141/tapr-texas-student-2024-2025.json) | Direct Texas Student for the 2023–24 and 2024–25 TAPR editions | `b86148a6147edb267ee93213053d5b126db46771f8bfc85a2f8beae918d582ec` |

The transfer release keeps all 518,490 publisher rows, including directional
details and reported totals, with their counts, labels, and masking. A reviewed
2021–22 overlay restores normalized partner IDs on 1,076 rows covering 34
charter districts and keeps the original labels available.
Incoming and outgoing report rows retain separate provenance. The data
support source-row analysis. Reconciled district-pair edges and direct
Texas transfer totals remain outside this release.

The TAPR releases retain raw columns alongside the reviewed field bindings.
Use the measurement period on each field. Some Student fields in the
2024–25 edition measure 2023–24. Five Staff measures have reviewed units
and periods for direct Texas and all 20 ESCs. Unbound fields remain raw.

```python
from teadata import DataRelease

transfers = DataRelease(
    "https://github.com/adpena/teadata/releases/download/v0.0.141/district-transfers-2013-2026.json",
    expected_sha256="61a6ef3075c33fb12b89c81985808e38a68dc1ab92ee27dc36d8c4cbbe224e63",
)
editions = transfers.catalog.editions(dataset="district_transfer_reports", include_metadata=False)
```

### 2026 entity snapshot and TPRS student data

The [v0.0.138 assets](https://github.com/adpena/teadata/releases/tag/v0.0.138)
include the 2025–26 TPRS Student Information attachment. It covers 9,105
campus reports from all 20 TEA rosters, 1,202 district reports, and a direct
Texas report. Those counts apply to this report family. The entity release
retains the entity snapshot's original field periods. Select the exact TPRS
source edition when analyzing 2025–26 Membership and Enrollment.

| Manifest | Manifest SHA-256 |
| --- | --- |
| [`release.json`](https://github.com/adpena/teadata/releases/download/v0.0.138/release.json) | `e4c3bd0c50e6cc3e3669741710682709a36342b650ab3148220954aab3aac988` |
| [`tprs-student-2026-campus-complete.release.json`](https://github.com/adpena/teadata/releases/download/v0.0.138/tprs-student-2026-campus-complete.release.json) | `c96effc9bcbfd01c7cd969082cf701a2dc4e1900b6d6973b23c0ed2d21559f9e` |

Pass either URL and its SHA-256 to `DataRelease`. Use the parent `release.json`
with `TEADATA_RELEASE_URL` and `TEADATA_RELEASE_SHA256` for an application that
needs the entity snapshot. Unset `TEADATA_RELEASE` when switching from a local
manifest to a URL. Select the attachment directly for source-only analysis.
The package keeps the data artifacts external.

Select the [v0.0.136 release assets](https://github.com/adpena/teadata/releases/tag/v0.0.136)
with `DataRelease(manifest_url, expected_sha256=manifest_sha256)`. The entity
manifest pins the native TPRS attachment. Select the attachment directly
for source-table work that does not need the entity snapshot.

| Manifest | Manifest SHA-256 |
| --- | --- |
| [`release.json`](https://github.com/adpena/teadata/releases/download/v0.0.136/release.json) | `5fcf6d2a5fe7647fb2da75258fd603237446dbe4bc56f0485cf8f45e906321ec` |
| [`tprs-students-2026.release.json`](https://github.com/adpena/teadata/releases/download/v0.0.136/tprs-students-2026.release.json) | `373041dfb0eb994ccde4a88f1e7e630e7b395bf9f7a51199655d843788a2b5f6` |

See [source coverage](source-coverage.md#published-2026-entity-snapshot) for
the exact scope and periods, and [school-year queries](querying.md#school-years-and-source-editions)
for examples using the attachment through the entity release.

### STAAR editions in v0.0.133

The [v0.0.133 assets](https://github.com/adpena/teadata/releases/tag/v0.0.133)
cover campus, district, ESC region, and Texas for each listed edition. The
historical manifests cover the 2023–24 and 2024–25 TAPR editions. The 2026
manifests cover the 2025–26 TPRS edition. End of Course is in the v0.0.132
supplement above.

| Manifest | Manifest SHA-256 |
| --- | --- |
| `tapr-staar-participation-2024-2025.release.json` | `a57715a99ea692f2c83e3271e6fdd50ca97348dcd2cf348904dbeb96ae8d2cf6` |
| `tapr-staar-school-progress-2024-2025.release.json` | `86a159c7649fca670078d98e04672aa124b7245c012005d8e96ed403c096c19f` |
| `tprs-staar-all-grades-2026.release.json` | `b399e271381f944ec3844d435f8e110c3c83049bdd75421e4eaa87e3ffd217c2` |
| `tprs-staar-bilingual-esl-growth-2026.release.json` | `4af1680438427b9174384ac17a043a8b2235bfdeb0b6de2931e6fa44df5a96de` |
| `tprs-staar-bilingual-esl-performance-2026.release.json` | `ac787ac1e9b005dddabf35b82abb082583a391fa39dc84fad9079dda8f4c5f54` |
| `tprs-staar-grades-3-to-8-2026.release.json` | `05654e8c3ce8a32052a4a0893e5defe7808d89c8222587c033b44e7923edce6c` |
| `tprs-staar-participation-2026.release.json` | `42320fc7cd9e069473708dbed791b18e4f0ec19b6a9113a207b73ae44f9e7a4d` |
| `tprs-staar-school-progress-2026.release.json` | `7dd625c228aa08b9f7525b5c9bf8993ec9efc6982408d1612b14a239fb5c8981` |
| `tprs-staar-tested-grade-3-2026.release.json` | `9a30a403189ff15be90fe7935825a581b545677b82204f90df9eb85ea1ef5214` |
| `tprs-staar-tested-grade-4-2026.release.json` | `23e42224e91c39febf8d5ddf8e28f95620e7e05adb17dff3c792abb76af2a522` |
| `tprs-staar-tested-grade-5-2026.release.json` | `96817b41940245d1960feed0dc1057d9ce56a8127489444f5e83d43921b4629c` |
| `tprs-staar-tested-grade-6-2026.release.json` | `75ed439f51045eec1dba5eb60ea5556c2149c5a928d78e53cd6c7e02c2189606` |
| `tprs-staar-tested-grade-7-2026.release.json` | `3e562a21804f1f05a27561f4c9608a80ab61bb72c20348e75eb7c3294ee9bd2a` |
| `tprs-staar-tested-grade-8-2026.release.json` | `cd252039981abc10bf7e9f60dc2c06d8c00413cdb2f6bf70040ae9e49b04e372` |

Each manifest exposes the retained publisher column labels, codes, and raw
tokens. The checks compared original-header CSV exports with 204,281,222
retained source cells across the 64 tables. Use the catalog's field definitions
and review the year, population, and disclosure rules before interpreting a
raw value. The tested-grade manifests can be used for the separately reviewed
[Texas comparison selectors](querying.md#compare-a-published-measure-with-texas).

The native admission gate also checks the exact published 2023–24 through
2025–26 All Grades and End-of-Course manifests. Each edition includes
campus, district, ESC region, and the direct Texas report. In addition to raw
and restored-header CSV comparisons, the gate compares 210 published rates
per edition and scope with an independently obtained named TEA report. The
checks cover the accountability subset and retain observed zero, suppression,
and missing values separately. Other columns retain their raw source tokens.
Compare local and Texas values within the same edition. The gate establishes
neither comparability between editions nor attachment to the default bundle.

### Exact retained-source parity

Export one exact native table with canonical field names by default. For a
complete raw TAPR table, all three formats can restore the reviewed TEA
headers in publisher column order. A crosswalk that records a code-only
export restores one header row. Other crosswalks restore label and code rows.

```python
release.to_csv(edition_key, "source.csv", restore_original_headers=True)
release.to_excel(edition_key, "source.xlsx", restore_original_headers=True)
frame = release.to_df(edition_key, restore_original_headers=True)
```

CSV and Excel stream to a new file or a caller-owned binary buffer. File paths
must be unused, and the result appears only after the export succeeds. The DataFrame materializes
the table with Arrow-backed dtypes. Restored code-only headers use a flat
column index. Label and code headers use a two-level index. Excel writes decimals and values requiring more than
15 digits of precision as text. If text would be changed or would produce
invalid worksheet XML, the Excel export directs you to CSV. Raw exports
retain source column order, leading zeroes and masking tokens. CSV
and DataFrame exports distinguish empty strings from nulls; spreadsheet
readers can represent empty Excel cells as missing. CSV quoting and line
endings follow the export writer.
When the original labels were split across records, the crosswalk supplies
their reviewed logical label row. Publisher annotations remain in the
retained source. Original-header export requires the complete raw table
because normalized or projected tables cannot reproduce its source layout.
For typed tables, exports contain public fields. Use `SourceFields.select()`
to include available raw tokens and statuses for a district or campus.

Use `release.provenance(edition_key).publisher_data_citation` for a
copyable citation of the publisher data and exact native source artifact. The
same citation appears in the XLSX Provenance sheet and in the companion
workbook available through `provenance.to_excel()`. A publisher may
revise historical data after marking it final. Keep the edition and
artifact hash with the citation. The download date is when TEA Data
obtained the source bytes. Publisher publication and revision dates
describe the publisher's edition separately. Structured provenance and the
workbook retain each known UTC `downloaded_at` and source hash. If a local
edition uses unchanged publisher bytes and its processing receipt links them
to a recorded download, the export also identifies that original download
and its publisher edition. It records the local observation and leaf
processing times separately. Inputs without a recorded download or that
verified lineage keep their download dates unrecorded.

CSV preserves literal publisher text, including text that spreadsheet apps
may interpret as formulas. Use the XLSX export to open those values as text
in a spreadsheet.

An offline check compares every raw cell in explicitly selected complete TAPR,
PEIMS student Enrollment, program and primary-disability, and district-transfer native leaves
against retained publisher CSV. It also compares the retained TAPR and transfer
preparations and checks typed values, statuses and source row locations for the
admitted PEIMS and district-transfer recipes. Select the existing release, its
provenance store and exact edition IDs. Repeat `--source-edition` for each
edition to check.

```sh
uv run --locked python -m teadata.verification --kind library \
  --source-parity /path/to/release.json --source-store /path/to/provenance \
  --source-edition EXACT_EDITION_ID
```

Add `--verify-export` to compare the restored-header CSV with the complete
retained raw TAPR table in source row order. This also checks both logical
header rows and reports any discrepancy separately from preparation parity.

The catalog, reviewed crosswalk and historical recipes bind the exact source
receipts, order, layout, field names and interpretation policy. The checker
does not substitute a current-code hash for a recorded historical producer.
Original IDs, whitespace, zeros, masks and source row locations are compared
where the recipe records them. Reports name the bound source receipts and show
row and cell coverage, per-column differences and bounded examples.

Keyed TAPR editions use one native key-to-row index and compare raw rows
independently of their storage order. Statewide TAPR singleton editions compare
the one observation directly, with its edition as identity. The typed check decodes CSV independently of the
producer's Arrow CSV reader, applies the same reviewed normalization rules
and compares ordered batches with the native outputs. It also rechecks the
district-transfer preparation's exact regional inputs and retained
annotations. Each target is streamed once. The default `working_bytes`
budget is 128 MiB, with separate slots for staged source rows and Arrow
batches or for TAPR tables and alignment. Inputs exceeding an explicit
budget remain uncovered. The limits do not bound total process RSS.

Prepared TAPR inputs may retain a different historical global or script digest.
Those identities remain provenance; matching today's script alone would not
prove unchanged transitive dependencies. Before any native leaf staging/writer,
the canonical producer replays each exact original and bound dictionary through
the current bounded reader and compares every column, row group and completed
layout/EOF with the retained preparation. It writes no replacement preparation.
Receipt, input, crosswalk, row/key and reference gates remain strict. The new
leaf records current raw revalidation separately while retaining the actual
historical preparation identities. Any disagreement blocks; this raw readback
does not confer scientific qualification or a user-approved exception.

`PASS_RAW_PARITY` establishes fidelity to the named retained inputs and the
recorded projection. Unsupported recipes and missing lineage remain uncovered.
Scientific mappings, measurement periods, units, policy applicability,
publisher authenticity and publisher correctness require separate evidence,
including the independent publisher witnesses used by the native release gate.

Every unexplained raw, key or contract mismatch blocks qualification. This
checker supports no exceptions, tolerances or automatic golden updates.
Repairing ETL to match the publisher needs no exception. A future intentional
difference requires specific user approval of the identified anomaly, evidence and
repair. Keep research comparisons between independently published sources
separate from ETL qualification.

### PEIMS primary-disability counts

`peims_special_education_by_primary_disability` is discoverable as a source-only
dataset for school years 2012–13 through 2025–26. Select an exact edition by its
ending year. The reviewed native scopes are Texas and district. TEA also offers
regional and county reports. Campus results are unavailable through this source.
Counts are from the October PEIMS snapshot for public schools, including charter
schools. Preserve each category's raw CSV token and status. The CSV masking
token is `-9999999` through 2017–18 and `-999` from 2018–19. `0` is an observed
zero. The figures and the program Enrollment and TAPR/TPRS
Membership measures have separate source lineages. Even published category sums
can differ from the program count. [TEA report selector](https://rptsvr1.tea.texas.gov/adhocrpt/adser.html)
and [report criteria](https://rptsvr1.tea.texas.gov/adhocrpt/Standard_Reports/About/abtspeced.html).

For 2012–13 through 2015–16, the district leaves add the technical support
columns `tea_district_type_code` and `tea_is_charter_lea` from the
[same-year TEA District Type roster](https://tea.texas.gov/taxonomy/school-data#district-type-data-search).
These columns join by exact six-digit district number. The edition metadata
links the roster and its receipt. An unmatched classification is null. From
2016–17 onward, the district leaves retain the original PEIMS `charter_status`
column. In the overlapping 2016–17 files, all 1,199 PEIMS rows matched the
district type source and agreed on charter classification. A school-year
classification records the publisher's category for that year. Opening and
closure dates have separate sources.

TEA permitted developmental delay classification beginning in 2024–25 and
ended new use of noncategorical early childhood beginning in 2025–26, with an
exception for previously identified students before age-six reevaluation.
The statewide publisher files show nonzero Developmental Delay records before
2024–25, including 14 and 12 in 2022–23 and 2023–24. Their lineage remains
unresolved. These raw counts are retained, and interpretation of the older
Developmental Delay series is on hold. TEA's 2023–24 TAPR glossary already
listed the reporting code. The eligibility guidance dates use of the current
criteria to 2024–25. Specific
learning disability is a broader category than dyslexia. [TEA eligibility definitions](https://spedsupport.tea.texas.gov/resource-library/disability-condition-eligibility-definitions).
[TEA reporting glossary, p. 31](https://rptsvr1.tea.texas.gov/perfreport/tapr/2024/glossary.pdf#page=31)

Build an unpublished candidate with the exact source configuration and the
retained public provenance store.

```sh
uv run --locked python -m teadata.scripts.refresh_peims \
  --store /path/to/retained/provenance --config teadata/teadata_sources.yaml \
  --config-sha256 CONFIG_SHA256 \
  --source peims_special_education_by_primary_disability 2023 \
  --source peims_special_education_by_primary_disability 2024 \
  --source peims_special_education_by_primary_disability 2025 \
  --source peims_special_education_by_primary_disability 2026 \
  --output /path/to/new/primary-disability-candidate
```

Use the candidate's `provenance` subdirectory for exact source parity. Separate
publisher HTML selections can independently verify fields and statuses; a
category omitted in an HTML view remains outside that witness's coverage.

### Native fields with retained technical support

An optional `column_support` in a native leaf contract separates real reviewed
publisher-header fields from physical raw/status/row-context columns. Each
`fields` entry names a normalized public field and its exact `raw` companion,
optional `status`, and optional field-specific `auxiliary` columns. Ordered
`context` columns carry only shared row/grain/locator information. These names
form one disjoint partition with the public fields and account for the complete
physical Arrow schema. Technical columns receive no invented publisher codes,
labels, positions, or additional research-variable entries. Extracting a district
ID from a combined name/number label is a recorded transformation; the original
label remains in its raw companion.

For these leaves, `variables()` and `field_metadata()` return detached `support`
pointers. `resolve_artifacts()` automatically selects a requested normalized
field's raw/status/auxiliary companions, required row context, and keys. It does
not select unrelated fields' support. Normalized count fields require both raw
and status columns: nullable values alone cannot distinguish suppression from
missing data. Given an exact selected `EditionKey` and count field:

```python
from teadata.values import measure

variable = next(row for row in catalog.variables(edition=key)
                if row["field"] == count_field)
plan, = catalog.resolve_artifacts([(key, count_field)])
table = release.analytical_dataset(plan["artifact"].identity).to_table(
    columns=list(plan["columns"]))
support = variable["support"]
raw = table[support["raw"]][0].as_py()
status = table[support["status"]][0].as_py()
value = measure(raw, catalog.policy(key.dataset, edition=key),
                unit="count", minimum=0)
assert value.status.value == status
```

The existing value policy remains the interpretation authority. Zero remains
observed; a suppressed token and a missing token may both have a null normalized
value and retain distinct statuses. Source-preparation/producer qualification
binds those transformations to the pinned processing recipe and inputs. The
native writer checks status vocabulary, value-presence consistency, and support
types; it does not invent or reapply a second masking policy. Publisher totals,
details and separators still require their explicit row-kind scope before any
aggregation. Schema3/4 scalar measurement APIs remain unavailable; selected
native projection and canonical `values.measure(raw, policy, ...)` are the
documented route. Existing leaves without `column_support` retain their original
contract bytes, field discovery, and projection behavior. This contract support
does not itself activate transfer datasets or qualify a new release.

### Publisher source qualifiers

`DatasetMetadata.source_qualifiers` is optional, frozen source metadata. It
distinguishes the `sof`, `peims_financial`, `accountability`, and
`ccmr_outcomes_bonus` families without
creating another provenance registry. A known publisher state names an existing
reviewed source reference and its retained acquisition evidence. The ordinary
catalog/reference gates verify that binding; storing a label does not establish
external field correctness or successful release qualification.

For an exact selected edition with these declarations:

```python
metadata = catalog.metadata(key.dataset, edition=key)
qualifiers = metadata.source_qualifiers
observations = catalog.acquisitions(key.dataset, edition=key)
field = catalog.field_metadata(selected_field, edition=key)
if qualifiers is not None:
    publisher_status = qualifiers.publisher_release_status
    publication_run = qualifiers.publication_run_id
    row_run_column = qualifiers.row_run_column
    financial_basis = qualifiers.financial_basis
    graduate_class_year = qualifiers.graduate_class_year
```

The same detached qualifier data appears in `metadata.to_dict()`, acquisition
`source_metadata`, and `field["metadata"]`. SOF publication run and the actual
per-row run are distinct: mixed row runs are retained, never rewritten to the
advertised publication run. A declared `row_run_column` must name a real
publisher-bound physical field or existing shared leaf context. Selecting a
field automatically projects that column, and `field["support"]["row_run_column"]`
identifies it. It does not add a key, copy cells into entity metadata, or load
unrelated fields. Source editions without a declared row-run column do not
acquire one by inference.

PEIMS `financial_basis` is explicitly `actual` or `budget`; SOF and accountability
publisher release wording is retained verbatim, including preliminary, near-final
or other source-specific labels. It is not a universal status enum or our
processing PASS/HOLD. Publication run IDs are explicit strings, not numerical
ordering rules. Edition identity, source periods, publisher release state,
acquisition time and processing qualification remain separate. Unknown values
stay unknown. Earlier immutable metadata, receipts and leaf semantic hashes
retain their original bytes when `source_qualifiers` is absent. These APIs do
not activate or qualify a new financial dataset.

For `ccmr_outcomes_bonus`, `graduate_class_year` is an explicitly declared
annual-graduate class year, validated as an integer from 1 to 9999. It requires
the existing reviewed source reference, as does known publisher release wording
such as `Early` or `Final`. It is distinct from a four-year graduation cohort,
the outcome-data windows, a calendar observation year and a funding fiscal year;
none of those are inferred from it. Keep Early and Final source contexts
separate, and retain an unknown measurement period when its window is not
established. The family does not accept SOF run or PEIMS financial-basis fields.
An absent class year remains omitted, including on existing qualifier families;
their serialized metadata and leaf semantic hashes remain unchanged.

### PEIMS Single File Financial Actuals

The source-only `peims_financial_single_file_actuals` dataset catalogs the
district and charter account archives for fiscal years ending 2013 through
2025. Each year has two separate tables at district scope. The seven account
codes form the unique row key within each table and exact source revision.
`financial_unit_code` can identify an administrative unit, so it cannot serve
as a campus identifier on its own. The row fund-year code and update date are
retained separately from the archive's fiscal edition.

`actual_amount` preserves the signed, whole-dollar amount as published, with
the raw token, observed status and CSV record number. The historical dictionary
describes `ACTAMT` in budget terms and says zero rows are absent. The current
publisher listing identifies the FY2023–FY2025 ZIPs as actuals, and their CSVs
contain explicit zeros. Release finality is unspecified. Reconciliation to derived
reports and signed district audits is a separate qualification step. TEA's
listing schedules FY2026 actuals for spring 2027 and currently offers FY2026
budgets. [TEA download listing](https://tea.texas.gov/about-tea/state-funding/state-funding-reports-and-data/peims-single-file-financial-data-downloads)

For an August 31 to June 30 fiscal year-end change, TEA requires a ten-month
signed audit and a twelve-month PEIMS submission in the transition year.
Establish each district's reporting window before comparing financial totals.
The signed audit's Instruction line is an all-program control. It cannot
reconcile a particular program intent code without separately aligned evidence.
[TEA fiscal year guidance](https://tea.texas.gov/data-reports/financial-compliance/fiscal-year-start-date)

Build an opt-in candidate from the exact retained archives and reference
receipts. The writer streams each CSV into Parquet and compares every row on
readback. Select the exact edition and project account and measure columns with
the Arrow dataset API. The account leaves stay outside default entity hydration.

For a reviewed pre-FY2023 actuals archive with unsorted keys, the packaged and
supplied source profiles must bind the same exact archive and declare
`key_order: publisher` for its sector. The producer keeps publisher row
order and record numbers, checks the full account key for duplicates on the
staged leaf, and removes its temporary DuckDB files before installation.
An unexpected token, duplicate key or resource failure blocks the candidate.
The FY2013 through FY2022 district and charter account archives have
exact source profiles. The publisher's ZIP-size labels for FY2019 district
and FY2022 charter differ from the retained files linked by that listing.
The exact linked files can be replayed in an unpublished native candidate.
TEA's [independently listed text exports and dictionaries](https://tea.texas.gov/about-tea/state-funding/state-funding-reports-and-data/peims-multiple-file-financial-data-downloads)
match all 4,872,439 FY2019 district account records and all 359,286 FY2022
charter account records in those files, including their update dates after
decoding the text date representation. The original ZIP size labels remain
part of the evidence. Cross-report controls, longitudinal comparability,
and public release admission are separate steps.

The [PEIMS summary workbook](https://tea.texas.gov/about-tea/state-funding/state-funding-reports-and-data/peims-financial-data-downloads)
supplies 48,236 published instruction and guidance and counseling controls
for district and charter General Fund and All Funds measures in FY2013–FY2022.
The [annual workbooks](https://tea.texas.gov/about-tea/state-funding/state-funding-reports-and-data/peims-financial-standard-reports)
provide 28,816 overlapping controls in FY2017–FY2022. General Fund and
charter All Funds matched directly. Every district All Funds difference
equaled the contribution from capital-project fund 699. Applying that
exclusion only to the comparison reproduced the published figures.
This is an empirical result for the checked measures and editions. The
raw account leaves retain the full fund data.

For FY2014, the district archive preserves the literal `NUL` financial unit code in two
rows for district `071902` and three for district `123910`. TEA's FY2014
multiple-file lookup defines those district/unit pairs as No Cost Center.
Use the edition's data-dictionary reference for the lookup and its archive
citation for the original CSV. The charter archive uses its separate publisher
account layout. Cross-report controls and comparisons across years require
separate qualification. [TEA multiple-file archive listing](https://tea.texas.gov/about-tea/state-funding/state-funding-reports-and-data/peims-multiple-file-financial-data-downloads)

```sh
uv run --locked python -m teadata.scripts.refresh_peims_actuals \
  --store "$TEADATA_PROVENANCE_DIR" \
  --config teadata/teadata_sources.yaml --config-sha256 "$CONFIG_SHA256" \
  --year 2023 --year 2024 --year 2025 --output "$ACTUALS_CANDIDATE"
```

#### Actual PWR operating-dollar controls

Run the scoped comparison against the [FY2023 Actual PWR workbook](https://tea.texas.gov/data-reports/financial-reports/school-finance-reports-and-data/2023-actual-pwr.xlsx), the [FY2024 Actual PWR workbook](https://tea.texas.gov/data-reports/financial-reports/school-finance-reports-and-data/actual2024-info-gen-all-w-fb.xlsx), and the [FY2025 Actual PWR workbook](https://tea.texas.gov/about-tea/state-funding/state-funding-reports-and-data/actual2025-info-gen-all.xlsx).

```sh
scripts/check --actual-pwr-controls --native-release "$ACTUALS_CANDIDATE/release.json" \
  --native-pin "$ACTUALS_MANIFEST_SHA256" --source-store "$PWR_PROVENANCE_DIR"
```

Use the candidate's own `provenance` directory for account raw bytes and receipts.
For the separate PWR store, copy the following tracked records to its `records/`
directory. Download each record's `requested_url`, verify the exact
`artifact.sha256` and `artifact.size_bytes`, and save the verified bytes in
`objects/<artifact.sha256>`. Retain the recorded acquisition and add a new
receipt separately if reacquiring a different publisher revision.

- FY2023 `2beb638ee1da5351a69e715b8dc6ac30dedfe8284c44ecdead5895efd8cd4bfa`
- FY2024 `f62a3201b892c354edcac791126075b1e8be4b27ec5e060d56aedb38e4bc14fe`
- FY2025 `f8a3128a833512452dfaef9af8030f07854f7f02fe8c2fa69d7f157c5d109b23`

`PASS_REVIEWED_ACTUAL_PWR_CONTROLS` means that raw account fidelity passed for
the three district leaves and every Independent ISD's published **Students with
Disabilities (PICs 23,33,43)** operating-dollar cell matched in both fund
groups. This is 2,028 comparisons in FY2023 and 2,026 each in FY2024 and FY2025. The raw
district roster must match the publisher's Independent and Common rows, and
the two workbook sheets must agree on classifications. The Common and charter
rows are outside the dollar comparison. The FY2024 physical All Funds sheet
`2024 AF Act` carries the publisher's distinct `TAB NAME` value `23_24 AF Act`.

The calculation uses objects 6100–6499 and excludes functions 71, 81, 91, 93,
97 and 99. General Fund uses funds 100, 101 and 199 and is included in All Funds.
Excluding capital-project Fund 699 reproduces these three frozen PWR All Funds
presentations. The report counts nonzero excluded Fund 699 contributions
separately. This empirical scope rule applies to this control only and leaves
the original account values intact. The FY2024 notes explicitly mention Fund
699 for operating revenue. The expenditure scope was established by the dollar
comparisons above. [FY2024 Actual report methodology](https://rptsvr1.tea.texas.gov/school.finance/forecasting/financial_reports/AbtAct24.docx) and [FY2025 Actual report methodology](https://rptsvr1.tea.texas.gov/school.finance/forecasting/financial_reports/AbtAct25.docx).

The same replay separately compares **Dyslexia or Related Disorder Services
(PIC 37)** using the same objects, function exclusions, fund filters and
Independent ISD roster. The `dyslexia_pic37` report contains 6,080 additional
publisher comparisons and retains its own Fund 699 counts. PIC 43 remains in
the published Students with Disabilities line. PIC 37 alone measures spending
coded to that line in each edition. Total dyslexia spending, the combined
allotment compliance measure, and cross-year comparability under changing
coding guidance require separate evidence. [TEA accounting guide, PIC 37 and 43](https://tea.texas.gov/data-reports/financial-accountability/fasrg/fasrg19-module1-far-appendices-0.pdf#page=226) and [TEA state allotment guidance](https://tea.texas.gov/data-reports/financial-compliance/state-allotment-programs).

Both presentations use PEIMS. This result leaves full-bundle semantic
qualification, signed-audit reconciliation, the narrower PIC 23+33 totals,
per-student rates and release activation outside its scope.

### PEIMS Single File Financial Budgets

`peims_financial_single_file_budgets` provides opt-in FY2026 district and
charter account tables. The producer shares the account reader with actuals
and requires the publisher's literal `BUDGAMT` column, explicit budget basis,
and the budget edition's own source receipts. `budget_amount` is a signed,
whole-dollar budget value. Raw amount, status, physical record number and
seven account codes are retained as in the actuals tables.

The FY2026 budget report notes use actuals wording and cite October 2022
membership. The archive listing and year-specific BudgetAmount definition
establish the budget basis and dollars. Per-student amounts, publication date,
and finality remain unassigned. The separate FY2026 Budget PWR provides
an independent Instruction control using functions 11 and 95 and objects
6100–6499. This control covers budgeted dollars and leaves reconciliation to
signed audits outside its scope. [TEA financial reports](https://tea.texas.gov/about-tea/state-funding/state-funding-reports-and-data/peims-financial-standard-reports)

```sh
uv run --locked python -m teadata.scripts.refresh_peims_budgets \
  --store "$TEADATA_PROVENANCE_DIR" \
  --config teadata/teadata_sources.yaml --config-sha256 "$CONFIG_SHA256" \
  --year 2026 --output "$BUDGET_CANDIDATE"
```

### Qualifying reviewed native bundles

For normal entity builds, `options.native_sources` accepts pinned two-field
selections as described in [the enrichment guide](enrichment.md#observations-across-school-years).
To obtain the equivalent complete descriptor programmatically:

```python
source = DataRelease("/path/to/native/release.json", offline=True,
                     expected_sha256=trusted_manifest_sha256)
ref = source.native_source_ref(location="staff-native.json")
print(ref.to_dict())
```

This metadata-only method reads the already opened catalog index, not observation
leaves or edition/schema payloads. It preserves all exact edition, scope, grain
and revision identities. It does not stage files, qualify values or publish data.
Entity releases already expose their attached descriptors as
`release.catalog.native_sources`; they cannot themselves become native inputs.
The expanded descriptor contract and ordinary lazy query paths remain unchanged.

The offline gate admits the reviewed native profile supplement, the separate
PEIMS primary-disability candidates, and the exact schema-4 profile
composition. Supply the trusted manifest SHA-256 for the bundle and its retained
source store.

```sh
scripts/check --native-release "$NATIVE_RELEASE" --native-pin "$NATIVE_SHA256" \
  --source-store "$TEADATA_PROVENANCE_DIR"
```

The existing schema-4 profile supplement retains its six 2025–26 PEIMS
Enrollment and program leaves and three district-transfer editions. It checks
raw parity and independent publisher reports from the supplied store using
`teadata/reference_cases/native_peims_transfers.json`.

The standalone [historical PEIMS student candidate](peims-sources.md#publisher-comparisons)
covers 18 leaves for 2022–23 through 2024–25. It requires the exact schema-3
manifest in `teadata/reference_cases/native_peims_historical.json`, the
candidate's bundled parity evidence, and the independent report store.

The schema-3 primary-disability candidates qualify only with the exact
manifest digest in `teadata/reference_cases/native_primary_disability.json`.
The 2022–23 through 2025–26 gate checks eight state and district leaves using the candidate's bundled
`provenance` directory and reads independent Austin and Texas HTML reports
from the supplied store. The 2022–23 and 2023–24 Austin HTML views omit
Developmental Delay. The gate reports those cells as outside HTML witness
coverage and compares their actual CSV tokens during raw parity.

The historical gate separately checks all 20 state and district leaves for
2012–13 through 2021–22, including the first four years' derived district
classifications. It compares the reported columns of one independent Austin
report and one Texas report for each edition. Several HTML reports omit a
disability category that is present in the CSV. The gate lists those
omissions as outside the HTML witness coverage.

The composed profile manifest is pinned in the primary-disability registry and
uses the same reviews for all 17 constituent editions. Supply one
content-addressed store containing the complete original source receipts and
bytes for both constituents and their independent TEA reports. The gate
checks the original leaf and processing identities and verifies that the
externalized disability metadata matches the reviewed inline metadata.

The same command admits the exact standalone PEIMS staffing and SPP Indicator
11 candidates listed in `teadata/reference_cases/native_staff_spp.json`. Keep
each candidate's bundled `provenance` directory beside its manifest and pass
the separate store containing its TEA HTML witnesses with `--source-store`.
Each staffing candidate compares its retained CSV cells using the typed source
verifier, then checks native values against eight independently selected Texas
and Austin staffing reports. The 2018–19 through 2021–22 candidate preserves
the original archive receipt IDs in its lineage. It is qualified as a standalone
candidate and awaits attachment to a published parent. Its four direct Texas
reports are separate from the four statewide-by-district extracts.
The archived criteria first explicitly exclude contracted staff in 2019–20.
The 2021–22 district-name bytes retain trailing NUL padding. The source notes
for the 2012–13 through 2017–18 extracts do not establish why some figures use
a period, so those editions remain outside the qualified staffing series.

Indicator 11 replays the native projection from
all 40 original regional workbooks, including raw tokens, typed values,
statuses and physical source locations. Seven separate TEA district reports
check the published rates and target flags. The Austin 2024–25 witness
retains both displayed rates, 99.6% in the workbook and 99.62% in the
individual report. Its exact receipt allows that documented difference in
display precision. No general tolerance is applied.

The two exact FY2026 budget manifests in
`teadata/reference_cases/native_budgets.json` use the same custody arrangement.
The gate streams both retained ZIPs and compares every account cell, signed
amount, status and record location with the native leaves. It also checks
General Fund and All Funds Instruction against the separately acquired TEA
Budget PWR workbook for every district and charter LEA in those archives.
That independent comparison covers Functions 11 and 95 and objects
6100–6499. Reconciliation to signed audits or other actuals products requires
separate evidence.

The reviewed FY2025 Federal Report Card and 2024–25 TAPR Staff Information
bundle uses the same command. Pass a single retained source store with the
original processing closures, publisher bytes and independent reports from
both constituents. Qualification replays all FRC values, raw tokens, statuses
and source rows at Texas, district and campus scope. Texas comes from the
direct state report. Separately selected district and campus reports check
eight published cells each. The staff editions compare all raw CSV cells and
original-header exports. Only the four campus and five district measures
listed in the independent staff comparison receive semantic coverage. The
other staff columns are retained for raw fidelity.
An entity release can attach this exact reviewed bundle through its native
catalog. Keep the child manifest and its provenance store adjacent for the
offline entity release check. That check replays both constituents and its
receipt is bound to the retained source bytes.

All modes verify the complete reviewed scope, manifest, metadata, leaf bytes
and processing receipts, then require raw and typed parity and independently
acquired TEA comparisons. Missing evidence or mismatches prevent qualification.
The result records each check separately. Publication and profile activation
remain separate operations.

Standalone qualification and the normal entity release gate select the same
reviewed source plan. An attached staffing, evaluation, budget or PEIMS/transfer
candidate therefore receives its existing exact source checks rather than a
separate parent allowlist. This does not attach a candidate or make its fields
available in a previously published release. Actual PWR and course control-only
checks remain separate; passing those checks is not full native qualification.

For a composed release, retain each child locally with an adjacent `provenance`
store containing its complete processing evidence and independent publisher
reports. The gate does not search other directories or fetch missing evidence.
Check receipts record evidence separately under each child manifest pin, including
multiple children of the same family. Capturing or reusing a receipt rehashes the
required retained records and bytes; it does not rerun semantic replay. Missing
or changed raw data, processing outputs or publisher witnesses invalidate reuse.

If the entity manifest references a published child URL, pass an explicit local
evidence map alongside the retained entity release:

```sh
scripts/check --release /retained/release.json --native-evidence /retained/evidence.json
```

The map uses `schema_version` 1, the exact `parent_sha256`, and a `manifests`
object keyed by every remote child manifest's SHA-256. Its values are local
manifest paths relative to the map, with an adjacent `provenance/` store for
each. Adjacent child references in the entity manifest keep their existing
paths. Verification checks the selected children's manifest pins, builds,
editions, files and publisher evidence offline. The map applies only to release
qualification and leaves published download locations intact. Provide the same
map with `--verify` or `--verify-latest` to recheck the corresponding receipt.

## File organization and names

TEA Data uses the following project conventions. They apply the consistency,
descriptive context, documented organization and unique identifiers discussed by
[Harvard](https://guides.library.harvard.edu/hgsefilenaming),
[Princeton](https://researchdata.princeton.edu/research-lifecycle-guide/data-acquisition/file-organization)
and [Stanford](https://guides.library.stanford.edu/c.php?g=1186700); those guides
describe best practices, not one mandated universal naming schema.

| Namespace | Existing name or identity | Authority |
| --- | --- | --- |
| Retained original bytes | `provenance/objects/<byte-SHA-256>` | Exact bytes; descriptive discovery comes from the receipt and catalog. |
| Acquisition and processing receipts | `provenance/records/<record-SHA-256>.json` | Canonical receipt identity, including its actual observation and typed parents. |
| Logical source editions | `EditionKey(dataset, edition, revision_sha256, scope, table, grain)` | Qualified source identity; the revision binds ordered input bytes. |
| Native leaves and external metadata | `<leaf-contract-SHA-256>.parquet`; `<resource-byte-SHA-256>.json` | `ArtifactRef` separates contract identity from physical byte identity; metadata descriptors bind their own bytes. |
| Release bundles | `<role>_<build_id>.pkl.gz`, `.sqlite` or `.parquet`, beside `release.json` | The release manifest binds roles, exact names, bytes and one build identity. |

Opaque internal CAS names remain useful unique identifiers. Dataset titles,
periods, publisher state, source URLs and exact edition selections in the same
catalog supply their descriptive context. An artifact's retained basename may
be chosen during acquisition; it is not automatically the publisher's original
attachment name. Retained URLs and response headers provide separate evidence.

Use ISO dates such as `YYYY-MM-DD` when a known date is needed, with its meaning
documented. Unknown publication dates stay unknown; an acquisition timestamp
must not supply one. A mixed-period release snapshot has no implied global
source year. Future display or download labels should derive from the existing
`EditionKey` and `DatasetMetadata`, using the existing publication name/location
guards. These conventions introduce no name registry or aliases and do not
rename datasets, retained evidence or published assets.

## Private school-finder listings

The private producer selects the latest curated `tefa` edition independently of
the public build year. Catalog key `2027` identifies the official Comptroller
school-finder snapshot for the stated 2026–27 program school year. It includes
only records explicitly tagged `Schools`, `Private School`, and `EFA-Eligible`;
these are directory listings, including pre-K and online providers. They do not
establish one listing per physical campus, all Texas private schools, actual
student enrollment, payments, approval dates, or governing public districts.
The snapshot's actual download time is retained separately from unknown
publisher publication/revision dates, upstream as-of time, and reuse license.

One `reader.columns` contract preserves all 16 publisher fields under
`tefa_listing_*` names, including original arrays, nested objects, nulls, and
coordinate values. Exact source IDs and names also project into the existing
`Campus.source_id` and `Campus.name` attributes; the latter uses the model's
existing uppercase presentation normalization. The namespaced source name
retains its original case. IDs remain opaque and
case-sensitive in the `tefa` namespace; matching names or addresses do not merge
listings or prove continuity with older identifiers. Common address, website,
and display-grade presentation fields derive only from those source fields.

An online-only listing has no physical map point even when the source supplies
coordinates. Local-capable listings use valid supplied coordinates without
geocoding, axis swapping, or sign repair. A Texas address with nonnegative
longitude or nonpositive latitude is quarantined from mapping; its raw
coordinates remain available. Missing, online-only, invalid, and unverified
source-provided points have distinct `private_listing_location_status` values.
Unrecognized or reversed display-grade ranges remain unknown in `grade_range`,
with the original label and `private_listing_grade_status` retained. Private
listings remain outside public TAPR, accountability, and finance populations.

The legacy `2025` spreadsheet remains accessible only through its explicit
`source` reader profile for historical research. Its original acquisition URL,
download date, and reference period remain unknown. It is not a fallback for the
official roster and is not retroactively attributed to the Comptroller. Older
released catalogs retain their original source contract and identities.

## Arrow analytical datasets

New schema-2 releases materialize the canonical scalar catalog once, from the
completed immutable entities SQLite artifact. They add campus and district
Parquet cells, named entity attributes, and a source/definition table. Source
hydration, canonical evaluation, and Arrow writing are timed separately in the
processing receipt's `diagnostics.analytical`. Stable source/count checks remain
in `validation.analytical`; measured runtime durations are per-run evidence,
not deterministic scientific validation. No second masking interpreter runs
during a scan.

```python
import pyarrow.dataset as ds
from teadata import current_release
from teadata.analytical import measurement_from_row

release = current_release()
cells = release.analytical_dataset("campus")  # ordinary Arrow Dataset
selection = (ds.field("kind") == "metric") & (ds.field("name") == "enrollment")
for batch in cells.to_batches(
    columns=["entity_id", "value_integer", "status", "reason", "dataset", "period"],
    filter=selection, batch_size=4096,
):
    pass  # pass a standard Arrow batch to pandas, Polars or a database loader
sources = release.analytical_dataset("sources")
attributes = release.analytical_dataset("campus_attributes")
path = release.artifact("campus_analytics")  # standard Parquet path
catalog.field_metadata(catalog.source_for_metric("enrollment", "campus")[1])
```

Cells use named `field`/`metric`, `dataset`, report `dataset_period`, effective
field `period`, `field_year`, `status`, `reason`, policy and unit columns. Source
rows include acquisition dates and URLs, dictionaries, glossaries and masking
references as native Arrow structs/lists, plus complete archival receipt JSON.
Known opaque fields retain catalog provenance; an unbound field has an unknown
period rather than a year inferred from its name. Derived attributes bind the
entities artifact, without inventing per-attribute source periods.

Raw, interpreted value, and presentation columns have explicit typed lanes.
Integers fitting Int64 remain native integers; wider integers use a separately
tagged canonical decimal lane, never a float. Raw dict/list JSON preserves
insertion order and nested types. Signed floating zero and integer versus float
disclosure bounds survive transport. `raw_present` means actual source-key
membership for field rows and is null for metric rows, whose absent-key
attribute fallback is evaluated by the canonical scalar API. Private school
not-applicable results can retain the actual source raw cell while their sparse
Measurement keeps its canonical null raw value. `measurement_from_row()`
materializes that scalar object only when requested; it does not reclassify.

Source-boundary values must be normalized JSON types accepted by EntityStore.
Arbitrary Python objects remain supported only through the scalar APIs. There
is no object-dtype column or request-time scalar fallback for a missing read
model. Older four-artifact schema-1 releases remain readable through source
APIs; explicit analytical requests require a rebuilt release.

Each Parquet footer binds schema version, role, build ID, catalog checksum,
entities checksum and actual producer code/lock/runtime inputs, separately from
the source catalog's processor ancestry. Catalog, enumeration and hydration use
one store-owned immutable SQLite connection with percent-safe file URIs. Before
publication the producer refuses WAL/journal sidecars or changed main-file
signatures/checksums. EntityStore uses one strict JSON decoder everywhere:
nullable SQL/JSON null becomes empty metadata, while malformed/nonobject JSON,
nonfinite numbers and unsupported integer conversion limits raise ContractError
rather than silently dropping source keys. The final manifest owns child checksums;
children do not contain their final manifest checksum, avoiding a hash cycle.
Verification rejects mixed sources, schemas, roles and row counts before
returning a standard Arrow Dataset. Release-local ordinals are optimization
columns; named public columns suffice for ordinary research queries.

The TAPR profile policy distinguishes primary suppression (`-1`), complementary suppression (`-3`), and invalid or unreasonable reported results (`-2`). There are no universal numeric bounds for those tokens. Year-specific masking references are retained with the contract. Unreviewed masking methodology blocks a build using that policy. Generic dataset reference periods describe the report; complete field-level dictionary review remains part of each dataset intake.

## Charter transfer estimates

The model remains `observed sum + 5 × suppressed flow count`, at origin-campus/destination-campus grain. Observed totals, protected counts, modeled contributions, and the model identifier stay separate. Five is the historical midpoint scenario, not a TEA disclosure bound or a confidence interval. Larger counts may also be masked. Missing, invalid, or unresolved flows are not silently assigned five. See the [versioned methodology](https://github.com/adpena/teadata/blob/c5cd4fe8b24d61bdcfe0f92faad3e7074f1d34d2/teadata/methodologies/charter-transfer-midpoint.md).

Unresolved entity joins are retained for investigation and block release publication. Affected complete totals and estimates are unavailable; the observed partial sum remains inspectable. The initial migration found 59 transfer rows for Rocketship Explore EL (`220820102`) absent from the spatial roster despite a matching TAPR record. The reporting roster now supplies historical entity identity and classification independently of geometry. Missing geometry does not discard analytical rows or invent coordinates. This repair does not establish an active/closed date or complete the dataset refresh.

## Rebuild from retained inputs

```bash
uv sync --locked --all-extras
# Set TEADATA_DATA_DIR if data is outside teadata/data/.
uv run python -m teadata.sources teadata/teadata_sources.yaml --all-versions --fetch-references
scripts/check
uv run python -m teadata.load_data
```

Source observation is explicit. It archives existing bytes without inventing original download dates. Metadata improvements preserve earlier actual download receipts for the same bytes alongside the new observation. Reference HTTP requests happen only with `--fetch-references`; builds make no implicit network requests. Local methodology files are versioned and archived. Changing reviewed methodology bytes requires explicit review and a changed `reviewed_sha256`; observation cannot approve that change. Receipts under `provenance/records/` are immutable and tracked; raw content-addressed objects under `provenance/objects/` are retained separately. Original acquisition URLs, download dates, licensing, and upstream transformation lineage remain unknown where migration evidence is insufficient. Local observation dates are not freshness evidence.

New retained-format builds embed the complete selected receipt graph, including
historical acquisition parents, nested reference receipts and processing inputs.
The explicit release qualification gate verifies that embedded graph with the
same canonical record checker before opening release artifacts. This checks
record identities, typed references and graph integrity; it does not establish
historical artifact availability or publisher authenticity. Existing consumer
constructors remain unchanged, and original receipt bytes and unknown timestamps
are preserved.

A changed ordered header layout fails its column schema. Review the source dictionary, parser, period, units, masking rules, and joins before updating that resource and its review hash. Do not replace a schema simply to silence a failure. The processing receipt separates structural coverage and join checks from pending source review; structural success is not researcher-grade certification. Current processing starts from the retained curated inputs; recovering and validating every upstream download/transformation is the next dataset-by-dataset audit.

Repeat-build comparisons apply to the recorded producer environment. Spreadsheet numeric inference can differ by one floating-point unit between operating systems, even with the same Python package versions. The current dependency migration preserves the retained macOS producer's analytical values exactly; it does not establish cross-platform floating-point identity. Dataset intake must review numeric parsing explicitly rather than silently accept comparison tolerances or change conversion rules. The catalog currently records Python, platform, and selected package versions; native-library versions and installed-wheel identities remain additional provenance work.

The AskTED adapter discovers archive controls from publisher year/season labels, verifies the response attachment year/season and enrollment header periods, and records its code identity. It acquires evidence without activating a configured dataset. The HTTP client bounds transfers/retries and honors `Retry-After`, deferring acquisition if the requested wait exceeds its limit. Publisher archive labels alone do not establish a bitemporal snapshot; row update dates and enrollment periods require separate review.

The builder sets `PYTHONHASHSEED=0`, records code and lockfile content identity and software versions, uses deterministic entity IDs, and writes deterministic gzip framing. It stages the entire bundle, verifies artifact bindings and a processing receipt, and atomically replaces the release pointer only after success. A failure leaves the previous pointer active. Exact-byte reproducibility is gated by publication refusing conflicting artifact bytes for an existing build identity; source and environment identities must match when comparing runs.

`TEADATA_CONFIG`, `TEADATA_PROVENANCE_DIR`, and `TEADATA_OUTPUT_DIR` select alternate build locations. Defaults are portable. The default build output is `teadata/.cache/`. Select an unpublished local build explicitly with `TEADATA_RELEASE`; generating it does not activate the packaged software default. Older tracked assets remain explicit fixture/rollback inputs.

### Rebuilding a core with attached sources

In 0.0.220 the entity core declares 32 attachments and its parent adds 99.
Use `release.native_sources` for the complete ordered selection. Reading
only the parent JSON would omit 32 sources. Eight locations in this example
are relative. Resolve each against the manifest that declared it before
moving it. A local copy of the parent alone cannot resolve those URLs.

When rebuilding the entity core, verify the new core with its retained
evidence. Then compare the full ordered source records in the old and new
selections, including resolved locations, manifest hashes, build IDs and
edition keys. Check intended differences against the release notes. A
matching list confirms selection only. It does not verify observation
values. A change to entity data gives downstream profiles a new build
identity. Rebuild and verify dependent snapshots before switching readers.
Keep the previous manifests and snapshots for citations and rollback.

## Runtime and rollout

Set `TEADATA_RELEASE` to a local manifest or `TEADATA_RELEASE_URL` to a
version-pinned remote manifest URL. Software 0.0.159 requires that explicit
selection: its wheel contains code/contracts but no default manifest or data.
Its source-checkout fallback is the historical `teadata/.cache/release.json`,
whose Git LFS artifacts must be hydrated; that graph lacks the sixteen native
attachments of the published normal 159 release.

Software 0.0.160 replaces that implicit historical fallback with a
small packaged `default_release.json`. It selects one qualified normal release
by a fixed versioned URL and manifest hash, identically in a checkout and wheel.
It neither looks up “latest” nor embeds the full data corpus. Its only wire keys
are `schema_version` (integer `1`, not Boolean), `url` (the official versioned
HTTPS manifest URL) and `sha256` (64 lowercase hex characters). The finalized
normal160 selector uses
`https://github.com/adpena/teadata/releases/download/v0.0.160/release.json`
with SHA-256
`1d0ff6904ef4b259562f4ec750a082b90226bf05f48a5e871c937b481f89df0a`.
That ordinary normal build preserves 13 base inputs and 16 prior children and
adds the qualified FY2026 district/charter budget child. It passed all 17 source
gates and bounded actual-parent Arrow/DataFrame/CSV/XLSX/SQLAlchemy checks.
During two-phase development only, `sha256: null` denotes an unfinalized selector
and raises `ContractError` before cache/network access; it is not a valid release.

Priority is an active `using_release` context, then explicit `TEADATA_RELEASE`,
then explicit `TEADATA_RELEASE_URL`, then the packaged pin. A stray environment
hash cannot replace the default's trusted hash; a mismatch fails configuration.
Historical explicit selections retain their own pins. Missing/malformed defaults
fail instead of selecting the historical cache. Tests and local build consumers
select fixture manifests explicitly. `DataEngine.load_default()` loads the
selection; bare `DataEngine()` remains an empty constructor. Importing the
package and constructing an empty engine do not fetch data.

For HTTP delivery, publish the unchanged manifest and hash-bound files adjacent
under one base URL, such as a GitHub Release asset directory. Raw GitHub URLs
for Git LFS files serve pointer text and fail checksum validation. Remote files
are cached by content hash and verified before use. A process pins a remote
release until restart; requests and rebuilds pin one release for their duration.
Pinned manifest downloads use the manifest SHA-256 as the cache key. Distinct
pins for one URL can coexist, and the same pinned bytes can be read from one
cache entry when selected through a mirror. Relative file and attachment
locations still resolve against the selected URL. Existing URL-keyed cache
entries remain readable when their bytes match the pin. An unpinned fetch
refreshes a separate URL slot. A pinned offline reopen can use those bytes
while they still match the requested pin. Download with an explicit pin when
retaining multiple revisions.

For a deployment that can download at build time, set `TEADATA_RELEASE_URL` to
the manifest URL and `TEADATA_RELEASE_SHA256` to its trusted lowercase SHA-256. Run
`current_release().verify()` at build time with `TEADATA_RELEASE_OFFLINE=0` to
populate and verify the cache. Use the same URL, pin, and cache location with
`TEADATA_RELEASE_OFFLINE=1` at runtime. The reader uses the cached remote
manifest and checks its pin in each new process. Missing or corrupt cached
files fail when the reader verifies or opens them. The offline setting defaults
to `0` and accepts only `0` or `1`. The manifest pin also applies when
`TEADATA_RELEASE` selects a local file. Use `release.manifest_sha256` to pass the
identity of the loaded manifest to a background job. When reopening a saved
release, `teadata.release.release_offline()` provides the scoped or configured
offline policy without opening the active manifest.

Concurrent callers sharing one `DataRelease` verify each artifact under a
process-local content-hash lock. Successful verification is reused only while
the artifact path and file signature still match; other artifacts can verify
concurrently. Leaf descriptors retain independent semantic checks even when
they reference the same bytes. Failures release the lock and remain retryable.
These locks are transient: copying, pickling and POSIX forking recreate them,
and separate release instances do not share verification results.

The reader rechecks the file signature after hashing and semantic validation
before accepting an artifact. On Windows with Python 3.11, file metadata cannot
reliably identify a same-size rewrite with a restored modification time, so
every access hashes and validates again. That platform fallback does not
guarantee detection of every modification during a read. These checks also do
not make a returned pathname immune to subsequent external changes. Offline
access still uses only retained verified cache files; locking never enables a
network fallback.

The application requires the coordinated library version, schema migrations, and release manifest. Publish and pin those together before deployment. Never merge the app against an older library tag. Preserve the previous deployed code and data bundle for rollback. The migration's missing joins, unreviewed documentation, unknown original download dates, and incomplete upstream lineage must remain visible; they prevent claiming this baseline has completed researcher-grade dataset certification.
# Catalog inspection and comparison

Software v0.0.156 introduced `catalog_inventory()` and `catalog_diff()`.
The immutable data release can remain v0.0.155. Open exact pinned releases, then
inspect or compare their existing catalog without creating an engine:

```python
from teadata.release import DataRelease

before = DataRelease("/retained/older/release.json", expected_sha256=older_sha, offline=True)
after = DataRelease("/retained/newer/release.json", expected_sha256=newer_sha, offline=True)
index = after.catalog_inventory()
changes = before.catalog_diff(after)  # before -> after
```

Both return detached, JSON-ready dictionaries with schema version 1 and exact
manifest/build identities. Default index mode uses only the already opened
root: base inputs, native attachment descriptors, edition keys and root metadata
resource descriptors. It performs no extra file or network reads. Partitions
and revisions remain separate. Attachment changes are visible even when edition
keys remain the same. A changed manifest is reported independently of the
projected rows.

Pass `include_variables=True` to inspect exact field metadata, periods, units,
publisher headers and value-policy/support identities. This can fetch missing
native manifests and metadata when the selected release permits online access.
Offline releases refuse missing metadata. Neither mode opens observation leaves
or a snapshot. Temporary readers bound the lifetime of decoded catalog metadata;
they do not fill or clear the caller's caches. Returned metadata still occupies
memory proportional to the requested result. Legacy scalar base inputs do not
provide a complete native variable index through this method.

## Stream native editions

Use `iter_catalog_editions()` to process the same detached native edition
rows one at a time. The iterator follows the standalone manifest's edition
order or the entity release's attachment and edition order. The full
inventory sorts by `edition_id` and also includes legacy base inputs,
attachment descriptors and resource lists.

```python
from contextlib import closing

with closing(after.iter_catalog_editions(
    dataset="campus_tapr_dropout_attendance", scope="campus", include_variables=True
)) as editions:
    for row in editions:
        print(row["edition_id"], row["edition"], len(row["variables"]))
```

Both filters are optional and match exact, case-sensitive strings. An
explicit selection with no match raises `ContractError` at call time. Use
`after.iter_catalog_editions()` without arguments to find available pairs
without opening files. A release with no native editions yields no rows
when unfiltered.

Variable mode reopens the pinned root on first use and opens only matching
attachments as you iterate. A schema 4 edition can require metadata from
other editions in the same source to validate dependencies. The reader
clears those decoded views before yielding each row. Schema 3 can retain
decoded metadata for the current attachment or standalone source. Use
`closing` when stopping early to release the iterator's references. Each
row you keep still occupies memory. A later metadata error stops iteration,
so exhaust the iterator before claiming complete coverage.

## Interpret inventory and comparison results

`metadata_inspected=False` means semantic metadata was not inspected, including
metadata inside attachments. An empty index diff does not prove its equality,
value equality, scientific comparability or safe automatic adoption. Inspect
field periods and source definitions before a trend; publisher report editions
are not measurement years. The report does not confer acquisition, semantic
qualification, publication or deployment approval. Local manifest paths can
appear in the release identity; review a report before sharing it publicly.

The source checkout's reproducible registration comparison is:

```bash
uv run --no-sync python scripts/source_inventory.py \
  --release /retained/release.json --sha256 "$MANIFEST_SHA256" \
  --config teadata/teadata_sources.yaml --include-variables
```

It is offline by default; `--online` explicitly permits metadata downloads.
Configuration registration and attachment are reported separately by dataset,
registered edition and attached scopes. Unestablished publisher availability,
acquisition/qualification and downstream deployment stay explicit. The coverage
file groups fields sharing identical period/unit metadata to avoid repeating
the same objects for every field. Use the library inventory for full bindings.

### Compare core artifacts before planning reuse

Compare two retained manifests with their independently recorded SHA-256 values.

```sh
uv run python -m teadata.scripts.release_core_comparison before/release.json after/release.json \
  --before-sha256 "$BEFORE_PIN" --after-sha256 "$AFTER_PIN"
```

The report separates changed core catalog and processing inputs, additive native
editions and declared output byte equality. The default comparison opens only
the two manifests. Use `--verify-equal-artifacts` to admit matching outputs
through both release readers. With the current entity manifest format, an
attached edition changes the embedded build identity even when the core
inputs match. Reusing those files across different build IDs requires a format
that identifies the entity build and the assembled release separately.

### Add native editions without rebuilding the entity artifacts

A schema 5 composition pins one already qualified schema 2 entity manifest and
one or more additional native sources. Build it only after qualifying the source
editions independently. The composition can sit beside a local core manifest,
or pin an immutable remote core URL. Use an exact adjacent JSON filename or
immutable URL for each native root. Relative core and added attachment
locations resolve against the manifest that declared them.

```python
from hashlib import sha256
import json
from pathlib import Path

from teadata.release import DataRelease

directory = Path("retained")
core = DataRelease(directory / "release.json",
                   expected_sha256=trusted_core_pin, offline=True)
native = DataRelease(directory / "staffing.json",
                     expected_sha256=trusted_staffing_pin, offline=True)
document = {
    "schema_version": 5,
    "core": {"location": core.path.name, "manifest_sha256": core.manifest_sha256},
    "native_sources": [native.native_source_ref(location=native.path.name).to_dict()],
}
raw = (json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n").encode()
candidate = directory / "composed.json"
with candidate.open("xb") as stream:
    stream.write(raw)
release = DataRelease(candidate, expected_sha256=sha256(raw).hexdigest(), offline=True)
assert release.core_manifest_sha256 == core.manifest_sha256
assert release.build_id == core.build_id
assert release.artifact("entities") == core.artifact("entities")
```

Use the composition's exact manifest SHA-256 when selecting the release. Its
`build_id`, processing receipt and `catalog` describe the immutable core.
`release.native_sources`, catalog inventory, entity namespaces and observation
queries include the additional edition selections. Query provenance records
both the selected entity release and the exact native source. The format
rejects composition chains and conflicting attachments. A new source may add
editions but cannot replace an edition already visible through the core.

Opening or listing a composition reads the two manifest indexes. Core artifacts
are still resolved through the core and native observation files are opened
only when needed. Use `release.verify()` for full integrity verification. The
existing producer qualification command still takes the original core and
native-source qualification takes the exact native source release. Hosting or
deploying this format requires a reader that supports both pinned manifests.
