# Source integration status

The packaged selector identifies **normal data release 0.0.223**. This is a
frozen analysis release. Software publication and application deployment are
separate gates. Historical requests keep their pins.
The [machine inventory](source-integration-status-0.0.223.json), generated from
the composed 0.0.223 manifest and current source configuration on December 27,
2026, records
128 registered IDs, 345 configured editions,
13 base inputs and 131 native attachments covering 92 dataset IDs and
891 edition/scope keys. Registration, acquisition, qualification and query
access are separate statuses.

- Manifest: `fcf1cf0e604f01f250d759f13acb618453de7010ec3900cc1b90a83c3f22be6d`.
- Entity core manifest: `46ac1bc71738515d3f2bcc20a416cbffc2fbd216c82a97d566f5143e62254fe6`.
- Build: `29cb2179bb1e7f3cb8a878d33ad65d0ad312b141539eac440c9d84a0ce5649b6`.
- Processing record: `4843c6cb9d399603371ce414dc820d7c52f61b909b408a3472b29ca6b8935550`.

Release 0.0.223 expands the [2025–26 TAPR membership projection](source-coverage.md#grade-membership-in-the-202526-tapr-bulk-files)
from 21 to 55 fields without changing the number of editions. The 34 added
fields contain 350,472 observations across Texas, districts and campuses.
The 216,468 earlier observations retain their values, statuses and source rows.
The revised projection has its own acquisition records. Use the
[0.0.221 inventory](source-integration-status-0.0.221.json) and release
when reproducing earlier citations. This change adds no attendance years.

Release 0.0.221 uses the final 2026 accountability workbook. The annual
summary revises 19 existing cells across five entities. The new campus
enrollment type describes admissions and is separate from the charter
indicator. The 12 other base inputs and all 131 resolved analytical
attachments match the [0.0.220 inventory](source-integration-status-0.0.220.json).
The new entity build leaves Explorer coverage unchanged.

Release 0.0.220 retains all 130 earlier attachments and adds the December
2025–26 TAPR Student Profile membership tables for Texas, 1,202 districts
and 9,105 campuses. The 11 reported counts and 10 reported percentages
match the corresponding TPRS values in Explorer revision 9. The source
records and field codes differ. Retain release pins when citing earlier
work.

The [membership reconciliation](source-coverage.md#202526-membership-and-enrollment-reconciliation)
covers 216,468 values. The 20 regional rows provide a statewide count
cross-check only. October enrollment remains a separate PEIMS measure.
This addition leaves attendance and chronic absence coverage unchanged.
[Previous inventory](source-integration-status-0.0.219.json)

Release 0.0.219 retains all 126 earlier attachments and adds four.
The December 19 named TPRS reports cover 2025–26 attendance and chronic
absence for Texas, all 20 regions and 1,201 reporting districts. District
111801 has an explicit no-data notice. The statewide rates are 94.1% and
17.1%, respectively. The earlier 16.5% chronic absence observation belongs
to a different revision of the same measurement year.

The 2026 TAPR bulk files add **2024–25** attendance and chronic absence
for 9,105 campus IDs, including suppressed and missing observations.
The fourth attachment adds 2022–23 chronic absence for all 20 regions.
[Methods and source coverage](attendance-sources.md#december-revision-of-the-202526-named-reports) ·
[Previous inventory](source-integration-status-0.0.218.json)

Release 0.0.218 adds 13 direct Texas Line 1 refined average daily attendance
observations from the archived Final Statewide Summary of Finances, covering
school years 2012–13 through 2024–25. The series retains each Final run and
source cell at the report's three-decimal precision. All 125 attachments from
0.0.217 retain their source identities, including the separately published
Near Final and local education agency editions.
[Methods and source coverage](attendance-sources.md#historical-final-statewide-funding-attendance) ·
[Previous inventory](source-integration-status-0.0.217.json)

Release 0.0.217 adds [eight historical membership groups](#following-a-student-group-across-years)
to 39 TAPR editions. One attachment supersedes four while preserving their
41 editions, including two unchanged regional tables. The other 124
attachments retain their source hashes.
[Previous inventory](source-integration-status-0.0.216.json)

Release 0.0.216 adds six PEIMS campus ethnicity editions covering 52,040
campus and year pairs. [Previous inventory](source-integration-status-0.0.215.json)

Release 0.0.215 extends the eight early TAPR editions with published
special education membership percentages. All 19,626 existing records
retain their original fields. [Previous inventory](source-integration-status-0.0.214.json)

The 0.0.214 release expands the existing ten campus TAPR membership
editions. Coverage of published special education counts and percentages
now begins in 2014–15. All other attachments keep their original sources.
[Source coverage](source-coverage.md) · [Previous inventory](source-integration-status-0.0.213.json)

The 0.0.213 release adds 2024–25 campus attendance as published in the
2026 Distinction Designations download. It keeps the distinction program's
eligibility and blank cells separate from the general attendance series.
[Methods and limitations](attendance-sources.md#campus-attendance-for-202425-and-202526) · [Previous inventory](source-integration-status-0.0.212.json)

The 0.0.212 release adds TEA's published special education membership counts
and percentages for Texas and districts from 2014–15 through 2024–25. The
selected historical TAPR attachment retains the original acquisitions and
previously qualified economic disadvantage fields.
[Source coverage](source-coverage.md) · [Previous inventory](source-integration-status-0.0.211.json)

Six historical TAPR chronic absence attachments cover twenty-one measurement
year and scope combinations. Texas rates cover 2018–19 through 2022–23,
district and campus rates through 2023–24, and ESC rates through 2021–22. Each
selected rate and both of its operands retain original disclosure tokens.
The 2022–23 ESC file still has a publisher error.
[Attendance methodology](attendance-sources.md#historical-tapr-chronic-absence)

The district attendance successor adds published 2024–25 chronic absence
rates for the recorded 1,202-district roster. Each observation retains its
original disclosure token and source coordinates. [Attendance methodology](attendance-sources.md#district-rates-for-school-year-202425)

One historical October enrollment attachment adds two campus editions, for
2012–13 and 2013–14. The primary sources are the Texas School Directories,
cross-checked against both archived PEIMS campus breakdowns on the original
school-year roster. The release preserves directory masks and identifies
missing or conflicting values. [Coverage and reconciliation](source-coverage.md#historical-campus-october-enrollment)
[Release and replay archive](https://github.com/adpena/teadata/releases/tag/v0.0.206)

Two TAPR campus membership attachments add 11 editions from 2014–15
through 2024–25. Each edition preserves original headers and publisher tokens.
Replay compared the complete selected bulk rows with the released observations
and checked one independent named campus report per edition. The retained
2012–13 and 2013–14 TAPR editions and the 2025–26 TPRS edition complete
the all-student membership series. October enrollment and annual attendance
have their own source coverage.
[Release and replay archive](https://github.com/adpena/teadata/releases/tag/v0.0.205)

The historical enrollment child adds fall ethnicity counts for 2012–13 through
2017–18, English learner identification counts for 2012–13 and 2013–14, and
annual TEA district types for 2012–13 through 2024–25. The older Texas
ethnicity estimates use the correctly labeled publisher HTML. Original
district masks and annual geography remain attributable.
[Methods and availability](source-coverage.md#historical-ethnicity-english-learners-and-district-types)

Two early PEIMS economic status editions add district and direct Texas fall
enrollment counts for economically disadvantaged students. Both comparison
operands preserve the detailed report's own masking. The 2025–26 county and
ESC ADA workbooks add separate area funding series reconciled to Texas Near
Final run 47422. See [methods and controls](source-coverage.md#historical-economic-status).

The compact map store retains the same edition coverage and source revisions.
It stores each shared district boundary once. Exact historical releases remain
available under their previous pins.

The Census Bureau's Texas public school participation attachment adds 13
statewide calendar years. It is a survey of resident children ages 5–17.
The TEA administrative enrollment and membership series remain separate.
[Coverage, definitions and replay](source-coverage.md#texas-public-school-participation)

The county ACS source adds two nonoverlapping five-year windows, 2015–2019
and 2020–2024, for all 254 Texas counties. Each edition uses Census county
FIPS and retains the literal B14003 estimates and margins of error.
[County coverage and replay](source-coverage.md#texas-county-participation)

October headcounts cover 253 reporting counties from 2012–13 through
2025–26 and all 20 ESCs from 2002–03 through 2025–26. New PEIMS district
editions complete the first two years of the all-student counts displayed
in the Enrollment Explorer. The historical reports retain the district
rosters, publisher names, charter classifications and suppressed cells.
Direct statewide refined ADA is available in distinct SOF estimate series
for 2025–26 and 2026–27.
[Definitions and retained controls](source-coverage.md#county-and-esc-october-enrollment)

Release 0.0.199 adds the 2026–27 Preliminary Summary of Finances Line 1
refined ADA input worksheets to the existing 2025–26 series. Both estimate
bases cover the 1,229 recipients reported in bulk run 47562. The dataset
retains the source's original decimal text, workbook coordinates, row run,
and value status. This release adds district-scope source rows.
[Definitions, state report reconciliation and preparation](attendance-sources.md#refined-ada-on-summary-of-finances-line-1)

## Annual attendance for Texas, ESCs, districts and campuses

Release 0.0.195 includes 2012–13 through 2017–18 TAPR attendance from
three report editions. The 2014–15 and 2016–17 editions use the Performance
download. The 2018–19 edition uses the Graduation download. Use
`attendance_all_students_percent` for the published all-student rate.
The historical `attendance_lep_percent` field follows each report's
measurement-year subgroup definition.
[Historical attendance methods](attendance-sources.md#201213-through-201718-tapr-attendance)

The 2020–21 TAPR GRAD edition adds 2018–19 and 2019–20 attendance for Texas,
all 20 ESCs, 1,204 districts and 8,840 campuses. Replay compared 845,460
original attendance cells and 88 named report rates. The 2019–20
reporting window ends at the fourth six-week period because of COVID-19.
The 2018–19 rate covers the full school year. The two native attachments
retain their qualification producer identity at source revision
`0241c813ca79002c1d8cda2539dd238ed885ce95`.
[Source definitions and researcher access](attendance-sources.md#201819-and-201920-legacy-tapr-attendance)

The 2022–23 TAPR edition adds 2020–21 and 2021–22 attendance through eight
qualified edition, scope and measurement period combinations. The 20,548
observations preserve original membership days, days present, rates and
the literal no-membership and suppression tokens. The qualification
replayed 863,016 literal attendance cells and 88 independent named rate
checks. Each legacy CSV uses one physical code header. The preserved
2020–21 source notes describe the remote attendance reporting rules.
[Attendance definitions and export details](attendance-sources.md#202021-and-202122-legacy-tapr-attendance)

The 2023–24 and 2024–25 TAPR editions report 2022–23 and 2023–24 attendance.
The published rates divide days present by days in membership for grades
1–12. Each scope uses direct TEA rows with the original tokens, day values
and separate blank and suppressed states. Texas and ESC results come from
their own reports. The rates are separate from snapshot enrollment and
membership and from average daily attendance used in school finance.

The six additional edition and scope combinations contributed 10,331 rows.
Qualification replayed 433,902 cells, checked 66 named report values and
matched 1,764 Texas and ESC cells to separately requested attendance-only
downloads. For the 2024 ESC and 2025 Texas files, the source reader requires
the exact retained publisher footer after the last data row.

[2023–24 TAPR methods](https://rptsvr1.tea.texas.gov/perfreport/tapr/2024/index.html) ·
[2024–25 TAPR methods](https://rptsvr1.tea.texas.gov/perfreport/tapr/2025/index.html)

## Historical TAPR student membership

### Following a student group across years

In 0.0.217, each of the state, district and campus membership tables
includes both published counts and percentages for 2012–13 through
2024–25. Select only the fields you need. Years identify the spring end
of each school year. For example, this reads Asian membership in Austin
ISD from the [TEA TAPR](https://rptsvr1.tea.texas.gov/perfreport/tapr/index.html)
downloads.

```python
from teadata.release import current_release

release = current_release()
trend = release.series(
    "district_tapr_student_membership",
    "asian_membership_count", "asian_membership_percent",
    scope="district", years=tuple(range(2013, 2026)),
    ids=("227901",),
)
trend.to_arrow()
```

Replace `asian` with `american_indian`, `pacific_islander`,
`two_or_more_races`, `african_american`, `hispanic`, `white` or
`eb_students_el`. The first seven race and ethnicity counts partition
membership. The language group overlaps those groups. Its publisher
dictionary wording changes from LEP to EL to EB/EL. This describes
student identification. It does not indicate enrollment in a particular
bilingual program. Follow the dictionary and glossary for the requested
year, especially for comparisons spanning changes in identification.
Use the separate TPRS reports for 2025–26.

The percentages come directly from TEA. A published zero stays zero.
The reviewed bulk cells all contain numeric tokens. An unexpected
marker stops admission. State definitions through 2022–23 retain the
district dictionary text and TEA's instructions for the state prefix.
The two latest campus files use expanded bulk selections with their own
source hashes, receipts and physical column positions. Earlier release
links remain pinned. The 2012–13 and 2013–14 regional tables retain
their previous fields.

[Reviewed source and evidence identifiers](../teadata/reference_cases/tapr_membership_groups.json)
cover 130,419 membership records. Verification replays the prior columns
and original CSV tokens, checks each race and ethnicity partition and
compares published percentages against counts using TEA's one decimal
place precision. Exactly halfway cases keep the reported value. Separate
named report and Snapshot checks cover 106,512 values. Campus and district
totals reconcile independently with Texas for all eight groups each year.

### Earlier releases

Release 0.0.195 includes 2012–13 and 2013–14 fall membership from the
TAPR student profiles for Texas, education service centers, districts and
campuses. The sources report total membership, economically disadvantaged
membership and special education membership. [Population and masking details](source-coverage.md#reading-early-tapr-student-profiles)

```python
from teadata.release import current_release

release = current_release()
membership = release.series(
    "state_tapr_student_membership",
    "total_membership_count",
    scope="state",
    years=[2013, 2014],
)
membership.to_excel("texas-tapr-membership.xlsx")
```

Release 0.0.207 restores the published economic disadvantage membership
percentage for both early years at all four scopes. In campus files the
original header is `CPETECOP`. The release preserves all prior fields, masks,
and publisher edition identities. Qualification compares 19,626 original rates
and eight independently named TEA reports, and checks original-header CSV
exports. These percentages describe fall membership.
[Release and replay archive](https://github.com/adpena/teadata/releases/tag/v0.0.207)

The historical membership producer qualifies 22 district and Texas editions
from 2014–15 through 2024–25. Release 0.0.196 delivered the all-student counts
from those editions. Release 0.0.208 adds TEA's published economically
disadvantaged membership count and percentage to the same edition keys. The
qualified release preserves 13,267 district rows, 11 direct Texas rows and
22 independently acquired publisher witnesses. Earlier release pins still
resolve to their original columns.
[Release and replay archive](https://github.com/adpena/teadata/releases/tag/v0.0.208)
Each row keeps the publisher's literal, an observed status, and the original
CSV record. It uses the separate TEA Snapshot district and Texas files as
value checks, with the named TAPR Student Information report for Texas
2023–24. The statewide observations come directly from TEA's Texas rows.
The expanded projection compares every percentage with the independent TEA
snapshot report and checks published counts against the exact retained STUD
download. Enrollment uses separately identified source fields. The 2012–13
and 2013–14 editions remain a separate source revision.

To rebuild with the exact retained inputs, pass the reviewed source composition
or the registered total-membership projection and its hash,
and the stores holding the original acquisitions and processing receipts.

```sh
uv run --offline python -m teadata.scripts.build_tapr_membership_history \
  SOURCE_RELEASE CHILD_DIRECTORY --source-sha256 SOURCE_SHA256 \
  --source-store RETAINED_TAPR_STORE --source-store RETAINED_SNAPSHOT_STORE
```

The producer verifies publisher values and original-header CSV before
exposing the child manifest. The [edition and evidence
registry](../teadata/reference_cases/tapr_membership_history.json) records
the exact inputs and reviewed native manifest. The source selection is
separate from the TEA Data package default.

## Historical End-of-Course STAAR

Version 0.0.187 adds 20 qualified combinations across five school years
(2012–13 through 2016–17) and four scopes (Texas, ESC, district and campus).
Publisher checks matched 1,012 cells in named reports, including masking
asterisks and dashes. Eligible fields and performance thresholds depend on
the edition. The 2012–13 English measures remain outside qualification.
[Edition details](source-coverage.md#accountability-assessment-readiness-and-special-education)

## Direct Texas CCMR

Version 0.0.186 adds eight statewide rating editions in
`state_accountability_ccmr`. Query `scope="state"` and the school year of the
annual graduates. Available cohort years end in 2017, 2018 and 2020–25.
The fields retain the graduate count, displayed credit and reported percentage
from the direct Texas report. The 2018 rating edition displays fractional
credit. Consult the edition-specific rules before interpreting changes.
[Source coverage and methods](source-coverage.md#source-editions-periods-and-exceptions)

## Historical STAAR, accountability detail and career readiness workbooks

Version 0.0.185 added 139 edition and scope combinations. Forty historical
STAAR2 tables cover Texas, ESCs, districts and campuses. Sixteen
accountability CCMR tables cover district and campus rating editions
2018, 2019 and 2021–26. Six 2026 detail tables cover Student Achievement
STAAR Performance, Academic Growth and Closing the Gaps at district and
campus scope. Replay compared
159,242,291 original CSV cells against each prepared table, final leaf and original-header export. Named publisher reports supplied
3,565 independent checks.

The 26 qualified CTE workbooks add 77 edition and scope combinations.
Literal OOXML and an independent workbook reader compared
2,643,140 cells across 301,909 rows.
Mixed school years, interim layouts, repeated certification keys and
unassigned ESC issues are described in the
[coverage and source exceptions](source-coverage.md#source-editions-periods-and-exceptions).

## Historical Student Programs and primary disability geography

The Programs backfill adds 24 Texas, district and campus editions from
2014–15 through 2021–22. The primary disability geography source adds 28
editions from 2012–13 through 2025–26. The shared verification dispatch
replayed 1,985,368 raw cells, checked 327 values from named Programs reports
and reconciled 51,912 county-by-ESC and ESC values against separate TEA
HTML reports. Raw markers, normalized status and source row are retained.
As published, a county may appear in several ESCs. See the
[coverage and classification notes](source-coverage.md#accountability-assessment-readiness-and-special-education).

## PEIMS teacher FTE and course enrollment

Three attachments cover statewide district and directly reported Texas data
from 2012–13 through 2025–26. The course code and scope are part of the grain, so
the same student or teacher can contribute to several courses. Native leaves
retain the raw publisher tokens, value statuses and source row locators.
Campus course affiliations remain under review.
See the [course source notes](peims-sources.md#build-and-verify-a-course-candidate).

## Historical PEIMS staffing

The 2018–19 through 2021–22 Staff FTE and Salary reports add 210,306
publisher rows across eight district and direct Texas editions. FTE uses
exact scale-two decimals. Published total and average base pay retain their
nominal dollar units. This source has no campus scope. Six earlier direct
Texas editions extend statewide staffing to 2012–13 and add 396 verified
publisher rows. The corresponding district editions remain outside coverage
while undetermined publisher dot tokens are investigated.
See the [staff source notes](peims-staff.md).

## TPRS CTE Membership

The two 2025–26 editions cover 1,202 districts and the direct Texas report.
The all-grade and grades 9–12 measures preserve separate denominators,
original report cells and rate statuses. The 97 district grades 9–12 rates
with zero denominators report `not_applicable`. See the
[coverage and district query example](source-coverage.md#accountability-assessment-readiness-and-special-education).

## STAAR publisher assessment rates

The normal release includes All Grades from 2012–13 through 2025–26 for
years with spring testing, and End-of-Course from 2023–24, at campus,
district, ESC region and direct Texas scopes. The statewide comparison
helper still uses its separately reviewed recent-year rate bindings. Independent named records were reconciled
for each included report edition and scope. Other physical columns keep
their source and export identity. Cross-year scientific comparability and
inferred denominators remain outside this qualification.

## Campus transfer report coverage

The normal catalog covers all six statewide campus transfer reports from
2020–21 through 2025–26. Release 0.0.172 added 2022–23 and 2023–24 with 279,340
and 297,734 publisher rows. All 27 earlier native attachments and 13 base
inputs keep their source identities. The default at campus scope remains
2025–26.

Each observation keeps the reporting campus, partner campus, published
direction, raw count token, value status and original row locator. Archived
AskTED records support historical reporting IDs that are absent from the
current registry. The retained district reports match 364 and 372 fully
observed directional district groups, respectively. Four pairs per edition
have different masking across directions. The reconciled edges remain on
hold, and the source rows retain each publisher observation. See the
[transfer source guide](transfer-sources.md) for scope and limitations.

## District transfer report history

The normal district namespace now offers 14 school years, 2012–13 through
2025–26, for the publisher's directional district transfer reports. The
11 added historical editions preserve all 389,183 rows from the separately
published v0.0.141 bundle, including raw count tokens, statuses, report directions,
publisher totals and separators. The reporting district is the entity bound to
each source row. Report rows do not establish a single statewide transfer count
or reconciled district-pair edges.

Qualification replayed the retained original rows and checked 12,073 rows from
20 independently selected TEA reports. For 2022–23, campus detail summed to the
same count in 364 fully visible directional district-pair groups. Groups with suppression
were excluded from that comparison, and the separate campus-edge hold remains.
The normal release preserves the 22 earlier attachment identities. The new child
is qualified separately, with an offline normal-parent query and export check.

## Retained SOF DPE coverage

`summary_of_finances_dpe` adds **486 fields: 462 numeric quantities and 24
literal code/text fields**, from the 2025–26 Near Final publication run 47422.
The source-wide roster has 1,243 LEA recipients in the first three tables;
I&S has 1,030. The roster includes 20 education service centers and Bowie County,
which are preserved as source recipients rather than invented district entities.
The normal entity snapshot contains 1,229 districts; it is not the source roster.

The full raw inventory preserves all 593 facts and 729,857 original cells.
The admitted subset passed exact source/value/status/coordinate replay for
598,560 cells and 110 frozen original-report display/workbook-cell pairs from
two district/run reports. These are distinct checks: the latter verify exact
retained text and raw-cell pairs, not recomputed report-rounding parity.
No publisher formula is certified or repaired. Source acquisitions were reused;
the original download dates remain in provenance.

Units distinguish currency, funding rates, headcounts, FTE and attendance
equivalents. Full source precision is retained without binary-float conversion.
Each field has its actual bound period; earlier tax, insurance and prior-law
observations do not inherit the funding year. Counts, codes, missing values and
observed zero remain separate. **104 fields remain held**, with exact reasons;
three attendance fields keep their existing canonical owner. See the
[field definitions, admission ledger and limits](sof-dpe-sources.md).

The existing catalog, lazy entity dataset namespace, case-insensitive field
selection, explicit/default year resolution and standard exports expose this
family through the normal parent. Actual Cayuga, Austin and charter A+ Academy
entity checks preserve child and normal-parent provenance. Representative real
DataFrame, CSV, Excel and SQLite exports preserve exact values and citations.
The SQLite check used exact decimal text storage and Arrow readback; it does
not establish another database dialect or every possible query.

All 21 preexisting native source pins and 13 base inputs are unchanged; their
matching source qualifications are reused. Current 179-field Student, Class
Size and 2024–25 continuity sources remain unchanged. The
[complete Student field accounting](tprs-student-field-status.md) separately
accounts for every retained physical cell and the precise remaining holds.
Mobility/discipline year conflicts, CTE token/denominator questions and publisher
blanks are not silently resolved or substituted. No general adjusted refined
ADA is filled from an SSRA-specific field.

Authenticated production continuity export remains unverified. Anonymous health,
Policy downloads and runtime identity checks do not establish that workflow.
Application adoption belongs to the application rollout, not this source proof.

## Qualified native coverage

The table lists exact publisher/report editions and **known bound field
periods**, not a promise that every raw column has a qualified metric. A school
year ending 2026 means 2025–26. Multiple periods in a source can describe lagged
fields. `Unspecified` stays unresolved; a stable name does not establish
comparability. Inspect the machine inventory or catalog field metadata for
individual definitions, units, population, revisions and source links.

| Native dataset | Report editions | Scopes | Bound field periods |
| --- | --- | --- | --- |
| `campus_tapr_staar_all_grades` | 2026 | campus | SY ending 2026 |
| `campus_tapr_staar_end_of_course` | 2024–2026 | campus | SY ending 2024–2026 |
| `campus_tapr_staff_profile` | 2025 | campus | SY ending 2025 |
| `campus_transfer_reports` | 2021–2026 | campus | SY ending 2021–2026 |
| `district_tapr_staar_all_grades` | 2026 | district | SY ending 2026 |
| `district_tapr_staar_end_of_course` | 2024–2026 | district | SY ending 2024–2026 |
| `district_tapr_staff_profile` | 2025 | district | SY ending 2025 |
| `district_transfer_reports` | 2013–2026 | district | SY ending 2013–2026 |
| `educator_district_new_hires_by_epp` | 5 | district | SY ending 2010–2026 |
| `educator_district_new_hires` | 5 | district | SY ending 2010–2026 |
| `educator_state_initial_certification_principal` | 2026-09 | state | Academic years ending 2016–2026 |
| `educator_state_initial_certification_superintendent` | 2026-09 | state | Academic years ending 2016–2026 |
| `educator_state_initial_certification_teacher` | 2026-09 | state | Academic years ending 2016–2026 |
| `educator_state_new_hires` | 2026-04 | state | SY ending 2016–2026 |
| `educator_state_retention_by_demographic_group` | 2026-04 | state | First-teaching cohorts ending 2014–2025 |
| `educator_state_retention_by_gender` | 2026-04 | state | First-teaching cohorts ending 2014–2025 |
| `educator_state_retention_by_preparation_route` | 2026-04 | state | First-teaching cohorts ending 2014–2017, 2019–2025 |
| `facility_usage_submission` | 2026 | district | SY ending 2026 |
| `facility_usage` | 2026 | district | SY ending 2026 |
| `first_financial_accountability_district` | 2026 | district | FY ending 2025 |
| `first_financial_accountability_university_charter` | 2026 | district | FY ending 2025 |
| `frc_per_pupil_expenditure` | 2025 | campus, district, state | FY ending 2025 |
| `peims_college_credit` | 2022–2026 | district, region, state | SY ending 2022–2026 |
| `peims_financial_single_file_budgets` | 2026 | district | FY ending 2026 |
| `peims_special_education_by_primary_disability` | 2013–2026 | district, state | SY ending 2013–2026 |
| `peims_staff_fte_and_salary` | 2019–2026 | district | SY ending 2019–2026 |
| `peims_staff_fte_and_salary` | 2013–2026 | state | SY ending 2013–2026 |
| `peims_student_enrollment_by_ethnicity` | 2019–2026 | campus, district, state | SY ending 2019–2026 |
| `peims_student_programs_and_special_populations` | 2023–2026 | campus, district, state | SY ending 2023–2026 |
| `peims_teacher_course_enrollment` | 2013–2026 | district, state | SY ending 2013–2026 |
| `region_tapr_staar_all_grades` | 2026 | region | SY ending 2026 |
| `region_tapr_staar_end_of_course` | 2024–2026 | region | SY ending 2024–2026 |
| `region_tapr_staff_profile` | 2025 | region | SY ending 2025 |
| `region_tapr_student_profile` | 2025 | region | SY ending 2024–2025 |
| `spp_timely_initial_evaluation` | 2025–2026 | district | SY ending 2024–2025 |
| `state_tapr_staar_all_grades` | 2026 | state | SY ending 2026 |
| `state_tapr_staar_end_of_course` | 2024–2026 | state | SY ending 2024–2026 |
| `state_tapr_staff_profile` | 2025 | state | SY ending 2025 |
| `summary_of_finances_attendance` | 47422 | district | SY ending 2026 |
| `summary_of_finances_dpe` | 47422 Near Final | district-keyed LEA recipients | Field-specific school/tax years and as-of dates; see contract |
| `tprs_attendance_chronic_absence` | 2025 | region, state | SY ending 2024–2025 |
| `tprs_attendance_chronic_absence` | 2026 | district | SY ending 2025 |
| `tprs_class_size` | 2026 | campus, district, state | SY ending 2026 |
| `tprs_student_continuity` | 2026 | campus, district, state | Baseline SY ending 2025; return/processing fall 2025 |
| `tprs_student_membership_enrollment_reports` | 2026 | campus, district, state | SY ending 2026 |

State means the directly published Texas scope, not a sum of ESCs or districts.
Regional, county and district reporting populations remain separate. Historical
source rosters can contain entities absent from the current entity snapshot;
source rows remain queryable without inventing historical entity attributes.

## Base entity inputs

These declared source periods describe the entity build. They do not assign
one common measurement year to every attached field or make a current address,
name or geometry historically accurate.

| Base dataset | Declared source period | Build status |
| --- | --- | --- |
| `accountability` | Calendar 2026 | loaded |
| `all_districts_reference` | Unspecified | loaded |
| `all_districts_reference2` | Unspecified | loaded |
| `campus_peims_financials` | FY ending 2024 | loaded |
| `campus_planned_closures` | As of 2025-10-03 | loaded |
| `campus_tapr_historical_enrollment` | SY ending 2015 | loaded |
| `campus_tapr_student_staff_profile` | SY ending 2025 | loaded |
| `campus_transfer_reports` | SY ending 2026 | loaded |
| `campuses` | SY ending 2025 | loaded |
| `charter_reference` | As of 2025-09-30 | loaded |
| `district_tapr_student_staff_profile` | SY ending 2025 | loaded |
| `districts` | SY ending 2026 | loaded |
| `tefa` | SY ending 2027 | loaded |

## Offline district and Texas enrollment review

The [STUD reader](../teadata/native_stud_enrollment.py) stages 2019–20
through 2025–26 district and statewide TAPR Student Information tables
from retained TEA downloads. This is a private source check. The packaged
0.0.223 release has no such attachment. See the
[TEA bulk downloads](https://rptsvr1.tea.texas.gov/perfreport/tapr/tapr_dd_download.html?year=2026)
for the reports and annual definitions.

Use a provenance store with all fourteen original downloads, dictionaries
and historical state instruction receipts. The input can be the retained
`provenance` directory of a previous review. Choose a new output directory.

```python
from pathlib import Path

from teadata.manifest import file_identity
from teadata.native_stud_enrollment import prepare_stud_enrollment
from teadata.provenance import ProvenanceStore
from teadata.release import DataRelease

path = prepare_stud_enrollment(
    sources=[ProvenanceStore(Path("retained/provenance"))],
    output=Path("stud-review"),
)
review = DataRelease(path, expected_sha256=file_identity(path)["sha256"], offline=True)
trend = review.series(
    "district_tapr_student_enrollment",
    "enrollment_total_students_count",
    "enrollment_special_education_count",
    "enrollment_special_education_percent",
    scope="district", ids=["015910"], years=range(2020, 2027),
)
trend.to_csv_bundle("north-east-enrollment.zip")
trend.to_excel("north-east-enrollment.xlsx")
trend.for_year(2026).to_csv("selected-tea-columns.csv", restore_original_headers=True)
```

The statewide series uses `state_tapr_student_enrollment`, scope `state` and
no district filter. The 37 fields comprise one enrollment total and 18 group
counts with their printed percentages. Preserve positive counts even when
TEA prints zero percent. The original-header option restores selected
publisher codes and raw tokens in source order. It requires the reviewed
projection and source records. A prior experimental projection cannot
acquire this capability by having the same CSV bytes.

The source check replayed 8,439 district rows and seven statewide rows.
Older statewide files retain SPNT codes even where TEA directs readers to
the district dictionary. Keep PNT enrollment separate from PET membership.
Cross-year comparability remains unassessed. Do not substitute these values
for masked PEIMS counts. Reconcile foster care, Title I and Texhoma ISD
before any combined comparison. Public inclusion requires a separate
scientific review, normal release composition and downstream qualification.

#### Check enrollment against the printed reports

For the retained 14-table review candidate, use the existing evidence
stores and `pdftotext` offline. This check reads the original CSVs and
annual dictionaries, replays each table and its original-header export,
then verifies the enrollment columns on every selected report. A different
manifest, missing report or conflicting value stops the check.

```python
from pathlib import Path

from teadata.native_stud_enrollment import audit_stud_enrollment
from teadata.provenance import ProvenanceStore

audit = audit_stud_enrollment(
    Path("retained/stud-review/release.json"),
    campus_reports=ProvenanceStore(Path("retained/campus/provenance")),
    student_reports=ProvenanceStore(Path("retained/student-information/provenance")),
)
print(audit["comparisons"], audit["distinct_facts"])  # 679 413
```

| Measurement years | Independent report evidence | Distinct facts |
| --- | --- | ---: |
| 2019–20 through 2024–25 | 13 campus reports repeat Austin ISD and Texas enrollment totals and 18 percentages after the membership columns | 228 |
| 2025–26 | Five Student Information reports give all 37 local values for Texas, 015910, 015911, 057829 and 211901 | 185 |

These are sample checks. The 216 historical subgroup counts for the
sampled rows have no corresponding printed district or state value on
these campus pages. Each entry in `audit["reports"]` identifies the
receipt, source, dictionary, entity, ending year and checked and unchecked
publisher codes. Agreement neither certifies all districts nor changes
which source the public Explorer uses.

## Limits and remaining integration work

- The current Student counts and five composition percentages have measurement year 2025–26. Lagged or differently
  defined fields are not silently advanced to that year. Supported frozen
  168-, 174- and 179-field comparison profiles remain separate; mixed or unknown
  profiles fail clearly. No cross-year scientific comparability is inferred.
- The 2017–18 preparation-route retention cohort stays held: the rules example
  and workbook disagree. Five route rows are excluded. Other admitted views
  do not repair or reconstruct them. Unreported follow-up horizons remain
  missing, with no older-value fallback.
- Certification detail remains unqualified because of repeated keys, absent
  detail and sum differences. Only published All/All/All totals are admitted.
  Two teacher totals differ from archived PDF editions; the latest publisher
  totals are used with explicit edition notes. Their cause remains unresolved.
- Initial certification, hiring, staff snapshots, continuous retention and
  turnover concern different populations and periods. Cohort ratios are
  publisher fractions. Overlapping views and certification roles are not additive.
- Other registered families still need source-specific acquisition, dictionaries,
  semantic qualification and normal-release integration. Priority gaps include
  further TAPR/TPRS and STAAR domains; earlier transfer years; PEIMS financial
  actuals; and broader student, readiness and finance history. Registration is
  not acquisition, qualification, release or query availability.
- Additional TPEIR and TEA research products need their own availability and
  source-contract review. This configuration/release comparison does not
  inventory unregistered producers or establish their absence from the project.
- Native primary-disability coverage reaches 2012–13 for district/Texas, but
  this is not comprehensive 2012–13 coverage for every source and scope.
  County/region integration and source-specific campus absences remain explicit.
- Preserve suppression, missingness, invalid, not-applicable and observed-zero
  states. No protected counts are reconstructed; no harmonization or scientific
  comparability is inferred from matching column names.

Use [source coverage](source-coverage.md), [enrichment and year selection](enrichment.md),
[release selection](data-releases.md), [educator workforce](educator-workforce-sources.md),
[PEIMS staff](peims-staff.md), [finance](financial-sources.md) and
[facility usage](facility-usage.md) for source-specific contracts.

## Reproduce and inspect

```sh
uv run --locked python scripts/source_inventory.py \
  --release "$TEADATA_MANIFEST_PATH" --sha256 "$TEADATA_MANIFEST_SHA256" \
  --config teadata/teadata_sources.yaml --include-variables
```

This reads verified catalog metadata, not observation leaves. The default index
mode omits variable metadata. `DataRelease.catalog_inventory()` and
`catalog_diff()` expose the same discoverable inventory without hydrating the
corpus. Native attachments join the normal pipeline through exact manifest pins;
there is no second enrichment or per-dataset entity-property list.

Without a year, observations resolve the latest eligible period once for the
requested dataset/scope in the selected release. Explicit unavailable years
raise helpful errors; they never substitute another year. Multi-row sources
retain their publisher keys and require selection instead of arbitrary scalars.
Year-aware state observations use the normal release; entity Query observations
remain district/campus scoped. This release does not introduce a State entity.

Frozen prior inventories remain available for
[0.0.154](source-integration-status-0.0.154.json),
[0.0.155](source-integration-status-0.0.155.json),
[0.0.157](source-integration-status-0.0.157.json),
[0.0.158](source-integration-status-0.0.158.json),
[0.0.159](source-integration-status-0.0.159.json),
[0.0.160](source-integration-status-0.0.160.json),
[0.0.161](source-integration-status-0.0.161.json),
[0.0.163](source-integration-status-0.0.163.json),
[0.0.175](source-integration-status-0.0.175.json), and
[0.0.185](source-integration-status-0.0.185.json).
The previous narrative is preserved in Git history; those historical counts
must not be reused as the current selected release.

### Statewide enrollment by school sector

Release 0.0.194 includes the reviewed native source for TEA’s June 2026
*Enrollment in Texas Public Schools, 2025–26*. It covers all public school
enrollment from 1987–88, state-authorized charter school enrollment from 1996–97 and district-authorized charter campus
enrollment from 2002–03. Each series runs through 2025–26. TEA counts students
in early education through grade 12 enrolled on the last Friday of October
and excludes state-administered school districts. The statewide total already
includes the two charter populations. Earlier sector years have no row.

Native release qualification replays the 93 count cells against the exact
publisher PDF in tables 2, 25 and 30 (PDF pages 18, 70 and 80), including the
original tokens, statuses and measurement years. Poppler is required for this
producer check. The CSV bundle and Excel provenance retain the verified
publisher download date and citation.

District PEIMS totals for districts flagged as open-enrollment charter match
TEA Table 25 for 2016–17 through 2020–21 and 2022–23 through 2025–26. The
2025–26 check covers 446,633 students in 182 districts. A masked 2021–22
district total prevents a complete sum. The 2014–15 and 2015–16 district
files omit the charter flag, which identifies only the state-authorized
sector in the reporting district file.

```python
from teadata.release import current_release

enrollment = current_release().series(
    "tea_statewide_public_school_enrollment",
    "state_authorized_charter_enrollment_count",
    scope="state",
    years=[1997, 2026],
)
enrollment.to_excel("texas-charter-enrollment.xlsx")
```

[TEA report](https://tea.texas.gov/data-reports/school-performance/accountability-research/enroll-2025-26.pdf)
