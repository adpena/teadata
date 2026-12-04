from pathlib import Path

from teadata.native_economic_status import read_economic_status


def test_economic_status_retains_disclosed_subgroup_and_masked_denominator(tmp_path: Path) -> None:
    path = tmp_path / "district.csv"
    path.write_text(
        'PEIMS DATA FOR SCHOOL YEAR 2012-2013\n'
        'STUDENT COUNTS LESS THAN 5 BUT NOT 0 AND RELATED INFORMATION ARE MASKED WITH "-9999999" IN COMPLIANCE WITH FERPA.\n'
        'Region, County Name, District Name, District Number, Charter Status, Eligible For Free Meals Count, '
        'Eligible For Free Meals Percent, Eligible For Reduced-Price Meals Count, Eligible For Reduced-Price Meals Percent, '
        'Other Economically Disadvantaged Count, Other Economically Disadvantaged Percent, Not Economically Disadvantaged '
        'Count, Not Economically Disadvantaged Percent, Total Count\n'
        '12, MCLENNAN COUNTY, WACO CHARTER SCHOOL, 161801, OPEN ENROLLMENT CHARTER, '
        '251, -9999999, 9, -9999999, 0, -9999999, -9999999, -9999999, -9999999\n'
        '20, KERR COUNTY, DIVIDE ISD, 133905, TRADITIONAL ISD/CSD, 0, 0, 0, 0, 0, 0, 13, 100.00, 13\n'
        '01, STARR COUNTY, FIXTURE ISD, 214902, TRADITIONAL ISD/CSD, 5, -9999999, -9999999, -9999999, '
        '0, -9999999, 10, -9999999, 18\n'
    )
    result = read_economic_status(path, 2013, "district")
    waco, divide, masked = (result[key] for key in ("161801", "133905", "214902"))
    assert (waco.disadvantaged, waco.total, waco.raw_counts[-1]) == (260, None, "-9999999")
    assert (divide.disadvantaged, divide.total) == (0, 13)
    assert (masked.disadvantaged, masked.total, masked.raw_counts[1]) == (None, 18, "-9999999")
