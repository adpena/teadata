import csv
from decimal import Decimal
import io

import pytest

from teadata.manifest import ContractError
from teadata.native_distinction_attendance import _METRICS, _read_projection


def fixture_source(*triples):
    codes = [f"FIELD_{i}" for i in range(105)]
    labels = [f"Other field {i}" for i in range(105)]
    codes[0], labels[0] = "CAMPUS", "Campus Number"
    dictionary = []
    for position, (code, label, _, _) in enumerate(_METRICS, 102):
        codes[position] = code
        labels[position] = "Campus 2025 Attendance: All Students " + label
        dictionary.append(f"<tr><td>{code}</td><td>Number</td><td></td><td>{labels[position]}</td></tr>")
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(labels)
    writer.writerow(codes)
    for index, values in enumerate(triples, 1):
        writer.writerow([f"'{index:09d}", *("" for _ in range(101)), *values])
    return output.getvalue().encode(), ("<table>" + "".join(dictionary) + "</table>").encode()


def test_distinction_attendance_preserves_exact_tokens_and_coordinates():
    table, fields, _, observed = _read_projection(*fixture_source(("1800", "2000.0", "90"), ("", "", "")))
    rate = _METRICS[-1][2]
    assert observed == 1
    assert table["campus_number"].to_pylist() == ["000000001", "000000002"]
    assert table["source_row"].to_pylist() == [3, 4]
    assert table[rate].to_pylist() == [Decimal("90.0"), None]
    assert table[rate + "_raw"].to_pylist() == ["90", ""]
    assert table[rate + "_status"].to_pylist() == ["observed", "missing"]
    assert table[rate + "_source_column"].to_pylist() == [105, 105]
    assert fields[-1]["publisher_type"] == "Number"


@pytest.mark.parametrize("tokens", [("1800", "", "90"), ("1800", "2000", "91"), ("1700", "1750", "97.1")])
def test_distinction_attendance_rejects_partial_triples_wrong_rates_and_below_threshold(tokens):
    with pytest.raises(ContractError, match="row 3"):
        _read_projection(*fixture_source(tokens))
