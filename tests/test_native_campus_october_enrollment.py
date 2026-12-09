import pytest

from teadata.manifest import ContractError
from teadata.native_campus_october_enrollment import _DirectoryCell, _directory_table


def _word(token, x, y):
    return f'<word xMin="{x}" xMax="{x + 4}" yMin="{y}">{token}</word>'


def _document(campus):
    header = "".join(_word(token, x, y) for token, x, y in (
        ("2012-13", 471, 90), ("Cnty.-dist.", 307, 100), ("Sch.", 336, 100),
        ("enroll-", 471, 100), ("ment", 474, 107),
    ))
    first = _word("001-902", 307, 120) + _word("001", 336, 130) + _word("206", 481, 130)
    second = _word(campus, 336, 120) + _word("–", 482, 120)
    return (f"<html><page>{header}{first}</page><page>{header}{second}</page>"
            + f"<page>{header}</page>" * 198 + "</html>").encode()


def test_directory_preserves_the_campus_prefix_across_pages_and_keeps_a_mask():
    assert _directory_table(_document("041"), 2013) == {
        "001902001": _DirectoryCell("206", 1), "001902041": _DirectoryCell("–", 2),
    }
    with pytest.raises(ContractError, match="Ambiguous campus enrollment"):
        _directory_table(_document("001"), 2013)
