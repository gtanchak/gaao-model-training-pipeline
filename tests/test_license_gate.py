"""Unit tests for the centralized license gate.

Run: python -m pytest tests/ -q   (or: python tests/test_license_gate.py)
The gate is the factory's legal-survival boundary, so both the accept list and
the reject list are exercised with realistic strings from Wikimedia / Archive.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from factory import approved, reject_reason  # noqa: E402

GOOD = [
    "CC0",
    "cc0 1.0",
    "CC0 1.0 Universal",
    "Public Domain",
    "publicdomain/zero/1.0",
    "https://creativecommons.org/publicdomain/zero/1.0/",
    "Public Domain Mark 1.0",
    "PDM",
    "No known copyright restrictions",
    "CC BY 4.0",
    "cc-by-4.0",
    "Attribution 3.0 Unported",
    "https://creativecommons.org/licenses/by/4.0/",
    "CC-BY",
]

BAD = [
    "",
    "   ",
    "All rights reserved",
    "CC BY-NC 4.0",
    "cc-by-nc-sa-4.0",
    "https://creativecommons.org/licenses/by-nc/4.0/",
    "CC BY-ND 4.0",
    "Attribution-NonCommercial 4.0",
    "CC BY-SA 4.0",
    "by-sa/3.0",
    "GPL-3.0",
    "Some proprietary license",
    "Attribution-NoDerivs",
]


def test_good_licenses_pass():
    for s in GOOD:
        assert approved(s), f"should ACCEPT: {s!r}"


def test_bad_licenses_fail():
    for s in BAD:
        assert not approved(s), f"should REJECT: {s!r} (reason={reject_reason(s)})"


def test_sa_is_rejected_even_though_free():
    # Share-alike is free but rejected on purpose (copyleft on model output).
    assert not approved("CC BY-SA 4.0")


def test_reject_reason_is_descriptive():
    assert "restricted" in reject_reason("CC BY-NC 4.0")
    assert reject_reason("") != ""


def test_no_false_positive_on_words_containing_markers():
    # 'scandinavian' contains 'nd'/'sa'-ish substrings but not as tokens.
    assert approved("CC0 scandinavian folk recording")
    assert approved("Public Domain — nda-free archive")  # 'nda' != 'nd' token


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as e:
                failures += 1
                print(f"FAIL {name}: {e}")
    print(f"\n{'ALL PASSED' if not failures else f'{failures} FAILED'}")
    sys.exit(1 if failures else 0)
