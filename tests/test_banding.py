import numpy as np
import pytest

from adaptivelut.banding import banding_score, gain_lut, grey_response
from adaptivelut.controls import limit_shadow_gain
from adaptivelut.luts import identity_lut


def test_identity_has_no_banding_and_returns_every_code():
    np.testing.assert_array_equal(grey_response(identity_lut(33))[:, 0], np.arange(256))
    assert banding_score(identity_lut(33)) == 0.0
    assert banding_score(gain_lut(1.0)) == 0.0


def test_score_grows_with_gain():
    scores = [banding_score(gain_lut(g)) for g in (1, 2, 4, 8)]
    assert scores == sorted(scores) and len(set(scores)) == 4
    assert scores[2] == pytest.approx(3.0, abs=0.6)  # a slope of 4 skips about 3 levels per step


def test_a_darkening_table_has_no_banding_by_this_measure():
    assert banding_score(gain_lut(0.5)) == 0.0


def test_the_limit_lowers_the_score():
    lut = gain_lut(8.0)
    assert banding_score(limit_shadow_gain(lut, 2.0)) < banding_score(lut)


def test_gain_lut_checks_its_input():
    with pytest.raises(ValueError):
        gain_lut(0)


def test_first_moves_the_window():
    lut = gain_lut(4.0)  # steep below 0.125 (code 32), gentle above
    assert banding_score(lut, first=40) < banding_score(lut)
    assert banding_score(lut, first=40, codes=32) < 1.0
