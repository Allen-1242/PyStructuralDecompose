import numpy as np
import pytest

from structuraldecompose import BreakPoints, StructuralDecompose

# Annual flow of the Nile, 1871-1970: the example series of the R package
NILE = np.array([
    1120, 1160, 963, 1210, 1160, 1160, 813, 1230, 1370, 1140,
    995, 935, 1110, 994, 1020, 960, 1180, 799, 958, 1140,
    1100, 1210, 1150, 1250, 1260, 1220, 1030, 1100, 774, 840,
    874, 694, 940, 833, 701, 916, 692, 1020, 1050, 969,
    831, 726, 456, 824, 702, 1120, 1100, 832, 764, 821,
    768, 845, 864, 862, 698, 845, 744, 796, 1040, 759,
    781, 865, 845, 944, 984, 897, 822, 1010, 771, 676,
    649, 846, 812, 742, 801, 1040, 860, 874, 848, 890,
    744, 749, 838, 1050, 918, 986, 797, 923, 975, 815,
    1020, 906, 901, 1170, 912, 746, 919, 718, 714, 740,
])


def test_defaults_find_the_nile_level_shift():
    assert BreakPoints(NILE).tolist() == [0, 28, 100]
    assert StructuralDecompose(NILE)["breakpoints"].tolist() == [0, 28, 100]


def test_components_add_up_to_the_series():
    out = StructuralDecompose(NILE)
    total = out["trend_line"] + out["seasonality"] + out["trend"] + out["remainder"]
    np.testing.assert_allclose(total, NILE)


def test_short_series_warns():
    short = np.repeat([10.0, 30.0], 15) + np.sin(np.arange(1, 31))
    with pytest.warns(UserWarning, match="larger break_level"):
        BreakPoints(short)
    assert BreakPoints(short, break_level=0.2).tolist() == [0, 15, 30]


def test_unknown_break_algorithm_is_rejected():
    with pytest.raises(ValueError, match="Unknown break_algorithm"):
        BreakPoints(NILE, break_algorithm="nope")
