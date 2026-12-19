import numpy as np

from edgecorner.canny import canny, hysteresis, non_max_suppression


def test_non_max_suppression_keeps_only_the_peak():
    magnitude = np.array(
        [[10, 10, 10], [60, 70, 60], [150, 160, 150], [80, 90, 80], [20, 20, 20]]
    )
    angles = np.full((5, 3), 90)

    result = non_max_suppression(magnitude, angles)

    assert result[1, 1] == 0
    assert result[2, 1] == 160
    assert result[3, 1] == 0


def test_hysteresis_on_hand_checked_row():
    row = np.array([[0, 85, 40, 20, 0, 0, 30, 0]])
    result = hysteresis(row, 20, 60)

    assert result[0, 1]  # 85: strong
    assert result[0, 2]  # 40: weak, touches 85
    assert result[0, 3]  # 20: weak, touches 40 (the chain)
    assert not result[0, 6]  # 30: weak, but no strong pixel in its chain


def test_canny_finds_a_vertical_edge():
    image = np.zeros((20, 20))
    image[:, 10:] = 200  # left half black, right half white: one edge between 9 and 10

    edges = canny(image, 5, 1, 20, 60)

    assert edges[:, 9:11].any()  # the edge is found on the line
    assert not edges[:, :8].any()  # nothing in the flat black area
    assert not edges[:, 12:].any()  # nothing in the flat white area
