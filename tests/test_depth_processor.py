from rockml.depth_processor import DepthProcessor
import numpy as np
import pandas as pd
import pytest


def test_apply_depth_shifts_positive():
    dp = DepthProcessor("/", "/")

    dummy_array = np.array(
        [1950, 1955.5, 2000, 2000.002, 2050, 2100, 2200, 2300, 2350])

    shifts = [
        (1950, 2000, 5),
        (2050, 2200, 7),
        (2300, 2350, 3)
    ]
    expected_result = np.array(
        [1955, 1960.5, 2005, 2000.002, 2057, 2107, 2207, 2303, 2353])

    np.testing.assert_allclose(
        dp.apply_depth_shifts(
            depth_core=dummy_array, shifts=shifts), expected_result,
        err_msg="Depth shift logic failed"
    )


def test_apply_depth_shifts_negative():
    dp = DepthProcessor("/", "/")

    dummy_array = np.array(
        [1949.9, 1950, 1955.5, 2000, 2000.002, 2050, 2100, 2200, 2250, 2300, 2350]
    )

    shifts = [
        (1950, 2000, -5),
        (2050, 2200, -7),
        (2300, 2350, -3),
    ]
    expected_result = np.array(
        [1949.9, 1945, 1950.5, 1995, 2000.002, 2043, 2093, 2193, 2250, 2297, 2347]
    )

    np.testing.assert_allclose(
        dp.apply_depth_shifts(
            depth_core=dummy_array, shifts=shifts), expected_result,
        err_msg="Depth shift logic failed"
    )


def test_apply_depth_shifts_no_shifts():
    dp = DepthProcessor("/", "/")

    dummy_array = np.array(
        [1949.9, 1950, 1955.5, 2000, 2000.002, 2050, 2100, 2200, 2250, 2300, 2350]
    )

    shifts = [
        (2000, 1950, -5),  # backwards top and bottom
        (2050, 2100, 0),  # zero shift value
    ]
    expected_result = dummy_array

    np.testing.assert_allclose(
        dp.apply_depth_shifts(
            depth_core=dummy_array, shifts=shifts), expected_result,
        err_msg="Depth shift logic failed"
    )


def test_apply_depth_shifts_empty_shifts():
    dp = DepthProcessor("/", "/")

    dummy_array = np.array(
        [1949.9, 1950, 1955.5, 2000, 2000.002, 2050, 2100, 2200, 2250, 2300, 2350]
    )

    shifts = []
    expected_result = dummy_array
    np.testing.assert_allclose(
        dp.apply_depth_shifts(
            depth_core=dummy_array, shifts=shifts), expected_result,
        err_msg="Depth shift logic failed"
    )


@pytest.mark.parametrize("shifts_data, expected", [
    ([(1949, 1950, 10)], pd.DataFrame({"DEPTH": [1959.9, 1960, 1955.5]})),
    ([(1949, 1950, -5)], pd.DataFrame({"DEPTH": [1944.9, 1945, 1955.5]}))
]
)
def test_apply_depth_shifts_labels(shifts_data, expected):
    dummy_data = pd.DataFrame({"DEPTH": [1949.9, 1950, 1955.5]})
    dp = DepthProcessor("/", "/")
    pd.testing.assert_frame_equal(
        dp.apply_depth_shifts_labels(dummy_data, shifts_data), expected)


def test__init_file_not_exists():
    file_path = "path/to/non_existent_file.npy"
    with pytest.raises(FileNotFoundError) as e:
        DepthProcessor(file_path, "/")

    assert file_path in str(e.value)
    assert "File not found:" in str(e.value)
