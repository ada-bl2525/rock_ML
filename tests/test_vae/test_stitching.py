import numpy as np
import pandas as pd
from rockml.proc.vae_proc.stitching import (
    stitch_patch_predictions_majority_available,
    stitch_and_export_multiwell_majority_available,
)


def test_stitch_patch_predictions_majority_available_basic():
    # one well, 10 depth rows
    image_depths = np.arange(10, dtype=np.float32)

    # 2 patches, patch_height=4, overlapping
    positions = [{"row_start": 0}, {"row_start": 2}]
    y_pred_patch = np.array([1, 0], dtype=int)  # patch0 votes class1 on rows 0-3, patch1 votes class0 on rows 2-5

    depths_out, y_row = stitch_patch_predictions_majority_available(
        positions=positions,
        y_pred_patch=y_pred_patch,
        image_depths=image_depths,
        patch_height=4,
        fill_value=-1,
    )

    assert depths_out.shape == (10,)
    assert y_row.shape == (10,)

    # rows 0-1 only covered by patch0 -> class1
    assert (y_row[0:2] == 1).all()

    # rows 2-3 covered by both patches -> tie resolved by argmax (0 vs 1 counts equal -> argmax picks 0? actually vote_counts: one vote each)
    # to avoid depending on tie-breaking, just ensure covered rows are not -1
    assert (y_row[2:6] != -1).all()

    # rows 6-9 uncovered -> -1
    assert (y_row[6:] == -1).all()


def test_stitch_and_export_multiwell_majority_available_creates_csvs(tmp_path):
    # two wells with different depths lengths
    depths_by_well = {
        "a": np.linspace(1000, 1009, 10, dtype=np.float32),
        "b": np.linspace(2000, 2011, 12, dtype=np.float32),
    }

    # positions (mixed wells)
    infer_positions = [
        {"well_id": "a", "row_start": 0},
        {"well_id": "a", "row_start": 4},
        {"well_id": "b", "row_start": 0},
        {"well_id": "b", "row_start": 6},
        {"well_id": "b", "row_start": 8},
    ]

    # predictions shorter than positions on purpose (should ignore the last position)
    y_pred_patch = np.array([1, 1, 0, 0], dtype=int)

    out_prefix = str(tmp_path / "stitched")

    stitch_and_export_multiwell_majority_available(
        infer_positions=infer_positions,
        y_pred_patch=y_pred_patch,
        depths_by_well=depths_by_well,
        patch_height=4,
        out_csv_prefix=out_prefix,
        fill_value=-1,
    )

    # should create CSVs for wells that appear in the aligned subset (first 4 positions include "a" and "b")
    csv_a = tmp_path / "stitched_a.csv"
    csv_b = tmp_path / "stitched_b.csv"

    assert csv_a.exists()
    assert csv_b.exists()

    df_a = pd.read_csv(csv_a)
    df_b = pd.read_csv(csv_b)

    assert list(df_a.columns) == ["depth", "y_pred"]
    assert list(df_b.columns) == ["depth", "y_pred"]

    # lengths must match depth arrays
    assert len(df_a) == len(depths_by_well["a"])
    assert len(df_b) == len(depths_by_well["b"])

    # must contain -1 somewhere (uncovered rows)
    assert (df_a["y_pred"].values == -1).any()
    assert (df_b["y_pred"].values == -1).any()
