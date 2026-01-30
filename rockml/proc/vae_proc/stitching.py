import numpy as np
import builtins
import pandas as pd
import os


def stitch_patch_predictions_majority_available(
    positions,
    y_pred_patch,
    image_depths,
    patch_height,
    *,
    fill_value=-1,
):
    """
    This function stitches patch-level predictions back to row-level predictions using majority voting,
    but only for rows that have at least one patch covering them. Rows with no coverage are assigned a fill value.
    Returns:
      depths: (H,) float32 array of depths
      y_row: (H,) int32 array of row-level predictions with majority voting, or fill_value for uncovered rows
    """
    H = len(image_depths)
    y_pred_patch = np.asarray(y_pred_patch, dtype=int)

    # use only available pairs
    n = builtins.min(len(positions), len(y_pred_patch))
    positions = positions[:n]
    y_pred_patch = y_pred_patch[:n]

    n_classes = int(y_pred_patch.max()) + 1 if y_pred_patch.size else 0
    vote_counts = np.zeros((H, n_classes), dtype=np.int32)

    for i, pred in enumerate(y_pred_patch):
        pos = positions[i]
        row_start = pos["row_start"] if isinstance(pos, dict) else int(pos[0])
        r0 = builtins.max(0, row_start)
        r1 = builtins.min(H, row_start + patch_height)
        if r0 < r1:
            vote_counts[r0:r1, pred] += 1

    votes = vote_counts.sum(axis=1)
    y_row = np.full(H, fill_value, dtype=np.int32)
    covered = votes > 0
    if n_classes > 0:
        y_row[covered] = vote_counts[covered].argmax(axis=1)

    return np.asarray(image_depths), y_row


def export_stitched_predictions_csv(
    image_depths,
    y_row,
    id_to_facies,
    out_csv="stitched_predictions_vae.csv",
):
    """
    Exports stitched row-level predictions to a CSV file.
    """
    if id_to_facies is None:
        data = {"depth": np.asarray(image_depths), "y_pred": np.asarray(y_row, dtype=int)}
    else:
        facies_names = [id_to_facies.get(int(y), "UNKNOWN") if y != -1 else "NO_DATA" for y in y_row]
        data = {
            "depth": np.asarray(image_depths),
            "facies_name": facies_names,
        }
    
    rockml_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..")
    )

    output_dir = os.path.join(rockml_root, "outputs")
    os.makedirs(output_dir, exist_ok=True)

    path = os.path.join(output_dir, out_csv)

    pd.DataFrame(data).to_csv(path, index=False)


def stitch_and_export_multiwell_majority_available(
    infer_positions,
    y_pred_patch,
    depths_by_well,
    patch_height,
    out_csv_prefix="stitched",
    fill_value=-1,
    manager=None,
):
    """
    Stitches and exports row-level predictions for multiple wells using majority voting,
    only for rows that have at least one patch covering them.
    Exports one CSV file per well.
    """

    # get facies name
    if manager is None:
        id_to_facies = None
    else:
        id_to_facies = {v: k for k, v in manager.global_facies_map.items()}

    y_pred_patch = np.asarray(y_pred_patch, dtype=int)

    # align globally (ignore extra positions or extra preds)
    n = builtins.min(len(infer_positions), len(y_pred_patch))
    infer_positions = infer_positions[:n]
    y_pred_patch = y_pred_patch[:n]

    # group by well using ONLY the aligned subset
    idx_by_well = {}
    for i, p in enumerate(infer_positions):
        idx_by_well.setdefault(p["well_id"], []).append(i)

    for w, idxs in idx_by_well.items():
        pos_w = [infer_positions[i] for i in idxs]
        y_w = y_pred_patch[idxs]
        image_depths = depths_by_well[w]

        depths_out, y_row = stitch_patch_predictions_majority_available(
            positions=pos_w,
            y_pred_patch=y_w,
            image_depths=image_depths,
            patch_height=patch_height,
            fill_value=fill_value,
        )

        export_stitched_predictions_csv(
            depths_out,
            y_row,
            id_to_facies=id_to_facies,
            out_csv=f"{out_csv_prefix}_{w}.csv",
        )
