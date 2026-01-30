import numpy as np
import pandas as pd

from rockml.proc.vae_proc.patching import limit_patches_stratified, create_patches


def _make_dummy_data(N=20, H=64, W=256, C=3):
    patches = np.arange(N * H * W * C, dtype=np.float32).reshape(N, H, W, C)
    labels = np.array([0] * 10 + [1] * 6 + [2] * 4, dtype=np.int64)  # make his imbalanced
    positions = [("wellA", float(i), float(i) + 0.5) for i in range(N)]
    log_feats = np.arange(N * 5, dtype=np.float32).reshape(N, 5)
    # print(patches.shape, labels.shape, len(positions), log_feats.shape)
    return patches, labels, positions, log_feats


def test_limit_patches_stratified_max_none_returns_unchanged():
    patches, labels, positions, log_feats = _make_dummy_data()

    # None passed as max pathces, num of patches should be unchanged
    p2, y2, pos2, lf2 = limit_patches_stratified(
        patches, labels, positions, max_patches=None, seed=42, log_feats=log_feats
    )

    # should be identical objects / content
    assert p2.shape == patches.shape
    assert np.array_equal(y2, labels)
    assert pos2 == positions
    assert np.array_equal(lf2, log_feats)


def test_limit_patches_stratified_limits_and_preserves_alignment_and_reproducible():
    patches, labels, positions, log_feats = _make_dummy_data(N=20)

    max_patches = 9
    p2a, y2a, pos2a, lf2a = limit_patches_stratified(
        patches, labels, positions, max_patches=max_patches, seed=42, log_feats=log_feats
    )
    p2b, y2b, pos2b, lf2b = limit_patches_stratified(
        patches, labels, positions, max_patches=max_patches, seed=42, log_feats=log_feats
    )

    # size limited correctly
    assert p2a.shape[0] == max_patches
    assert y2a.shape[0] == max_patches
    assert len(pos2a) == max_patches
    assert lf2a.shape[0] == max_patches

    # reproducible for same seed
    assert np.array_equal(p2a, p2b)
    assert np.array_equal(y2a, y2b)
    assert pos2a == pos2b
    assert np.array_equal(lf2a, lf2b)

    # should not introduce classes outside original set
    assert set(np.unique(y2a)).issubset(set(np.unique(labels)))


def test_create_patches_basic_without_logs():
    # create a dummy image data
    H, W, C = 8, 6, 3
    image = np.random.randint(0, 255, size=(H, W, C), dtype=np.uint8)
    image_depths = np.arange(H, dtype=np.float32)  # 0..7 maps one depth per row

    # create dummy label: facies A for rows 0..3, facies B for rows 4..7 ---
    labels_df = pd.DataFrame(
        {
            "Start Depth": [0.0, 4.0],
            "End Depth": [4.0, 8.0],
            "Facies Class Name": ["A", "B"],
        }
    )

    patches, labels, facies_to_id, positions, log_feats = create_patches(
        image=image,
        image_depths=image_depths,
        labels_df=labels_df,
        patch_height=4,
        stride=4,
        min_coverage=1.0,  # require all rows labeled
        patch_width=None,
        max_patches_per_well=None,
        logs_lookup=None,
        well_id=None,
    )

    # Two patches: rows [0to3] and [4to7]
    assert patches.shape == (2, 4, W, C)
    assert labels.shape == (2,)
    assert isinstance(facies_to_id, dict)
    assert len(positions) == 2
    assert log_feats is None

    # facies mapping should include both classes
    assert set(facies_to_id.keys()) == {"A", "B"}

    # Majority labels should match patch region
    # First patch is entirely A, second patch is entirely B
    assert labels[0] == facies_to_id["A"]
    assert labels[1] == facies_to_id["B"]

    # Position tuple format: (row_start, depth_top, majority_label)
    assert positions[0][0] == 0
    assert positions[1][0] == 4


def test_create_patches_with_logs_returns_log_feats():
    # create a dummy image data
    H, W, C = 8, 6, 3
    image = np.random.randint(0, 255, size=(H, W, C), dtype=np.uint8)
    image_depths = np.arange(H, dtype=np.float32)

    labels_df = pd.DataFrame(
        {
            "Start Depth": [0.0, 4.0],
            "End Depth": [4.0, 8.0],
            "Facies Class Name": ["A", "B"],
        }
    )

    # ---- THIS PART OF CREATING DUMMY LOGS LOOKUP WAS ASSISTED BY GEN-AI ---- #
    # dummy logs lookup for well "well-1"
    # depth samples align with image_depths
    logs_lookup = {
        "__log_cols__": ("GR", "RDEP"),
        "well-1": {
            "depth": np.array(image_depths, dtype=np.float64),
            "logs": np.stack([np.linspace(10, 20, H), np.linspace(100, 200, H)], axis=1).astype(np.float32),
        },
    }

    patches, _, _, _, log_feats = create_patches(
        image=image,
        image_depths=image_depths,
        labels_df=labels_df,
        patch_height=4,
        stride=4,
        min_coverage=1.0,
        logs_lookup=logs_lookup,
        well_id="Well-1",  # should be lowercased inside the lookup, if not, then can't read lookup
        log_mode="midpoint",
    )

    assert patches.shape[0] == 2
    assert log_feats is not None
    assert log_feats.shape == (2, 2)  # (N,F) where F=2 log columns
    assert log_feats.dtype == np.float32


def test_create_patches_respects_min_coverage_filters_out():
    # Image with depths, but only part of it labeled => should filter out if min_coverage high
    H, W = 8, 6
    image = np.random.randint(0, 255, size=(H, W), dtype=np.uint8)  # grayscale OK
    image_depths = np.arange(H, dtype=np.float32)

    # Only label rows 0to3, leaving rows 4to7 as -1
    labels_df = pd.DataFrame(
        {
            "Start Depth": [0.0],
            "End Depth": [4.0],
            "Facies Class Name": ["A"],
        }
    )

    patches, labels, _, positions, log_feats = create_patches(
        image=image,
        image_depths=image_depths,
        labels_df=labels_df,
        patch_height=4,
        stride=4,
        min_coverage=1.0,  # requires 4/4 rows labeled
    )

    # Only the first patch (rows 0to3) meets coverage; second patch (4to7) has 0 labeled rows
    assert patches.shape[0] == 1
    assert labels.shape[0] == 1
    assert len(positions) == 1
    assert log_feats is None
