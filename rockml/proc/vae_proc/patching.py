import numpy as np
import builtins
from collections import defaultdict

from rockml.proc.vae_proc.log import raw_logs_for_patch_window


def limit_patches_stratified(patches, labels, positions, max_patches, seed=42, log_feats=None):
    """
    This function is to keep up to max_patches while trying to preserve class distribution.
    """

    # if no max patches defined, or within limit, return as is
    if max_patches is None or len(labels) <= max_patches:
        return patches, labels, positions, log_feats

    # initialize random number generator
    rng = np.random.default_rng(seed)

    # group by class, make dictionary of class to list of indices
    by_class = defaultdict(list)
    for i, y in enumerate(labels):
        by_class[int(y)].append(i)

    # determine how many to take from each class
    classes = sorted(by_class.keys())
    k = len(classes)

    # initail numof patches per class
    base = max_patches // builtins.max(k, 1)

    chosen = []
    leftovers = []

    # get indices for this class, shuffle, take base number, rest go to leftovers
    for c in classes:
        idxs = np.array(by_class[c], dtype=int)
        rng.shuffle(idxs)
        take = builtins.min(base, len(idxs))
        chosen.extend(idxs[:take].tolist())
        leftovers.extend(idxs[take:].tolist())

    # shuffle the leftovers, take many as neede d to fill max patches
    rng.shuffle(leftovers)
    need = max_patches - len(chosen)
    if need > 0:
        chosen.extend(leftovers[:need])

    chosen = np.asarray(chosen, dtype=int)

    # finally, gather the outputs
    patches2 = patches[chosen]
    labels2 = labels[chosen]
    positions2 = [positions[i] for i in chosen]
    log_feats2 = log_feats[chosen] if log_feats is not None else None
    return patches2, labels2, positions2, log_feats2


def create_patches(
    image,
    image_depths,
    labels_df,
    patch_height=64,
    stride=32,
    min_coverage=0.7,
    patch_width=None,
    max_patches_per_well=None,
    logs_lookup=None,
    well_id=None,
    log_mode="midpoint",
):
    """
    This function creates patches from a well image and corresponding depth labels.
    It extracts patches of specified height and width, assigns labels based on majority facies class,
    and optionally retrieves log features for each patch.
    Returns:
      patches: (N, patch_height, patch_width, C) or (N, patch_height, patch_width) depending on input
      labels:  (N,)
      facies_to_id: dict
      positions: list of tuples (row_start, depth_top, majority_label)
      log_feats: (N,F) or None
    """
    # validate the dataypes of inputs
    patch_height = int(patch_height)
    stride = int(stride)
    H, W = image.shape[:2]
    patch_width = int(patch_width) if patch_width is not None else W
    max_patches_per_well = int(max_patches_per_well) if max_patches_per_well is not None else None

    # facies mapping (per-well local)
    unique_facies = sorted(labels_df["Facies Class Name"].astype(str).str.strip().unique())
    facies_to_id = {f: i for i, f in enumerate(unique_facies)}

    # pixel label per image row
    pixel_labels = np.full(H, -1, dtype=np.int32)
    for _, row in labels_df.iterrows():
        start = float(row["Start Depth"])
        end = float(row["End Depth"])
        facies = str(row["Facies Class Name"]).strip()

        # skip unknown /unmapped facies
        if facies not in facies_to_id:
            continue

        # map facies to integer label
        lab = facies_to_id[facies]

        # mark pixels in this depth range with this label
        m = (image_depths >= start) & (image_depths < end)
        pixel_labels[m] = lab

    patches, labels, positions = [], [], []
    log_feats_list = []

    # determine if we want use logs
    want_logs = (logs_lookup is not None) and (well_id is not None)

    # slide over the image to extract patches
    for i in range(0, H - patch_height + 1, stride):
        # extract the patch and corresponding pixel labels
        patch = image[i : i + patch_height, :patch_width]
        pl = pixel_labels[i : i + patch_height]
        valid = pl != -1

        # check min coverage
        if valid.sum() < int(patch_height * float(min_coverage)):
            continue

        v = pl[valid]
        if v.size == 0:
            continue

        # determine majority facies class in valid pixels
        maj = int(np.bincount(v).argmax())
        d_top = float(image_depths[i])
        d_bot = float(image_depths[i + patch_height - 1])

        # get log features if requested
        if want_logs:
            lf, _ = raw_logs_for_patch_window(logs_lookup, well_id, d_top, d_bot, mode=log_mode)
            log_feats_list.append(lf)

        patches.append(patch)
        labels.append(maj)
        positions.append((i, d_top, maj))

    # since patches is a lot, convert it to numpy array for efficiency
    patches = np.asarray(patches) if len(patches) else np.empty((0,), dtype=np.uint8)
    labels = np.asarray(labels, dtype=np.int64) if len(labels) else np.empty((0,), dtype=np.int64)

    log_feats = None
    if want_logs and len(log_feats_list):
        log_feats = np.asarray(log_feats_list, dtype=np.float32)

    # if we define max patches, limit them stratified
    if max_patches_per_well is not None and len(labels) > max_patches_per_well:
        patches, labels, positions, log_feats = limit_patches_stratified(
            patches, labels, positions, max_patches_per_well, seed=42, log_feats=log_feats
        )

    return patches, labels, facies_to_id, positions, log_feats
