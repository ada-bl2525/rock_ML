import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import gc
from rockml.proc.vae_proc.io import load_well_data
from rockml.proc.vae_proc.log import prepare_logs_df, build_logs_lookup
from rockml.proc.vae_proc.patching import create_patches
from rockml.models.facies_classifiers.vae.entity import (
    MemoryEfficientGeologicalDatasetManager,
    MemoryEfficientCoreDataset,
)
import pickle
import numpy as np
import traceback

FACIES_GROUP_MAP = {
    "bs": "bs_nc",
    "nc": "bs_nc",
    "is": "is_ih",
    "ih": "is_ih",
    "sh": "sh",
    "os": "os_s",
    "s": "os_s",
}


def group_facies_labels_df(
    labels_df,
    group_map,
    facies_col="Facies Class Name",
    keep_unmapped=True,
    unmapped_value="OTHER",
):
    """
    Group facies in an interval labels dataframe.
    Arguments
    labels_df : pd.DataFrame
        Must contain a facies column (default: 'Facies Class Name').
    group_map : dict
        Mapping from original facies name -> grouped facies name.
        Example: {"bs":"bs_nc", "nc":"bs_nc", "ih":"is_ih", "is":"is_ih", etc}.
    facies_col : str
        Column name containing facies labels.
    keep_unmapped : bool
        If True, leaves facies not in group_map unchanged.
        If False, sets unmapped facies to `unmapped_value`.
    unmapped_value : str
        Value used when keep_unmapped=False.

    Returns:
    pd.DataFrame
        Copy of labels_df with grouped facies names in facies_col.
    """
    df = labels_df.copy()
    df[facies_col] = df[facies_col].astype(str).str.strip()

    mapped = df[facies_col].map(group_map)

    if keep_unmapped:
        df[facies_col] = mapped.fillna(df[facies_col])
    else:
        df[facies_col] = mapped.fillna(unmapped_value)

    return df


def compute_mean_std(dataset, batch_size=32, num_workers=4):
    """
    compute per-channel mean and std over the dataset using a DataLoader.
    Args:
        dataset: torch.utils.data.Dataset
        batch_size: int
        num_workers: int
    Returns:
        mean: torch.Tensor of shape (C,)
        std: torch.Tensor of shape (C,)
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    channel_sum = None
    channel_sq = None
    n_pixels = 0

    for batch in loader:
        x = batch["image"]  # (B,C,H,W)
        b, c, h, w = x.shape
        x = x.view(b, c, -1)

        if channel_sum is None:
            channel_sum = torch.zeros(c, dtype=torch.float64)
            channel_sq = torch.zeros(c, dtype=torch.float64)

        channel_sum += x.sum(dim=(0, 2)).double()
        channel_sq += (x.double() ** 2).sum(dim=(0, 2))
        n_pixels += b * h * w

    mean = (channel_sum / n_pixels).float()
    std = torch.sqrt(channel_sq / n_pixels - mean.double() ** 2).float()
    return mean, std


def build_inference_dataset_and_loader(
    well_ids,
    *,
    well_data,  # logs dataframe
    cache_dir="./patch_cache",
    target_width=755,
    patch_height=64,
    stride=32,
    min_coverage=0.9,
    max_patches_per_well=None,
    log_mode="midpoint",
    mean=None,
    std=None,
    batch_size=32,
    num_workers=4,
    shuffle=False,
    crop_mode="center",
    crop_w=256,
):
    """
    Build inference dataset + dataloader inferencing well/s, and keep depths for stitching.
    Args:
        well_ids: list[str] or str
            Well IDs to process.
        well_data: pd.DataFrame
            Logs dataframe for all wells.
        cache_dir: str
            Directory to cache patches.
        target_width: int
            Target width to resize well images to.
        patch_height: int
            Height of patches to extract.
        stride: int
            Stride for patch extraction.
        min_coverage: float
            Minimum coverage of labeled pixels in a patch.
        max_patches_per_well: int
            Maximum patches to extract per well.if None will return all patches
        log_mode: str
            How to extract log features for patches.
        mean: list[float] or None
            Per-channel mean for normalization. If None, compute from data.
        std: list[float] or None
            Per-channel std for normalization. If None, compute from data.
        batch_size: int
            Batch size for DataLoader.
        num_workers: int
            Number of workers for DataLoader.
        shuffle: bool
            Whether to shuffle data in DataLoader.
        crop_mode: str
            Crop mode for dataset.
        crop_w: int
            Crop width for dataset.

    Returns:
        manager, infer_ds, infer_loader, depths_by_well

    where depths_by_well[well_id] = image_depths (H,)
    """
    # normalize well_ids to list[str]
    if isinstance(well_ids, str):
        well_ids = [well_ids]
    well_ids = [str(w).strip().lower() for w in well_ids]

    manager = MemoryEfficientGeologicalDatasetManager(target_width=target_width, cache_dir=cache_dir)

    # logs lookup
    logs_df = prepare_logs_df(well_data)
    logs_lookup = build_logs_lookup(logs_df)

    depths_by_well = {}
    successful = []

    # process only requested wells
    for well_id in well_ids:
        try:
            image, depths, labels_df = load_well_data(well_id=well_id, base_path="../rockml/data")
            depths_by_well[well_id] = depths  # keep for stitching

            labels_df = group_facies_labels_df(labels_df, FACIES_GROUP_MAP)

            # create patches
            patches, labels, facies_map, positions, log_feats = create_patches(
                image,
                depths,
                labels_df,
                patch_height=patch_height,
                stride=stride,
                min_coverage=min_coverage,
                max_patches_per_well=max_patches_per_well,
                logs_lookup=logs_lookup,
                well_id=well_id,
                log_mode=log_mode,
            )

            manager.add_well(
                well_id=well_id,
                patches=patches,
                labels=labels,
                positions=positions,
                local_facies_map=facies_map,
                log_feats=log_feats,
            )

            successful.append(well_id)
            del image, labels_df, patches, labels, positions
            gc.collect()

        except Exception:
            print(f"Failed well {well_id}")
            traceback.print_exc()

    if not successful:
        raise RuntimeError("No wells were successfully processed; cannot build inference dataset.")

    #  Build a single "all" split dict from cached meta for all processed wells
    positions_out = []
    labels_out = []
    log_feats_out = []

    for w, info in manager.well_data.items():
        with open(info["meta_path"], "rb") as f:
            meta = pickle.load(f)

        y = np.asarray(meta["labels"], dtype=np.int64)
        pos = meta["positions"]
        lf = meta.get("log_feats", None)
        n = int(info["num_patches"])

        for i in range(n):
            row_start, depth_start, _ = pos[i]
            positions_out.append(
                {
                    "well_id": w,
                    "patch_path": info["patch_path"],
                    "cache_idx": i,
                    "row_start": int(row_start),
                    "depth_start": float(depth_start),
                }
            )

        labels_out.append(y)
        if lf is not None:
            log_feats_out.append(lf)

    split_all = {
        "labels": np.concatenate(labels_out, axis=0) if labels_out else np.empty((0,), dtype=np.int64),
        "positions": positions_out,
        "log_feats": np.concatenate(log_feats_out, axis=0) if log_feats_out else None,
    }

    # transforms
    if (mean is None) or (std is None):
        stat_tf = transforms.Compose([transforms.Lambda(lambda x: x / 255.0)])
        stat_ds = MemoryEfficientCoreDataset(split_all, transform=stat_tf, crop_mode=crop_mode, crop_w=crop_w)
        mean_t, std_t = compute_mean_std(stat_ds, batch_size=batch_size, num_workers=num_workers)
        mean, std = mean_t.tolist(), std_t.tolist()

    infer_tf = transforms.Compose(
        [
            transforms.Lambda(lambda x: x / 255.0),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    infer_ds = MemoryEfficientCoreDataset(split_all, transform=infer_tf, crop_mode=crop_mode, crop_w=crop_w)
    infer_loader = DataLoader(
        infer_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )

    return manager, infer_ds, infer_loader, depths_by_well


def predict(vae, clf, inference_loader, device):
    """
    Perform inference using the provided VAE and classifier on the inference_loader.
    Args:
        vae: MultiModalVAE
            Pre-trained VAE model for feature extraction.
        clf: LatentClassifier
            Pre-trained classifier model.
        inference_loader: DataLoader
            DataLoader for inference dataset.
        device: torch.device
            Device to run inference on (CPU or GPU).
    Returns:
        y_true_inference_all: np.ndarray
            True labels for all inference samples.
        y_pred_inference_all: np.ndarray
            Predicted labels for all inference samples.
    """
    vae.eval()
    clf.eval()

    y_true_inference_all = []
    y_pred_inference_all = []

    with torch.no_grad():
        for batch in inference_loader:
            x_img = batch["image"].to(device) if torch.is_tensor(batch["image"]) else None
            x_tab = batch["log_feat"].to(device).float() if torch.is_tensor(batch["log_feat"]) else None
            y = batch["label"]

            # extract latent (use mu)
            z = vae.extract_latent(x_img=x_img, x_tab=x_tab, use_mu=True)

            # classify
            logits = clf(z)
            y_pred = logits.argmax(dim=1)

            y_true_inference_all.append(y.cpu())
            y_pred_inference_all.append(y_pred.cpu())

    y_true_inference_all = torch.cat(y_true_inference_all).numpy()
    y_pred_inference_all = torch.cat(y_pred_inference_all).numpy()

    return y_true_inference_all, y_pred_inference_all
