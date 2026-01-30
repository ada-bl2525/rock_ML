import numpy as np
import pickle
from pathlib import Path
import torch
from torch.utils.data import Dataset


class MemoryEfficientGeologicalDatasetManager:
    """
    This class manages geological core image patches and their associated metadata, using caching to
    handle large datasets efficiently.
    """

    def __init__(self, target_width=755, cache_dir="./patch_cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.target_width = int(target_width)

        self.well_data = {}  # dictionary of well_id to data info
        self.global_facies_map = {}  # dictionary of facies name to integer id
        self.next_global_id = 0
        self.splits = None

    def _to_global_labels(self, local_labels: np.ndarray, local_facies_map: dict):
        """
        Convert local facies labels (per-well) to global labels using the provided local facies mapping.
        Return:
        global_labels: np.ndarray of shape (N,) with global facies ids
        """
        local_to_global = {}
        for facies_name, local_id in local_facies_map.items():
            # assign global id if not already assigned
            if facies_name not in self.global_facies_map:
                self.global_facies_map[facies_name] = self.next_global_id
                self.next_global_id += 1
            local_to_global[int(local_id)] = self.global_facies_map[facies_name]

        return np.array([local_to_global.get(int(lb), -1) for lb in local_labels], dtype=np.int64)

    def add_well(self, well_id, patches, labels, positions, local_facies_map, metadata=None, log_feats=None):
        """
        Add a well's patches and metadata to the cache..
        Return:
            y_global: np.ndarray of shape (N,) with global facies ids
        """
        w = str(well_id).strip().lower()

        # save patches as a memory-mapped .npy file
        patch_path = self.cache_dir / f"{w}_patches.npy"
        np.save(patch_path, patches.astype(np.uint8, copy=False))

        # convert local labels to global labels
        y_global = self._to_global_labels(labels, local_facies_map)

        # check length
        n = int(len(y_global))
        if len(positions) != n:
            raise ValueError(f"[{w}] positions mismatch: {len(positions)} vs {n}")
        if log_feats is not None and len(log_feats) != n:
            raise ValueError(f"[{w}] log_feats mismatch: {len(log_feats)} vs {n}")

        # save metadata as a pickle file
        meta_path = self.cache_dir / f"{w}_meta.pkl"
        with open(meta_path, "wb") as f:
            pickle.dump(
                {
                    "labels": y_global,
                    "positions": positions,
                    "log_feats": log_feats,
                    "metadata": metadata or {},
                },
                f,
            )

        # record well data info
        self.well_data[w] = {
            "patch_path": str(patch_path),
            "meta_path": str(meta_path),
            "num_patches": n,
        }

        print(f"Added well {w}: {n} patches")
        return y_global

    def create_well_based_splits(self, test_wells, val_wells):
        """
        create train/val/test splits based on well ids.
        Returns:
          splits: dict with keys "train", "val", "test", each containing:
            - "labels": np.ndarray of shape (N,) with global facies ids
            - "positions": list of dicts with keys:
                - "well_id": str
                - "patch_path": str
                - "cache_idx": int
                - "row_start": int
                - "depth_start": float
            - "log_feats": np.ndarray of shape (N,F) or None
        """
        # normalize well ids
        test_wells = [str(w).strip().lower() for w in (test_wells or [])]
        val_wells = [str(w).strip().lower() for w in (val_wells or [])]

        # make all well set
        all_wells = sorted(self.well_data.keys())
        all_set = set(all_wells)

        # check for missing wells
        missing_test = [w for w in test_wells if w not in all_set]
        missing_val = [w for w in val_wells if w not in all_set]
        if missing_test or missing_val:
            raise KeyError(
                f"Missing wells.\nMissing test: {missing_test}\nMissing val: {missing_val}\nAvailable: {all_wells}"
            )

        # check for overlaps
        if set(test_wells) & set(val_wells):
            raise ValueError(f"Overlap test/val: {set(test_wells) & set(val_wells)}")

        # determine train wells
        train_wells = [w for w in all_wells if (w not in set(test_wells)) and (w not in set(val_wells))]

        def combine(wells):
            """
            Combine data from multiple wells into a single split.
            Returns:
                out: dict with keys:
                    - "labels": np.ndarray of shape (N,) with global facies ids
                    - "positions": list of dicts with keys:
                        - "well_id": str
                        - "patch_path": str
                        - "cache_idx": int
                        - "row_start": int
                        - "depth_start": float
                    - "log_feats": np.ndarray of shape (N,F) or None
            """
            positions_out = []
            labels_out = []
            log_feats_out = []

            # -----  THIS PART OF THE CODE WAS ASSISTED BY GEN-AI -----
            for w in wells:
                info = self.well_data[w]
                with open(info["meta_path"], "rb") as f:
                    meta = pickle.load(f)

                y = np.asarray(meta["labels"], dtype=np.int64)
                pos = meta["positions"]
                lf = meta.get("log_feats", None)

                n = info["num_patches"]
                if len(y) != n or len(pos) != n:
                    raise ValueError(f"[{w}] meta mismatch (labels/positions) vs num_patches={n}")
                if lf is not None and len(lf) != n:
                    raise ValueError(f"[{w}] meta mismatch log_feats vs num_patches={n}")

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

            out = {
                "labels": np.concatenate(labels_out, axis=0) if labels_out else np.empty((0,), dtype=np.int64),
                "positions": positions_out,
                "log_feats": np.concatenate(log_feats_out, axis=0) if log_feats_out else None,
            }
            return out

        self.splits = {
            "train": combine(train_wells),
            "val": combine(val_wells),
            "test": combine(test_wells),
        }

        print("\nSPLITS:")
        for name, wells in [("train", train_wells), ("val", val_wells), ("test", test_wells)]:
            n = sum(self.well_data[w]["num_patches"] for w in wells)
            print(f"  {name.upper()}: {len(wells)} wells, {n:,} patches")

        return self.splits

    def __instantiate_pytorch_dataset(self, split_name, transform=None, crop_mode="center", crop_w=256):
        """
        Create a PyTorch Dataset for the specified split.
        Returns:
          dataset: MemoryEfficientCoreDataset
        """
        if self.splits is None:
            raise ValueError("Call create_well_based_splits(...) first.")
        return MemoryEfficientCoreDataset(
            self.splits[split_name], transform=transform, crop_mode=crop_mode, crop_w=crop_w
        )

    def create_pytorch_datasets(self, split_name, transform=None, crop_mode="center", crop_w=256):
        """
        Create PyTorch Datasets for train/val/test splits.
        Returns:
          dataset: MemoryEfficientCoreDataset
        """
        return self.__instantiate_pytorch_dataset(split_name, transform=transform, crop_mode=crop_mode, crop_w=crop_w)


class MemoryEfficientCoreDataset(Dataset):
    """
    PyTorch Dataset for memory-efficient loading of geological core image patches and metadata.
    Args:
      - split_data: dict with keys "labels", "positions", "log_feats" (optional)
      - transform: optional torchvision transforms to apply to images
      - crop_mode: "random" or "center" cropping for width
      - crop_w: target width after cropping
    Returns:
      - dict with keys:
          - "image": torch.Tensor of shape (C,H,W)
          - "log_feat": torch.Tensor of shape (F,)
          - "label": torch.Tensor scalar
          - "well_id": str
          - "sample_idx": int
    """

    def __init__(self, split_data, transform=None, crop_mode="random", crop_w=256):
        self.labels = np.asarray(split_data["labels"], dtype=np.int64)
        self.positions = split_data["positions"]
        self.log_feats = split_data.get("log_feats", None)  # (N,F) or None
        self.transform = transform
        self.crop_mode = crop_mode
        self.crop_w = crop_w
        self._memmaps = {}

        # determine F once (so zeros have correct shape)
        self.F = int(self.log_feats.shape[1]) if self.log_feats is not None else 1

    def __len__(self):
        return int(len(self.labels))

    # ------ THE IDEA IMPLEMENTATION OF memmap WAS ASSISTED BY GEN-AI ------
    def _memmap(self, path):
        if path not in self._memmaps:
            self._memmaps[path] = np.load(path, mmap_mode="r")
        return self._memmaps[path]

    def _crop_width(self, x: torch.Tensor):
        """
        Crop the width of the image tensor x to self.crop_w using the specified crop_mode.
        Args:
        - x: torch.Tensor of shape (C,H,W)
        Returns:
        - x_cropped: torch.Tensor of shape (C,H,crop_w)
        """
        if self.crop_w is None:
            return x
        _, _, W = x.shape
        if W <= self.crop_w:
            return x

        if self.crop_mode == "random":
            start = int(np.random.randint(0, W - self.crop_w + 1))
        else:
            start = int((W - self.crop_w) // 2)

        return x[:, :, start : start + self.crop_w]

    def __getitem__(self, idx):
        y = int(self.labels[idx])
        pos = self.positions[idx]
        arr = self._memmap(pos["patch_path"])
        patch = arr[pos["cache_idx"]]  # (H,W,C) or (H,W)

        # to (C,H,W)
        if patch.ndim == 2:
            patch = patch[None, :, :]
        else:
            patch = np.transpose(patch, (2, 0, 1))

        x = torch.from_numpy(patch.copy()).float()
        x = self._crop_width(x)  # crop the image to target width

        if self.transform:
            x = self.transform(x)

        # get log features
        if self.log_feats is None:
            lf = torch.zeros(self.F, dtype=torch.float32)
        else:
            lf = torch.from_numpy(self.log_feats[idx]).float()

        return {
            "image": x,
            "log_feat": lf,
            "label": torch.tensor(y, dtype=torch.long),
            "well_id": pos["well_id"],
            "sample_idx": idx,
        }

    def get_class_weights(self):
        """
        Compute class weights inversely proportional to class frequencies.
        Returns:
            class_weights: torch.Tensor of shape (num_classes,)
        """
        y = self.labels[self.labels >= 0]
        n_classes = int(y.max() + 1) if y.size else 1
        counts = np.bincount(y, minlength=n_classes).astype(np.float64)
        total = counts.sum()
        w = total / (n_classes * (counts + 1e-6))
        return torch.tensor(w, dtype=torch.float32)

    def get_sample_weights(self):
        """
        Get sample weights based on class weights for imbalanced datasets.
        Returns:
            sample_weights: torch.Tensor of shape (N,)
        """
        cw = self.get_class_weights().numpy()
        y = np.clip(self.labels, 0, len(cw) - 1)
        return torch.tensor(cw[y], dtype=torch.float32)
