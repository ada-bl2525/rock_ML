import numpy as np
import pandas as pd
import torch

import rockml.proc.vae_proc.utils as m


### --- PART OF THIS TEST FUNCTION IS HELPED BY GENERATIVE AI, such as making dummy and stub function --- ###
def test_build_inference_dataset_and_loader_simple(monkeypatch, tmp_path):
    # dummy well manager
    class DummyManager:
        def __init__(self, target_width=755, cache_dir="./patch_cache"):
            self.target_width = target_width
            self.cache_dir = tmp_path
            self.well_data = {}

        def add_well(self, well_id, patches, labels, positions, local_facies_map, metadata=None, log_feats=None):
            w = str(well_id).strip().lower()
            # fake meta path for later "loading"
            meta_path = self.cache_dir / f"{w}_meta.pkl"
            patch_path = self.cache_dir / f"{w}_patches.npy"

            # store minimal metadata exactly as builder expects
            import pickle

            with open(meta_path, "wb") as f:
                pickle.dump(
                    {"labels": labels, "positions": positions, "log_feats": log_feats, "metadata": metadata or {}},
                    f,
                )

            self.well_data[w] = {
                "meta_path": str(meta_path),
                "patch_path": str(patch_path),
                "num_patches": len(labels),
            }

    # dummy well dataset
    class DummyDataset:
        def __init__(self, split_dict, transform=None, crop_mode="center", crop_w=256):
            self.split = split_dict
            self.positions = split_dict["positions"]
            self.transform = transform

        def __len__(self):
            return len(self.split["positions"])

        def __getitem__(self, idx):
            # minimal batch keys that inference loop uses
            # image: (C,H,W), log_feat: (F,), label: int
            x = torch.zeros(1, 64, 64)
            lf = torch.zeros(10)
            y = int(self.split["labels"][idx]) if len(self.split["labels"]) else 0
            return {"image": x, "log_feat": lf, "label": torch.tensor(y)}

    # dummy functons
    def fake_prepare_logs_df(df):
        return df

    def fake_build_logs_lookup(df):
        return {"__log_cols__": ("a",)}

    def fake_load_well_data(well_id, base_path=None, **kwargs):
        # image: (H,W,3), depths: (H,), labels_df: any df
        H, W = 128, 20
        image = np.zeros((H, W, 3), dtype=np.uint8)
        depths = np.linspace(1000.0, 1000.0 + (H - 1) * 0.5, H).astype(np.float32)
        labels_df = pd.DataFrame({"Start Depth": [1000.0], "End Depth": [1000.0 + 10.0], "Facies Class Name": ["a"]})
        return image, depths, labels_df

    def fake_group_facies_labels_df(labels_df, group_map):
        return labels_df

    def fake_create_patches(
        image,
        depths,
        labels_df,
        patch_height=64,
        stride=32,
        min_coverage=0.9,
        max_patches_per_well=None,
        logs_lookup=None,
        well_id=None,
        log_mode="midpoint",
    ):
        # 3 patches per well
        patches = np.zeros((3, patch_height, image.shape[1], 3), dtype=np.uint8)
        labels = np.array([0, 1, 0], dtype=np.int64)
        facies_map = {"a": 0, "b": 1}
        positions = [(0, float(depths[0]), 0), (32, float(depths[32]), 1), (64, float(depths[64]), 0)]
        log_feats = np.zeros((3, 10), dtype=np.float32)
        return patches, labels, facies_map, positions, log_feats

    def fake_compute_mean_std(dataset, batch_size=32, num_workers=4):
        return torch.tensor([0.5]), torch.tensor([0.2])

    # patch into module under test
    monkeypatch.setattr(m, "MemoryEfficientGeologicalDatasetManager", DummyManager)
    monkeypatch.setattr(m, "MemoryEfficientCoreDataset", DummyDataset)
    monkeypatch.setattr(m, "prepare_logs_df", fake_prepare_logs_df)
    monkeypatch.setattr(m, "build_logs_lookup", fake_build_logs_lookup)
    monkeypatch.setattr(m, "load_well_data", fake_load_well_data)
    monkeypatch.setattr(m, "group_facies_labels_df", fake_group_facies_labels_df)
    monkeypatch.setattr(m, "create_patches", fake_create_patches)
    monkeypatch.setattr(m, "compute_mean_std", fake_compute_mean_std)

    # run the function
    dummy_logs = pd.DataFrame({"WELL": ["204-20-1"], "DEPTH": [1000.0]})
    manager, infer_ds, infer_loader, depths_by_well = m.build_inference_dataset_and_loader(
        well_ids=["204-20-1", "204-19-3a"],
        well_data=dummy_logs,
        cache_dir=str(tmp_path),
        patch_height=64,
        stride=32,
        min_coverage=0.9,
        batch_size=2,
        num_workers=0,
    )

    # asserts
    assert set(depths_by_well.keys()) == {"204-20-1", "204-19-3a"}
    assert hasattr(manager, "well_data")
    assert len(infer_ds) == 6  # 3 patches per well * 2 wells
    batch = next(iter(infer_loader))
    assert "image" in batch and "log_feat" in batch and "label" in batch
