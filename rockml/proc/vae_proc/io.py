import glob
from pathlib import Path

import numpy as np
import pandas as pd


def load_well_data(well_id, base_path="./data"):
    """
    Load:
      - core image .npy
      - depth vector .npy
      - facies labels .csv
    """
    w = str(well_id).strip()
    print(f"Loading {w}...")

    labels_path = Path(base_path) / "labels" / "shift_faciesclass" / f"{w}.csv"
    labels_df = pd.read_csv(labels_path)

    depth_files = glob.glob(str(Path(base_path) / "Processed_Data" / w / "*depths*.npy"))
    if not depth_files:
        raise FileNotFoundError(f"No depth files found for well {w}")
    image_depths = np.load(depth_files[0])

    image_files = glob.glob(str(Path(base_path) / "Processed_Data" / w / "*image*.npy"))
    if not image_files:
        # fallback: any .npy that isn't depths
        all_npy = glob.glob(str(Path(base_path) / "Processed_Data" / w / "*.npy"))
        image_files = [f for f in all_npy if "depth" not in Path(f).name.lower()]
        if not image_files:
            raise FileNotFoundError(f"No image .npy files found for well {w}")
    image = np.load(image_files[0])

    print(f"Loaded {w}: image {image.shape}, depths {image_depths.shape}, labels {labels_df.shape}")
    return image, image_depths, labels_df
