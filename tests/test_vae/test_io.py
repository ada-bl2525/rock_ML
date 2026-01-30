import pandas as pd
import numpy as np

from rockml.proc.vae_proc.io import load_well_data


def test_load_well_data_success(tmp_path):
    well_id = "204-19-3A"

    # dummy directory structure and files
    base_path = tmp_path
    labels_dir = base_path / "labels" / "shift_faciesclass"
    proc_dir = base_path / "Processed_Data" / well_id

    labels_dir.mkdir(parents=True)
    proc_dir.mkdir(parents=True)

    # dummy labels
    labels_df = pd.DataFrame(
        {
            "DEPTH": [1000, 1001, 1002],
            "FACIES": [1, 2, 3],
        }
    )
    labels_path = labels_dir / f"{well_id}.csv"
    labels_df.to_csv(labels_path, index=False)

    # dummy depths
    depths = np.array([1000.0, 1001.0, 1002.0])
    np.save(proc_dir / f"{well_id}_depths.npy", depths)

    # dummy image
    image = np.random.rand(3, 64, 64)
    np.save(proc_dir / f"{well_id}_image.npy", image)

    # load the data using the function
    img_out, depths_out, labels_out = load_well_data(
        well_id=well_id,
        base_path=base_path,
    )

    # assert the type
    assert isinstance(img_out, np.ndarray)
    assert isinstance(depths_out, np.ndarray)
    assert isinstance(labels_out, pd.DataFrame)
    # assert the shape
    assert img_out.shape == image.shape
    assert np.array_equal(depths_out, depths)
    assert labels_out.equals(labels_df)
