# Arcadia project
## RockML Group

## Project Overview
This project, titled "From Core to Computation", focuses on deep and machine learning strategies for geological data interpretation in the mythical Arcadia's Avalon Basin.
Participants will explore the Paleocene deep-marine strata within Quadrants 204 and 205, encompassing significant oil-producing fields and a non-reservoir well (204/24-6).
Project structures include:


## Data and Model Weights

Please put you data inside of `rockml/data` folder. The pretrained weights of each models is already provided in `rockml/models/models_weights`.
The `rockml/data` folder should contain the following structure:

---
rockml/
├── data/
│   ├── Processed_Data
│   │   ├── well_id_1
│   │   │   |── well_id_1_depths.npy
│   │   │   |── well_id_1_image.npy
│   │   ├── well_id_2
│   │   │   |── well_id_2_depths.npy
│   │   │   |── well_id_2_image.npy
│   │   └── ...
│   ├── labels
│   │   ├── shift_faciesclass
│   │   │   |── well_id_1.csv
│   │   │   |── ...
│   │   └── permeability
│   │   │   |── well_id_1.csv
│   │   │   |── ...
│   ├── wirelineLog
│   │   ├── well_id_logs.las
│   │   └── ...
│   └── ...

---

p.s. data for training can be downloaded in [here](https://drive.google.com/drive/folders/1fFbanBLDqQn6Cu9QYzdRgm92YiixV1X-?usp=drive_link)

# Outputs

Predicted outputs from the models will be saved in the `rockml/outputs` folder.

---
rokcml/
├── outputs

---



## Software Installation Guide
## Installation Instructions
```bash
# Clone project
git clone https://github.com/ese-ada-lovelace-2025/acds-arcadia-rockml.git
cd acds-arcadia-rockml
```

## Create and Activate a Virtual Environment
Install conda to run the following cell:
```bash
conda create -n rockml-env python=3.13
conda activate rockml-env
```

### Install Dependencies/the Package
```bash
pip install -e .
```

### Install Optional Development Tools
For running tests and formatting:
```bash
pip install pytest ruff
```
### Testing
To install pytest:
```bash
pip install ".[test]"
```
 With [pytest](https://doc.pytest.org/en/latest) installed, the tests can be run with:
```bash
# To run all tests:
pytest
```
or
```bash
# To include doctests:
python -m pytest 
```

## Minimum Sample Implementation

To see a minimum working example, it is provided in the `notebooks` folder.
For permeability predictor -> `notebooks/permeability_RF_predictor.ipynb`
For facies classifier -> `notebooks/vae_implementation.ipynb`
For visualization -> `notebooks/Visualiation.ipynb`

---
notebooks/
├── Visualization.ipynb
├── permeability_RF_predictor.ipynb
├── vae_implementation.ipynb

---
