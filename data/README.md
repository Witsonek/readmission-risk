# Data

## Source and license

Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014).
*Diabetes 130-US Hospitals for Years 1999–2008* [Dataset].
UCI Machine Learning Repository. DOI: `10.24432/C5230J`.

The dataset is licensed under Creative Commons Attribution 4.0
International (CC BY 4.0). This repository does not redistribute the
raw or processed data.

## Download

1. Open the [official UCI dataset page](https://doi.org/10.24432/C5230J).
2. Select **Download** and extract the archive locally.
3. From the repository root, create `data/raw/` if it does not exist.
4. Place `diabetic_data.csv` at `data/raw/diabetic_data.csv`.
   This is the only input file required to reproduce the experiment.
   `IDS_mapping.csv` is a reference file and is not required to run
   the notebooks.

Keep the downloaded CSV files and processed data out of version control.

## Project target

Each row represents one inpatient encounter. The prediction is made at
discharge. The project sets `target` to `1` when `readmitted == "<30"`
and to `0` otherwise. The target describes recorded early readmission,
not whether an intervention could have prevented it.