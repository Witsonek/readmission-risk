# 30-Day Readmission Risk: From Baseline to Decision Threshold

This educational machine learning project predicts, at hospital discharge,
whether an inpatient encounter is followed by a recorded readmission marked
`<30` in the UCI Diabetes 130-US Hospitals dataset. It is not a clinical
decision system.

## Approach

The unit of analysis is an inpatient encounter. The analysis excludes
encounters with discharge disposition codes for death or hospice
(11, 13, 14, 19, 20, and 21). The hospice exclusions are a cohort design
choice, not a claim that those patients cannot be readmitted.

The training, validation, and test splits were grouped by patient so no
patient appeared in more than one split. A dummy baseline, logistic
regression, and LightGBM were compared on the validation set using
Average Precision (AP) as the primary metric. Logistic regression and its
decision threshold were selected on validation data and frozen before
evaluation on the held-out test set.

The threshold analysis uses an illustrative cost in which a false negative
(a missed early readmission) counts five times as much as a false positive
(a false alert).

## Held-out test results

The test set contained 19,870 encounters from 14,038 patients.

| Metric | Test result |
|---|---:|
| Average Precision (AP) | 0.2081 |
| Constant-score AP reference | 0.1139 |
| Precision at the frozen threshold | 23.6% |
| Recall at the frozen threshold | 23.0% |
| Alerts per 1,000 encounters | 111.1 |

The frozen threshold flagged 520 of 2,263 recorded early readmissions and
generated 1,687 false alerts. Under the illustrative cost assumptions,
the model incurred 523.5 units per 1,000 encounters, compared with 569.5
for alerting nobody.

## Test confusion matrix

![Confusion matrix for the frozen decision threshold on the held-out test set](reports/final_test/test_confusion_matrix.png)

## Limitations

The model predicts recorded early readmission, not whether a readmission
was preventable. The illustrative costs are not estimates of hospital
savings. The historical holdout does not establish clinical benefit or
generalization to future patients or other hospitals. At the selected
threshold, the model missed most recorded early readmissions.

## Reproduce the results

Use a fresh working copy so the published results remain unchanged.
The original experiment used Python 3.13.15. Run the commands below
from the repository root.

On macOS, install the OpenMP runtime required by LightGBM if it is not
already available:

```bash
brew install libomp
```

Create the environment, install dependencies, and run the tests:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

1. Follow the [data download instructions](data/README.md) and place
   `diabetic_data.csv` at `data/raw/diabetic_data.csv`.
2. Open the repository root in VS Code with the Python and Jupyter
   extensions. For each notebook, select the kernel that uses
   `.venv/bin/python` from this working copy.
3. Run the notebooks in order:
   - [`02_split_and_baselines.ipynb`](notebooks/02_split_and_baselines.ipynb)
     creates the patient-grouped splits, trains the models, and saves
     validation predictions and metrics.
   - [`03_threshold_and_calibration.ipynb`](notebooks/03_threshold_and_calibration.ipynb)
     selects the model and threshold on validation data and saves
     the frozen decision.
   - [`04_final_test_and_errors.ipynb`](notebooks/04_final_test_and_errors.ipynb)
     evaluates the frozen decision on the held-out test set and saves
     aggregate results. Before running it, move `reports/final_test/`
     outside the working copy if that directory already exists. The
     notebook refuses to overwrite an existing final evaluation directory.

Load only pickle and joblib artifacts that you generated locally or
obtained from a source you trust.