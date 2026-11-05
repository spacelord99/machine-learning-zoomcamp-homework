# FORCE Lithology Prediction from Well Logs

ML Zoomcamp 2026 Midterm Project

## Problem and intended use

This project predicts lithology from wireline log measurements in wells excluded from model training.

The intended use is to support a geoscientist’s initial interpretation and identify intervals requiring closer review. Predictions require geological quality control and do not replace expert interpretation. Reported class probabilities are model estimates, not calibrated geological confidence.

## Dataset

Source: [FORCE 2020 Machine Learning Competition](https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition).

Citation: Bormann P., Aursand P., Dilib F., Dischington P., Manral S. (2020). FORCE Machine Learning Competition.

The training dataset contains:

- 1,170,511 depth samples.
- 98 wells.
- 29 original columns.
- 12 recorded lithology classes.

The notebook and training script download `train.zip` directly from the original repository when it is absent. Raw data are not required in this GitHub repository. Consult the source repository for dataset documentation and applicable usage terms.

### Inputs

`GR`, `RDEP`, `RMED`, `DTC`, `CALI`, `RHOB`, `NPHI`.

Measurements must use the same units and conventions as the source dataset. No unit conversion is performed by the service.

Target: `FORCE_2020_LITHOFACIES_LITHOLOGY`.

Well names, lithology labels and interpretation-confidence fields are excluded from predictive inputs.

## Data preparation and exploration

The notebook examines:

- Lithology frequencies and class imbalance.
- Measurement coverage and missing values.
- Log distributions.
- A training-well panel showing logs against measured depth.
- Impurity-based and validation permutation feature importance.

Missing measurements are imputed using training-set medians. Missing-value indicators are included. Logistic regression additionally uses standard scaling fitted on training data.

Histogram displays use the central 98% of training measurements for readability; this does not remove observations from model training.

## Validation design

Entire wells are kept separate:

| Partition | Wells | Samples |
|---|---:|---:|
| Training | 58 | 674,770 |
| Validation | 20 | 248,818 |
| Test | 20 | 246,923 |

The exact allocation is saved in `well_split.csv`, using seed 42.

Models and parameters were selected using validation macro F1. Test model evaluation was performed after selection. The deployed model remains trained on the original training partition.

Macro F1 is calculated over the actual lithology classes present in the respective evaluation partition. Accuracy and per-class metrics are also reported.

## Models and results

| Model | Validation accuracy | Validation macro F1 |
|---|---:|---:|
| Majority-class baseline | 0.6831 | 0.0738 |
| Initial decision tree | 0.7162 | 0.2429 |
| Tuned decision tree | 0.6813 | 0.2628 |
| Tuned logistic regression | 0.7367 | 0.2244 |
| Tuned random forest | **0.7513** | **0.2841** |

Tuning covered:

- Decision tree: depths 6, 10 and 16; minimum leaf sizes 20, 50 and 200.
- Logistic regression: C values 0.01, 0.1 and 1.0. All runs converged.
- Random forest: depths 12 and 20; minimum leaf sizes 20 and 50; 100 trees.

Selected random forest:

- `n_estimators=100`
- `max_depth=20`
- `min_samples_leaf=20`
- `max_features="sqrt"`
- `random_state=42`

### Final test results

Across 20 held-out wells:

- Accuracy: **0.7312**
- Macro F1: **0.3752**

The difference between validation and test results reflects different held-out wells and their class distributions.

### Feature importance

Validation permutation importance ranked GR highest, followed by RHOB and NPHI. Their mean macro F1 decreases were approximately 0.0886, 0.0678 and 0.0675.

CALI ranked second in impurity-based importance but last in permutation importance. Feature rankings describe model behaviour, not causation. Correlated measurements and missingness can affect the results.

Permutation analysis used a fixed 20,000-sample validation subset and three repeats. Repeat standard deviations do not represent uncertainty across wells.

### Limitations

- Code `88000` is absent from training and cannot be learned by this classifier.
- Code `93000` occurs only in training; independent performance cannot be estimated.
- Several minority lithologies have poor recall.
- Depth samples within wells are correlated. Sample counts are not counts of independent geological observations.
- One fixed well allocation was used; performance may change with a different allocation or region.
- Measurement availability and borehole conditions may affect predictions.
- The service returns lithology codes. Refer to the source dataset for their definitions.

## Project files

- `midterm-project-notebook.ipynb`: exploration, tuning, evaluation and export.
- `well_split.csv`: fixed well allocation.
- `train.py`: reproducible training and model export.
- `predict.py`: FastAPI prediction service.
- `requirements.txt`: pinned runtime dependencies.
- `Dockerfile`: Python 3.12 prediction-service container.
- `.dockerignore`: Docker build exclusions.
- `artifacts/`: saved model, metrics and feature-importance results.
- `evidence/`: screenshots demonstrating the running service.

## Environment setup

Run commands from this project folder. Python 3.12 is the deployment environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For notebook execution, also install the notebook dependencies:

```bash
python -m pip install -r requirements-notebook.txt
```

Open the notebook with a kernel using this environment and execute cells in order. Training and permutation-importance cells can take several minutes.

## Reproduce training

```bash
python train.py
```

The script downloads the dataset if needed, validates `well_split.csv`, and trains only on training wells.

By default, outputs are saved separately:

```text
artifacts/reproduced/final_model.joblib
artifacts/reproduced/training_metadata.json
```

To create the model at the path expected by the service:

```bash
python train.py --output-dir artifacts
```

This replaces an existing `artifacts/final_model.joblib`. Training does not automatically retune models or evaluate the test partition.

## Run the service directly

```bash
python -m uvicorn predict:app --host 127.0.0.1 --port 8000
```

Interactive documentation: `http://127.0.0.1:8000/docs`.

Health check:

```bash
curl --fail http://127.0.0.1:8000/health
```

## Build and run with Docker

Model binaries are excluded from Git. Before building Docker,
generate the model by running:

```bash
python train.py --output-dir artifacts

```bash
docker build -t force-lithology .
docker run -d --name force-lithology-test -p 127.0.0.1:8001:8000 force-lithology
docker logs force-lithology-test
```

Check health:

```bash
curl --fail http://127.0.0.1:8001/health
```

Request a prediction:

```bash
curl --fail-with-body http://127.0.0.1:8001/predict \
  -H "Content-Type: application/json" \
  -d '{"GR":88.937461853,"RDEP":1.4192999601,"RMED":1.4148000479,"DTC":159.80560303,"CALI":13.042572975,"RHOB":null,"NPHI":0.4554075301}'
```

Expected predicted code for this example: `65000`.

GR is required. Other supported measurements can be omitted or set to `null`; the saved pipeline imputes them. Unknown fields and non-finite numeric inputs are rejected.

Stop and remove the test container when finished:

```bash
docker stop force-lithology-test
docker rm force-lithology-test
```

## Deployment evidence

The Docker service was tested in GitHub Codespaces through a forwarded port. It returned HTTP 200 and the same predicted code and probabilities as the saved model.

The forwarded URL depends on the Codespace being active and its access settings; it is not permanent public hosting.

![Prediction request](evidence/docker-service-input.png)

![Successful prediction response](evidence/docker-service-test.jpg)