# MAGNIT TECH × HSE Hackathon — Uplift Modeling

## Case

Case №2: **Uplift modeling for marketing campaign optimization**.

The task is to estimate, for each customer, the expected incremental effect of receiving a personalized recommendation on `rec_spend`.

The final model returns an uplift score:

```text
UPLIFT_SCORE = E[rec_spend | treatment = 1, X] - E[rec_spend | treatment = 0, X]
```

The final submission file is `predictions.csv` with two columns:

```csv
user_id,UPLIFT_SCORE
```

---

## Business idea

A standard response model predicts who is likely to buy.  
An uplift model predicts **whose behavior will change because of the communication**.

The model is intended to prioritize customers from the `Persuadables` segment and avoid wasting budget on:

- `Sure things` — customers who would buy anyway;
- `Lost causes` — customers who will not buy even with communication;
- `Sleeping dogs` — customers whose response may become worse after communication.

---

## Data

The training dataset contains:

- customer features;
- `communication_type`;
- `treatment_flg`;
- target variable `rec_spend`.

The test dataset contains:

- customer features;
- `communication_type`.

The test dataset does **not** contain `treatment_flg` and `rec_spend`.

Key observations from EDA:

```text
train shape: 355246 rows, 89 columns
test shape: 118414 rows, 87 columns
treatment rate: 0.4955
target mean: 21.14
zero rate in rec_spend: 0.9020
```

Mean target by group:

```text
control:   19.56
treatment: 22.75
ATE:        3.19
```

The target is continuous, highly zero-inflated and has a long right tail.

---

## Approach

The final solution uses a **Hurdle T-learner based on CatBoost**.

The reason for using a hurdle approach is that `rec_spend` has two different components:

1. whether the customer makes a purchase;
2. how much the customer spends if the purchase happens.

Therefore, the task is decomposed into two parts.

### 1. Purchase probability models

```text
P(rec_spend > 0 | treatment = 1, X)
P(rec_spend > 0 | treatment = 0, X)
```

### 2. Conditional spend models

The spend models are trained only on customers with `rec_spend > 0`.

The target is transformed as:

```python
log_rec_spend = log1p(rec_spend)
```

The models estimate:

```text
E[log1p(rec_spend) | rec_spend > 0, treatment = 1, X]
E[log1p(rec_spend) | rec_spend > 0, treatment = 0, X]
```

### Final uplift score

For each customer:

```python
expected_treatment = p_treatment * expm1(y_treatment_log)
expected_control = p_control * expm1(y_control_log)

UPLIFT_SCORE = expected_treatment - expected_control
```

---

## Validation

Validation was performed using a stratified train/validation split.

The split was stratified by:

- `treatment_flg`;
- `communication_type`;
- `is_purchase = rec_spend > 0`.

The main local metric is:

```text
uplift@10
```

It is calculated as the difference in average `rec_spend` between treatment and control groups among the top 10% customers ranked by predicted uplift score.

Bootstrap was also used to estimate the lower bound of the confidence interval.

Best local result:

```text
Model: Hurdle T-learner
Base model: CatBoost
Iterations: 300

uplift@10:       20.6051
bootstrap mean:  20.7733
bootstrap lower: 17.0858
```

Comparison with alternative baselines:

```text
Hurdle T-learner, 300 iterations:
uplift@10 = 20.6051
bootstrap lower = 17.0858

Direct T-learner, 300 iterations:
uplift@10 = 17.5690
bootstrap lower = 13.2607

Hurdle T-learner, 500 iterations:
uplift@10 = 18.6308
bootstrap lower = 15.3193

Hurdle T-learner, 400 iterations, depth 7:
uplift@10 = 18.1927
bootstrap lower = 14.3029
```

The final selected model is:

```text
Hurdle T-learner, CatBoost, 300 iterations
```

---

## Repository structure

```text
.
├── src/
│   ├── __init__.py
│   ├── check_data.py
│   ├── config.py
│   ├── features.py
│   ├── io_utils.py
│   ├── metrics.py
│   ├── models.py
│   ├── predict.py
│   └── train.py
│
├── artifacts/
│   ├── model.joblib
│   └── metrics_final.json
│
├── data/
│   └── .gitkeep
│
├── Dockerfile
├── requirements.txt
├── predictions.csv
├── run_local.sh
└── README.md
```

The `data/` directory is not committed to the repository.  
The input files should be placed there locally.

Expected local data files:

```text
data/train.parquet
data/test.parquet
data/data_description.xlsx
```

---

## Environment

Recommended Python version:

```text
Python 3.11
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Main dependencies:

```text
pandas
numpy
scikit-learn
catboost
pyarrow
joblib
tqdm
openpyxl
```

---

## Local training

Train the final model:

```bash
python -m src.train \
  --train data/train.parquet \
  --model artifacts/model_hurdle_t_300.joblib \
  --metrics-out artifacts/metrics_hurdle_t_300.json \
  --iterations 300 \
  --n-bootstrap 200 \
  --thread-count 4
```

After training, the final model used for inference is saved as:

```text
artifacts/model.joblib
```

---

## Local inference

Run inference on the test dataset:

```bash
python -m src.predict \
  --test data/test.parquet \
  --model artifacts/model.joblib \
  --out predictions.csv
```

Expected output:

```text
predictions.csv
```

with columns:

```csv
user_id,UPLIFT_SCORE
```

---

## Check predictions

```bash
python -c "import pandas as pd; df=pd.read_csv('predictions.csv'); print(df.head()); print(df.shape); print(df.columns.tolist()); print(df.isna().sum()); print(df['UPLIFT_SCORE'].describe())"
```

Expected checks:

```text
shape: (118414, 2)
columns: ['user_id', 'UPLIFT_SCORE']
missing values in UPLIFT_SCORE: 0
```

---

## Docker build

Build Docker image:

```bash
docker build -t magnit-uplift .
```

---

## Docker inference

For Git Bash on Windows:

```bash
MSYS_NO_PATHCONV=1 docker run --rm \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd):/app/output" \
  magnit-uplift
```

For Linux/macOS:

```bash
docker run --rm \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd):/app/output" \
  magnit-uplift
```

The container expects the test file at:

```text
/app/data/test.parquet
```

The output is written to:

```text
/app/output/predictions.csv
```

The model is copied into the Docker image:

```text
/app/artifacts/model.joblib
```

---

## Reproducibility

The solution uses a fixed random seed:

```python
RANDOM_STATE = 42
```

The following parts are fixed:

- train/validation split;
- CatBoost random seed;
- bootstrap random seed;
- feature column order;
- prediction row order.

Docker inference was checked against local inference.

Maximum absolute difference between local and Docker predictions:

```text
8.88e-14
```

This is only floating-point numerical noise.

---

## Final submission

Final file:

```text
predictions.csv
```

Format:

```csv
user_id,UPLIFT_SCORE
```

Number of rows:

```text
118414
```

There are no missing values in `UPLIFT_SCORE`.

---

## Notes

The final repository should include:

```text
src/
Dockerfile
requirements.txt
README.md
artifacts/model.joblib
artifacts/metrics_final.json
predictions.csv
```

The repository should not include:

```text
data/train.parquet
data/test.parquet
data/data_description.xlsx
```
