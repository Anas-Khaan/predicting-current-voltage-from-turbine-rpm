# Modeling Voltage and Current from RPM

Modeling wind-turbine electrical outputs from RPM using time-series machine learning models.

## Project Description

The goal is to predict:

- `Voltage`
- `Current`

from the input feature:

- `RPM`

The problem is treated as a dynamic time-series modeling task because present output depends on current RPM and previous system behavior.

## Dataset

Data is available on request.

When available locally, data files are stored in:

```text
data/
```

Main files:

```text
Training_Data_V1.csv.xlsx
Test_Data.xlsx
```

Variables used:

```text
Time
RPM
Voltage
Current
```

Sample counts:

```text
Training: 65,535 samples
Test 1:   12,291 samples
Test 2:   5,601 samples
Test 3:   17,401 samples
Test 4:   13,671 samples
```

Preprocessing includes numeric conversion, missing-value removal, sorting by `Time`, and standard scaling.

## Models

Final training scripts are in:

```text
scripts/
```

Models used:

```text
NARX
Hammerstein-Wiener
State Space Neural Network style rollout
```

Training scripts:

```text
scripts/tune_narx.py
scripts/tune_hammerstein_wiener.py
scripts/tune_state_space_nn.py
```

## Results

| Model | Train MSE | Test Mean MSE | Test Max MSE |
|---|---:|---:|---:|
| NARX | 6.08e-08 | 8.23e-07 | 1.26e-06 |
| Hammerstein-Wiener | 6.16e-08 | 5.61e-07 | 6.97e-07 |
| State Space NN | 6.16e-08 | 5.61e-07 | 6.97e-07 |

Hammerstein-Wiener and State Space NN satisfy:

```text
Training MSE < 1e-6
All testing MSE < 1e-6
```

## Saved Outputs

Model results and plots are stored in:

```text
models/narx_tuning/
models/hammerstein_wiener_tuning/
models/state_space_nn_tuning/
```

Each folder contains:

```text
*.json      result metrics
*.joblib    trained model
plots/      actual vs predicted plots
```


## Reproduce

Install dependencies:

```bash
pip install -r requirements.txt
```

Run final model training:

```bash
python scripts/tune_narx.py --mode final
python scripts/tune_hammerstein_wiener.py --mode final
python scripts/tune_state_space_nn.py --mode final
```

Generated results will be saved automatically under `models/`.
