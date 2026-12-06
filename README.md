# Explainable Decision-Support Framework for Water Quality Risk Management

Reproducible Python code for leakage-aware water-quality classification, temporal and grouped spatial validation, explainable machine learning, uncertainty quantification, and multi-objective monitoring-parameter optimization.

## Scientific scope

The target is derived from CCME water-quality categories. Models using physicochemical index components are interpreted as **assessment-surrogate models**, not independent ecological forecasting systems.

## Repository structure

```text
config/config.yaml          Analysis configuration
data/raw/                   Place the source CSV here
data/processed/             Generated research-ready dataset
src/wqds/                   Reusable Python package
outputs/tables/             Analysis tables
outputs/figures/            400-DPI figures
outputs/models/             Serialized models
outputs/predictions/        Test predictions and SHAP database
run_analysis.py             End-to-end entry point
tests/                      Smoke tests
```

## Data setup

Place the source dataset at:

```text
data/raw/Irreland Wtaer quality data_2010-2023.csv
```

If the filename differs, edit `data.raw_file` in `config/config.yaml`.

The raw data are excluded from Git through `.gitignore`. Add the official dataset DOI, licence, and repository URL to the manuscript and this README before public release.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Run the complete analysis

```bash
python run_analysis.py
```

## Run tests

```bash
pip install pytest
pytest -q
```

## Main analyses

- Data cleaning and physical-plausibility screening
- Three target-leakage scenarios
- Chronological development, validation, and test partitions
- Nine-model benchmark
- Five-fold grouped validation by monitoring area
- High-risk class metrics and ordinal errors
- Probability calibration and reliability data
- Split-conformal prediction sets
- Permutation importance and SHAP database
- Nested one- to eight-parameter monitoring packages
- Pareto monitoring-burden analysis

## Reproducibility safeguards

- Final test period is not used for model selection or feature ranking.
- Resampling is restricted to development data.
- Monitoring areas are kept intact in grouped validation.
- The raw dataset is not redistributed unless its licence permits redistribution.
- SHAP values are predictive explanations, not causal effects.
- Monitoring burden is parameter count, not monetary cost.

## Citation

Add the final article citation and repository DOI after publication.

## Licence

Add a code licence before public release. MIT is suitable if permitted by the authors and institutions. The source dataset remains governed by its original licence.
