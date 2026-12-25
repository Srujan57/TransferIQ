# TransferIQ — Soccer Player Valuation Engine

## Overview
TransferIQ uses three machine learning models to predict soccer player market values, each capturing a different dimension of value:

| Model | Concept |
|---|---|
| **Market Perception** | Prestige, international profile, league context, transfer history |
| **Inherent Ability** | Position-specific talent assessment (separate model per position) |
| **Club Utility** | Playing time, tactical contribution, reliability, contract |

The final prediction is an equal-weight average of the three.

## Results
Trained on seasons up to 2023, tested on the 2024 season. R² is measured on log market value.

| Test players | R² | Median error |
|---|---|---|
| All 1,900 | 0.700 | €2.18M |
| 1,303 with an earlier season | 0.888 | €1.89M |
| Same players, guessing their last known value | 0.784 | €3.00M |
| 597 with no earlier season | 0.328 | €2.86M |

## Key Design Decisions
- **History features from past seasons only**: previous market value and career average rating come from earlier seasons.
- **No `highest_market_value_in_eur` or `mv_growth_ratio`**: both are derived from the value being predicted. An earlier version used them and reported R² 0.863 overall, which overstated accuracy.
- **Temporal split**: no season used for testing is used for training.

## Limitations
- Accuracy is much lower for players with no earlier season in the data.
- `international_caps` and `international_goals` are a single snapshot per player, so earlier training seasons see later totals.
- The notebooks are early prototypes and do not reproduce the numbers above.

## Project Structure
```
TransferIQ/
├── app/
│   └── main.py                  # Streamlit dashboard
├── data/
│   └── master_all_seasons.csv   # Dataset
├── models/
│   └── transferiq_model.pkl     # Trained model (generated)
├── src/
│   ├── models/
│   │   ├── market_model.py          # Model 2
│   │   ├── inherent_ability_model.py # Model 2b
│   │   └── player_value_to_parent_model.py  # Model 3
│   ├── integration/
│   │   └── final_equation.py        # Combined equation + training
│   ├── utils/
│   │   ├── data_loader.py
│   │   ├── feature_engineering.py
│   │   └── metrics.py
│   └── pipeline.py
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the models
```bash
python src/integration/final_equation.py
```
This trains all three sub-models, evaluates them, and saves the combined model to `models/transferiq_model.pkl`.

### 3. Launch the dashboard
```bash
streamlit run app/main.py
```

## Methodology
Each sub-model uses **HistGradientBoostingRegressor** (scikit-learn's LightGBM equivalent). The target is `log1p(market_value_in_eur)` to handle the skewed value distribution. Predictions are converted back to EUR via `expm1()`.

The final valuation equation is:
```
predicted_value = expm1((market_pred + ability_pred + utility_pred) / 3)
```
