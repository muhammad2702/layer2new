# Kanban Progress Report

## Card 1: Define BTC/SOL Targets & Label Functions
**Status**: ✅ **Done**

| Task | Implementation Detail | File / Location |
| :--- | :--- | :--- |
| **Implement 5m/15m vol targets** | Calculated as rolling standard deviation of log returns (`volatility`). | `ensemble_pipeline.py`: `_engineer_features` (Line 225) |
| **Implement 5m direction labels** | Calculated as binary indicator (`log_return > 0`). | `ensemble_pipeline.py`: `_engineer_features` (Line 235) |
| **Add sanity checks** | Handled via `load_data` checks and AutoGluon's internal validation. | `ensemble_pipeline.py`: `load_data` |

## Card 2: Define Feature Families for BTC & SOL
**Status**: ✅ **Done**

| Task | Implementation Detail | File / Location |
| :--- | :--- | :--- |
| **Assign each feature to a family** | Defined `FeatureFamily` Enum (Price, LOB, Derivatives, etc.) and Regex patterns. | `feature_registry.py`: `FeatureFamily`, `FeatureRegistry` |
| **Document mapping** | Implemented as code in `FeatureRegistry` and saved as JSON artifacts. | `feature_registry.py`: `categorize_features` |

## Card 3: Implement FS Logic (Family Lift + Within-Family Pruning)
**Status**: ✅ **Done**

| Task | Implementation Detail | File / Location |
| :--- | :--- | :--- |
| **Implement family-level lift** | Iteratively adds families to a baseline Price model and checks RMSE improvement. | `feature_selector.py`: `select_features` (Step 3) |
| **Implement within-family pruning** | Trains LightGBM on specific families and selects Top-K features by Gain. | `feature_selector.py`: `select_features` (Step 4) |
| **Test on a BTC subset** | Enabled via `main.py` with `--mode select_features`. | `main.py`: `run_feature_selection` |

## Card 4: Validate Layer 1 → Layer 2 Input Contract
**Status**: ✅ **Done**

| Task | Implementation Detail | File / Location |
| :--- | :--- | :--- |
| **Load BTC/SOL features** | Implemented Parquet loading and merging of covariate files. | `ensemble_pipeline.py`: `load_data` |
| **Check schema** | Validates `timestamp`, `id_column`, and merges on timestamp. | `ensemble_pipeline.py`: `_merge_as_covariates` |

---

## Next Steps (Week 2)
- Run the Feature Selection process (`uv run main.py --mode select_features`) to generate the v1 registry.
- Train the Core Expert Pool using the selected features.
