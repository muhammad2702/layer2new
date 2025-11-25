# Implementation Plan: Feature Selection & Categorization (Layer 2)

## 1. Objective
Implement a robust Feature Selection (FS) system for Cryptobot Layer 2 that categorizes features into families (Price, LOB, Derivatives, etc.) and selects the most predictive features using a "Family Lift + Within-Family Pruning" approach, as per the SRS.

## 2. Feature Families (Categorization)

Based on the SRS and standard data schemas, we define the following families:

| Family | Description | Typical Columns / Patterns |
| :--- | :--- | :--- |
| **Price/Returns** | Core OHLCV and derived technicals | `open`, `high`, `low`, `close`, `volume`, `vwap`, `log_return`, `volatility`, `rsi`, `macd` |
| **LOB/OFI** | Order book state and flow imbalance | `bid_px_L*`, `ask_px_L*`, `bid_sz_L*`, `ask_sz_L*`, `ofi`, `spread`, `depth_imbalance` |
| **Derivatives** | Futures/Perps specific data | `open_interest`, `funding_rate`, `predicted_funding`, `liquidations_long`, `liquidations_short` |
| **Cross-Asset** | Correlated assets (merged covariates) | `close_ETH`, `close_SOL`, `close_SPX`, `close_GOLD`, `close_DXY` |
| **Sentiment** | Social/News sentiment | `sentiment_score`, `buzz`, `tweet_volume` |
| **Calendar** | Time-based features | `hour`, `day_of_week`, `is_weekend`, `is_holiday`, `month` |
| **Slow Macro** | Low-frequency economic data | `cpi`, `fed_rate`, `etf_flows`, `stablecoin_mcap` |

## 3. New Components

### A. `feature_registry.py`
**Purpose**: Central source of truth for feature definitions and their families.
- **Classes**:
    - `FeatureFamily` (Enum): Enumerates the families above.
    - `FeatureRegistry`: Manages the mapping of `column_name` -> `FeatureFamily`.
    - **Functionality**:
        - `get_family(column_name)`: Returns the family for a given column using regex patterns (e.g., `.*_ETH` -> Cross-Asset).
        - `load_selected_features(path)`: Loads the pruned feature list from disk.
        - `save_selected_features(path)`: Saves the pruned feature list.

### B. `feature_selector.py`
**Purpose**: Implements the logic to select features based on importance and lift.
- **Classes**:
    - `LightGBMFeatureSelector`:
        - `train_baseline(df, target)`: Trains a model with only Price/Returns family.
        - `calculate_family_lift(df, target)`: Iteratively adds one family to baseline and measures metric improvement (Lift).
        - `prune_within_family(df, target, family)`: Trains a model on *only* that family's features and selects Top-K based on Gain/Split importance.
        - `run_full_selection()`: Orchestrates the entire process and returns a `FeatureRegistry` object with selected features.

## 4. Changes to Existing Files

### `ensemble_pipeline.py`
- **Modification**: Update `TimeSeriesPipeline` to accept a `feature_registry_path` in `__init__`.
- **Logic Change**: In `load_data`, after merging all raw data:
    1.  If `feature_registry_path` exists, load it.
    2.  Filter the `self.df` columns to keep *only* the features listed in the registry (plus mandatory ones like `timestamp`, `item_id`, `target`).
    3.  This ensures the models (L1) only see the "Golden" features.

### `main.py`
- **Modification**: Add a new mode/flag to run Feature Selection.
- **Workflow**:
    1.  **Mode 1: Feature Selection (Week 1 Task)**
        - Load all available raw data (Price + Orderbook + Covariates).
        - Initialize `LightGBMFeatureSelector`.
        - Run `calculate_family_lift`.
        - Run `prune_within_family` for winning families.
        - Save result to `artifacts/feature_registry_v1.json`.
    2.  **Mode 2: Training (Existing)**
        - Load `artifacts/feature_registry_v1.json`.
        - Initialize `TimeSeriesPipeline` with this registry.
        - Train L1 and Stacker as usual.

## 5. Execution Steps (Week 1)

1.  **Implement `feature_registry.py`**: Define the regex rules for categorization.
2.  **Implement `feature_selector.py`**: Build the LightGBM wrapper.
3.  **Update `main.py`**: Add the "Run Feature Selection" block.
4.  **Run**: Execute the selection on BTC/SOL data to generate the v1 registry.
5.  **Verify**: Check `artifacts/feature_registry_v1.json` to ensure sensible features were selected (e.g., `ofi` and `volatility` should likely be there).
