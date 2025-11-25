## Multi-Layer Stacked Ensembling with Time Series Forecasting Algorithms

The layer_2 folder contains all the logic required to train many time series forecasting algorithms on many covariates, with the ability to add in additional indicator flags for weekends or holidays. After base models (layer 1 or L1 models) are trained on all relevant data, a multi-layer stacked ensemble approach described [here](https://openreview.net/pdf?id=ve5Q1q1W5n) is used to combine these predictions into a single probabilistic forecast. No model is perfect, but by taking linear and non-linear combinations of many predictions from many models, an ensembling pipeline like this can learn when to use what information. This closely mimics both fully connected layers in traditional neural networks, as well as democratic voting/ panels of experts commonly utilized across a wide variety of domains.


<p align="center">
  <img
    src="./conceptual_architecture.png"
    alt="High-level architecture diagram"
    width="800"
  />
</p>

### Features

- **Multiple Data Paths**: Process data from multiple sources (currently using directories and local files)
- **Covariate Merging**: Merge data from different paths as additional covariates (columns) with automatic naming
- **Flexible Configuration**: Easy-to-configure pipeline for easy iteration
- **Multiple File Formats**: Support for Parquet, CSV, and JSON files (currently only using Parquet)
- **Error Handling**: Error handling and logging
- **AutoGluon Integration**: Uses AutoGluon for time series prediction with many models
- **Multi-layer Ensemble**: Implements multi-layer stacking approach presented here: https://openreview.net/pdf?id=ve5Q1q1W5n
- **Artifact Management**: Saves intermediate results and predictions for analysis and visualization

## File Structure

```
layer_2/
├── main.py                          # Main entry point for training pipeline
├── inference.py                     # Script for making future predictions
├── ensemble_pipeline.py             # Core pipeline implementation
├── conceptual_architecture.png      # Architecture diagram
├── README.md                        # This file
├── pyproject.toml                   # Project configuration (uv)
├── requirements.txt                 # Python dependencies
├── uv.lock                          # Dependency lock file
│
├── multi_layer_stacking/            # Multi-layer stacking implementation
│   ├── src/                         # Code from multi-layer research paper
│   │   └── atse/                    # ATSE (Adaptive Time Series Ensemble)
│   │       ├── __init__.py
│   │       ├── data.py              
│   │       ├── elo_utils.py         
│   │       ├── linear_stacker_regressor.py
│   │       ├── lrschedulers.py      
│   │       ├── metrics.py           
│   │       ├── models.py           
│   │       ├── scalers.py           
│   │       ├── tabular_models.py   
│   │       └── utils.py            
│   ├── paper_implementation/
│   │   ├── train_l1.py             # Layer 1 training script
│   │   └── train_stacker.ipynb     # Stacker training notebook
│   └── test_scripts/
│       └── test_torch.py
│
├── artifacts/                      # Generated artifacts (not in git)
│   ├── l1.pkl                      # Layer 1 predictions
│   ├── inference.pkl               # Inference results
│   ├── stacker_predictions.png     # Prediction visualizations
│   ├── stacker_vs_l1_models.png    # Performance comparisons
│   └── autogluon_models/           # AutoGluon model artifacts (base models)
│
└── AutogluonModels/                # AutoGluon model directories for stacker models (not in git, these can be ignored or deleted)
    └── ag-*/                       # Timestamped model folders
```

### Basic Usage

The main entry point is `main.py` which demonstrates the complete ensemble pipeline training process:

```python
from ensemble_pipeline import TimeSeriesPipeline

# Define models for Layer 1
models = {
    "Naive": {},
    "DirectTabular": [{'model_name': "GBM"}],
}

# Configuration
config = {
    'data_paths': [
        "../../crypto/BTC-USDT/spot/15m",
        "../../commodities/GOLD/15min/spot/fmp",
    ],
    'target_column': 'close',
    'timestamp_column': 'timestamp',
    'id_column': 'item_id',
    'freq': '15min',
    'prediction_length': 4,
    'eval_metric': 'SQL',
    'hyperparameters': models,
    'include_all_columns': False,  # Set to True to include all columns (open, high, low, etc.)
}

# Run the complete pipeline
pipeline = TimeSeriesPipeline(**config)

# Load and split data
data = pipeline.load_data()
train_data, test_data = pipeline.split_data(data)

# Layer 1: Train base models
predictor = pipeline.train_model(train_data)

# Save Layer 1 artifacts
artifact = predictor._simulation_artifact(data)
save_pkl.save(f"artifacts/l1.pkl", artifact)

# Train ensemble stacker
stacker_artifact = pipeline.train_ensembles(
    l1_artifact_path="artifacts/l1.pkl",
)

# Make predictions with the stacker
stacker_predictions = pipeline.make_stacker_predictions(
    stacker_artifact=stacker_artifact
)

# Plot results
pipeline.plot_stacker_results(
    stacker_artifact=stacker_artifact,
    lookback_window=50,
    save_plots=True,
    output_dir="artifacts"
)
```

### Running the Pipeline

To run the complete pipeline, execute the following command in the layer_2 directory:

```bash
uv run .\main.py
```

This will:
1. Load data from multiple sources
2. Train Layer 1 models
3. Save Layer 1 predictions as artifacts
4. Train ensemble stackers
5. Generate final predictions
6. Create visualization plots

### Multi-Path with Covariate Merging

The pipeline automatically merges data from multiple paths as covariates:

```python
config = {
    'data_paths': [
        "../../crypto/BTC-USDT/spot/15m",      # Base dataset (BTC)
        "../../commodities/GOLD/15min/spot/fmp", # Merged as GOLD covariates
    ],
    # ... other config options
}
```

## Multi-Layer Architecture

The pipeline implements a multi-layer ensemble approach:

### Layer 1: Base Models
- Trains multiple individual models (Naive, DirectTabular, etc.)
- Generates out-of-fold predictions for each model
- Saves predictions as artifacts (`artifacts/l1.pkl`)

### Layer 2: Ensembles
- Uses Layer 1 predictions as features
- Trains a meta-models to combine base model predictions
- Generates ensemble predictions

### Layer 3: Multi-Layer Stacking
- Automatically configured in the train_ensembles method
- Combines the different Layer 2 methods in an additional ensemble
- Generally achieves the best performance

### Artifacts Generated
- `artifacts/l1.pkl`: Layer 1 model predictions and metadata
- `artifacts/stacker_predictions.png`: Visualization of stacker predictions
- `artifacts/stacker_vs_l1_models.png`: Performance comparison plots

## Configuration Options

### Parameters

- `data_paths` (List[str]): List of paths to data directories or files (first path is base, others are merged as covariates)
- `target_column` (str): Name of the target column to predict (default: "close")
- `timestamp_column` (str): Name of the timestamp column (default: "timestamp")
- `id_column` (str): Name of the ID column for grouping time series (default: "item_id")
- `freq` (str): Frequency of the time series (default: "15min" for 15 minutes)
- `prediction_length` (int): Number of time steps to predict (default: 4)
- `eval_metric` (str): Evaluation metric for model training (default: "SQL")
- `timezone` (str): Timezone for timestamp conversion (None for UTC, None is the default)
- `include_weekend_indicator` (bool): Whether to include weekend indicators as a known covariate (default: False)
- `country_holiday_indicator` (List[str]): List of country codes to include holiday indicators for (default: None) (See complete list of country codes [here](https://pypi.org/project/holidays/))
- `include_all_columns` (bool): If True, include all columns when reading files. If False (default), only include close, volume, timestamp, and id columns.

### Model Configuration

- `hyperparameters` (Dict[str, Any]): Dictionary defining which models to train in Layer 1
- Manual model configuration: https://auto.gluon.ai/stable/tutorials/timeseries/forecasting-indepth.html#manually-configuring-models
- Available models: https://auto.gluon.ai/stable/tutorials/timeseries/forecasting-model-zoo.html
- Custom models: https://auto.gluon.ai/stable/tutorials/timeseries/advanced/forecasting-custom-model.html


## Inference

After training all of the base models by running the main script, future predictions can be made by running the following in the layer_2 folder:

```bash
uv run .\inference.py
```

This will go through the following steps:
- Load in trained base models
- Make predictions for the validation window using base models
- Make future predictions using base models
- Train the multi-layer stacking model on validation + future predictions
- Make future predictions with the ensemble
- Save and plot results

## General Notes

- When the multi-layer stacking paper was written, the implementation was done in autogluon 1.2. The atse source code has been upgraded to work with autogluon 1.4, but is otherwise the same as the original
- During inference, performance metrics used in the orignal paper are not calculated since there is no test set to compare against when making future predictions