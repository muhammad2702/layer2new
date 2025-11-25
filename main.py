from autogluon.common.savers import save_pkl
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ensemble_pipeline import TimeSeriesPipeline

# Define base models
models = {
    "Naive": {},
    "DirectTabular": [{'model_name': "GBM"}],
    # Add more models as needed
}

# Common configuration
# Common configuration
# Update this path to match your training environment
DATA_ROOT = r"C:\Users\Wayne\Desktop\crypto_bot\data_ingestion\data"

base_config = {
    'data_paths': [
        # Base: BTC OHLCV (Assumed to exist based on project context)
        os.path.join(DATA_ROOT, "crypto/BTC-USDT/spot/15m"),
        
        # Covariate 1: Orderbook Data (Assumed to exist)
        os.path.join(DATA_ROOT, "crypto/BTC-USDT/orderbook/15m"),
        
        # Covariate 2: S&P 500 Futures (ESUSD) - Proxy for Market State
        # Matches report: commodities/ESUSD/15min/spot/fmp
        os.path.join(DATA_ROOT, "commodities/ESUSD/15min/spot/fmp"),
        
        # Covariate 3: Brent Crude (BZUSD) - Proxy for Commodities/Inflation
        # Matches report: commodities/BZUSD/15min/spot/fmp
        os.path.join(DATA_ROOT, "commodities/BZUSD/15min/spot/fmp"),

        # Covariate 4: Corn (CORNUSD) - Proxy for Agricultural Commodities
        # Matches report: commodities/CORNUSD/15min/spot/fmp
        os.path.join(DATA_ROOT, "commodities/CORNUSD/15min/spot/fmp"),
    ],
    'timestamp_column': 'timestamp',
    'id_column': 'item_id',
    'freq': '15min',
    'prediction_length': 4,
    'eval_metric': 'MASE', # MASE is often better for volatility/returns than SQL
    'hyperparameters': models,
    'include_weekend_indicator': True,
    'country_holiday_indicator': ["US", "CN"],
    'include_all_columns': True, # CRITICAL: This ensures Orderbook/Equity columns are loaded
}

def run_pipeline_for_target(target_name: str):
    print(f"\n{'='*50}")
    print(f"Running Pipeline for Target: {target_name}")
    print(f"{'='*50}\n")
    
    # Create specific config for this target
    config = base_config.copy()
    config['target_column'] = target_name
    
    # Initialize Pipeline
    pipeline = TimeSeriesPipeline(**config)

    # Load and Process Data (includes feature engineering for 'volatility' and 'direction')
    data = pipeline.load_data()
    
    # Split Data
    train_data, test_data = pipeline.split_data(data)

    # Layer 1: Train Base Models
    predictor = pipeline.train_models(train_data)

    # Save L1 Artifacts
    artifact_path = f"artifacts/l1_{target_name}.pkl"
    artifact = predictor._simulation_artifact(data)
    save_pkl.save(artifact_path, artifact)
    
    # Layer 2: Train Stacker
    stacker_artifact = pipeline.train_ensembles(
        l1_artifact_path=artifact_path,
    )
    
    # Make Predictions
    pipeline.make_stacker_predictions(
        stacker_artifact=stacker_artifact
    )
    
    # Plot Results
    pipeline.plot_stacker_results(
        stacker_artifact=stacker_artifact,
        lookback_window=100,
        save_plots=True,
        output_dir="artifacts"
    )

def run_feature_selection(target_name: str):
    print(f"\n{'='*50}")
    print(f"Running Feature Selection for Target: {target_name}")
    print(f"{'='*50}\n")
    
    from feature_registry import FeatureRegistry
    from feature_selector import FeatureSelector
    
    # Config for loading ALL data
    config = base_config.copy()
    config['target_column'] = target_name
    
    # Initialize Pipeline just to load data
    pipeline = TimeSeriesPipeline(**config)
    
    # Load Data (this includes feature engineering)
    print("Loading data for feature selection...")
    pipeline.load_data()
    df = pipeline.df
    
    # Initialize Registry and Selector
    registry = FeatureRegistry()
    selector = FeatureSelector(registry)
    
    # Run Selection
    print("Starting selection process...")
    selector.select_features(df, target_col=target_name)
    
    # Save Registry
    output_path = f"artifacts/feature_registry_{target_name}.json"
    registry.save(output_path)
    print(f"Feature Registry saved to {output_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'select_features'], help='Mode to run: train or select_features')
    args = parser.parse_args()

    if args.mode == 'select_features':
        # Run Feature Selection
        run_feature_selection("volatility")
        run_feature_selection("log_return")
        
    else:
        # Train Models (using the registry if it exists)
        # Note: You might want to update base_config to point to the registry file dynamically
        # For now, we'll just run the standard training as before, 
        # but in a real flow, you'd pass feature_registry_path=f"artifacts/feature_registry_{target}.json"
        
        # 1. Predict Volatility
        # Update config to use registry if available
        if os.path.exists("artifacts/feature_registry_volatility.json"):
            base_config['feature_registry_path'] = "artifacts/feature_registry_volatility.json"
        run_pipeline_for_target("volatility")
        
        # 2. Predict Direction
        if os.path.exists("artifacts/feature_registry_log_return.json"):
            base_config['feature_registry_path'] = "artifacts/feature_registry_log_return.json"
        run_pipeline_for_target("log_return")