from autogluon.common.savers import save_pkl
from autogluon.timeseries import TimeSeriesPredictor
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ensemble_pipeline import TimeSeriesPipeline

# Arguments for `models` and `config` need to be the same ones that were used during training
models = {
    "Naive": {},
    #"PatchTST": {},
    #"TemporalFusionTransformer": {},
    "DirectTabular": [{'model_name': "GBM"}],
    #"Chronos": {"model_path": "bolt_base"},
}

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
    'include_weekend_indicator': True,
    'country_holiday_indicator': ["US", "CN"]
}

if __name__ == "__main__":

    # Create the pipeline
    pipeline = TimeSeriesPipeline(**config)

    # Load all the latest data
    new_data = pipeline.load_data()

    # Load the predictor
    predictor = TimeSeriesPredictor.load("artifacts/autogluon_models")

    # Make predictions for the validation window using the L1 models
    val_window_predictions = pipeline.make_l1_validation_predictions(predictor=predictor, ts_df=new_data)

    # Future predictions
    future_predictions = pipeline.make_predictions(predictor=predictor, ts_df=new_data)

    # Create inference artifact -- this includes all l1 predictions for the validation window and future data
    inference_artifact = pipeline._simulation_artifact_inference(predictor=predictor, test_data=new_data, val_predictions=val_window_predictions, future_predictions=future_predictions)
    save_pkl.save(f"artifacts/inference.pkl", inference_artifact)

    # Layer 2 (train stacker model)
    stacker_artifact = pipeline.train_ensembles(
        l1_artifact_path="artifacts/inference.pkl",
        is_inference=True,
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
        output_dir="artifacts",
        is_inference=True
    )