# RESEARCH PAPER IMPLEMENTATION

import numpy as np
import pandas as pd
from autogluon.timeseries import TimeSeriesPredictor, TimeSeriesDataFrame
from autogluon.common.savers import save_pkl

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ensemble_pipeline import TimeSeriesPipeline

# Used in the paper
all_models = {
    "Naive": {},
    "AutoETS": {},
    "DynamicOptimizedTheta": {},
    # "DeepAR": {"ag_args_fit": {"max_time_limit": 9000}},
    "PatchTST": {},
    "TemporalFusionTransformer": {},
    "DirectTabular": {"model_hyperparameters": {'TABPFNV2': {}}},
    "RecursiveTabular": {"model_hyperparameters": {'TABPFNV2': {}}},
    "TiDEModel": {},
    # "DLinearModel": {"scaling": "std", "ag_args_fit": {"max_time_limit": 9000}},
    "Chronos": {"model_path": "bolt_base", "ag_args_fit": {"max_time_limit": 9000}},
}

# Example for quick results
dummy_models = {
    "SeasonalNaive": {"ag_args_fit": {"max_time_limit": 9000}},
    "DynamicOptimizedTheta": {"ag_args_fit": {"max_time_limit": 9000}},
    "Chronos": {"model_path": "bolt_base", "ag_args_fit": {"max_time_limit": 9000}},
}

config = {
    'data_paths': [
        "../../../crypto/BTC-USDT/spot/15m",  # Base dataset
        # "../../../crypto/ETH-USDT/spot/15m",
        # "../../../commodities/XAUUSD/15min/spot/fmp", many issues with gold

    ],
    'target_column': 'close',
    'timestamp_column': 'timestamp',
    'id_column': 'item_id',
    'freq': '15min',
    'prediction_length': 4,
    'eval_metric': 'SQL',
    'hyperparameters': all_models,
}

if __name__ == "__main__":
    # I'm stealing a piece of code from the original pipeline I wrote to load in data
    pipeline = TimeSeriesPipeline(**config)

    data = pipeline.load_data()
    
    ts_df = pipeline.create_timeseries_dataframe(data)

    # Not sure if this is the best way to split data but it looks like it's working as expected
    # Split into train and test sets
    ts_df_train = ts_df.iloc[:-4]
    ts_df_test = ts_df.iloc[-4:]


    predictor = TimeSeriesPredictor(
        prediction_length=4,
        target=config['target_column'],
        freq=config['freq'],
        eval_metric="SQL",
        verbosity=1,
        path="../artifacts/autogluon_models",
    )
    predictor.fit(
        ts_df_train,
        hyperparameters=all_models,
        refit_every_n_windows=1,
        enable_ensemble=False,
        num_val_windows=5,
        time_limit=400000,  # just a large number for the per-model time limit to kick in
    )

    # Save OOF predictions for validation and test data
    artifact = predictor._simulation_artifact(ts_df)
    save_pkl.save(f"../artifacts/l1.pkl", artifact)
