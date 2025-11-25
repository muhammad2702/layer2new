from ensemble_pipeline import TimeSeriesPipeline


def chronos_basic():
    """
    This is the most basic way to run Chronos
    """
    config = {
        'data_paths': [
            "crypto/BTC-USDT/spot/15m/binanceus",
        ],
        'target_column': 'close',
        'timestamp_column': 'timestamp',
        'id_column': 'exchange',
        'freq': '15T',
        'prediction_length': 4,
        'eval_metric': 'MASE',
        'hyperparameters': {
            "Chronos": {}
        }
    }
    pipeline = TimeSeriesPipeline(**config)
    predictions = pipeline.run_pipeline(plot_results=False)
    print(predictions)
    return predictions

def chronos_finetune():
    """
    Chronos models can be finetuned on the training data
    """
    config = {
        'data_paths': [
            "crypto/BTC-USDT/spot/15m/binanceus",
        ],
        'target_column': 'close',
        'timestamp_column': 'timestamp',
        'id_column': 'exchange',
        'freq': '15T',
        'prediction_length': 4,
        'eval_metric': 'MASE',
        'hyperparameters': {
            "Chronos": [
                {"model_path": "bolt_base", "fine_tune": True, "ag_args": {"name_suffix": "FineTuned"}}
            ]
        }
    }
    pipeline = TimeSeriesPipeline(**config)
    predictions = pipeline.run_pipeline(plot_results=False)
    print(predictions)
    return predictions


"""
A note on covariates:

Chronos is a univariate model, but Autogluon provides a way to pass in exogenous variables. 
Chronos can only use these if they are known in the future (ie at prediction time).
This means other spot prices cannot be used unless you want to deliberately lag those variables by an offset of the prediction interval.
Eg. To add USD/CAD exchange rate, the series must be shifted forward 15 minutes if you are predicting 15 minutes out.
"""


def main():
    chronos_basic()
    #chronos_finetune()


if __name__ == '__main__':
    main()