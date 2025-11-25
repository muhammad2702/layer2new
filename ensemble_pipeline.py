import pandas as pd
import glob
import os
from typing import List, Dict, Optional, Any, Tuple
from pathlib import Path
from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor
from autogluon.common.loaders import load_pkl
from autogluon.common.savers import save_pkl
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import logging
import sys
import holidays

# Import atse module for stacker models
sys.path.append(os.path.join(os.path.dirname(__file__), "multi_layer_stacking"))
import src.atse as atse

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TimeSeriesPipeline:
    """
    Pipeline Class for Time Series Prediction with Multiple Paths and Covariates

    This class provides a framework for:
    - Processing multiple data sources (currently from different directories)
    - Merging data from different paths as additional covariates (adding in columns)
    - Training base time series models with AutoGluon
    - Making predictions
    - Training ensemble stacker models
    - Making predictions with ensembles
    - Plotting results
    """
    
    def __init__(
        self,
        data_paths: List[str],
        target_column: str = "close",
        timestamp_column: str = "timestamp",
        id_column: str = "item_id",
        freq: str = "15min",
        prediction_length: int = 4,
        eval_metric: str = "MASE",
        timezone: Optional[str] = None,
        hyperparameters: Optional[Dict[str, Any]] = None,
        include_weekend_indicator: bool = False,
        country_holiday_indicator: Optional[List[str]] = None,
        include_all_columns: bool = False,
        num_val_windows: int = 5,
        feature_registry_path: Optional[str] = None
    ):
        """
        Initialize the TimeSeriesPipeline.
        
        Args:
            data_paths: List of paths to data directories or files (first path is the target dataset, others are merged as covariates)
            target_column: Name of the target column to predict (likely 'close')
            timestamp_column: Name of the timestamp column (likely 'timestamp')
            id_column: Name of the ID column for grouping time series (default value assigned is "main", this would only change if multiple targets were set at once)
            freq: Frequency of the time series (e.g., "15min" for 15 minutes)
            prediction_length: Number of time steps to predict (default: 4)
            eval_metric: Evaluation metric for model training (default: "MASE", use "SQL" for probabalistic predictions)
            timezone: Timezone for timestamp conversion (None for UTC)
            hyperparameters: Model hyperparameters dictionary (default: None)
            include_weekend_indicator: whether or not weekend indicators should be included as a known covariate (default: False)
            country_holiday_indicator: A list of country codes of which to include holiday indicators for (default: None)
            include_all_columns: If True, include all columns when reading files. If False (default), only include close, volume, timestamp, and id columns.
            num_val_windows: Number of validation windows to use during training (default: 5)
            feature_registry_path: Path to a JSON file containing selected features. If provided, only these features will be used.
        """
        self.data_paths = data_paths
        self.target_column = target_column
        self.timestamp_column = timestamp_column
        self.id_column = id_column
        self.freq = freq
        self.prediction_length = prediction_length
        self.eval_metric = eval_metric
        self.timezone = timezone
        self.hyperparameters = hyperparameters
        self.df = None
        self.ts_df = None
        self.predictor = None
        self.include_weekend_indicator = include_weekend_indicator
        self.country_holiday_indicator = country_holiday_indicator
        self.include_all_columns = include_all_columns
        self.num_val_windows = num_val_windows
        self.feature_registry_path = feature_registry_path
        self.holidays_object = {}
        self.known_covariates_list = []
        
        # Load registry if provided
        self.registry = None
        if self.feature_registry_path and os.path.exists(self.feature_registry_path):
            from feature_registry import FeatureRegistry
            self.registry = FeatureRegistry()
            self.registry.load(self.feature_registry_path)

    def load_data(self, file_pattern: str = "*.parquet") -> TimeSeriesDataFrame:
        """
        Load data from multiple paths, preprocess, and create TimeSeriesDataFrame.
        First path is the base dataset (usually BTC data), 
        subsequent paths are merged as additional covariates.
        
        Args:
            file_pattern: Pattern to match files (e.g., "*.parquet", "*.csv")
            
        Returns:
            TimeSeriesDataFrame ready for model training
        """
        if not self.data_paths:
            raise ValueError("No data paths specified")

        
        # Load base dataset from first path
        base_path = self.data_paths[0]
        logger.info(f"Loading base dataset from: {base_path}")
        base_df = self._load_path_data(base_path, file_pattern)
        
        if base_df is None:
            raise ValueError(f"No data found in base path: {base_path}")
        
        logger.info(f"Base dataset shape: {base_df.shape}")
        
        # If only one path, return base dataset with consistent processing
        if len(self.data_paths) == 1:
            # Convert timestamp column to timezone-naive datetime64 format (required by AutoGluon)
            base_df[self.timestamp_column] = pd.to_datetime(base_df[self.timestamp_column]).dt.tz_localize(None)
            # Fill missing timestamps
            base_df = self._fill_missing_timestamps(base_df)
            # Add item_id column
            base_df['item_id'] = 'main'
            logger.info(f"Added 'item_id' column with value 'main'")
            
            # Store the DataFrame and preprocess
            self.df = base_df
            self.df = self._preprocess_data(self.df)
            
            # Create and return TimeSeriesDataFrame
            self.ts_df = self._create_timeseries_dataframe(self.df)
            return self.ts_df
        
        # Merge additional datasets as covariates
        merged_df = base_df.copy()
        
        for i, path in enumerate(self.data_paths[1:], 1):
            logger.info(f"Loading covariate dataset {i} from: {path}")
            covariate_df = self._load_path_data(path, file_pattern)
            
            if covariate_df is not None:
                logger.info(f"Covariate dataset {i} shape: {covariate_df.shape}")
                logger.info(f"Covariate dataset {i} columns: {list(covariate_df.columns)}")
                
                # Extract suffix from path for column naming
                suffix = self._extract_path_suffix(path)
                merged_df = self._merge_as_covariates(merged_df, covariate_df, suffix)
                logger.info(f"Merged dataset shape after adding {suffix}: {merged_df.shape}")
            else:
                logger.warning(f"No data found in path: {path}")

        # Convert timestamp column to timezone-naive datetime64 format (required by AutoGluon)
        merged_df[self.timestamp_column] = pd.to_datetime(merged_df[self.timestamp_column]).dt.tz_localize(None)
        
        # Fill missing timestamps
        merged_df = self._fill_missing_timestamps(merged_df)

        # Add item_id column with value "main" for all rows
        merged_df['item_id'] = 'main'
        
        logger.info(f"Final merged dataset shape: {merged_df.shape}")
        
        # Store the DataFrame and preprocess
        self.df = merged_df
        self.df = self._preprocess_data(self.df)
        
        # Engineer features (Volatility, Direction, etc.)
        self.df = self._engineer_features(self.df)
        
        # Filter features if registry is present
        if self.registry:
            selected_cols = self.registry.get_selected_columns()
            # Always keep mandatory columns
            mandatory_cols = [self.timestamp_column, self.id_column, self.target_column]
            
            # Ensure mandatory columns are in the list
            final_cols = list(set(selected_cols + mandatory_cols))
            
            # Keep only columns that exist in the dataframe
            final_cols = [c for c in final_cols if c in self.df.columns]
            
            logger.info(f"Filtering features based on registry. Keeping {len(final_cols)} columns.")
            self.df = self.df[final_cols]

        # Create and return TimeSeriesDataFrame
        self.ts_df = self._create_timeseries_dataframe(self.df)
        return self.ts_df

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer features specifically for Volatility and Direction prediction.
        
        Adds:
        - 'log_return': Logarithmic returns of the close price
        - 'volatility': Rolling standard deviation of log returns (Realized Volatility)
        - 'direction': Binary direction (1 for up, 0 for down) - primarily for classification, 
                       but for regression we often predict the raw return.
        """
        df = df.copy()
        
        # Ensure data is sorted by timestamp
        df = df.sort_values(by=self.timestamp_column)
        
        # Calculate Log Returns (better for stationarity than raw price)
        # log_ret = ln(P_t / P_{t-1})
        df['log_return'] = np.log(df['close'] / df['close'].shift(1))
        
        # 1. Volatility Target
        # Calculate 15m Realized Volatility (e.g., rolling std dev over last 12 periods = 3 hours)
        # You can adjust the window size based on your definition of "15m volatility" 
        # (e.g., is it instantaneous or trailing?)
        vol_window = 12 
        df['volatility'] = df['log_return'].rolling(window=vol_window).std()
        
        # 2. Direction Target
        # We want to predict the *future* direction. 
        # However, the TimeSeriesPredictor predicts the future values of the *target column*.
        # So if we set target='direction_target', it will try to predict this column.
        # Let's create a continuous proxy for direction: 'future_return'
        # But for standard TS forecasting, we usually just predict 'close' or 'log_return' 
        # and derive direction from that.
        # If the user explicitly wants a 'direction' column:
        df['direction'] = (df['log_return'] > 0).astype(int)
        
        # Fill NaNs created by shifting/rolling
        df = df.fillna(0)
        
        logger.info(f"Engineered features: 'log_return', 'volatility', 'direction'.")
        return df
    
    def _read_file(self, file_path: str) -> Optional[pd.DataFrame]:
        """
        Read a single file based on its extension.
        
        If include_all_columns is False (default), only loads close, volume, timestamp, and id columns.
        If include_all_columns is True, loads all columns from the file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            DataFrame or None if reading fails
        """
        try:
            file_ext = Path(file_path).suffix.lower()
            
            if file_ext == '.parquet':
                df = pd.read_parquet(file_path)
            elif file_ext == '.csv':
                df = pd.read_csv(file_path)
            elif file_ext in ['.json', '.jsonl']:
                df = pd.read_json(file_path)
            else:
                logger.warning(f"Unsupported file format: {file_ext}")
                return None
            
            # Check if timestamp column exists
            if self.timestamp_column not in df.columns:
                logger.warning(f"Timestamp column '{self.timestamp_column}' not found in {file_path}")
                return None
            
            # If include_all_columns is True, return all columns
            if self.include_all_columns:
                return df
            
            # Otherwise, filter to only include necessary columns (default behavior)
            required_cols = [self.timestamp_column, self.id_column, 'close', 'volume']
            available_cols = [col for col in required_cols if col in df.columns]
            
            # Select only the available required columns
            df = df[available_cols]
            return df
                
        except Exception as e:
            logger.error(f"Error reading file {file_path}: {e}")
            return None
    
    def _load_path_data(self, path: str, file_pattern: str) -> Optional[pd.DataFrame]:
        """
        Load all data from a single path (file or directory).
        
        Args:
            path: Path to file or directory
            file_pattern: Pattern to match files
            
        Returns:
            Combined DataFrame from all files in the path
        """
        dataframes = []
        
        if os.path.isfile(path):
            # Single file
            df = self._read_file(path)
            if df is not None:
                dataframes.append(df)
        else:
            # Directory with multiple files
            files = glob.glob(os.path.join(path, file_pattern))
            logger.info(f"Found {len(files)} files in {path}")
            
            for file in files:
                df = self._read_file(file)
                if df is not None:
                    dataframes.append(df)
        
        if not dataframes:
            return None
        
        # Combine all dataframes from this path
        combined_df = pd.concat(dataframes, ignore_index=True)
        return combined_df
    
    def _extract_path_suffix(self, path: str) -> str:
        """
        Extract a meaningful suffix from the path for column naming.
        
        Args:
            path: File or directory path
            
        Returns:
            Suffix string for column naming
        """
        # Convert to Path object for easier manipulation
        path_obj = Path(path)
        
        # If it's a file, use the parent directory
        if path_obj.is_file():
            path_obj = path_obj.parent
        
        # Extract meaningful parts from the path
        path_parts = path_obj.parts
        
        # Look for crypto pair patterns like "BTC-USDT", "ETH-USDT"
        for part in reversed(path_parts):
            if '-' in part and len(part.split('-')) >= 2:
                return part
        
        # Fallback: use the last directory name
        return path_obj.name if path_obj.name else "unknown"
    
    def _merge_as_covariates(self, base_df: pd.DataFrame, covariate_df: pd.DataFrame, suffix: str) -> pd.DataFrame:
        """
        Merge covariate dataframe with base dataframe as additional columns.
        
        Args:
            base_df: Base DataFrame
            covariate_df: DataFrame to merge as covariates
            suffix: Suffix to add to covariate column names
            
        Returns:
            Merged DataFrame
        """
        # Check if covariate_df is valid
        if covariate_df is None or covariate_df.empty:
            logger.warning(f"Covariate dataframe for {suffix} is None or empty. Skipping merge.")
            return base_df
        
        logger.info(f"Starting merge for {suffix} - Base shape: {base_df.shape}, Covariate shape: {covariate_df.shape}")
        logger.info(f"Base columns: {list(base_df.columns)}")
        logger.info(f"Covariate columns: {list(covariate_df.columns)}")
        
        # Prepare covariate dataframe for merging
        merge_df = covariate_df.copy()
        base_df_copy = base_df.copy()
        
        # Use only timestamp as merge key (id_column may differ across datasets)
        merge_key = self.timestamp_column
        columns_to_rename = {}
        
        for col in merge_df.columns:
            if col != merge_key:
                columns_to_rename[col] = f"{col}_{suffix}"
        
        merge_df = merge_df.rename(columns=columns_to_rename)
        logger.info(f"Renamed covariate columns: {list(merge_df.columns)}")
        
        # Check if timestamp column exists in both dataframes
        if merge_key not in base_df_copy.columns:
            logger.warning(f"Timestamp column '{merge_key}' not found in base dataframe. Skipping merge for {suffix}.")
            return base_df
        
        if merge_key not in merge_df.columns:
            logger.warning(f"Timestamp column '{merge_key}' not found in covariate dataframe. Skipping merge for {suffix}.")
            return base_df
        
        # Normalize timezone information to avoid merge conflicts
        # Convert both timestamp columns to datetime and remove timezone info
        base_df_copy[merge_key] = pd.to_datetime(base_df_copy[merge_key])
        merge_df[merge_key] = pd.to_datetime(merge_df[merge_key])
        
        # Remove timezone information from both dataframes
        if base_df_copy[merge_key].dt.tz is not None:
            base_df_copy[merge_key] = base_df_copy[merge_key].dt.tz_localize(None)
        if merge_df[merge_key].dt.tz is not None:
            merge_df[merge_key] = merge_df[merge_key].dt.tz_localize(None)
        
        # Perform left join to ensure no missing values across datasets with different lengths
        merged_df = base_df_copy.merge(merge_df, on=merge_key, how='left')
        
        logger.info(f"Merged {suffix} data on timestamp column: {merge_key}")

        return merged_df
    
    def _fill_missing_timestamps(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fill missing timestamps in the dataframe.
        """
        min_timestamp = df[self.timestamp_column].min()
        max_timestamp = df[self.timestamp_column].max()

        complete_timestamp_range = pd.date_range(start=min_timestamp, end=max_timestamp, freq=self.freq)
        complete_timestamp_range = complete_timestamp_range.to_frame(index=False)
        complete_timestamp_range.columns = [self.timestamp_column]

        df = complete_timestamp_range.merge(df, on=self.timestamp_column, how='left')
        df = df.ffill().bfill().dropna().reset_index(drop=True)

        return df
    
    def _preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess time series column with respect to timezone.
        """
        processed_df = df.copy()
        
        # Convert timestamp column
        if self.timestamp_column in processed_df.columns:
            processed_df[self.timestamp_column] = pd.to_datetime(processed_df[self.timestamp_column])
            
            # Handle timezone
            if self.timezone:
                processed_df[self.timestamp_column] = processed_df[self.timestamp_column].dt.tz_convert(self.timezone)
            else:
                # Default to UTC, remove timezone info if present
                if processed_df[self.timestamp_column].dt.tz is not None:
                    processed_df[self.timestamp_column] = processed_df[self.timestamp_column].dt.tz_localize(None)
        
        return processed_df
    
    def _add_weekend_indicator(self, ts_df: TimeSeriesDataFrame) -> TimeSeriesDataFrame:
        """
        Add a weekend indicator column to the dataframe.
        """
        ts_df = ts_df.copy()
        timestamps = ts_df.index.get_level_values("timestamp")
        ts_df["weekend"] = pd.Categorical(timestamps.weekday.isin([5, 6]))
        return ts_df
    
    def _add_holiday_indicators(self, ts_df: TimeSeriesDataFrame, country_holiday_indicator: List[str]) -> TimeSeriesDataFrame:
        """
        Adds holiday indicators for each country included in the holidays list.
        """
        def _add_holiday_features(
            ts_df: TimeSeriesDataFrame,
            country_key: str,
            country_holidays: dict,
            include_individual_holidays: bool = False,
            include_holiday_indicator: bool = True,
        ) -> TimeSeriesDataFrame:
            """Add holiday indicator columns to a TimeSeriesDataFrame."""
            ts_df = ts_df.copy()
            timestamps = ts_df.index.get_level_values("timestamp")
            country_holidays_df = pd.get_dummies(pd.Series(country_holidays)).astype(float)
            holidays_df = country_holidays_df.reindex(timestamps.date).fillna(0)
            if include_individual_holidays:
                ts_df[holidays_df.columns] = holidays_df.values
            if include_holiday_indicator:
                ts_df[country_key] = pd.Categorical(holidays_df.max(axis=1))
            return ts_df
        
        if not self.holidays_object:
            timestamps = ts_df.index.get_level_values("timestamp")
            for country in country_holiday_indicator:
                country_key = "holidays_" + country
                self.holidays_object[country_key] = holidays.country_holidays(
                    country=country,
                    years=range(timestamps.min().year, timestamps.max().year + 1)
                )
                ts_df = _add_holiday_features(ts_df, country_key, self.holidays_object[country_key])
        else:
            for k, v in self.holidays_object.items():
                ts_df = _add_holiday_features(ts_df, k, v)

        return ts_df

    def _create_timeseries_dataframe(self, df: pd.DataFrame) -> TimeSeriesDataFrame:
        """
        Create AutoGluon TimeSeriesDataFrame from pandas DataFrame.
        
        Args:
            df: Input DataFrame
            
        Returns:
            TimeSeriesDataFrame
        """
        ts_df = TimeSeriesDataFrame.from_data_frame(
            df,
            id_column=self.id_column,
            timestamp_column=self.timestamp_column,
        )

        if self.include_weekend_indicator:
            ts_df = self._add_weekend_indicator(ts_df)
        
        if self.country_holiday_indicator:
            ts_df = self._add_holiday_indicators(ts_df, self.country_holiday_indicator)
        
        logger.info(f"Created TimeSeriesDataFrame with shape: {ts_df.shape}")

        return ts_df
    
    def split_data(self, ts_df: TimeSeriesDataFrame) -> Tuple[TimeSeriesDataFrame, TimeSeriesDataFrame]:
        """
        Split the data into training and testing sets.
        """
        train = ts_df.iloc[:-self.prediction_length]
        test = ts_df.iloc[-self.prediction_length:]

        return train, test
    
    def train_models(
        self,
        ts_df: TimeSeriesDataFrame,
        hyperparameters: Optional[Dict[str, Any]] = None,
    ) -> TimeSeriesPredictor:
        """
        Train the time series prediction model.
        
        Args:
            ts_df: TimeSeriesDataFrame for training
            hyperparameters: Model hyperparameters (overrides config hyperparameters if provided)
            
        Returns:
            Trained TimeSeriesPredictor
        """
        # Use provided hyperparameters, fallback to config hyperparameters, then default
        if hyperparameters is None:
            hyperparameters = self.hyperparameters or {"DirectTabular": {}}
        

        if self.include_weekend_indicator:
            self.known_covariates_list.append("weekend")
        if self.country_holiday_indicator:
            for country in self.country_holiday_indicator:
                self.known_covariates_list.append(f"holidays_{country}")
        
        predictor_kwargs = {
            "freq": self.freq,
            "prediction_length": self.prediction_length,
            "target": self.target_column,
            "eval_metric": self.eval_metric,
            "verbosity": 3,
            "path": "artifacts/autogluon_models",
        }
        
        if self.known_covariates_list:
            predictor_kwargs["known_covariates_names"] = self.known_covariates_list
        
        predictor = TimeSeriesPredictor(**predictor_kwargs)
        
        logger.info("Starting model training...")
        logger.info(f"Using hyperparameters: {hyperparameters}")
        
        # Train the model
        predictor.fit(
            ts_df,
            hyperparameters=hyperparameters,
            refit_every_n_windows=1,
            enable_ensemble=False,
            num_val_windows=self.num_val_windows,
            time_limit=400000,
        )
        
        logger.info("Model training completed")
        return predictor
    
    def make_predictions(self, predictor: TimeSeriesPredictor, ts_df: TimeSeriesDataFrame) -> Dict[str, TimeSeriesDataFrame]:
        """
        Make predictions using all trained models. 
        Handles creating a future DataFrame if known covariates are present.
        
        Args:
            predictor: Trained TimeSeriesPredictor
            ts_df: TimeSeriesDataFrame for prediction
            
        Returns:
            Dictionary mapping model names to their predictions (TimeSeriesDataFrame)
        """
        logger.info("Making predictions with all models...")
        
        # Populate known_covariates_list from config if not already set (e.g., during inference)
        if not self.known_covariates_list:
            if self.include_weekend_indicator:
                self.known_covariates_list.append("weekend")
            if self.country_holiday_indicator:
                for country in self.country_holiday_indicator:
                    self.known_covariates_list.append(f"holidays_{country}")
        
        # Get all model names
        trainer = predictor._trainer
        model_names = trainer.get_model_names()
        logger.info(f"Getting predictions from {len(model_names)} models: {model_names}")
        
        # Handle known covariates if needed
        if self.known_covariates_list:
            # Create future data frame for known covariates
            known_covariates = predictor.make_future_data_frame(ts_df)
            
            # Convert to TimeSeriesDataFrame for consistent handling
            known_covariates_tsdf = TimeSeriesDataFrame.from_data_frame(
                known_covariates,
                id_column=self.id_column,
                timestamp_column=self.timestamp_column,
            )
            
            if self.include_weekend_indicator:
                known_covariates_tsdf = self._add_weekend_indicator(known_covariates_tsdf)
            if self.country_holiday_indicator:
                known_covariates_tsdf = self._add_holiday_indicators(known_covariates_tsdf, self.country_holiday_indicator)
            
            known_covariates = known_covariates_tsdf
        
        # Get predictions from all models
        predictions_dict = trainer.get_model_pred_dict(
            model_names=model_names,
            data=ts_df,
            known_covariates=known_covariates,
            use_cache=True,
            raise_exception_if_failed=False  # Don't fail if one model fails
        )
        
        # Handle case where get_model_pred_dict returns a tuple instead of dict
        if isinstance(predictions_dict, tuple):
            # Extract the dictionary from the tuple (usually first element)
            predictions_dict = predictions_dict[0] if len(predictions_dict) > 0 else {}
        
        logger.info(f"Successfully got predictions from {len([p for p in predictions_dict.values() if p is not None])} models")
        
        return predictions_dict
    
    def make_l1_validation_predictions(self, predictor: TimeSeriesPredictor, ts_df: TimeSeriesDataFrame) -> Dict[str, List[TimeSeriesDataFrame]]:
        """
        Make predictions for the validation window using the L1 models.
        """

        # Get trainer and model names
        trainer = predictor._trainer
        base_models = trainer.get_model_names(level=0)

        # Prepare data for validation window splitting
        prepared_data = predictor._check_and_prepare_data_frame(ts_df)
        prepared_data = predictor._learner.feature_generator.transform(prepared_data)
        
        # Split data into validation windows using the trainer's val_splitter
        val_windows = list(trainer.val_splitter.split(prepared_data))
        
        # Store predictions grouped by model
        val_window_predictions: Dict[str, List[TimeSeriesDataFrame]] = {
            model: [] for model in base_models
        }
        
        # Loop through each validation window and make predictions
        for _, val_fold in val_windows:
            window_predictions = self.make_predictions(predictor=predictor, ts_df=val_fold)
            
            # Transform from window-grouped to model-grouped format
            for model in base_models:
                if model in window_predictions and window_predictions[model] is not None:
                    val_window_predictions[model].append(window_predictions[model])
                else:
                    # If model failed, append None or empty DataFrame
                    val_window_predictions[model].append(None)
        
        return val_window_predictions
    

    def _check_data_for_evaluation(self, predictor: TimeSeriesPredictor, data: TimeSeriesDataFrame, name: str = "data"):
        """Make sure that provided evaluation data includes both historic and future time series values."""
        if data.num_timesteps_per_item().min() <= predictor.prediction_length:
            raise ValueError(
                f"Cannot reserve last prediction_length={predictor.prediction_length} time steps for evaluation in some "
                f"time series in {name}. Please make sure that {name} includes both historic and future data, and that"
                f"all time series have length > prediction_length (at least {predictor.prediction_length + 1})"
            )

    def _simulation_artifact_inference(
        self, 
        predictor: TimeSeriesPredictor,
        test_data: TimeSeriesDataFrame, 
        val_predictions: Dict[str, List[TimeSeriesDataFrame]], 
        future_predictions: Dict[str, TimeSeriesDataFrame]
    ) -> dict:
        """
        [Advanced] Computes and returns the necessary information to perform offline ensemble simulation.
        ***Modified version of _simulation_artifact_inference that handles inference***
        
        Args:
            predictor: Trained TimeSeriesPredictor instance
            test_data: Test data TimeSeriesDataFrame
            val_predictions: Validation predictions dictionary
            future_predictions: Future predictions dictionary
            
        Returns:
            Dictionary containing simulation artifact data
        """
        def select_target(ts_df: TimeSeriesDataFrame) -> TimeSeriesDataFrame:
            ts_df = ts_df.copy()
            ts_df.static_features = None
            return ts_df[[predictor.target]]

        test_data = predictor._check_and_prepare_data_frame(test_data)
        self._check_data_for_evaluation(predictor=predictor, data=test_data, name="test_data")
        test_data = predictor._learner.feature_generator.transform(test_data)

        trainer = predictor._trainer

        y_val: List[TimeSeriesDataFrame] = [
            select_target(df) for df in trainer._get_ensemble_oof_data(train_data=test_data, val_data=None)
        ]
        y_test: TimeSeriesDataFrame = select_target(test_data)

        # Extend y_test by prediction_length entries with freq intervals, filled with 0s
        extended_data = []
        index_names = y_test.index.names
        id_col_name = index_names[0] if index_names[0] else 'item_id'
        timestamp_col_name = index_names[1] if index_names[1] else 'timestamp'
        
        for item_id in y_test.index.get_level_values(0).unique():
            item_data = y_test.loc[item_id]
            last_timestamp = item_data.index[-1]
            
            new_timestamps = pd.date_range(
                start=last_timestamp,
                periods=predictor.prediction_length + 1,
                freq=y_test.freq
            )[1:]
            
            for ts in new_timestamps:
                extended_data.append({
                    id_col_name: item_id,
                    timestamp_col_name: ts,
                    predictor.target: 0.0
                })
        

        extended_df = pd.DataFrame(extended_data)
        extended_ts_df = TimeSeriesDataFrame.from_data_frame(
            extended_df,
            id_column=id_col_name,
            timestamp_column=timestamp_col_name,
        )
        y_test = pd.concat([y_test, extended_ts_df]).sort_index()

        simulation_dict = dict(
            pred_proba_dict_val=val_predictions,
            pred_proba_dict_test=future_predictions,
            y_val=y_val,
            y_test=y_test,
            target=predictor.target,
            prediction_length=predictor.prediction_length,
            eval_metric=predictor.eval_metric.name,
            eval_metric_seasonal_period=getattr(predictor, 'eval_metric_seasonal_period', None),
            quantile_levels=predictor.quantile_levels,
        )
        return simulation_dict
    
    def _load_artifact(self, l1_artifact_path: str) -> Dict[str, Any]:
        """
        Load and process L1 predictions artifact.
        
        Args:
            l1_artifact_path: Path to the L1 predictions artifact
            
        Returns:
            Processed data dictionary containing predictions, labels, and metadata
        """
        logger.info(f"Loading L1 artifact from: {l1_artifact_path}")
        
        # Load L1 predictions artifact
        l1_artifact = load_pkl.load(l1_artifact_path)
        
        # Process the artifact into format needed for stacking
        logger.info("Processing L1 predictions artifact...")
        data = atse.data.process_simulation_artifact(l1_artifact)
        
        # Log information about the data
        n_folds = len(data["y_val"])
        n_pred = data["prediction_length"]
        n_models = len(data["models"])
        logger.info(f"Number of folds: {n_folds}")
        logger.info(f"Prediction length: {n_pred}")
        logger.info(f"Number of L1 models: {n_models}")
        logger.info(f"L1 models: {data['models']}")
        
        return data
    
    def _score_ensembles(
        self,
        y_val: Any,
        y_test: Any,
        y_val_preds: Any,
        y_test_preds: Any,
        data: Dict[str, Any]
    ) -> Dict[str, float]:
        """
        Compute validation and test scores for predictions.
        
        Args:
            y_val: Validation labels
            y_test: Test labels
            y_val_preds: Validation predictions
            y_test_preds: Test predictions
            data: Data dictionary containing evaluation metric info
            
        Returns:
            Dictionary with 'val_score' and 'test_score' keys
        """
        Metric = atse.get_ag_metric(data["eval_metric"])
        
        if np.isnan(y_test_preds).any().any():
            return {"val_score": np.nan, "test_score": np.nan}
        
        test_loss = atse.compute_loss(Metric, y_test, y_test_preds, data)
        val_loss = atse.compute_loss(Metric, y_val, y_val_preds, data)
        
        return {"val_score": -val_loss, "test_score": -test_loss}
    
    def _train_and_eval_ensembles(
        self,
        ensemble_model: Any,
        data: Dict[str, Any],
        is_inference: bool = False
    ) -> Dict[str, Any]:
        """
        Train and evaluate an ensemble model.
        
        Args:
            ensemble_model: The ensemble model to train
            data: Data dictionary containing predictions and labels
            
        Returns:
            Dictionary containing scores, predictions, and model
        """
        # Train the ensemble model
        logger.info("Training ensemble model...")
        ensemble_model.fit_ensemble(
            model_predictions_per_window=data["y_val_preds"],
            labels_per_window=data["y_val"],
        )
        
        # Generate predictions
        logger.info("Evaluating ensemble model...")
        y_test_pred = ensemble_model.predict(data["y_test_preds"], data=data["y_test_in"])
        y_val_pred = [
            ensemble_model.predict(y_val_preds, data=y_val_in)
            for y_val_preds, y_val_in in zip(
                atse.val_preds_to_folds(data["y_val_preds"]),
                data["y_val_in"]
            )
        ]
        
        if not is_inference:
            # Compute scores
            scores = self._score_ensembles(data["y_val"], data["y_test"], y_val_pred, y_test_pred, data)
        
        return {
            "model": ensemble_model,
            "val_predictions": y_val_pred,
            "test_predictions": y_test_pred,
            "val_score": scores["val_score"] if not is_inference else None,
            "test_score": scores["test_score"] if not is_inference else None,
        }
    
    def train_ensembles(
        self,
        l1_artifact_path: str = "artifacts/l1.pkl",
        stacker_config: Optional[Dict[str, Any]] = None,
        is_inference: bool = False # If true, do not evaluate on any test set (only validation)
    ) -> Dict[str, Any]:
        """
        Train a stacker model (Layer 2) using predictions from Layer 1 models.
        
        Args:
            l1_artifact_path: Path to the L1 predictions artifact (saved from train_models)
            stacker_config: Configuration for the stacker model. If None, uses default StackedEnsemble.
                           Should be a dict with keys:
                           - 'model_type': Type of stacker ('StackedEnsemble', 'LinearEnsemble', 'AGTabularStackerModel', etc.)
                           - 'model_kwargs': Kwargs for the stacker model
            
        Returns:
            Dictionary containing the trained stacker model, data, config, predictions, and scores
        """
        # Load and process L1 artifact
        data = self._load_artifact(l1_artifact_path)
        
        # Get metric
        metric = atse.metrics.get_metric(data["eval_metric"])
        
        # Default stacker configuration: StackedEnsemble with multiple base models
        if stacker_config is None:
            stacker_config = {
                'model_type': 'StackedEnsemble',
                'model_kwargs': {
                    'stacker_model': ("GreedyEnsemble", {"tqdm": True}),
                    'base_models': [
                        ["SimpleAverage", {"kind": "median"}],
                        ["GreedyEnsemble", {"ensemble_size": 100}],
                        ["AGTabularStackerModel", {
                            "stacker_model_str": "GBM",
                            "scaler": "standard",
                            "hyperparameters": {"num_boost_round": 100}
                        }],
                        ["LinearEnsemble", {
                            "tqdm": True,
                            "weights_per": "mqq",
                            "weight_transform": "square"
                        }]
                    ],
                    'retrain': True,
                    'verbose': True,
                }
            }
        
        # Create the stacker model
        model_type = stacker_config['model_type']
        model_kwargs = stacker_config.get('model_kwargs', {})
        
        logger.info(f"Creating stacker model: {model_type}")
        logger.info(f"Model kwargs: {model_kwargs}")
        
        # Get the model class from atse.MODELS
        if model_type not in atse.MODELS:
            raise ValueError(f"Unknown model type: {model_type}. Available: {list(atse.MODELS.keys())}")
        
        ModelClass = atse.MODELS[model_type]
        stacker_model = ModelClass(
            metric=metric,
            target=data["target"],
            **model_kwargs
        )
        
        # Train and evaluate the stacker model
        if not is_inference:
            result = self._train_and_eval_ensembles(stacker_model, data)
        else:
            result = self._train_and_eval_ensembles(stacker_model, data, is_inference=True)
        
        if not is_inference:
            # Log scores
            if not np.isnan(result["val_score"]):
                logger.info(f"Stacker validation score: {result['val_score']:.4f}")
                if not is_inference:
                    logger.info(f"Stacker test score: {result['test_score']:.4f}")
                logger.info(f"Stacker test score: {result['test_score']:.4f}")
        
        # Get model importances if available
        if hasattr(stacker_model, 'get_model_importances'):
            logger.info("\nModel importances (contribution of each L1 model):")
            importances = stacker_model.get_model_importances()
            for m, imp in zip(data["models"], importances):
                logger.info(f"  {m}: {imp:.4f}")
        
        logger.info("Stacker model training completed!")
        
        # Return the model and data directly (no saving)
        return {
            'model': result["model"],
            'data': data,
            'config': stacker_config,
            'val_predictions': result["val_predictions"],
            'test_predictions': result["test_predictions"],  # Keep predictions even in inference mode for plotting
            'val_score': result["val_score"],
            'test_score': result["test_score"] if not is_inference else None,
        }
    
    def make_stacker_predictions(
        self,
        stacker_artifact: Dict[str, Any],
        return_data: bool = True
    ) -> Dict[str, Any]:
        """
        Make predictions using the trained stacker model.
        
        Args:
            stacker_artifact: Dictionary containing the stacker model and data
            return_data: Whether to return the full data dict with predictions
            
        Returns:
            Dictionary containing predictions and metadata
        """
        logger.info("Making stacker predictions...")
        
        # Extract model and data from artifact
        stacker_model = stacker_artifact['model']
        data = stacker_artifact['data']
        
        # Make predictions on test data
        logger.info("Making stacker predictions on test set...")
        test_predictions_dict = data["y_test_preds"]
        test_data_past = data["y_test_in"]
        
        ensemble_prediction = stacker_model.predict(test_predictions_dict, data=test_data_past)
        
        logger.info(f"Ensemble prediction shape: {ensemble_prediction.shape}")
        logger.info(f"\nEnsemble predictions:\n{ensemble_prediction}")
        
        result = {
            'predictions': ensemble_prediction,
            'test_data': data["y_test"],
            'l1_predictions': test_predictions_dict,
            'models': data['models'],
            'target': data['target'],
        }
        
        if return_data:
            result['full_data'] = data
        
        return result
    
    def plot_stacker_results(
        self,
        stacker_artifact: Dict[str, Any],
        lookback_window: int = 50,
        save_plots: bool = False,
        output_dir: str = "artifacts",
        is_inference: bool = False
    ) -> None:
        """
        Plot stacker model results comparing predictions vs actual values.
        Creates two plots:
        1. Historical prices + stacked ensemble predictions vs actual (if not inference)
        2. All L1 models vs stacked ensemble vs actual (if not inference)
        
        Args:
            stacker_artifact: Dictionary containing the stacker model and data
            lookback_window: Number of historical timesteps to show for context
            save_plots: Whether to save plots to files
            output_dir: Directory to save plots if save_plots=True
            is_inference: If True, skip plotting actual values (predicting future)
        """
        logger.info("Plotting stacker results...")
        
        # Extract data from artifact
        data = stacker_artifact['data']
        ensemble_prediction = stacker_artifact.get('test_predictions')
        
        
        # Extract data
        y_test_full = data["y_test"]
        pred_timestamps = ensemble_prediction.index.get_level_values('timestamp')
        first_pred_time = pred_timestamps[0]
        
        # Get actual values that correspond to prediction timestamps (only if not inference)
        actual_values = None
        if not is_inference:
            actual_test_values = y_test_full.loc[
                y_test_full.index.get_level_values('timestamp').isin(pred_timestamps)
            ]
            actual_values = actual_test_values[data["target"]].values
        
        # Get historical context
        # In inference mode, use y_test_in which contains historical data before predictions
        if is_inference and "y_test_in" in data:
            historical_data = data["y_test_in"]
        else:
            historical_data = y_test_full[
                y_test_full.index.get_level_values('timestamp') < first_pred_time
            ]
        
        historical_context = historical_data.tail(lookback_window)
        historical_values = historical_context[data["target"]].values
        historical_timestamps = historical_context.index.get_level_values('timestamp')
        
        # Get prediction values
        pred_median = ensemble_prediction['0.5'].values
        pred_10 = ensemble_prediction['0.1'].values
        pred_90 = ensemble_prediction['0.9'].values
        pred_20 = ensemble_prediction['0.2'].values
        pred_80 = ensemble_prediction['0.8'].values
        
        # PLOT 1: Historical Prices and Stacked Ensemble Predictions
        fig1, ax1 = plt.subplots(figsize=(15, 6))
        
        # Plot historical prices (context)
        ax1.plot(historical_timestamps, historical_values,
                'o-', color='gray', linewidth=1.5, markersize=4,
                label='Historical Prices', alpha=0.7, zorder=3)
        
        # Plot actual values in forecast window (only if not inference)
        if not is_inference and actual_values is not None:
            ax1.plot(pred_timestamps, actual_values,
                    'o-', color='black', linewidth=2, markersize=8,
                    label='Actual (Test Window)', zorder=5)
        
        # Plot median prediction
        ax1.plot(pred_timestamps, pred_median,
                's-', color='blue', linewidth=2, markersize=6,
                label='Predicted (Median)', zorder=4)
        
        # Plot prediction intervals
        ax1.fill_between(pred_timestamps, pred_10, pred_90,
                        alpha=0.2, color='blue', label='80% Prediction Interval')
        ax1.fill_between(pred_timestamps, pred_20, pred_80,
                        alpha=0.3, color='blue', label='60% Prediction Interval')
        
        # Add vertical line to separate historical from forecast
        ax1.axvline(x=first_pred_time, color='red', linestyle='--', linewidth=2,
                   alpha=0.5, label='Forecast Start')
        
        # Formatting
        ax1.set_xlabel('Timestamp', fontsize=12)
        ax1.set_ylabel('Price', fontsize=12)
        title1 = 'Historical Prices and Stacked Ensemble Predictions' + (' vs Actual' if not is_inference else ' (Future Forecast)')
        ax1.set_title(title1, fontsize=14, fontweight='bold')
        ax1.legend(loc='best', fontsize=10)
        ax1.grid(True, alpha=0.3)
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
        plt.tight_layout()
        
        if save_plots:
            plot1_path = os.path.join(output_dir, "stacker_predictions.png")
            plt.savefig(plot1_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved plot 1 to: {plot1_path}")
        
        plt.show()
        
        # PLOT 2: Compare All L1 Models vs Stacked Ensemble
        fig2, ax2 = plt.subplots(figsize=(16, 8))
        
        # Plot historical prices (context)
        ax2.plot(historical_timestamps, historical_values,
                'o-', color='gray', linewidth=1.5, markersize=3,
                label='Historical Prices', alpha=1, zorder=1)
        
        # Plot actual values in forecast window (only if not inference)
        if not is_inference and actual_values is not None:
            ax2.plot(pred_timestamps, actual_values,
                    'o-', color='black', linewidth=3, markersize=10,
                    label='Actual', zorder=10)
        
        # Plot each L1 model's median prediction
        models = data["models"]
        colors = plt.cm.tab10(np.linspace(0, 1, len(models)))
        for i, model_name in enumerate(models):
            y_pred = data["y_test_preds"][model_name]
            # Get median prediction (0.5 quantile)
            if '0.5' in y_pred.columns:
                ax2.plot(pred_timestamps, y_pred['0.5'].values,
                        '--', alpha=1, linewidth=1.5,
                        color=colors[i], label=f'{model_name}')
        
        # Plot stacked ensemble median on top
        ax2.plot(pred_timestamps, pred_median,
                's-', color='red', linewidth=3, markersize=8,
                label='Stacked Ensemble', zorder=9)
        
        # Add vertical line to separate historical from forecast
        ax2.axvline(x=first_pred_time, color='red', linestyle='--', linewidth=2,
                   alpha=0.3)
        
        # Formatting
        ax2.set_xlabel('Timestamp', fontsize=12)
        ax2.set_ylabel('Price', fontsize=12)
        title2 = 'All L1 Models vs Stacked Ensemble' + (' vs Actual' if not is_inference else ' (Future Forecast)')
        ax2.set_title(title2, fontsize=14, fontweight='bold')
        ax2.legend(loc='best', fontsize=9, ncol=2)
        ax2.grid(True, alpha=0.3)
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
        plt.tight_layout()
        
        if save_plots:
            plot2_path = os.path.join(output_dir, "stacker_vs_l1_models.png")
            plt.savefig(plot2_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved plot 2 to: {plot2_path}")
        
        plt.show()
        
        logger.info("Plotting completed")