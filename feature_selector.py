import pandas as pd
import numpy as np
import lightgbm as lgb
from typing import List, Dict, Tuple
import logging
from feature_registry import FeatureRegistry, FeatureFamily

logger = logging.getLogger(__name__)

class FeatureSelector:
    """
    Implements Family-Level Screening and Within-Family Pruning using LightGBM.
    """
    
    def __init__(self, registry: FeatureRegistry):
        self.registry = registry
        self.params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'verbosity': -1,
            'seed': 42
        }

    def _train_evaluate(self, df: pd.DataFrame, features: List[str], target_col: str) -> float:
        """
        Train a LightGBM model and return the RMSE score (lower is better).
        Uses a simple time-series split (last 20% for validation).
        """
        if not features:
            return float('inf')
            
        # Sort by time
        df = df.sort_values('timestamp')
        
        # Split
        n = len(df)
        train_size = int(n * 0.8)
        
        train_df = df.iloc[:train_size]
        val_df = df.iloc[train_size:]
        
        X_train = train_df[features]
        y_train = train_df[target_col]
        X_val = val_df[features]
        y_val = val_df[target_col]
        
        # Create dataset
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        # Train
        model = lgb.train(
            self.params,
            train_data,
            num_boost_round=1000,
            valid_sets=[val_data],
            callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(0)]
        )
        
        # Best score
        score = model.best_score['valid_0']['rmse']
        return score

    def _get_feature_importance(self, df: pd.DataFrame, features: List[str], target_col: str) -> pd.DataFrame:
        """
        Train a model and return feature importance.
        """
        # Sort by time
        df = df.sort_values('timestamp')
        n = len(df)
        train_size = int(n * 0.8)
        train_df = df.iloc[:train_size]
        
        X_train = train_df[features]
        y_train = train_df[target_col]
        
        train_data = lgb.Dataset(X_train, label=y_train)
        
        model = lgb.train(
            self.params,
            train_data,
            num_boost_round=100
        )
        
        importance = pd.DataFrame({
            'feature': features,
            'importance': model.feature_importance(importance_type='gain')
        })
        
        return importance.sort_values('importance', ascending=False)

    def select_features(self, df: pd.DataFrame, target_col: str, top_k_per_family: int = 10):
        """
        Main execution method for Feature Selection.
        1. Categorize all available columns.
        2. Establish Baseline (Price family).
        3. Family Lift: Check which families improve over baseline.
        4. Within-Family Pruning: Select top K features from winning families.
        """
        logger.info("Starting Feature Selection...")
        
        # 1. Categorize
        all_cols = [c for c in df.columns if c not in ['timestamp', 'item_id', target_col]]
        categorized = self.registry.categorize_features(all_cols)
        
        # 2. Baseline (Price Family)
        price_features = categorized[FeatureFamily.PRICE.value]
        logger.info(f"Training Baseline with {len(price_features)} Price features...")
        baseline_score = self._train_evaluate(df, price_features, target_col)
        logger.info(f"Baseline RMSE: {baseline_score:.6f}")
        
        # Always keep Price features (pruned later)
        winning_families = [FeatureFamily.PRICE.value]
        
        # 3. Family Lift
        for family, features in categorized.items():
            if family == FeatureFamily.PRICE.value or not features:
                continue
                
            logger.info(f"Testing Family: {family} ({len(features)} features)...")
            
            # Combine Price + Current Family
            candidate_features = price_features + features
            score = self._train_evaluate(df, candidate_features, target_col)
            
            lift = baseline_score - score
            logger.info(f"Family {family} Score: {score:.6f}, Lift: {lift:.6f}")
            
            if lift > 0:
                logger.info(f"-> Family {family} SELECTED (Positive Lift)")
                winning_families.append(family)
            else:
                logger.info(f"-> Family {family} REJECTED (No Lift)")
        
        # 4. Within-Family Pruning
        final_selected = {}
        
        for family in winning_families:
            features = categorized[family]
            if not features:
                continue
                
            logger.info(f"Pruning Family: {family}...")
            importance_df = self._get_feature_importance(df, features, target_col)
            
            # Select Top K
            top_features = importance_df.head(top_k_per_family)['feature'].tolist()
            final_selected[family] = top_features
            logger.info(f"Selected {len(top_features)} features for {family}: {top_features}")
            
        # Update Registry
        self.registry.selected_features = final_selected
        logger.info("Feature Selection Complete.")
