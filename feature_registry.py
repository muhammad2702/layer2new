from enum import Enum
from typing import Dict, List, Optional, Any
import re
import json
import os
import logging

logger = logging.getLogger(__name__)

class FeatureFamily(str, Enum):
    PRICE = "price"
    LOB = "lob"  # Limit Order Book / OFI
    DERIVATIVES = "derivatives"
    CROSS_ASSET = "cross_asset"
    SENTIMENT = "sentiment"
    CALENDAR = "calendar"
    SLOW_MACRO = "slow_macro"
    UNKNOWN = "unknown"

class FeatureRegistry:
    """
    Manages feature definitions, categorization, and persistence of selected features.
    """
    
    def __init__(self):
        self.selected_features: Dict[str, List[str]] = {family.value: [] for family in FeatureFamily}
        
        # Regex patterns for auto-categorization
        self.patterns = [
            (FeatureFamily.PRICE, r"^(open|high|low|close|volume|vwap|log_return|volatility|return|price).*"),
            (FeatureFamily.LOB, r"^(bid|ask|spread|depth|ofi|imbalance).*"),
            (FeatureFamily.DERIVATIVES, r"^(funding|open_interest|oi|liquidations|predicted_funding).*"),
            (FeatureFamily.SENTIMENT, r"^(sentiment|buzz|tweet).*"),
            (FeatureFamily.CALENDAR, r"^(hour|day|month|weekend|holiday).*"),
            (FeatureFamily.SLOW_MACRO, r"^(etf|flow|inflation|cpi|fed).*"),
            # Cross-asset usually has a suffix like _ETH, _SPX, but we need to be careful not to match _BTC if BTC is target
            # We'll handle cross-asset by checking for known asset suffixes in the column name if it doesn't match others
            (FeatureFamily.CROSS_ASSET, r".*_(ETH|SOL|BNB|SPX|NDX|GOLD|DXY|USDT).*"),
        ]

    def get_family(self, column_name: str) -> FeatureFamily:
        """
        Determine the family of a feature based on its name.
        """
        # Lowercase for matching
        col_lower = column_name.lower()
        
        # Check explicit patterns
        for family, pattern in self.patterns:
            if re.match(pattern, col_lower):
                return family
        
        # Fallback for cross-asset if it looks like a merged covariate (e.g. close_GOLD)
        if "_" in column_name and not column_name.startswith("holidays_"):
            # This is a heuristic: if it has an underscore and wasn't caught by price/lob, it might be cross asset
            # But let's be safe and default to UNKNOWN or check specific suffixes if needed.
            # For now, let's assume if it has a suffix of another asset, it's cross asset.
            pass

        return FeatureFamily.UNKNOWN

    def categorize_features(self, columns: List[str]) -> Dict[str, List[str]]:
        """
        Categorize a list of column names into families.
        """
        categorized = {family.value: [] for family in FeatureFamily}
        
        for col in columns:
            # Skip core identifiers
            if col in ["timestamp", "item_id", "target"]:
                continue
                
            family = self.get_family(col)
            categorized[family.value].append(col)
            
        return categorized

    def save(self, path: str):
        """Save selected features to JSON."""
        with open(path, 'w') as f:
            json.dump(self.selected_features, f, indent=4)
        logger.info(f"Feature registry saved to {path}")

    def load(self, path: str):
        """Load selected features from JSON."""
        if not os.path.exists(path):
            logger.warning(f"Feature registry file not found: {path}")
            return
            
        with open(path, 'r') as f:
            self.selected_features = json.load(f)
        logger.info(f"Feature registry loaded from {path}")

    def get_selected_columns(self) -> List[str]:
        """Get a flat list of all selected columns across all families."""
        all_cols = []
        for cols in self.selected_features.values():
            all_cols.extend(cols)
        return all_cols
