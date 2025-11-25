"""
Script to check for data quality issues in gold (XAUUSD) OHLCV data.
Checks for missing timestamps, data anomalies, and other quality issues.
"""

import os
import pandas as pd
import numpy as np
from datetime import timedelta
import glob


# Configuration
#DATA_PATH = "../../../commodities/XAUUSD/15min/spot/fmp"
DATA_PATH = "../../../crypto/ETH-USDT/spot/15m"
INTERVAL_MINUTES = 15


def load_all_data(data_path):
    """Load all parquet files from the specified path."""
    parquet_files = glob.glob(os.path.join(data_path, '*.parquet'))
    
    if not parquet_files:
        print(f"ERROR: No parquet files found in: {data_path}")
        return None
    
    print(f"Found {len(parquet_files)} parquet files")
    
    # Load and combine all parquet files
    dfs = []
    for file in sorted(parquet_files):
        try:
            df = pd.read_parquet(file)
            dfs.append(df)
            print(f"  Loaded: {os.path.basename(file)} ({len(df)} rows)")
        except Exception as e:
            print(f"  ERROR loading {os.path.basename(file)}: {e}")
    
    if not dfs:
        return None
    
    # Combine all dataframes
    combined_df = pd.concat(dfs, ignore_index=True)
    return combined_df


def check_data_quality(df):
    """Comprehensive data quality checks for OHLCV data."""
    print("\n" + "=" * 80)
    print("DATA QUALITY ANALYSIS")
    print("=" * 80)
    
    if df is None or df.empty:
        print("ERROR: No data to analyze")
        return
    
    # Basic data info
    print(f"\nBasic Data Information:")
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    print(f"  Data types:\n{df.dtypes}")
    
    # Check for required OHLCV columns
    required_cols = ['open', 'high', 'low', 'close', 'volume']
    available_cols = [col for col in required_cols if col in df.columns]
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    print(f"\n  Available OHLCV columns: {available_cols}")
    if missing_cols:
        print(f"  Missing OHLCV columns: {missing_cols}")
    
    # 1. NULL/NaN Values Check
    print(f"\n1. NULL/NaN Values:")
    print("-" * 40)
    null_counts = df.isnull().sum()
    total_rows = len(df)
    
    for col in df.columns:
        null_count = null_counts[col]
        null_pct = (null_count / total_rows) * 100
        if null_count > 0:
            print(f"  {col}: {null_count} ({null_pct:.2f}%)")
    
    if null_counts.sum() == 0:
        print("  No NULL values found ✓")
    
    # 2. Duplicate Records Check
    print(f"\n2. Duplicate Records:")
    print("-" * 40)
    if 'timestamp' in df.columns:
        duplicate_timestamps = df.duplicated(subset=['timestamp']).sum()
        print(f"  Duplicate timestamps: {duplicate_timestamps}")
    
    duplicate_rows = df.duplicated().sum()
    print(f"  Completely duplicate rows: {duplicate_rows}")
    
    # 3. OHLCV Logic Validation
    if all(col in df.columns for col in ['open', 'high', 'low', 'close']):
        print(f"\n3. OHLCV Logic Validation:")
        print("-" * 40)
        
        # High should be >= Open, Low, Close
        high_violations = ((df['high'] < df['open']) | 
                          (df['high'] < df['low']) | 
                          (df['high'] < df['close'])).sum()
        print(f"  High < (Open/Low/Close): {high_violations} violations")
        
        # Low should be <= Open, High, Close
        low_violations = ((df['low'] > df['open']) | 
                         (df['low'] > df['high']) | 
                         (df['low'] > df['close'])).sum()
        print(f"  Low > (Open/High/Close): {low_violations} violations")
        
        # Check for zero or negative prices
        zero_prices = ((df['open'] <= 0) | (df['high'] <= 0) | 
                      (df['low'] <= 0) | (df['close'] <= 0)).sum()
        print(f"  Zero or negative prices: {zero_prices} violations")
        
        # Check for identical OHLC (suspicious)
        identical_ohlc = ((df['open'] == df['high']) & 
                         (df['high'] == df['low']) & 
                         (df['low'] == df['close'])).sum()
        print(f"  Identical OHLC values: {identical_ohlc} records ({identical_ohlc/len(df)*100:.2f}%)")
    
    # 4. Volume Analysis
    if 'volume' in df.columns:
        print(f"\n4. Volume Analysis:")
        print("-" * 40)
        zero_volume = (df['volume'] == 0).sum()
        negative_volume = (df['volume'] < 0).sum()
        print(f"  Zero volume records: {zero_volume} ({zero_volume/len(df)*100:.2f}%)")
        print(f"  Negative volume records: {negative_volume}")
        
        if zero_volume < len(df):
            non_zero_volume = df[df['volume'] > 0]['volume']
            print(f"  Volume statistics (non-zero):")
            print(f"    Mean: {non_zero_volume.mean():.2f}")
            print(f"    Median: {non_zero_volume.median():.2f}")
            print(f"    Min: {non_zero_volume.min():.2f}")
            print(f"    Max: {non_zero_volume.max():.2f}")
    
    # 5. Price Movement Analysis
    if 'close' in df.columns:
        print(f"\n5. Price Movement Analysis:")
        print("-" * 40)
        
        # Calculate price changes
        df_sorted = df.sort_values('timestamp') if 'timestamp' in df.columns else df
        price_changes = df_sorted['close'].pct_change()
        
        # Extreme price movements (>10% in 15 minutes is suspicious for gold)
        extreme_moves = (abs(price_changes) > 0.10).sum()
        print(f"  Extreme price moves (>10%): {extreme_moves}")
        
        if extreme_moves > 0:
            extreme_mask = abs(price_changes) > 0.10
            extreme_indices = df_sorted[extreme_mask].index
            print(f"  Extreme move examples:")
            for idx in extreme_indices[:5]:  # Show first 5
                if idx > 0:
                    prev_price = df_sorted.loc[idx-1, 'close']
                    curr_price = df_sorted.loc[idx, 'close']
                    change_pct = ((curr_price - prev_price) / prev_price) * 100
                    timestamp = df_sorted.loc[idx, 'timestamp'] if 'timestamp' in df.columns else f"Row {idx}"
                    print(f"    {timestamp}: {prev_price:.2f} → {curr_price:.2f} ({change_pct:+.2f}%)")
        
        # Price statistics
        print(f"  Price statistics:")
        print(f"    Mean: ${df['close'].mean():.2f}")
        print(f"    Median: ${df['close'].median():.2f}")
        print(f"    Min: ${df['close'].min():.2f}")
        print(f"    Max: ${df['close'].max():.2f}")
        print(f"    Std Dev: ${df['close'].std():.2f}")
    
    # 6. Timestamp Analysis
    if 'timestamp' in df.columns:
        print(f"\n6. Timestamp Analysis:")
        print("-" * 40)
        
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df_sorted = df.sort_values('timestamp')
        
        # Check for future dates
        now = pd.Timestamp.now(tz='UTC')
        future_dates = (df_sorted['timestamp'] > now).sum()
        print(f"  Future timestamps: {future_dates}")
        
        # Check for very old dates (before 1970 is suspicious)
        very_old = (df_sorted['timestamp'] < pd.Timestamp('1970-01-01', tz='UTC')).sum()
        print(f"  Very old timestamps (pre-1970): {very_old}")
        
        # Weekend/Holiday trading (gold markets are typically closed weekends)
        weekend_trading = df_sorted[df_sorted['timestamp'].dt.dayofweek.isin([5, 6])].shape[0]
        print(f"  Weekend trading records: {weekend_trading} ({weekend_trading/len(df)*100:.2f}%)")
    
    # 7. Data Consistency Checks
    print(f"\n7. Data Consistency:")
    print("-" * 40)
    
    # Check for constant values (suspicious)
    for col in ['open', 'high', 'low', 'close']:
        if col in df.columns:
            unique_values = df[col].nunique()
            if unique_values == 1:
                print(f"  {col}: CONSTANT VALUE ({df[col].iloc[0]}) - SUSPICIOUS!")
            elif unique_values < 10:
                print(f"  {col}: Only {unique_values} unique values - potentially suspicious")
    
    # 8. File-by-File Analysis
    print(f"\n8. Per-File Analysis:")
    print("-" * 40)
    
    # This would require tracking which file each row came from
    # For now, we'll note this limitation
    print("  Note: Per-file analysis requires modification to load_all_data() function")
    print("  to track source files for each record.")


def check_missing_timestamps(df, interval_minutes=15):
    """Check for missing timestamps in the dataframe."""
    if df is None or df.empty:
        print("ERROR: No data to check")
        return
    
    # Ensure timestamp column exists
    if 'timestamp' not in df.columns:
        print("ERROR: 'timestamp' column not found in data")
        return
    
    # Convert timestamp to datetime if not already
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Sort by timestamp
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Remove duplicates
    original_count = len(df)
    df = df.drop_duplicates(subset=['timestamp'], keep='first')
    if len(df) < original_count:
        print(f"INFO: Removed {original_count - len(df)} duplicate timestamps")
    
    print(f"\nData Summary:")
    print(f"  Total records: {len(df)}")
    print(f"  Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"  Expected interval: {interval_minutes} minutes")
    
    # Calculate time differences between consecutive timestamps
    df['time_diff'] = df['timestamp'].diff()
    
    # Expected time difference
    expected_diff = timedelta(minutes=interval_minutes)
    
    # Find gaps (where time difference is greater than expected)
    gaps = df[df['time_diff'] > expected_diff].copy()
    
    if gaps.empty:
        print(f"\nNo missing timestamps found. All {interval_minutes}-minute intervals are present.")
        return
    
    print(f"\nFound {len(gaps)} gaps in the data:")
    print("=" * 80)
    
    total_missing = 0
    for idx, row in gaps.iterrows():
        prev_timestamp = df.loc[idx - 1, 'timestamp']
        current_timestamp = row['timestamp']
        gap_duration = row['time_diff']
        
        # Calculate how many intervals are missing
        missing_intervals = int(gap_duration.total_seconds() / 60 / interval_minutes) - 1
        total_missing += missing_intervals
        
        print(f"\nGap #{len(gaps) - len(gaps[gaps.index <= idx]) + 1}")
        print(f"  Last seen:     {prev_timestamp}")
        print(f"  Next seen:     {current_timestamp}")
        print(f"  Gap duration:  {gap_duration}")
        print(f"  Missing {interval_minutes}m intervals: {missing_intervals}")
        
        # Show first few missing timestamps
        if missing_intervals > 0:
            print(f"  Missing timestamps:")
            missing_ts = prev_timestamp
            for i in range(min(5, missing_intervals)):
                missing_ts += expected_diff
                print(f"    - {missing_ts}")
            if missing_intervals > 5:
                print(f"    ... and {missing_intervals - 5} more")
    
    print("\n" + "=" * 80)
    print(f"\nSummary:")
    print(f"  Total gaps: {len(gaps)}")
    print(f"  Total missing {interval_minutes}m intervals: {total_missing}")
    print(f"  Data completeness: {len(df) / (len(df) + total_missing) * 100:.2f}%")
    
    # Calculate expected vs actual records based on date range
    start_date = df['timestamp'].min()
    end_date = df['timestamp'].max()
    total_time = end_date - start_date
    expected_records = int(total_time.total_seconds() / 60 / interval_minutes) + 1
    
    print(f"\nAdditional Statistics:")
    print(f"  Expected records (based on date range): {expected_records}")
    print(f"  Actual records: {len(df)}")
    print(f"  Missing records: {expected_records - len(df)}")


def main():
    """Main function to run comprehensive data quality checks."""
    print("=" * 80)
    print("GOLD DATA QUALITY ANALYSIS")
    print("=" * 80)
    print(f"Path: {DATA_PATH}")
    print("=" * 80)
    
    # Check if path exists
    if not os.path.exists(DATA_PATH):
        print(f"\nERROR: Path does not exist: {DATA_PATH}")
        print("\nMake sure you are running this script from the correct directory.")
        print("The path should be relative to where you run the script.")
        return
    
    # Load all data
    print("\nLoading data...")
    df = load_all_data(DATA_PATH)
    
    if df is not None and not df.empty:
        # Run comprehensive data quality checks
        check_data_quality(df)
        
        # Check for missing timestamps
        print("\n" + "=" * 80)
        print("TIMESTAMP ANALYSIS")
        print("=" * 80)
        check_missing_timestamps(df, INTERVAL_MINUTES)
        
        # Summary
        print("\n" + "=" * 80)
        print("ANALYSIS COMPLETE")
        print("=" * 80)
        print("Review the results above for any data quality issues.")
        print("Pay special attention to:")
        print("- OHLCV logic violations")
        print("- Extreme price movements")
        print("- Missing or duplicate timestamps")
        print("- Constant values or suspicious patterns")
        
    else:
        print("ERROR: Failed to load data")


if __name__ == "__main__":
    main()
