"""
Script to check for missing timestamps in merged crypto/commodities data.
Checks the merged CSV file created by train_l1.py containing BTC, ETH, and XAUUSD data.
"""

import os
import pandas as pd
from datetime import timedelta
import glob


# Configuration
CSV_FILE_PATH = "../artifacts/merged_data.csv"
INTERVAL_MINUTES = 15


def load_merged_data(csv_path):
    """Load the merged CSV file."""
    if not os.path.exists(csv_path):
        print(f"ERROR: CSV file not found: {csv_path}")
        print("Make sure you've run train_l1.py first to generate the merged data file.")
        return None
    
    try:
        df = pd.read_csv(csv_path)
        print(f"Loaded merged CSV file: {os.path.basename(csv_path)} ({len(df)} rows)")
        print(f"Columns: {list(df.columns)}")
        return df
    except Exception as e:
        print(f"ERROR loading {os.path.basename(csv_path)}: {e}")
        return None


def analyze_data_coverage(df):
    """Analyze data coverage for each dataset in the merged data."""
    print(f"\nData Coverage Analysis:")
    print("=" * 60)
    
    # Identify columns for each dataset
    btc_cols = [col for col in df.columns if not ('_ETH-USDT' in col or '_fmp' in col) and col != 'timestamp']
    eth_cols = [col for col in df.columns if '_ETH-USDT' in col]
    gold_cols = [col for col in df.columns if '_fmp' in col]
    
    print(f"BTC columns ({len(btc_cols)}): {btc_cols}")
    print(f"ETH columns ({len(eth_cols)}): {eth_cols}")
    print(f"Gold columns ({len(gold_cols)}): {gold_cols}")
    
    # Check data availability for each dataset
    if btc_cols:
        btc_non_null = df[btc_cols[0]].notna().sum()  # Use first BTC column as proxy
        print(f"\nBTC data availability: {btc_non_null}/{len(df)} ({btc_non_null/len(df)*100:.1f}%)")
    
    if eth_cols:
        eth_non_null = df[eth_cols[0]].notna().sum()  # Use first ETH column as proxy
        print(f"ETH data availability: {eth_non_null}/{len(df)} ({eth_non_null/len(df)*100:.1f}%)")
    
    if gold_cols:
        gold_non_null = df[gold_cols[0]].notna().sum()  # Use first Gold column as proxy
        print(f"Gold data availability: {gold_non_null}/{len(df)} ({gold_non_null/len(df)*100:.1f}%)")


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
    
    print(f"\nMerged Data Summary:")
    print(f"  Total records: {len(df)}")
    print(f"  Total columns: {len(df.columns)}")
    print(f"  Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"  Expected interval: {interval_minutes} minutes")
    
    # Analyze data coverage for each dataset
    analyze_data_coverage(df)
    
    # Calculate time differences between consecutive timestamps
    df['time_diff'] = df['timestamp'].diff()
    
    # Expected time difference
    expected_diff = timedelta(minutes=interval_minutes)
    
    # Find gaps (where time difference is greater than expected)
    gaps = df[df['time_diff'] > expected_diff].copy()
    
    if gaps.empty:
        print(f"\nNo missing timestamps found. All {interval_minutes}-minute intervals are present.")
        return
    
    print(f"\nFound {len(gaps)} timestamp gaps:")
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
        if missing_intervals > 0 and missing_intervals <= 10:
            print(f"  Missing timestamps:")
            missing_ts = prev_timestamp
            for i in range(missing_intervals):
                missing_ts += expected_diff
                print(f"    - {missing_ts}")
        elif missing_intervals > 10:
            print(f"  Missing timestamps (first 5):")
            missing_ts = prev_timestamp
            for i in range(5):
                missing_ts += expected_diff
                print(f"    - {missing_ts}")
            print(f"    ... and {missing_intervals - 5} more")
    
    print("\n" + "=" * 80)
    print(f"\nTimestamp Gap Summary:")
    print(f"  Total gaps: {len(gaps)}")
    print(f"  Total missing {interval_minutes}m intervals: {total_missing}")
    print(f"  Timestamp completeness: {len(df) / (len(df) + total_missing) * 100:.2f}%")
    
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
    """Main function to run the timestamp check."""
    print("=" * 80)
    print("Checking Missing Timestamps in Merged Data")
    print("=" * 80)
    print(f"CSV File: {CSV_FILE_PATH}")
    print("=" * 80)
    
    # Load merged CSV data
    print("\nLoading merged data...")
    df = load_merged_data(CSV_FILE_PATH)
    
    if df is not None and not df.empty:
        # Check for missing timestamps
        check_missing_timestamps(df, INTERVAL_MINUTES)
    else:
        print("ERROR: Failed to load merged data")
        print("\nTo generate the merged data file:")
        print("1. Run: cd ../multi_layer_stacking")
        print("2. Run: uv run train_l1.py")
        print("3. Then run this script again")


if __name__ == "__main__":
    main()
