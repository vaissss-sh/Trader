import pandas as pd
import numpy as np

def audit_dataset(df, name):
    """
    Data Audit: Prints shape, data types, null values, and duplicate counts.
    """
    print(f"--- Data Audit: {name} ---")
    print(f"Shape: {df.shape}")
    print("\nData Types:")
    print(df.dtypes)
    print("\nNull Values:")
    print(df.isnull().sum())
    print(f"\nDuplicate Counts: {df.duplicated().sum()}")
    print("-" * 30 + "\n")

def process_data(bitcoin_path, trader_path):
    print("Loading datasets...")
    df_btc = pd.read_csv(bitcoin_path)
    df_trader = pd.read_csv(trader_path)
    
    # 2. Data Audit
    audit_dataset(df_btc, "Bitcoin Fear & Greed Index")
    audit_dataset(df_trader, "Historical Trader Data")
    
    # 3. Alignment
    print("Aligning timestamps...")
    # The BTC data has a 'date' column in YYYY-MM-DD format
    df_btc['date'] = pd.to_datetime(df_btc['date'])
    
    # The trader data has a 'Timestamp IST' column
    df_trader['timestamp'] = pd.to_datetime(df_trader['Timestamp IST'], format='%d-%m-%Y %H:%M', errors='coerce')
    
    # 4. Feature Engineering
    # COMMENT: Why align at the Daily Level?
    # The Bitcoin Fear & Greed index is a macroeconomic sentiment metric provided on a daily basis. 
    # To join high-frequency intra-day trading data with this sentiment without introducing data leakage 
    # or forward/backward-looking bias, we must aggregate the trader actions up to the lowest 
    # common granularity (which is daily).
    
    print("Engineering features at the daily level per account...")
    
    # Pre-calculate win status (binary)
    # Assuming positive PnL denotes a winning trade.
    df_trader['is_win'] = (df_trader['Closed PnL'] > 0).astype(int)
    
    # Segregate Buy and Sell volumes for Long_Short_Ratio calculation
    # Vectorized `np.where` is highly efficient for this.
    # Using 'Size USD' as the volume scalar
    df_trader['buy_volume'] = np.where(df_trader['Side'].str.upper() == 'BUY', df_trader['Size USD'], 0)
    df_trader['sell_volume'] = np.where(df_trader['Side'].str.upper() == 'SELL', df_trader['Size USD'], 0)
    
    # Check if a leverage column exists; if not, we use a placeholder of NaN to satisfy the calculation schema.
    has_leverage = 'Leverage' in df_trader.columns
    if has_leverage:
        leverage_col = 'Leverage'
    else:
        df_trader['leverage_placeholder'] = np.nan
        leverage_col = 'leverage_placeholder'
        
    # Use efficient grouping and vectorization via pandas `groupby` and `agg` on the daily frequency
    daily_trader_stats = df_trader.groupby([
        'Account', 
        pd.Grouper(key='timestamp', freq='D')
    ]).agg(
        Daily_PnL=('Closed PnL', 'sum'),
        Win_Rate=('is_win', 'mean'), # binary win rate (winning trades / total trades)
        Avg_Trade_Size=('Size USD', 'mean'),
        Leverage_Mean=(leverage_col, 'mean'),
        Trade_Count=('Account', 'count'),
        buy_vol_sum=('buy_volume', 'sum'),
        sell_vol_sum=('sell_volume', 'sum')
    ).reset_index()
    
    # Rename Account column back to a standardized account_id
    daily_trader_stats.rename(columns={'Account': 'account_id'}, inplace=True)
    
    # Calculate Long/Short Ratio. Added a small epsilon to avoid Division by Zero errors on sell_vol_sum = 0
    epsilon = 1e-9
    daily_trader_stats['Long_Short_Ratio'] = daily_trader_stats['buy_vol_sum'] / (daily_trader_stats['sell_vol_sum'] + epsilon)
    
    # Keeping buy_vol_sum and sell_vol_sum for advanced visualizations
    
    # COMMENT: Handling 'Days with No Trades'
    # Performing the inner groupby naturally skips days where an account made absolutely no trades. 
    # If we were to reindex the dataframe to include all missing days and forward-fill values, 
    # we would introduce significant bias by artificially inflating trade sizes, leveraging, and PnL.
    # To truly avoid bias, days with no trades should either genuinely be missing (handled as gaps 
    # in time series downstream inference) or we can explicitly fill PnL=0 and Trade_Count=0 
    # while leaving categorical/average columns (like Avg_Trade_Size, Leverage_Mean) as NaN.
    # Here we retain the sparse representation (only trading days).
    
    print("Feature engineering complete. Sample of daily aggregated data:")
    print(daily_trader_stats.head())
    
    return daily_trader_stats

if __name__ == "__main__":
    # Updated paths considering the datasets are just directly within the folder.
    BTC_DATA_PATH = "bitcoin_fear_greed_index.csv" 
    TRADER_DATA_PATH = "historical_data.csv"
    
    try:
        processed_data = process_data(BTC_DATA_PATH, TRADER_DATA_PATH)
        processed_data.to_csv("daily_trader_features.csv", index=False)
        print("\nSuccessfully saved processed features to 'daily_trader_features.csv'")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please check the dataset paths.")
    except KeyError as e:
        print(f"Error: Missing expected column {e} in the dataset.")
        print("Please adjust the column names in the script to match your CSV headers.")
