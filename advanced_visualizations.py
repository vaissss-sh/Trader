import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import os

sns.set_theme(style="whitegrid")

if not os.path.exists("plots"):
    os.makedirs("plots")

def load_data():
    trader_df = pd.read_csv("daily_trader_features.csv")
    trader_df['timestamp'] = pd.to_datetime(trader_df['timestamp'])
    
    btc_df = pd.read_csv("bitcoin_fear_greed_index.csv")
    btc_df['date'] = pd.to_datetime(btc_df['date'])
    
    merged_df = pd.merge(trader_df, btc_df, left_on='timestamp', right_on='date', how='inner')
    merged_df.rename(columns={'value': 'sentiment_value', 'classification': 'sentiment_class'}, inplace=True)
    
    # Leverage safety fill
    merged_df['Leverage_Mean'] = merged_df['Leverage_Mean'].fillna(1.0)
    
    return merged_df

def plot_1_sentiment_pnl(df):
    """
    1. The "Sentiment Impact" Violin Plot
    X-axis: Sentiment Categories
    Y-axis: Daily PnL
    Includes a horizontal line at PnL=0 and a Point Plot for mean PnL.
    """
    plt.figure(figsize=(10, 6))
    order = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
    
    # Filter out extreme outliers purely for better visualization of the violin bodies
    # Or just use the original
    plot_df = df.copy()
    
    sns.violinplot(
        x='sentiment_class', 
        y='Daily_PnL', 
        data=plot_df, 
        order=order,
        color="skyblue",
        inner=None, 
        alpha=0.6
    )
    
    # Overlay swarmplot or pointplot for mean
    sns.pointplot(
        x='sentiment_class', 
        y='Daily_PnL', 
        data=plot_df, 
        order=order,
        estimator=np.mean, 
        color="red", 
        markers="D", 
        linestyles="--",
        label="Mean PnL"
    )
    
    plt.axhline(0, color='black', linestyle='-', linewidth=1.5, zorder=0)
    plt.title("Figure 1: Daily PnL Distribution Across Sentiment Categories", fontweight='bold')
    plt.xlabel("Sentiment Classification")
    plt.ylabel("Daily PnL (USD)")
    # Since PnL has massive outliers, optionally limit y-axis using quantiles to see the box/violin structure
    pnl_95 = plot_df['Daily_PnL'].quantile(0.95)
    pnl_05 = plot_df['Daily_PnL'].quantile(0.05)
    margin = (pnl_95 - pnl_05) * 0.5
    plt.ylim(pnl_05 - margin, pnl_95 + margin)
    
    plt.tight_layout()
    plt.savefig("plots/plot_1_sentiment_pnl.png", dpi=300)
    plt.close()

def plot_2_behavioral_corr(df):
    """
    2. The "Behavioral Correlation" Plot
    Scatter Plot with Regression Line
    X-axis: Fear & Greed Index Score (0-100)
    Y-axis: Average Leverage
    Color: Win Rate
    """
    plt.figure(figsize=(10, 6))
    
    # We use a standard scatter plot colored by win_rate and overlay a regplot
    scatter = plt.scatter(
        x=df['sentiment_value'],
        y=df['Leverage_Mean'],
        c=df['Win_Rate'],
        cmap='RdYlGn',
        alpha=0.7,
        edgecolor='k'
    )
    
    sns.regplot(
        x='sentiment_value', 
        y='Leverage_Mean', 
        data=df, 
        scatter=False, 
        color='blue', 
        line_kws={"linestyle": "--"}
    )
    
    plt.colorbar(scatter, label="Win Rate")
    plt.title("Figure 2: Sentiment Score vs. Average Leverage Use (Colored by Win Rate)", fontweight='bold')
    plt.xlabel("Fear & Greed Index (0-100)")
    plt.ylabel("Average Leverage")
    plt.tight_layout()
    plt.savefig("plots/plot_2_behavioral_correlation.png", dpi=300)
    plt.close()

def plot_3_risk_reward_hexbin(df):
    """
    3. The "Risk vs. Reward" Hexbin Map
    X: Trade Frequency
    Y: Average Leverage
    Z: Mean PnL
    """
    plt.figure(figsize=(10, 6))
    
    # We want Z to be the mean Daily_PnL in each bin.
    # To handle negative values well in a colormap, a diverging map like 'coolwarm' is good.
    hb = plt.hexbin(
        x=df['Trade_Count'],
        y=df['Leverage_Mean'],
        C=df['Daily_PnL'],
        reduce_C_function=np.mean,
        gridsize=30,
        cmap='coolwarm',
        mincnt=1
    )
    
    cb = plt.colorbar(hb)
    cb.set_label('Mean Daily PnL (USD)')
    
    plt.title("Figure 3: Risk vs. Activity - Hexbin Density of Average PnL", fontweight='bold')
    plt.xlabel("Daily Trade Frequency")
    plt.ylabel("Average Leverage")
    
    # Often frequency has huge right tails, applying log scale to X axis helps reveal clusters
    if df['Trade_Count'].max() > 500:
        plt.xscale('log')
        plt.xlabel("Daily Trade Frequency (Log Scale)")
        
    plt.tight_layout()
    plt.savefig("plots/plot_3_risk_reward_hexbin.png", dpi=300)
    plt.close()

def plot_4_long_short_stacked(df):
    """
    4. The "Long/Short Bias" Stacked Bar
    X: Sentiment Buckets
    Y: Proportion of Long vs Short Volume
    """
    if 'buy_vol_sum' not in df.columns or 'sell_vol_sum' not in df.columns:
        print("buy_vol_sum or sell_vol_sum not found for stacked bar chart.")
        return
        
    plt.figure(figsize=(10, 6))
    order = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
    
    # Group by sentiment class and sum the buy/sell volumes across all traders
    grouped = df.groupby('sentiment_class')[['buy_vol_sum', 'sell_vol_sum']].sum().reindex(order)
    
    # Calculate proportions
    grouped['total_vol'] = grouped['buy_vol_sum'] + grouped['sell_vol_sum']
    grouped['long_prop'] = grouped['buy_vol_sum'] / grouped['total_vol']
    grouped['short_prop'] = grouped['sell_vol_sum'] / grouped['total_vol']
    
    # Plotting
    bottom = np.zeros(len(order))
    
    plt.bar(order, grouped['long_prop'], label='Long (Buy) Proportion', color='green', alpha=0.7)
    plt.bar(order, grouped['short_prop'], bottom=grouped['long_prop'], label='Short (Sell) Proportion', color='red', alpha=0.7)
    
    plt.axhline(0.5, color='black', linestyle='--', linewidth=1)
    
    plt.title("Figure 4: Market Bias (Long vs. Short Volume Proportion) by Sentiment Phase", fontweight='bold')
    plt.xlabel("Sentiment Classification")
    plt.ylabel("Proportion of Total Trade Volume")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig("plots/plot_4_long_short_stacked.png", dpi=300)
    plt.close()

def plot_5_rf_feature_importance(df):
    """
    5. The "Bonus" Predictive Feature Importance
    Train RF to predict next_day profitability
    Plot the Feature Importances
    """
    plt.figure(figsize=(10, 5))
    
    model_df = df.sort_values(by=['account_id', 'date']).copy()
    model_df['is_drawdown_day'] = (model_df['Daily_PnL'] < 0).astype(int)
    model_df['next_day_pnl'] = model_df.groupby('account_id')['Daily_PnL'].shift(-1)
    model_df['profitable_tomorrow'] = (model_df['next_day_pnl'] > 0).astype(int)
    model_df['Win_Rate'].fillna(0, inplace=True)
    
    features = ['sentiment_value', 'Leverage_Mean', 'is_drawdown_day', 'Trade_Count', 'Win_Rate']
    target = 'profitable_tomorrow'
    
    model_df = model_df.dropna(subset=[target] + features)
    
    if len(model_df) < 5:
        print("Not enough data to train RF for feature importance plot.")
        return
        
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    rf_model.fit(model_df[features], model_df[target])
    
    importances = pd.Series(rf_model.feature_importances_, index=features).sort_values(ascending=False)
    
    sns.barplot(x=importances.values, y=importances.index, palette='viridis')
    plt.title("Figure 5: Random Forest Feature Importance for Predicting Next-Day Profitability", fontweight='bold')
    plt.xlabel("Relative Importance Score")
    plt.ylabel("Predictive Features")
    plt.tight_layout()
    plt.savefig("plots/plot_5_rf_importance.png", dpi=300)
    plt.close()

if __name__ == "__main__":
    df = load_data()
    print("Generating Figure 1...")
    plot_1_sentiment_pnl(df)
    print("Generating Figure 2...")
    plot_2_behavioral_corr(df)
    print("Generating Figure 3...")
    plot_3_risk_reward_hexbin(df)
    print("Generating Figure 4...")
    plot_4_long_short_stacked(df)
    print("Generating Figure 5...")
    plot_5_rf_feature_importance(df)
    print("Successfully generated all 5 advanced plots in the 'plots' folder!")
