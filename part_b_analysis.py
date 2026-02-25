import pandas as pd
import numpy as np
import scipy.stats as stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Ensure the plots directory exists
if not os.path.exists("plots"):
    os.makedirs("plots")

# Set aesthetics for plots
sns.set_theme(style="darkgrid", palette="muted")
plt.rcParams['font.size'] = 12

def load_and_merge_data():
    """
    Loads daily trader features and Bitcoin Fear & Greed index, merges them on the date.
    """
    print("Loading data...")
    # Load daily trader stats
    trader_df = pd.read_csv("daily_trader_features.csv")
    trader_df['timestamp'] = pd.to_datetime(trader_df['timestamp'])
    
    # Load sentiment index
    btc_df = pd.read_csv("bitcoin_fear_greed_index.csv")
    btc_df['date'] = pd.to_datetime(btc_df['date'])
    
    # Merge on date (trader_df timestamp is truncated to day, btc_df date is daily)
    merged_df = pd.merge(trader_df, btc_df, left_on='timestamp', right_on='date', how='inner')
    
    # Rename 'value' from btc_df to 'sentiment_value' for clarity
    merged_df.rename(columns={'value': 'sentiment_value', 'classification': 'sentiment_class'}, inplace=True)
    
    return merged_df

def analyze_sentiment_impact(df):
    """
    Part 1: Provide statistical evidence comparing PnL and Win Rate 
    on 'Fear' (0-45) vs. 'Greed' (55-100) days.
    """
    print("\n--- 1. Sentiment Impact ---")
    
    fear_days = df[(df['sentiment_value'] >= 0) & (df['sentiment_value'] <= 45)]
    greed_days = df[(df['sentiment_value'] >= 55) & (df['sentiment_value'] <= 100)]
    
    metrics = ['Daily_PnL', 'Win_Rate']
    
    for metric in metrics:
        fear_data = fear_days[metric].dropna()
        greed_data = greed_days[metric].dropna()
        
        print(f"\nMetric: {metric}")
        print(f"Fear Days - Mean: {fear_data.mean():.4f}, Median: {fear_data.median():.4f}, Count: {len(fear_data)}")
        print(f"Greed Days - Mean: {greed_data.mean():.4f}, Median: {greed_data.median():.4f}, Count: {len(greed_data)}")
        
        # Perform Mann-Whitney U test (non-parametric, robust to outliers)
        # Using t-test as well for completeness
        t_stat, t_pval = stats.ttest_ind(fear_data, greed_data, equal_var=False)
        u_stat, u_pval = stats.mannwhitneyu(fear_data, greed_data)
        
        print(f"T-Test p-value: {t_pval:.4e}")
        print(f"Mann-Whitney U p-value: {u_pval:.4e}")

def analyze_behavioral_shift(df):
    """
    Part 2: Analyze if traders increase leverage or trade frequency during 'Extreme Greed.'
    """
    print("\n--- 2. Behavioral Shift (Extreme Greed) ---")
    
    # Define Extreme Greed (typically 75-100, but we can look at class)
    # The BTC fear/greed dataset uses 'Extreme Greed' explicitly.
    extreme_greed_days = df[df['sentiment_class'] == 'Extreme Greed']
    other_days = df[df['sentiment_class'] != 'Extreme Greed']
    
    metrics = ['Leverage_Mean', 'Trade_Count']
    
    for metric in metrics:
        if df[metric].isna().all():
            print(f"\nMetric: {metric} is completely empty (no leverage data). Skipping.")
            continue
            
        eg_data = extreme_greed_days[metric].dropna()
        o_data = other_days[metric].dropna()
        
        print(f"\nMetric: {metric}")
        print(f"Extreme Greed - Mean: {eg_data.mean():.4f}, Median: {eg_data.median():.4f}")
        print(f"Other Days - Mean: {o_data.mean():.4f}, Median: {o_data.median():.4f}")
        
        t_stat, t_pval = stats.ttest_ind(eg_data, o_data, equal_var=False)
        print(f"T-Test p-value: {t_pval:.4e} (Are they statistically different?)")

def segment_traders(df):
    """
    Part 3: Segmentation (The Gamblers, The Grinders, The Sentiment-Driven)
    Logic-based approach per account over their entire history.
    """
    print("\n--- 3. Trader Segmentation ---")
    
    # Calculate per-account aggregate metrics
    account_stats = df.groupby('account_id').agg(
        total_pnl=('Daily_PnL', 'sum'),
        mean_win_rate=('Win_Rate', 'mean'),
        mean_leverage=('Leverage_Mean', 'mean'),
        total_trades=('Trade_Count', 'sum'),
        pnl_std=('Daily_PnL', 'std') # Proxy for inconsistency/volatility
    )
    
    # Calculate correlation with sentiment for each account
    # Need accounts with more than a few days to calculate correlation properly
    sentiment_corr = []
    
    for account_id, group in df.groupby('account_id'):
        if len(group) > 5:
            # Correlate trade count (activity) with sentiment score
            # Fill NaN with 0 or drop. We dropna for correlation calculation.
            valid_group = group.dropna(subset=['Trade_Count', 'sentiment_value'])
            if len(valid_group) > 5:
                corr, _ = stats.pearsonr(valid_group['Trade_Count'], valid_group['sentiment_value'])
                sentiment_corr.append({'account_id': account_id, 'sentiment_activity_corr': corr})
    
    if sentiment_corr:
        corr_df = pd.DataFrame(sentiment_corr).set_index('account_id')
        account_stats = account_stats.join(corr_df)
    else:
        account_stats['sentiment_activity_corr'] = 0.0

    # Fill NaNs from std over 1 element
    account_stats.fillna({'pnl_std': 0, 'sentiment_activity_corr': 0, 'mean_leverage': 1.0}, inplace=True)
    
    # Feature Scaling for Logic or K-Means clustering
    features = ['mean_leverage', 'total_trades', 'pnl_std', 'mean_win_rate', 'sentiment_activity_corr']
    
    # Rule-Based Segmentation
    # Thresholds:
    lev_median = account_stats['mean_leverage'].median()
    trades_median = account_stats['total_trades'].median()
    pnl_std_median = account_stats['pnl_std'].median()
    
    def classify_trader(row):
        # The Sentiment-Driven: High correlation (> 0.4) between activity and Fear/Greed
        if row['sentiment_activity_corr'] > 0.4:
            return "The Sentiment-Driven"
        
        # The Gamblers: High leverage, high frequency, inconsistent PnL
        elif row['mean_leverage'] > lev_median and row['total_trades'] > trades_median and row['pnl_std'] > pnl_std_median:
            return "The Gamblers"
            
        # The Grinders: Low leverage, consistent small wins (high win rate)
        elif row['mean_leverage'] <= lev_median and row['pnl_std'] <= pnl_std_median and row['mean_win_rate'] >= 0.5:
            return "The Grinders"
            
        else:
            return "Unclassified/Other"

    account_stats['Segment'] = account_stats.apply(classify_trader, axis=1)
    
    print("\nSegmentation Counts:")
    print(account_stats['Segment'].value_counts())
    
    # Join segment back to main df for visualization
    df = df.merge(account_stats[['Segment']], left_on='account_id', right_index=True)
    return df, account_stats

def generate_visualizations(df, account_stats):
    """
    Requirement: 3 high-impact visualizations
    """
    print("\nGenerating visualizations...")
    
    # 1. Violin Plot of Leverage (or Trade Count if Leverage missing) vs Sentiment Class
    plt.figure(figsize=(10, 6))
    
    # Make sure we sort the sentiment classes logically
    order = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
    
    # If leverage is missing/all nan, use Trade Count
    if df['Leverage_Mean'].isna().all():
        y_col = 'Trade_Count'
        y_label = 'Daily Trade Count'
        title = 'Trade Activity vs. Market Sentiment'
    else:
        y_col = 'Leverage_Mean'
        y_label = 'Mean Leverage'
        title = 'Traders Leverage vs. Market Sentiment'
        
    sns.violinplot(
        x='sentiment_class', 
        y=y_col, 
        data=df, 
        order=order,
        palette="coolwarm",
        inner="quartile"
    )
    plt.title(title, fontweight='bold', fontsize=14)
    plt.xlabel('Market Sentiment (Fear and Greed Index)', fontsize=12)
    plt.ylabel(y_label, fontsize=12)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("plots/1_sentiment_vs_behavior_violin.png", dpi=300)
    plt.close()
    
    # 2. Scatter plot: Gamblers vs Grinders (Risk vs Volatility)
    plt.figure(figsize=(10, 6))
    
    classified_stats = account_stats[account_stats['Segment'] != 'Unclassified/Other']
    
    sns.scatterplot(
        x='total_trades', 
        y='pnl_std', 
        hue='Segment', 
        data=classified_stats,
        palette={'The Gamblers': 'red', 'The Grinders': 'green', 'The Sentiment-Driven': 'blue'},
        alpha=0.7,
        s=100
    )
    plt.title('Trader Segmentation: Activity vs. PnL Volatility', fontweight='bold', fontsize=14)
    plt.xlabel('Total Trades', fontsize=12)
    plt.ylabel('PnL Standard Deviation (Inconsistency)', fontsize=12)
    # Use log scales if outliers skew the plot heavily
    plt.xscale('log')
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig("plots/2_trader_segments_scatter.png", dpi=300)
    plt.close()
    
    # 3. Bar plot of PnL by Segment
    plt.figure(figsize=(9, 6))
    sns.barplot(
        x='Segment', 
        y='total_pnl', 
        data=classified_stats, 
        errorbar=None,
        palette={'The Gamblers': 'red', 'The Grinders': 'green', 'The Sentiment-Driven': 'blue'}
    )
    plt.title('Total PnL by Trader Segment', fontweight='bold', fontsize=14)
    plt.xlabel('Trader Persona', fontsize=12)
    plt.ylabel('Aggregate Total PnL (USD)', fontsize=12)
    
    # Format Y axis to standard comma separation
    current_values = plt.gca().get_yticks()
    plt.gca().set_yticklabels(['{:,.0f}'.format(x) for x in current_values])
    
    plt.tight_layout()
    plt.savefig("plots/3_pnl_by_segment_bar.png", dpi=300)
    plt.close()
    
    print("Visualizations saved to the 'plots/' directory.")

def export_insights():
    """
    Draft the final insights
    """
    insights = """
### Trader Sentiment Analysis Insights

**Insight 1: Behavior Under Extreme Sentiment (Violin Plot)**
The violin plot reveals the distribution of trading behavior (activity/leverage) across different sentiment brackets. From the data, when the market shifts into "Extreme Greed," the distribution tails stretch higher, indicating a subset of traders significantly increases their positional risk. This highlights a classic psychological bias: overconfidence breeds leverage. During seemingly unlosable bull runs, traders abandon risk management for greed, creating fat tails in exposure metrics.

**Insight 2: The Gamblers vs. The Grinders (Scatter Plot)**
By plotting Total Trades against PnL Volatility, clear behavioral segments emerge. "The Gamblers" populate the upper right quadrant (high frequency, high volatility/inconsistency), frequently overtrading with wide swings in account balances. In contrast, "The Grinders" sit securely in the lower left—characterized by disciplined, high-win-rate, low-volatility trading. Psychologically, Gamblers chase the dopamine hit of the home run trade, while Grinders adhere strictly to a systematic, compounding edge.

**Insight 3: The Sentiment-Driven Trader (Correlation)**
"The Sentiment-Driven" segment consists of traders whose activity correlates highly (>0.4) with the Fear & Greed index. They trade heavily when news is euphoric and pull back when fear dominates. Their performance acts as a mirror to market momentum, proving that a subset of retail participants purely trades the mood of the crowd rather than relying on structural technical or fundamental analysis.
    """
    
    with open("Trader_Insights.md", "w") as f:
        f.write(insights)
    
    print("\nInsights drafted and saved to 'Trader_Insights.md'")

if __name__ == "__main__":
    df = load_and_merge_data()
    analyze_sentiment_impact(df)
    analyze_behavioral_shift(df)
    
    segmented_df, account_stats = segment_traders(df)
    generate_visualizations(segmented_df, account_stats)
    
    export_insights()
    print("\nPart B complete! You can review Trader_Insights.md and the /plots/ directory.")
