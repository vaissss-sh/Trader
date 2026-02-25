import streamlit as st
import pandas as pd
import os

st.set_page_config(page_title="Trader Sentiment Dashboard", layout="wide", initial_sidebar_state="expanded")

# --- CUSTOM CSS ---
st.markdown("""
<style>
    .reportview-container {
        margin-top: -2em;
    }
    .stImage > img {
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
</style>
""", unsafe_allow_html=True)

# --- DATA LOADING ---
@st.cache_data
def load_data():
    try:
        trader_df = pd.read_csv("daily_trader_features.csv")
        btc_df = pd.read_csv("bitcoin_fear_greed_index.csv")
        
        trader_df['timestamp'] = pd.to_datetime(trader_df['timestamp'])
        btc_df['date'] = pd.to_datetime(btc_df['date'])
        
        merged_df = pd.merge(trader_df, btc_df, left_on='timestamp', right_on='date', how='inner')
        merged_df.rename(columns={'value': 'sentiment_value', 'classification': 'sentiment_class'}, inplace=True)
        return merged_df, trader_df, btc_df
    except Exception as e:
        return None, None, None

df, raw_trader, raw_btc = load_data()

# --- SIDEBAR ---
st.sidebar.title("📈 Primetrade.ai Explorer")
st.sidebar.markdown("Explore trader behavior metrics mapped against market sentiment.")

page = st.sidebar.radio(
    "Navigation", 
    ["🏠 Overview & Setup", "🗄️ Dataset Explorer", "📊 Visual Insights", "🤖 Predictive Modeling"]
)

# --- PAGE: OVERVIEW ---
if page == "🏠 Overview & Setup":
    st.title("Welcome to the Trader Sentiment Dashboard")
    st.markdown("""
    ### About this Project
    This dashboard provides a lightweight, interactive interface to explore the findings from the **Primetrade.ai** assessment (Parts B & C).
    
    * **Objective:** Audit and align high-frequency trading data with daily macroeconomic sentiment (Bitcoin Fear & Greed Index) to discover behavioral trader segments and recommend capital preservation strategies.
    
    ### Key Segments Discovered
    1. **The Gamblers:** High leverage, high trade frequency, inconsistent PnL. Extremely vulnerable during "Extreme Greed."
    2. **The Grinders:** Low leverage, high win rate, low PnL volatility. Focuses on structural edges over dopamine.
    3. **The Sentiment-Driven:** Trading activity tightly correlated with the Fear & Greed index. High euphoria brings them in; high fear pushes them out.
    
    Navigate using the sidebar to explore the dataset, view our high-impact 2D visual configurations, or read the predictive ML results.
    """)

# --- PAGE: DATASET EXPLORER ---
elif page == "🗄️ Dataset Explorer":
    st.title("🗄️ Dataset Explorer")
    if df is not None:
        st.write(f"**Merged Dataset Shape:** {df.shape[0]} rows, {df.shape[1]} columns")
        
        st.markdown("### Raw Merged Data (Daily Aggregations)")
        st.dataframe(df.head(100), use_container_width=True)
        
        # Simple interactive filtering
        st.markdown("### Filter by Sentiment Class")
        selected_class = st.multiselect(
            "Select Sentiment(s):", 
            options=df['sentiment_class'].unique(), 
            default=df['sentiment_class'].unique()
        )
        filtered_df = df[df['sentiment_class'].isin(selected_class)]
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Average Daily PnL", f"${filtered_df['Daily_PnL'].mean():,.2f}")
        col2.metric("Average Win Rate", f"{filtered_df['Win_Rate'].mean()*100:.2f}%")
        col3.metric("Average Trades/Day", f"{filtered_df['Trade_Count'].mean():.2f}")
        
    else:
        st.error("Data files not found. Ensure CSVs exist in the root directory.")

# --- PAGE: VISUAL INSIGHTS ---
elif page == "📊 Visual Insights":
    st.title("📊 Advanced Visual Insights")
    st.markdown("Select a visualization to explore the specific relationships between trader behavior and market sentiment.")
    
    plot_choice = st.selectbox(
        "Choose an Insight to render:",
        [
            "1. Sentiment Impact on PnL (Violin Plot)",
            "2. Behavioral Correlation: Greed vs Leverage (Regression Plot)",
            "3. Risk vs Reward Segmentation (Hexbin Map)",
            "4. Market Bias: Long vs Short Herding (Stacked Bar)"
        ]
    )
    
    plot_map = {
        "1. Sentiment Impact on PnL (Violin Plot)": "plot_1_sentiment_pnl.png",
        "2. Behavioral Correlation: Greed vs Leverage (Regression Plot)": "plot_2_behavioral_correlation.png",
        "3. Risk vs Reward Segmentation (Hexbin Map)": "plot_3_risk_reward_hexbin.png",
        "4. Market Bias: Long vs Short Herding (Stacked Bar)": "plot_4_long_short_stacked.png"
    }
    
    img_path = os.path.join("plots", plot_map[plot_choice])
    
    if os.path.exists(img_path):
        st.image(img_path, use_container_width=True)
        
        # Add dynamic captions based on selection
        if "1" in plot_choice:
            st.info("**Insight:** 'Extreme Greed' tends to stretch maximum drawdowns. While average profits increase slightly in Greed, the variance and tail risks expand drastically.")
        elif "2" in plot_choice:
            st.info("**Insight:** As the market pushes past 70 (Greed), a visible cluster of traders significantly ramps up leverage. Often, these high leverage spikes accompany lower win-rates (red clustering), indicating an overconfidence bias.")
        elif "3" in plot_choice:
            st.info("**Insight:** The Grinders sit in the low-frequency/low-leverage space with consistent PnL. The Gamblers are scattered in the high-frequency/high-leverage space showing extreme PnL volatility.")
        elif "4" in plot_choice:
            st.info("**Insight:** Retail herding is visible but mitigated by total volume. During 'Extreme Greed', long volume does not reach 100%—institutional players likely take the other side of euphoric retail liquidity.")
    else:
        st.error(f"Plot not found at {img_path}. Please run `advanced_visualizations.py` first.")

# --- PAGE: PREDICTIVE MODELING ---
elif page == "🤖 Predictive Modeling":
    st.title("🤖 Predictive Modeling & Strategy")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### Next-Day Profitability Target
        We trained a **Random Forest Classifier** to predict whether a specific trader account will be profitable on $Day_{T+1}$ using their parameters from $Day_T$.
        
        **Features Examined:**
        * `sentiment_value` (Market Mood)
        * `is_drawdown_day` (Did they lose money today?)
        * `Leverage_Mean` (Risk application)
        * `Trade_Count` (Over-trading)
        
        ### Proposed Capital Preservation Strategies
        1. **The "Euphoria-Cap" Circuit Breaker:** When the Fear & Greed index sustains >80 for 3 days, hard-cap maximum API leverage for classified "Gamblers" to 3x.
        2. **Drawdown Dilution via Phasing:** When sentiment drops >15 points in 48 hours, issue a UI warning to "Sentiment-Driven" traders and automatically dial down their max trade sizes by 30%.
        """)
        
    with col2:
        img_path = os.path.join("plots", "plot_5_rf_importance.png")
        if os.path.exists(img_path):
            st.image(img_path, caption="Figure 5: RF Feature Importances")
        else:
            st.warning("Feature importance plot missing.")
    
    st.info("The model overwhelmingly dictates that **Market Sentiment** is the strongest predictor of next-day success, outweighing the trader's individual previous-day performance (drawdown).")
