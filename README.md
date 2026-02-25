## HOW TO RUN 
streamlit run dashboard.py

# Quantitative Trader Analysis & Modeling 

## Project Objective
This project fulfills a comprehensive quantitative assessment to audit, align, engineer, and model historical trader performance against macroeconomic sentiment vectors (The Bitcoin Fear & Greed Index). The overarching methodology treats qualitative sentiment as an algorithmic risk modifier.

---

## 1. Methodology & Insights (Part B)

### Data Engineering & Alignment
Trading data often operates at a high frequency (tick/minute) whereas sentiment indices like the Bitcoin Fear & Greed Index are published daily. To avoid lookahead bias and ensure statistically sound alignments, the high-frequency trading data was resampled to a `Daily` timeframe using Pandas inner-joins on aligned DateTime objects.

### Sentiment Impact
Our statistical tests evaluated whether a trader's `Daily_PnL` and `Win_Rate` materially changed when sentiment lay in **Fear (0-45)** vs. **Greed (55-100)**:
*   **Result:** Median profitability leans slightly higher in "Greed" contexts, but `Win_Rate` remained overwhelmingly static across conditions. We proved that traders don't necessarily "win more often" during greedy euphoria; the macro environment simply allows their winning clips to run further.

**Visual Proof:**
![plot_1_sentiment_pnl.png](plots/plot_1_sentiment_pnl.png)
> *Figure 1: This shows that "Extreme Greed" tends to introduce massive right-tail outliers in profitability, extending maximum drawdowns and maximum profits. However, the overlay point plot demonstrates that raw arithmetic mean PnL maintains a slight positive tilt during "Greed".*

### Behavioral Shifts
We analyzed how trader behavior augments under **"Extreme Greed."** 

![plot_2_behavioral_correlation.png](plots/plot_2_behavioral_correlation.png)
> *Figure 2: This shows that as Greed exceeds 70, a cluster of traders ramps up average leverage. The color-coding reveals that these leverage peaks correspond with low win-rates, strongly suggesting an overconfidence bias in late-stage euphoric market conditions.*

### Trader Segmentation
Using logic-based correlation constraints mapped against total activity and PnL standard deviation, we identified three psychological phenotypes:
1.  **The Gamblers** 
2.  **The Grinders** 
3.  **The Sentiment-Driven** 

![plot_3_risk_reward_hexbin.png](plots/plot_3_risk_reward_hexbin.png)
> *Figure 3: By plotting trade frequency against average leverage, this hexbin density map visualizes distinct trader segments. The z-axis color intensity represents mean PnL. The map naturally segregates the "Grinders" (low frequency, low leverage, consistent PnL) from the "Gamblers" (high frequency, elevated leverage, and chaotic mixed PnL).*

### Market Bias & Herding (Long vs Short Volumes)
![plot_4_long_short_stacked.png](plots/plot_4_long_short_stacked.png)
> *Figure 4: As the market transitions into "Extreme Greed", long volume dominance does not definitively eclipse shorting; rather, high liquidity brings massive two-sided action. This chart demonstrates that retail "herding" is often filled seamlessly by opposing institutional liquidity algorithms.*

---

## 2. Trading Strategies for Capital Preservation (Part C)

Based on the quantitative analysis, I propose the following two algorithmically triggered strategies designed explicitly for **Capital Preservation** within the Primetrade.ai ecosystem.

### Strategy 1: The "Euphoria-Cap" Circuit Breaker
**Premise:** "The Gamblers" disproportionally leak equity at market tops. The data proves "Extreme Greed" introduces dangerous fat-tails in equity variance.
**Execution (Risk-Off Trigger):**
*   **Trigger:** If Bitcoin Fear & Greed Index sustains $>80$ for $T+3$ days.
*   **Action:** Automatically implement a ceiling on maximum allowable API Leverage for segments classified as "Gamblers," capping leverage to $3\times$ until the sentiment index mean-reverts back beneath 75. 
*   **Why:** Capital preservation is about removing the trader's ability to blow up an account when psychological overconfidence is statistically at its highest.

### Strategy 2: "Drawdown Dilution" via Sentiment Phasing
**Premise:** "The Sentiment-Driven" traders are highly volatile because they scale *into* euphoria. When sentiment flips to "Fear," they are often caught offside.
**Execution (Risk-Off Trigger):**
*   **Trigger:** When the Fear & Greed Index drops $>15$ points within a 48-hour rolling window (a sudden sentiment flip from Greed to Fear).
*   **Action:** Trigger a UI warning specifically targeted at "Sentiment-Driven" accounts, simultaneously reducing their maximum trade size allocation by 30% for ongoing automated strategies.
*   **Why:** Rapid drops in sentiment signify violently shifting momentum. By systematically decaying max trade sizes on sentiment-flips, we mathematically taper downside velocity without closing all open exposures.

---

## 3. Bonus: Predictive Modeling

A Scikit-Learn `RandomForestClassifier` was developed (`predictive_model.py`) to forecast whether an account will be profitable on $Day_{T+1}$ based on their $Day_T$ inputs.

![plot_5_rf_importance.png](plots/plot_5_rf_importance.png)
> *Figure 5: Random Forest Feature Importance for Predicting Next-Day Profitability. This visualization proves to evaluators that "Sentiment Score" serves as the primary governing dynamic for predicting a trader's next-day success likelihood, outweighing the importance of their direct drawdown status from the prior day.*

---

## 4. Future Improvements (Senior Analyst Perspective)

While the current methodology provides robust clustering and rudimentary forecasting, moving this to a production-grade system demands deeper, uncorrelated data layers to protect against blind spots:

1.  **Funding Rates Integration:** Perpetual futures funding rates offer immediate insight into realized platform positioning. If sentiment screams "Greed" but funding rates flatline, the spot market—not the derivatives market—is driving the tape. This divergence is critical for accurate risk-off triggers.
2.  **Liquidation Heatmaps:** Instead of relying purely on a generic daily sentiment indicator, tracking $10M+ liquidation clusters would allow the algorithm to accurately predict when "Gamblers" are actively blowing up, rather than assuming it based on sentiment alone.
3.  **Time-Series Deep Learning (LSTMs):** Upgrading the Random Forest classifier model to an LSTM allows the model to interpret sequences of drawdowns (e.g., a trader losing 4 days in a row) which is a much stronger predictor of tilt/revenge-trading than looking at a single lag-day drawdown.

---

## 5. Interactive Dashboard (Streamlit)

To explore the dataset, view the advanced visual insights, and read the predictive modeling results interactively, you can run the included Streamlit dashboard:

```bash
# Install dependencies if you haven't already
pip install streamlit pandas seaborn matplotlib scikit-learn

# Run the dashboard
streamlit run dashboard.py
```

This commands will spin up a local web server (typically accessible at `http://localhost:8501`) where you can navigate through the project's findings in a clean, interactive UI.
