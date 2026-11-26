import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
import seaborn as sns
import yfinance as yf
import warnings

warnings.filterwarnings(
    action="ignore",
    category=FutureWarning,
    module="yfinance",
)


def plot_risk_dashboard(
    tickers,
    current_weights,
    optimal_weights,
    daily_returns,
    corr_matrix,
    mc_paths,
    total_value,
    var_95_usd,
):
    """Draw a 4-panel dashboard with the results of the risk analysis."""
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), facecolor="#0f172a")
    fig.suptitle(
        f"QUANTITATIVE RISK AND PORTFOLIO DASHBOARD (Capital: ${total_value:,.2f})",
        fontsize=16,
        fontweight="bold",
        color="#f8fafc",
        y=0.98,
    )

    # 1. PANEL 1: Weights comparison
    ax1 = axes[0, 0]
    ax1.set_facecolor("#1e293b")
    x = np.arange(len(tickers))
    width = 0.35

    ax1.bar(
        x - width / 2,
        current_weights * 100,
        width,
        label="Current",
        color="#38bdf8",
    )
    ax1.bar(
        x + width / 2,
        optimal_weights * 100,
        width,
        label="Optimal (Sharpe)",
        color="#4ade80",
    )
    ax1.set_title(
        "1. Weight Rebalancing (%)",
        color="#f8fafc",
        fontsize=12,
        fontweight="bold",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(tickers, color="#cbd5e1")
    ax1.set_ylabel("Percentage (%)", color="#cbd5e1")
    ax1.legend(facecolor="#0f172a", edgecolor="none", labelcolor="#f8fafc")
    ax1.grid(axis="y", alpha=0.15)

    # 2. PANEL 2: Correlation matrix
    ax2 = axes[0, 1]
    ax2.set_facecolor("#1e293b")
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        ax=ax2,
        cbar=False,
        linewidths=0.5,
        annot_kws={"size": 10, "weight": "bold"},
    )
    ax2.set_title(
        "2. Asset Correlation Matrix",
        color="#f8fafc",
        fontsize=12,
        fontweight="bold",
    )

    # 3. PANEL 3: Return distribution and VaR (95%)
    ax3 = axes[1, 0]
    ax3.set_facecolor("#1e293b")
    portfolio_returns_usd = daily_returns.dot(current_weights) * total_value

    ax3.hist(
        portfolio_returns_usd,
        bins=50,
        color="#3b82f6",
        alpha=0.6,
        density=True,
        edgecolor="none",
    )
    ax3.axvline(
        -var_95_usd,
        color="#ef4444",
        linestyle="--",
        linewidth=2,
        label=f"VaR 95% 1D: -${var_95_usd:,.0f}",
    )
    ax3.set_title(
        "3. Daily P&L Distribution and VaR Limit",
        color="#f8fafc",
        fontsize=12,
        fontweight="bold",
    )
    ax3.set_xlabel("Daily Profit / Loss ($)", color="#cbd5e1")
    ax3.legend(facecolor="#0f172a", edgecolor="none", labelcolor="#f8fafc")
    ax3.grid(alpha=0.15)

    # 4. PANEL 4: Monte Carlo projections (1 year)
    ax4 = axes[1, 1]
    ax4.set_facecolor("#1e293b")
    horizon = mc_paths.shape[1] - 1
    t = np.arange(horizon + 1)

    # Draw 100 random paths as background
    sample_idx = np.random.choice(
        mc_paths.shape[0], 100, replace=False
    )
    for i in sample_idx:
        ax4.plot(t, mc_paths[i, :], color="#38bdf8", alpha=0.08)

    # Percentiles P10, P50, P90
    p10 = np.percentile(mc_paths, 10, axis=0)
    p50 = np.percentile(mc_paths, 50, axis=0)
    p90 = np.percentile(mc_paths, 90, axis=0)

    ax4.plot(
        t,
        p50,
        color="#f59e0b",
        linewidth=2,
        label=f"Neutral (P50): ${p50[-1]:,.0f}",
    )
    ax4.plot(
        t,
        p90,
        color="#10b981",
        linewidth=2,
        linestyle="--",
        label=f"Optimistic (P90): ${p90[-1]:,.0f}",
    )
    ax4.plot(
        t,
        p10,
        color="#ef4444",
        linewidth=2,
        linestyle="--",
        label=f"Pessimistic (P10): ${p10[-1]:,.0f}",
    )
    ax4.set_title(
        "4. 1-Year Monte Carlo Projection (Simulation)",
        color="#f8fafc",
        fontsize=12,
        fontweight="bold",
    )
    ax4.set_xlabel("Trading Days", color="#cbd5e1")
    ax4.set_ylabel("Capital ($)", color="#cbd5e1")
    ax4.legend(facecolor="#0f172a", edgecolor="none", labelcolor="#f8fafc")
    ax4.grid(alpha=0.15)

    plt.tight_layout(pad=3.0)
    plt.show()


def analyse_portfolio(
    positions: dict,
    period: str = "2y",
    risk_free_rate: float = 0.03,
    horizon_days: int = 252,
    n_simulations: int = 10000,
):
    tickers = list(positions.keys())
    quantities = np.array(list(positions.values()))

    print("Fetching market data from Yahoo Finance...\n")

    data = yf.download(tickers, period=period)["Close"]
    if isinstance(data, pd.Series):
        data = data.to_frame()
    data = data[tickers].dropna()

    # 1. Current position
    last_prices = data.iloc[-1].values
    position_values = last_prices * quantities
    total_value = np.sum(position_values)
    current_weights = position_values / total_value

    # 2. Returns, covariance and correlation
    daily_returns = data.pct_change().dropna()
    mu_daily = daily_returns.mean()
    mu_annual = (1 + mu_daily) ** 252 - 1
    cov_daily = daily_returns.cov()
    cov_annual = cov_daily * 252
    corr_matrix = daily_returns.corr()

    # Current metrics
    current_return = np.dot(current_weights, mu_annual)
    current_vol = np.sqrt(
        np.dot(current_weights.T, np.dot(cov_annual, current_weights))
    )

    current_sharpe = (
        current_return - risk_free_rate
    ) / current_vol

    # 3. Value at Risk (VaR 95% 1D)
    z_95 = norm.ppf(0.95)
    portfolio_daily_vol = current_vol / np.sqrt(252)

    var_95_1d_pct = z_95 * portfolio_daily_vol - (current_return / 252)
    var_95_1d_usd = total_value * var_95_1d_pct
    var_95_10d_usd = var_95_1d_usd * np.sqrt(10)  # square-root-of-time scaling

    # B) Historical VaR (5th percentile of actual returns)
    historical_portfolio_returns = daily_returns.dot(current_weights)
    var_95_hist_pct = -np.percentile(historical_portfolio_returns, 5)
    var_95_hist_usd = total_value * var_95_hist_pct

    # 4. Weight optimisation (Sharpe)
    def minus_sharpe(w):
        r = np.dot(w, mu_annual)
        v = np.sqrt(np.dot(w.T, np.dot(cov_annual, w)))
        return -(r - risk_free_rate) / v

    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    bounds = tuple((0.0, 1.0) for _ in range(len(tickers)))
    w0 = np.ones(len(tickers)) / len(tickers)

    res_opt = minimize(
        minus_sharpe, w0, method="SLSQP", bounds=bounds, constraints=constraints
    )
    optimal_weights = res_opt.x
    opt_return = np.dot(optimal_weights, mu_annual)
    opt_vol = np.sqrt(np.dot(optimal_weights.T, np.dot(cov_annual, optimal_weights)))
    opt_sharpe = (opt_return - risk_free_rate) / opt_vol

    # 5. Monte Carlo projections
    dt = 1 / 252
    mu_sim = current_return
    vol_sim = current_vol

    Z = np.random.normal(0, 1, (n_simulations, horizon_days))
    drift = (mu_sim - 0.5 * vol_sim**2) * dt
    shock = vol_sim * np.sqrt(dt) * Z
    simulated_returns = np.exp(drift + shock)

    paths = np.zeros((n_simulations, horizon_days + 1))
    paths[:, 0] = total_value
    for t in range(1, horizon_days + 1):
        paths[:, t] = paths[:, t - 1] * simulated_returns[:, t - 1]

    # Draw the charts dashboard
    plot_risk_dashboard(
        tickers=tickers,
        current_weights=current_weights,
        optimal_weights=optimal_weights,
        daily_returns=daily_returns,
        corr_matrix=corr_matrix,
        mc_paths=paths,
        total_value=total_value,
        var_95_usd=var_95_1d_usd,
    )

    final_values = paths[:, -1]
    pessimistic_p10 = np.percentile(final_values, 10)
    neutral_p50 = np.percentile(final_values, 50)
    optimistic_p90 = np.percentile(final_values, 90)

    # ------------------------------------------------------------------
    # PRINT RESULTS TO THE CONSOLE
    # ------------------------------------------------------------------
    print("=" * 70)
    print(f"1. POSITIONS AND WEIGHTS SUMMARY (Total value: ${total_value:,.2f})")
    print("=" * 70)
    df_pos = pd.DataFrame(
        {
            "Shares": quantities,
            "Current Price": last_prices,
            "Total Value ($)": position_values,
            "Current Weight (%)": current_weights * 100,
            "Optimal Weight (%)": optimal_weights * 100,
        },
        index=tickers,
    )
    print(df_pos.round(2).to_string())

    print("\n" + "=" * 70)
    print("2. RISK METRICS: VALUE AT RISK (VaR at 95% confidence)")
    print("=" * 70)
    print(
        "Parametric VaR (1 day):   "
        f" ${var_95_1d_usd:,.2f} ({var_95_1d_pct*100:.2f}% of the portfolio)"
    )
    print(
        "Parametric VaR (10 days): "
        f" ${var_95_10d_usd:,.2f} ({var_95_10d_usd/total_value*100:.2f}% of the"
        " portfolio)"
    )
    print(
        "Historical VaR (1 day):   "
        f" ${var_95_hist_usd:,.2f} ({var_95_hist_pct*100:.2f}% of the portfolio)"
    )

    print("\n" + "=" * 70)
    print("3. REBALANCING: CURRENT VS OPTIMISED PORTFOLIO")
    print("=" * 70)
    print(
        f"Expected annual return:  Current: {current_return*100:.2f}%  |"
        f"  Optimal: {opt_return*100:.2f}%"
    )
    print(
        f"Volatility (risk):       Current: {current_vol*100:.2f}%  |"
        f"  Optimal: {opt_vol*100:.2f}%"
    )
    print(
        f"Sharpe ratio (Rf=3%):    Current: {current_sharpe:.2f}   |  Optimal:"
        f" {opt_sharpe:.2f}"
    )

    print("\n" + "=" * 70)
    print(
        f"4. 1-YEAR PROJECTION (MONTE CARLO - {n_simulations:,} PATHS)"
    )
    print("=" * 70)
    print(
        "Pessimistic scenario (10th percentile): "
        f" ${pessimistic_p10:,.2f} ({(pessimistic_p10/total_value - 1)*100:+.2f}%)"
    )
    print(
        "Neutral scenario     (50th percentile): "
        f" ${neutral_p50:,.2f} ({(neutral_p50/total_value - 1)*100:+.2f}%)"
    )
    print(
        "Optimistic scenario  (90th percentile): "
        f" ${optimistic_p90:,.2f} ({(optimistic_p90/total_value - 1)*100:+.2f}%)"
    )


# ==========================================
# RUN
# ==========================================
if __name__ == "__main__":
    my_portfolio = {
        "ANET": 1,
        "GOOG": 2,
        "NVDA": 1,
        }
    analyse_portfolio(positions=my_portfolio, period="2y")
