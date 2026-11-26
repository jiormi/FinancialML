"""Quantitative stock screener and Monte Carlo price projection.

Run it directly to print a full report for a list of tickers:
    python screener.py
"""

import numpy as np
import pandas as pd
import yfinance as yf
import scipy.stats as stats
import warnings

warnings.filterwarnings(
    action="ignore",
    category=FutureWarning,
    module="yfinance",
)


def compute_rsi(series, period=14):
  delta = series.diff()
  gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
  loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
  rs = gain / loss
  return 100 - (100 / (1 + rs))


def _record(criteria, criterion_id, name, passed, **values):
  """Store a criterion result so it can be returned (e.g. through the API)."""
  criteria.append({"id": criterion_id, "criterion": name, "passed": bool(passed), **values})


def get_market_parameters():
    """Return the risk-free rate (10Y Treasury yield) and the equity market premium."""
    tnx = yf.Ticker("^TNX")
    df_tnx = tnx.history(period="5d")

    if not df_tnx.empty:
        rf_annual = df_tnx["Close"].iloc[-1] / 100.0  # ^TNX is quoted in % (e.g. 4.25)
    else:
        rf_annual = 0.042  # Fallback

    market_premium = 0.050  # Consensus equity risk premium (Damodaran)
    return rf_annual, market_premium


def needs_jump_diffusion(log_returns, std_threshold=2.5, kurtosis_threshold=3.5):
    """Check the series for extreme jumps (drops/rallies).

    Returns True if it detects fat tails or frequent jumps.
    """
    mean = log_returns.mean()
    std = log_returns.std()

    # 1. Count outlier returns (> N standard deviations)
    outliers = np.abs(log_returns - mean) > (std_threshold * std)
    jump_share = np.sum(outliers) / len(log_returns)

    # 2. Excess kurtosis (Normal = 0 in scipy.stats, 3 in the classic definition)
    excess_kurtosis = stats.kurtosis(log_returns)

    # Trigger: high kurtosis or more than 3% of days are jumps
    requires_jumps = (excess_kurtosis > kurtosis_threshold) or (
        jump_share > 0.03
    )

    return requires_jumps, jump_share, excess_kurtosis


def simulate_merton_jump_diffusion(
    S0, annual_drift, annual_vol, days, n_sim, lambda_jumps, mu_j, sigma_j
):
    """Monte Carlo simulator for Merton Jump-Diffusion (MJD)."""
    dt = 1 / 252

    # Drift compensation to cancel out the expected mean of the jumps (Itô)
    k = np.exp(mu_j + 0.5 * sigma_j**2) - 1
    mjd_drift = (annual_drift - 0.5 * annual_vol**2 - lambda_jumps * k) * dt

    # 1. Continuous diffusion component
    Z = np.random.normal(0, 1, size=(days, n_sim))
    diffusion_increments = np.exp(mjd_drift + annual_vol * np.sqrt(dt) * Z)

    # 2. Discontinuous jump component (Poisson)
    # Number of jumps per day per path
    n_jumps = np.random.poisson(lambda_jumps * dt, size=(days, n_sim))

    # Accumulated jump size
    jump_size = np.ones((days, n_sim))
    jump_idx = n_jumps > 0

    if np.any(jump_idx):
        # To keep it vectorised, size the jump according to the number of jumps
        for i in range(1, np.max(n_jumps) + 1):
            mask = n_jumps == i
            if np.any(mask):
                # Sum of normal variables N(mu_j * i, sigma_j^2 * i)
                jump_size[mask] = np.exp(
                    np.random.normal(mu_j * i, sigma_j * np.sqrt(i), size=np.sum(mask))
                )

    # Combined total path
    total_increments = diffusion_increments * jump_size
    price_paths = S0 * np.cumprod(total_increments, axis=0)

    return price_paths


def simulate_gbm_capm(S0, annual_drift, annual_vol, days, n_sim):
    """Monte Carlo simulator for standard GBM."""
    dt = 1 / 252
    daily_drift = (annual_drift - 0.5 * annual_vol**2) * dt
    daily_vol = annual_vol * np.sqrt(dt)

    Z = np.random.normal(0, 1, size=(days, n_sim))
    increments = np.exp(daily_drift + daily_vol * Z)
    price_paths = S0 * np.cumprod(increments, axis=0)

    return price_paths


def simulate_gbm_capm_momentum(
    S0,
    rf_annual,
    beta,
    market_premium,
    annual_vol,
    recent_momentum,
    days,
    n_sim,
    half_life_days=63
):
    """
    GBM simulation combining CAPM (long term) and momentum (short term).

    - recent_momentum: recent annualised return of the stock (e.g. 0.35 for +35% over the last year).
    - half_life_days: days for the excess momentum to lose half of its strength
                      (63 days = ~3 months of momentum persistence).
    """
    dt = 1 / 252

    # 1. Long-term equilibrium drift via CAPM
    capm_drift = rf_annual + beta * market_premium

    # 2. Current excess return over CAPM
    excess_momentum = recent_momentum - capm_drift

    # 3. Decay constant (lambda) based on the half-life
    lambda_decay = np.log(2) / (half_life_days / 252)

    # 4. Time vector for the momentum decay
    t = np.arange(1, days + 1)[:, np.newaxis]  # Shape: (days, 1)

    # 5. Time-varying drift: starts reflecting momentum and converges to CAPM
    time_drift = capm_drift + excess_momentum * np.exp(-lambda_decay * (t * dt))

    # 6. GBM increments
    daily_drift = (time_drift - 0.5 * annual_vol**2) * dt
    daily_vol = annual_vol * np.sqrt(dt)

    Z = np.random.normal(0, 1, size=(days, n_sim))
    increments = np.exp(daily_drift + daily_vol * Z)

    price_paths = S0 * np.cumprod(increments, axis=0)

    return price_paths


def simulate_adaptive_projection(
    ticker_symbol, n_simulations=10000, projection_days=126, history_period="2y"
):
    """Analyse the price series and run GBM or Merton Jump-Diffusion depending on its volatility."""
    tk = yf.Ticker(ticker_symbol)
    df = tk.history(period=history_period)

    if df.empty:
        print(f"No data for {ticker_symbol}, moving on to the next company...")
        return 0, 0, None

    current_price = df["Close"].iloc[-1]
    log_returns = np.log(df["Close"] / df["Close"].shift(1)).dropna()

    # 1. Market parameters and beta
    rf_annual, market_premium = get_market_parameters()
    beta = tk.info.get("beta", 1.0)
    beta = 1.0 if beta is None else beta

    # CAPM drift to avoid historical trend bias
    capm_annual_drift = rf_annual + beta * market_premium
    annual_vol = log_returns.std() * np.sqrt(252)

    # 2. Statistical diagnosis of the series
    use_jumps, jump_share, kurtosis = needs_jump_diffusion(log_returns)

    print("\n" + "=" * 55)
    print(f" VOLATILITY DIAGNOSIS AND MODEL SELECTION: {ticker_symbol.upper()}")
    print("=" * 55)
    print(f"Excess kurtosis: {kurtosis:.2f} (Normal ref: 0.00)")
    print(f"Share of days with extreme jumps (>2.5σ): {jump_share * 100:.2f}%")

    # 3. Run the selected model
    if use_jumps:
        print("\n[STATUS]: High frequency of fat tails / sudden jumps detected.")
        print(" -> Selected model: MERTON JUMP-DIFFUSION (MJD)")

        # Heuristic estimate of the jump parameters
        daily_std = log_returns.std()
        daily_mean = log_returns.mean()
        jump_mask = np.abs(log_returns - daily_mean) > (2.0 * daily_std)

        jump_returns = log_returns[jump_mask]
        lambda_jumps = len(jump_returns) / (len(log_returns) / 252)  # Annual frequency
        mu_j = jump_returns.mean() if len(jump_returns) > 0 else -0.02
        sigma_j = jump_returns.std() if len(jump_returns) > 0 else 0.05
        model = "merton_jump_diffusion"

        paths = simulate_merton_jump_diffusion(
            S0=current_price,
            annual_drift=capm_annual_drift,
            annual_vol=annual_vol,
            days=projection_days,
            n_sim=n_simulations,
            lambda_jumps=lambda_jumps,
            mu_j=mu_j,
            sigma_j=sigma_j,
        )
    else:
        print("\n[STATUS]: Price behaviour is relatively continuous.")
        print(" -> Selected model: GEOMETRIC BROWNIAN MOTION (GBM + CAPM)")
        model = "gbm_capm_momentum"

        # paths = simulate_gbm_capm(
        #     S0=current_price,
        #     annual_drift=capm_annual_drift,
        #     annual_vol=annual_vol,
        #     days=projection_days,
        #     n_sim=n_simulations,
        # )

        return_6m = (df["Close"].iloc[-1] / df["Close"].iloc[-126]) - 1
        recent_momentum = (1 + return_6m)**(252 / 126) - 1  # last 6 months

        paths = simulate_gbm_capm_momentum(
          S0=current_price,
          rf_annual=rf_annual,
          beta=beta,
          market_premium=market_premium,
          annual_vol=annual_vol,
          recent_momentum=recent_momentum,
          days=projection_days,
          n_sim=n_simulations,
        )

    # 4. Results
    final_prices = paths[-1]
    mean_price = np.mean(final_prices)
    median = np.median(final_prices)
    p5 = np.percentile(final_prices, 5)
    p95 = np.percentile(final_prices, 95)
    stop_price = 0.95 * current_price
    expected_return = (mean_price - current_price) / current_price

    print("-" * 55)
    print(f"Current price (S0): ${current_price:.2f}")
    print(f"Mean target price (E[S_T]): ${mean_price:.2f}")
    print(f"Expected move: {expected_return*100:.2f} %")
    print(f"Expected median: ${median:.2f}")
    print(f"90% confidence interval (P5 - P95): ${p5:.2f} - ${p95:.2f}")
    print(f"Exit price (5% loss): ${stop_price:.2f}")

    summary = {
        "ticker": ticker_symbol.upper(),
        "projection_days": projection_days,
        "n_simulations": n_simulations,
        "model": model,
        "excess_kurtosis": kurtosis,
        "jump_share": jump_share,
        "beta": beta,
        "rf_annual": rf_annual,
        "capm_annual_drift": capm_annual_drift,
        "annual_vol": annual_vol,
        "current_price": current_price,
        "mean_price": mean_price,
        "median": median,
        "p5": p5,
        "p95": p95,
        "expected_return_pct": expected_return * 100,
        "stop_price": stop_price,
    }
    return final_prices, paths, summary


def _row(df, names):
  """Return the first available row of a financial statement, sorted
  chronologically (oldest -> newest) and without NaN. None if missing."""
  if df is None or df.empty:
    return None
  for n in names:
    if n in df.index:
      series = pd.to_numeric(df.loc[n], errors="coerce").dropna()
      if not series.empty:
        return series.sort_index()
  return None


def evaluate_fundamental_quality(ticker):
  """Business-quality checks on the annual financial statements
  (yfinance usually provides 4-5 fiscal years).

  Returns (points, n_criteria, criteria).
  """
  n_criteria = 5
  points = 0
  criteria = []
  print("\n--- Business quality (annual history) ---")

  try:
    inc = ticker.income_stmt
    cf = ticker.cashflow
    bs = ticker.balance_sheet
  except Exception as e:
    print(f"• Financial statements not available ({e}). 0/{n_criteria}")
    return 0, n_criteria, criteria

  revenue = _row(inc, ["Total Revenue", "Operating Revenue"])
  ebit = _row(inc, ["EBIT", "Operating Income"])
  net_income = _row(inc, ["Net Income", "Net Income Common Stockholders"])
  pretax = _row(inc, ["Pretax Income"])
  tax = _row(inc, ["Tax Provision"])
  ocf = _row(cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
  capex = _row(cf, ["Capital Expenditure"])
  sbc = _row(cf, ["Stock Based Compensation"])
  debt = _row(bs, ["Total Debt"])
  equity = _row(bs, ["Stockholders Equity", "Common Stock Equity"])
  cash = _row(bs, ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"])
  shares = _row(bs, ["Ordinary Shares Number", "Share Issued"])

  # 13. Does it sell more every year and hold up in bad years?
  #     CAGR > 5%, at most 1 down year and no drop worse than -10%.
  name = "Revenue growing and resilient"
  if revenue is not None and len(revenue) >= 3:
    years = len(revenue) - 1
    cagr = (revenue.iloc[-1] / revenue.iloc[0]) ** (1 / years) - 1 if revenue.iloc[0] > 0 else np.nan
    change = revenue.pct_change().dropna()
    down_years = int((change < 0).sum())
    worst = change.min()
    cond = cagr > 0.05 and down_years <= 1 and worst > -0.10
    points += cond
    print(
        f"• {name}: {cond} (CAGR {years}y: {cagr*100:.1f}%"
        f" | Down years: {down_years}/{years} | Worst year: {worst*100:.1f}%)"
    )
    _record(criteria, "revenue_trend", name, cond,
            cagr=cagr, down_years=down_years, years=years, worst_year=worst)
  else:
    print(f"• {name}: insufficient data")
    _record(criteria, "revenue_trend", name, False, note="insufficient data")

  # 14. Does it turn revenue into solid, stable EBIT?
  #     Mean EBIT margin >= 15%, minimum >= 10% and std dev <= 5 pp.
  name = "Solid and stable EBIT margin"
  if revenue is not None and ebit is not None:
    margin = (ebit / revenue).dropna()
    if len(margin) >= 3:
      cond = margin.mean() >= 0.15 and margin.min() >= 0.10 and margin.std() <= 0.05
      points += cond
      print(
          f"• {name}: {cond} (Mean: {margin.mean()*100:.1f}%"
          f" | Min: {margin.min()*100:.1f}% | Std dev: {margin.std()*100:.1f} pp)"
      )
      _record(criteria, "ebit_margin", name, cond,
              mean=margin.mean(), minimum=margin.min(), std_dev=margin.std())
    else:
      print(f"• {name}: insufficient data")
      _record(criteria, "ebit_margin", name, False, note="insufficient data")
  else:
    print(f"• {name}: data not available")
    _record(criteria, "ebit_margin", name, False, note="data not available")

  # 15. Is real cash coming in?
  #     OCF and FCF (OCF - CAPEX) positive every year and
  #     cumulative FCF / cumulative net income >= 80%.
  name = "Real cash generation (OCF & FCF > 0, FCF/NI >= 80%)"
  if ocf is not None and len(ocf) >= 3:
    capex_aligned = capex.reindex(ocf.index).fillna(0) if capex is not None else 0
    fcf = ocf + capex_aligned  # yfinance reports CAPEX as a negative number
    ocf_ok = bool((ocf > 0).all())
    fcf_ok = bool((fcf > 0).all())
    if net_income is not None:
      ni = net_income.reindex(fcf.index).dropna()
      conversion = fcf.loc[ni.index].sum() / ni.sum() if ni.sum() > 0 else np.nan
    else:
      conversion = np.nan
    cond = ocf_ok and fcf_ok and (np.isnan(conversion) or conversion >= 0.8)
    points += cond
    print(
        f"• {name}: {cond}"
        f" (OCF+: {int((ocf > 0).sum())}/{len(ocf)} | FCF+: {int((fcf > 0).sum())}/{len(fcf)}"
        f" | FCF/NI conversion: {conversion*100:.0f}%)"
    )
    _record(criteria, "cash_conversion", name, cond,
            positive_ocf_years=int((ocf > 0).sum()), positive_fcf_years=int((fcf > 0).sum()),
            years=len(ocf), fcf_to_net_income=conversion)
  else:
    print(f"• {name}: insufficient data")
    _record(criteria, "cash_conversion", name, False, note="insufficient data")

  # 16. ROIC = NOPAT / invested capital (debt + equity - cash)
  #     >15% consistently = quality; <10% = growth destroys value.
  name = "ROIC > 15% consistently"
  if ebit is not None and debt is not None and equity is not None:
    tax_rate = (tax / pretax).clip(0, 0.35) if (tax is not None and pretax is not None) else None
    capital = debt.add(equity, fill_value=np.nan)
    if cash is not None:
      capital = capital - cash.reindex(capital.index).fillna(0)
    capital = capital.where(capital > 0)  # negative equity -> unreliable ROIC
    dates = ebit.index.intersection(capital.dropna().index)
    if len(dates) >= 2:
      t = tax_rate.reindex(dates).fillna(0.21) if tax_rate is not None else 0.21
      roic = (ebit.loc[dates] * (1 - t) / capital.loc[dates]).dropna()
      years_above_15 = int((roic > 0.15).sum())
      cond = years_above_15 >= len(roic) - 1 and roic.min() > 0.10
      points += cond
      roic_txt = " | ".join(f"{d.year}: {v*100:.1f}%" for d, v in roic.items())
      print(f"• {name}: {cond} ({roic_txt})")
      _record(criteria, "roic", name, cond,
              roic_by_year={str(d.year): v for d, v in roic.items()})
      if roic.median() < 0.10:
        print("  ⚠️  Median ROIC < 10%: the more it grows, the more value it destroys.")
    else:
      print(f"• {name}: unreliable invested capital (negative equity or no data)")
      _record(criteria, "roic", name, False, note="unreliable invested capital")
  else:
    print(f"• {name}: data not available")
    _record(criteria, "roic", name, False, note="data not available")

  # 17. Dilution: share count must not grow > 1% a year (CAGR)
  name = "No dilution (share count CAGR <= 1%)"
  if shares is not None and len(shares) >= 2 and shares.iloc[0] > 0:
    years = len(shares) - 1
    dil = (shares.iloc[-1] / shares.iloc[0]) ** (1 / years) - 1
    cond = dil <= 0.01
    points += cond
    sbc_txt = ""
    if sbc is not None and revenue is not None:
      sbc_rev = (sbc / revenue.reindex(sbc.index)).dropna()
      if not sbc_rev.empty:
        sbc_txt = f" | SBC/Revenue last year: {sbc_rev.iloc[-1]*100:.1f}%"
    print(
        f"• {name}: {cond}"
        f" (Annual share count change: {dil*100:+.2f}%{sbc_txt})"
    )
    _record(criteria, "dilution", name, cond, annual_share_change=dil)
  else:
    print(f"• {name}: data not available")
    _record(criteria, "dilution", name, False, note="data not available")

  return points, n_criteria, criteria


def evaluate_strategy(ticker_symbol):
  print(f"\n{'='*40}\nAnalysing ticker: {ticker_symbol}\n{'='*40}")
  try:
    ticker = yf.Ticker(ticker_symbol)
    info = ticker.info
  except Exception as e:
    print(f"Error fetching information for {ticker_symbol}: {e}")
    return {"ticker": ticker_symbol.upper(), "error": f"Could not fetch information: {e}"}

  criteria = []
  score = 0
  total_criteria = (
      14  # Criteria that can be automated quantitatively via yfinance
  )

  # 1. Market Cap > 2B
  market_cap = info.get("marketCap", 0)
  cond_market_cap = market_cap and market_cap > 2e9
  if cond_market_cap:
    score += 1
  print(
      f"• Market Cap > 2B: {cond_market_cap} (Current:"
      f" {market_cap/1e9:.2f}B USD)"
  )
  _record(criteria, "market_cap", "Market Cap > 2B", cond_market_cap, value=market_cap)

  # 2. P/E between 30 and 50
  pe = info.get("trailingPE", None)
  cond_pe = pe is not None and 30 <= pe <= 50
  if cond_pe:
    score += 1
  print(f"• P/E (30-50): {cond_pe} (Current: {pe})")
  _record(criteria, "pe", "P/E (30-50)", cond_pe, value=pe)

  # Download price history for the technical analysis
  df = ticker.history(period="2y")
  if df.empty:
    print("❌ Not enough price history for the technical analysis.")
    return {"ticker": ticker_symbol.upper(), "error": "No price history available",
            "criteria": criteria}

  # 3. SMA50 above SMA200 (uptrend / golden cross)
  df["SMA50"] = df["Close"].rolling(window=50).mean()
  df["SMA200"] = df["Close"].rolling(window=200).mean()
  last = df.iloc[-1]
  cond_sma = last["SMA50"] > last["SMA200"]
  if cond_sma:
    score += 1
  print(
      f"• SMA50 > SMA200: {cond_sma} (SMA50: {last['SMA50']:.2f} | SMA200:"
      f" {last['SMA200']:.2f})"
  )
  _record(criteria, "sma", "SMA50 > SMA200", cond_sma, sma50=last["SMA50"], sma200=last["SMA200"])

  # 4. RSI between 40 and 75
  df["RSI"] = compute_rsi(df["Close"])
  current_rsi = df["RSI"].iloc[-1]
  cond_rsi = 40 < current_rsi < 75
  if cond_rsi:
    score += 1
  print(f"• RSI (40-75): {cond_rsi} (Current: {current_rsi:.2f})")
  _record(criteria, "rsi", "RSI (40-75)", cond_rsi, value=current_rsi)

  # 5. Positive 3-month return (momentum)
  if len(df) >= 63:
    return_3m = (df["Close"].iloc[-1] - df["Close"].iloc[-63]) / df[
        "Close"
    ].iloc[-63]
    cond_mom = return_3m > 0
    if cond_mom:
      score += 1
    print(f"• Positive 3M return: {cond_mom} ({return_3m*100:.2f}%)")
    _record(criteria, "return_3m", "Positive 3M return", cond_mom, value=return_3m)
  else:
    print("• 3M return: insufficient data")
    _record(criteria, "return_3m", "Positive 3M return", False, note="insufficient data")

  # 5.B Positive 1-month return (momentum)
  if len(df) >= 31:
    return_1m = (df["Close"].iloc[-1] - df["Close"].iloc[-31]) / df[
        "Close"
    ].iloc[-31]
    cond_mom1 = return_1m > 0
    if cond_mom1:
      score += 1
    print(f"• Positive 1M return: {cond_mom1} ({return_1m*100:.2f}%)")
    _record(criteria, "return_1m", "Positive 1M return", cond_mom1, value=return_1m)
  else:
    print("• 1M return: insufficient data")
    _record(criteria, "return_1m", "Positive 1M return", False, note="insufficient data")

  # 5.C Relative strength vs index (S&P 500 / STOXX 600) > 80% of its 1-year range
  name = "Relative strength (>80% of 1Y range)"
  try:
    currency = info.get("currency", "USD")
    is_us = (currency == "USD") and ("." not in ticker_symbol)
    bench_symbol = "^GSPC" if is_us else "^STOXX"

    # Download the index history for the same period
    bench_df = yf.Ticker(bench_symbol).history(period="1y")

    if not df.empty and not bench_df.empty:
      # Align both series by date to avoid holiday mismatches
      # (normalised to timezone-naive dates: stock and index may trade in different time zones)
      stock_close = df["Close"].copy()
      bench_close = bench_df["Close"].copy()
      stock_close.index = stock_close.index.tz_localize(None).normalize()
      bench_close.index = bench_close.index.tz_localize(None).normalize()
      df_ratio = pd.DataFrame({
          "Stock": stock_close,
          "Bench": bench_close,
      }).dropna()

      if len(df_ratio) >= 126:  # At least 6 months of data
        # RS ratio (stock price / index price)
        rs_ratio = df_ratio["Stock"] / df_ratio["Bench"]

        rs_current = rs_ratio.iloc[-1]
        rs_min = rs_ratio.min()
        rs_max = rs_ratio.max()

        # Position of the ratio within its 1-year range, in %
        if rs_max > rs_min:
          rs_percentile = ((rs_current - rs_min) / (rs_max - rs_min)) * 100
        else:
          rs_percentile = 0.0

        cond_rs = rs_percentile >= 80.0
        if cond_rs:
          score += 1
        print(
            f"• Relative strength vs {bench_symbol} (>80% of 1Y range): {cond_rs}"
            f" (Current level: {rs_percentile:.1f}%)"
        )
        _record(criteria, "relative_strength", name, cond_rs,
                benchmark=bench_symbol, value=rs_percentile)
      else:
        print("• Relative strength: insufficient data to align with the index")
        _record(criteria, "relative_strength", name, False,
                benchmark=bench_symbol, note="insufficient data")
    else:
      print(f"• Relative strength: could not download data for {bench_symbol}")
      _record(criteria, "relative_strength", name, False,
              benchmark=bench_symbol, note="no index data")

  except Exception as e:
    print(f"• Relative strength: not available ({e})")
    _record(criteria, "relative_strength", name, False, note=f"not available: {e}")

  # 6. Net debt / EBITDA < 4 (above 4x = danger zone)
  total_debt = info.get("totalDebt", 0) or 0
  total_cash = info.get("totalCash", 0) or 0
  ebitda = info.get("ebitda", None)
  net_debt = total_debt - total_cash
  if net_debt <= 0:
    net_debt_ebitda = net_debt / ebitda if ebitda and ebitda > 0 else 0.0
  else:
    net_debt_ebitda = (
        net_debt / ebitda if ebitda and ebitda > 0 else float("inf")
    )
  cond_debt = net_debt_ebitda < 4
  if cond_debt:
    score += 1
  print(
      f"• Net debt / EBITDA < 4: {cond_debt} (Ratio: {net_debt_ebitda:.2f}"
      f" | Net debt: {net_debt/1e9:.2f}B)"
  )
  _record(criteria, "net_debt_ebitda", "Net debt / EBITDA < 4", cond_debt,
          value=net_debt_ebitda, net_debt=net_debt)

  # 7. High ROE and ROA (ROE > 10%, ROA > 5%)
  roe = info.get("returnOnEquity", 0) or 0
  roa = info.get("returnOnAssets", 0) or 0
  cond_profitability = roe > 0.10 and roa > 0.05
  if cond_profitability:
    score += 1
  print(
      f"• ROE (>10%) and ROA (>5%): {cond_profitability} (ROE: {roe*100:.2f}% |"
      f" ROA: {roa*100:.2f}%)"
  )
  _record(criteria, "roe_roa", "ROE > 10% and ROA > 5%", cond_profitability, roe=roe, roa=roa)

  # 8. Cash generation (positive free cash flow)
  fcf = info.get("freeCashflow", 0)
  cond_cash = fcf is not None and fcf > 0
  if cond_cash:
    score += 1
  print(f"• Positive FCF: {cond_cash} (FCF: {fcf})")
  _record(criteria, "fcf", "Positive FCF", cond_cash, value=fcf)

  # 9. Analysts recommend buying
  rec_key = info.get("recommendationKey", "")
  cond_analysts = rec_key in ["buy", "strong_buy"]
  if cond_analysts:
    score += 1
  print(
      f"• Analysts recommend buy: {cond_analysts} (Consensus:"
      f" {rec_key})"
  )
  _record(criteria, "analysts", "Analysts recommend buy", cond_analysts, value=rec_key)

  # 10. No imminent earnings (next 14 days)
  try:
    calendar = ticker.calendar
    imminent = False
    earnings_dates = []

    if calendar is not None:
      # 1. yfinance returns a dict
      if isinstance(calendar, dict):
        earnings_dates = calendar.get("Earnings Date", [])

      # 2. yfinance returns a DataFrame
      elif isinstance(calendar, pd.DataFrame) and not calendar.empty:
        if "Earnings Date" in calendar.index:
          earnings_dates = calendar.loc["Earnings Date"].tolist()
        elif "Earnings Date" in calendar.columns:
          earnings_dates = calendar["Earnings Date"].tolist()

      # Make sure it is iterable
      if not isinstance(earnings_dates, (list, pd.Series, np.ndarray)):
        earnings_dates = [earnings_dates]

      # Check the dates
      today = pd.Timestamp.today().normalize()
      for f in earnings_dates:
        if pd.notna(f):
          # Convert to timestamp, drop the time zone and the time of day
          d_ts = pd.to_datetime(f).tz_localize(None).normalize()
          days_left = (d_ts - today).days
          if 0 <= days_left <= 14:
            imminent = True
            break

    cond_earnings = not imminent
  except Exception:
    # No data (very common for European or Chinese companies): assume True
    cond_earnings = True

  if cond_earnings:
    score += 1
  print(f"• No imminent earnings (<14 days): {cond_earnings}")
  _record(criteria, "earnings", "No imminent earnings (<14 days)", cond_earnings)

  # 11. Revenue growth (year over year)
  rev_growth = info.get("revenueGrowth", 0) or 0
  cond_rev = rev_growth > 0.10
  if cond_rev:
    score += 1
  print(f"• Revenue growth YoY > 10%: {cond_rev} ({rev_growth*100:.2f}%)")
  _record(criteria, "revenue_growth", "Revenue growth YoY > 10%", cond_rev, value=rev_growth)

  # 12. Strong operating margin (>15%)
  op_margin = info.get("operatingMargins", 0) or 0
  cond_margin = op_margin > 0.15
  if cond_margin:
    score += 1
  print(f"• Operating margin > 15%: {cond_margin} (Current: {op_margin*100:.2f}%)")
  _record(criteria, "operating_margin", "Operating margin > 15%", cond_margin, value=op_margin)

  # 13-17. Multi-year fundamental quality (annual financial statements)
  fund_points, n_fund, fund_criteria = evaluate_fundamental_quality(ticker)
  score += fund_points
  total_criteria += n_fund

  # Threshold check
  percentage = (score / total_criteria) * 100
  print(f"\n--- Quantitative result ---")
  print(f"Score: {score}/{total_criteria} ({percentage:.1f}%)")

  if percentage >= 80:
    print(
        "✅ Clears the 80% threshold. Worth a deeper qualitative review"
        " (sector leadership, management changes, insider buying)."
    )
  elif percentage >= 70:
    print(
        "🟠 Reaches 70%: possible candidate, worth a closer"
        " quantitative study."
    )
  else:
    print(
        "❌ Does not reach the 80% required by the strategy on quantitative"
        " metrics."
    )

  if percentage >= 80:
    verdict = "pass"
  elif percentage >= 70:
    verdict = "candidate"
  else:
    verdict = "fail"

  return {
      "ticker": ticker_symbol.upper(),
      "name": info.get("longName") or info.get("shortName"),
      "currency": info.get("currency"),
      "score": score,
      "total_criteria": total_criteria,
      "percentage": percentage,
      "verdict": verdict,
      "criteria": criteria,
      "fundamental_quality": fund_criteria,
  }


if __name__ == "__main__":
  # Sample lists (ASML on Euronext Amsterdam, LVMH in Paris, Microsoft in the US)
#  tickers = ["ASML.AS", "MC.PA", "MSFT", "BC.MI", "MONC.MI"]
#  tickers = ["TTE.PA", "NESTE.HE","REP.MC"]
#  tickers = ["REP.MC"]
#  tickers = ["ANET", "NVDA", "GOOGL", "FLEX"]

#  tickers = ["NET", "FCX", "SNOW", "MRVL", "DELL", "CRWD", "TER", "SMTC", "RBRK"]
  tickers = ["DELL", "TER", "SMTC"]


  for t in tickers:
    evaluate_strategy(t)
    print("\n" + "=" * 55)
    print(f"6-MONTH FORECAST:")
    print("=" * 55)
    final_prices, paths, _ = simulate_adaptive_projection(t)
    print("\n" + "=" * 55)
    print(f"1-YEAR FORECAST:")
    print("=" * 55)
    final_prices, paths, _ = simulate_adaptive_projection(t, projection_days=252)
