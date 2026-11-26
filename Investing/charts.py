"""Time series used to plot the criteria from screener.py.

Reproduces the same calculations (and thresholds) as `evaluate_strategy` and
`evaluate_fundamental_quality`, but returns the full history instead of only
the latest value, so each criterion can be drawn against its threshold.
"""

import numpy as np
import pandas as pd
import yfinance as yf

from screener import _row, compute_rsi

CHART_DAYS = 252  # last year of trading shown in the price/RSI charts


def _dates(index) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in index]


def _list(series) -> list:
    return [None if pd.isna(v) else float(v) for v in series]


def _technical(tk: yf.Ticker, ticker_symbol: str, info: dict) -> dict:
    df = tk.history(period="2y")
    if df.empty:
        return {}
    close = df["Close"]
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    rsi = compute_rsi(close)
    last = df.index[-CHART_DAYS:]

    out = {
        "price": {
            "dates": _dates(last),
            "close": _list(close.loc[last]),
            "sma50": _list(sma50.loc[last]),
            "sma200": _list(sma200.loc[last]),
            # Reference points of the momentum criteria (1M and 3M ago)
            "ref_1m": _dates(df.index[[-31]])[0] if len(df) >= 31 else None,
            "ref_3m": _dates(df.index[[-63]])[0] if len(df) >= 63 else None,
        },
        "rsi": {"dates": _dates(last), "values": _list(rsi.loc[last]), "min": 40, "max": 75},
    }

    # Relative strength: same calculation as in evaluate_strategy
    currency = info.get("currency", "USD")
    bench_symbol = "^GSPC" if (currency == "USD" and "." not in ticker_symbol) else "^STOXX"
    bench = yf.Ticker(bench_symbol).history(period="1y")
    if not bench.empty:
        s = close.copy()
        b = bench["Close"].copy()
        s.index = s.index.tz_localize(None).normalize()
        b.index = b.index.tz_localize(None).normalize()
        pair = pd.DataFrame({"s": s, "b": b}).dropna()
        if len(pair) >= 126:
            ratio = pair["s"] / pair["b"]
            ratio = ratio / ratio.iloc[0] * 100  # base 100 = one year ago
            lo, hi = ratio.min(), ratio.max()
            out["relative_strength"] = {
                "dates": _dates(ratio.index),
                "ratio": _list(ratio),
                "benchmark": bench_symbol,
                "threshold": float(lo + 0.8 * (hi - lo)),  # 80% of the 1-year range
                "minimum": float(lo),
                "maximum": float(hi),
            }
    return out


def _fundamental(tk: yf.Ticker) -> dict:
    try:
        inc, cf, bs = tk.income_stmt, tk.cashflow, tk.balance_sheet
    except Exception:
        return {}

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

    def annual(series):
        if series is None or series.empty:
            return None
        return {"years": [str(d.year) for d in series.index], "values": _list(series)}

    out = {}
    if revenue is not None:
        out["revenue"] = annual(revenue)
        if ebit is not None:
            out["ebit_margin"] = annual((ebit / revenue).dropna())
        if sbc is not None:
            out["sbc_to_revenue"] = annual((sbc / revenue.reindex(sbc.index)).dropna())

    if ocf is not None:
        capex_aligned = capex.reindex(ocf.index).fillna(0) if capex is not None else 0
        fcf = ocf + capex_aligned
        years = ocf.index
        out["cash"] = {
            "years": [str(d.year) for d in years],
            "ocf": _list(ocf),
            "fcf": _list(fcf),
            "net_income": _list(net_income.reindex(years)) if net_income is not None else None,
        }

    if ebit is not None and debt is not None and equity is not None:
        tax_rate = (tax / pretax).clip(0, 0.35) if (tax is not None and pretax is not None) else None
        capital = debt.add(equity, fill_value=np.nan)
        if cash is not None:
            capital = capital - cash.reindex(capital.index).fillna(0)
        capital = capital.where(capital > 0)
        dates = ebit.index.intersection(capital.dropna().index)
        if len(dates) >= 1:
            t = tax_rate.reindex(dates).fillna(0.21) if tax_rate is not None else 0.21
            out["roic"] = annual((ebit.loc[dates] * (1 - t) / capital.loc[dates]).dropna())

    if shares is not None:
        out["shares"] = annual(shares)

    return {k: v for k, v in out.items() if v}


def criteria_series(ticker_symbol: str) -> dict:
    tk = yf.Ticker(ticker_symbol)
    info = tk.info or {}
    technical = _technical(tk, ticker_symbol, info)
    if not technical:
        return {"ticker": ticker_symbol, "error": "No price history available"}
    return {
        "ticker": ticker_symbol,
        "currency": info.get("currency"),
        **technical,
        **_fundamental(tk),
    }
