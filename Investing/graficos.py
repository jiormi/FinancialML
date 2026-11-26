"""Series temporales para visualizar los criterios de Inversion.py.

Reproduce los mismos cálculos (y umbrales) que `evaluar_estrategia` y
`evaluar_calidad_fundamental`, pero devolviendo la historia completa en lugar
de solo el último valor, para poder dibujar cada criterio frente a su umbral.
"""

import numpy as np
import pandas as pd
import yfinance as yf

from Inversion import _fila, calcular_rsi

DIAS_GRAFICO = 252  # último año de cotización en los gráficos de precio/RSI


def _fechas(index) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in index]


def _lista(serie) -> list:
    return [None if pd.isna(v) else float(v) for v in serie]


def _tecnico(tk: yf.Ticker, ticker_symbol: str, info: dict) -> dict:
    df = tk.history(period="2y")
    if df.empty:
        return {}
    close = df["Close"]
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    rsi = calcular_rsi(close)
    ult = df.index[-DIAS_GRAFICO:]

    out = {
        "precio": {
            "fechas": _fechas(ult),
            "cierre": _lista(close.loc[ult]),
            "sma50": _lista(sma50.loc[ult]),
            "sma200": _lista(sma200.loc[ult]),
            # Puntos de referencia de los criterios de momentum (hace 1M y 3M)
            "ref_1m": _fechas(df.index[[-31]])[0] if len(df) >= 31 else None,
            "ref_3m": _fechas(df.index[[-63]])[0] if len(df) >= 63 else None,
        },
        "rsi": {"fechas": _fechas(ult), "valores": _lista(rsi.loc[ult]), "min": 40, "max": 75},
    }

    # Fuerza relativa: mismo cálculo que en evaluar_estrategia
    divisa = info.get("currency", "USD")
    bench_symbol = "^GSPC" if (divisa == "USD" and "." not in ticker_symbol) else "^STOXX"
    bench = yf.Ticker(bench_symbol).history(period="1y")
    if not bench.empty:
        s = close.copy()
        b = bench["Close"].copy()
        s.index = s.index.tz_localize(None).normalize()
        b.index = b.index.tz_localize(None).normalize()
        par = pd.DataFrame({"s": s, "b": b}).dropna()
        if len(par) >= 126:
            ratio = par["s"] / par["b"]
            ratio = ratio / ratio.iloc[0] * 100  # base 100 = hace 1 año
            lo, hi = ratio.min(), ratio.max()
            out["fuerza_relativa"] = {
                "fechas": _fechas(ratio.index),
                "ratio": _lista(ratio),
                "benchmark": bench_symbol,
                "umbral": float(lo + 0.8 * (hi - lo)),  # 80 % del rango anual
                "minimo": float(lo),
                "maximo": float(hi),
            }
    return out


def _fundamental(tk: yf.Ticker) -> dict:
    try:
        inc, cf, bs = tk.income_stmt, tk.cashflow, tk.balance_sheet
    except Exception:
        return {}

    revenue = _fila(inc, ["Total Revenue", "Operating Revenue"])
    ebit = _fila(inc, ["EBIT", "Operating Income"])
    net_income = _fila(inc, ["Net Income", "Net Income Common Stockholders"])
    pretax = _fila(inc, ["Pretax Income"])
    tax = _fila(inc, ["Tax Provision"])
    ocf = _fila(cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
    capex = _fila(cf, ["Capital Expenditure"])
    sbc = _fila(cf, ["Stock Based Compensation"])
    debt = _fila(bs, ["Total Debt"])
    equity = _fila(bs, ["Stockholders Equity", "Common Stock Equity"])
    cash = _fila(bs, ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"])
    shares = _fila(bs, ["Ordinary Shares Number", "Share Issued"])

    def anual(serie):
        if serie is None or serie.empty:
            return None
        return {"anios": [str(d.year) for d in serie.index], "valores": _lista(serie)}

    out = {}
    if revenue is not None:
        out["ventas"] = anual(revenue)
        if ebit is not None:
            out["margen_ebit"] = anual((ebit / revenue).dropna())
        if sbc is not None:
            out["sbc_ventas"] = anual((sbc / revenue.reindex(sbc.index)).dropna())

    if ocf is not None:
        capex_al = capex.reindex(ocf.index).fillna(0) if capex is not None else 0
        fcf = ocf + capex_al
        anios = ocf.index
        out["caja"] = {
            "anios": [str(d.year) for d in anios],
            "ocf": _lista(ocf),
            "fcf": _lista(fcf),
            "beneficio_neto": _lista(net_income.reindex(anios)) if net_income is not None else None,
        }

    if ebit is not None and debt is not None and equity is not None:
        tasa = (tax / pretax).clip(0, 0.35) if (tax is not None and pretax is not None) else None
        capital = debt.add(equity, fill_value=np.nan)
        if cash is not None:
            capital = capital - cash.reindex(capital.index).fillna(0)
        capital = capital.where(capital > 0)
        fechas = ebit.index.intersection(capital.dropna().index)
        if len(fechas) >= 1:
            t = tasa.reindex(fechas).fillna(0.21) if tasa is not None else 0.21
            out["roic"] = anual((ebit.loc[fechas] * (1 - t) / capital.loc[fechas]).dropna())

    if shares is not None:
        out["acciones"] = anual(shares)

    return {k: v for k, v in out.items() if v}


def series_criterios(ticker_symbol: str) -> dict:
    tk = yf.Ticker(ticker_symbol)
    info = tk.info or {}
    tecnico = _tecnico(tk, ticker_symbol, info)
    if not tecnico:
        return {"ticker": ticker_symbol, "error": "No hay datos históricos de precios"}
    return {
        "ticker": ticker_symbol,
        "divisa": info.get("currency"),
        **tecnico,
        **_fundamental(tk),
    }
