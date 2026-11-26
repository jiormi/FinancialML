import datetime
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


def calcular_rsi(series, period=14):
  delta = series.diff()
  gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
  loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
  rs = gain / loss
  return 100 - (100 / (1 + rs))


def _criterio(lista, nombre, cumple, **valores):
  """Registra el resultado de un criterio para poder devolverlo (p. ej. vía API)."""
  lista.append({"criterio": nombre, "cumple": bool(cumple), **valores})

def obtener_parametros_mercado():
    """Obtiene la Tasa Libre de Riesgo (Bono 10Y) y la Prima de Mercado."""
    tnx = yf.Ticker("^TNX")
    df_tnx = tnx.history(period="5d")

    if not df_tnx.empty:
        rf_annual = df_tnx["Close"].iloc[-1] / 100.0  # ^TNX cotiza en % (ej. 4.25)
    else:
        rf_annual = 0.042  # Fallback

    market_premium = 0.050  # Prima de Riesgo Consenso (Damodaran)
    return rf_annual, market_premium

def evaluar_necesidad_jump_diffusion(log_returns, umbral_std=2.5, umbral_curtosis=3.5):
    """Evalúa la presencia de saltos extremos (Drops/Rallies) en la serie.

    Retorna True si detecta colas pesadas o saltos frecuentes.
    """
    media = log_returns.mean()
    std = log_returns.std()

    # 1. Conteo de retornos atípicos (> N desviaciones estándar)
    outliers = np.abs(log_returns - media) > (umbral_std * std)
    proporcion_saltos = np.sum(outliers) / len(log_returns)

    # 2. Exceso de Curtosis (Normal = 0 en scipy stats, 3 en definición clásica)
    curtosis_exceso = stats.kurtosis(log_returns)

    # Criterio de activación: si la curtosis es alta o más del 3% de días son saltos
    requiere_jumps = (curtosis_exceso > umbral_curtosis) or (
        proporcion_saltos > 0.03
    )

    return requiere_jumps, proporcion_saltos, curtosis_exceso


def simular_merton_jump_diffusion(
    S0, drift_anual, vol_anual, dias, n_sim, lambda_jumps, mu_j, sigma_j
):
    """Simulador Monte Carlo para Merton Jump-Diffusion (MJD)."""
    dt = 1 / 252

    # Compensación del drift para neutralizar la media esperada de los saltos (Itô)
    k = np.exp(mu_j + 0.5 * sigma_j**2) - 1
    drift_mjd = (drift_anual - 0.5 * vol_anual**2 - lambda_jumps * k) * dt

    # 1. Componente Difusivo Continuo
    Z = np.random.normal(0, 1, size=(dias, n_sim))
    incrementos_difusivos = np.exp(drift_mjd + vol_anual * np.sqrt(dt) * Z)

    # 2. Componente Discontinuo de Saltos (Poisson)
    # Número de saltos por día por trayectoria
    n_saltos = np.random.poisson(lambda_jumps * dt, size=(dias, n_sim))

    # Magnitud acumulada de los saltos
    magnitud_saltos = np.ones((dias, n_sim))
    indices_saltos = n_saltos > 0

    if np.any(indices_saltos):
        # Para simplificar la vectorización, aproximamos la magnitud según el n° de saltos
        for i in range(1, np.max(n_saltos) + 1):
            mask = n_saltos == i
            if np.any(mask):
                # Suma de variables normales N(mu_j * i, sigma_j^2 * i)
                magnitud_saltos[mask] = np.exp(
                    np.random.normal(mu_j * i, sigma_j * np.sqrt(i), size=np.sum(mask))
                )

    # Trayectoria Total combinada
    incrementos_totales = incrementos_difusivos * magnitud_saltos
    precios_trayectoria = S0 * np.cumprod(incrementos_totales, axis=0)

    return precios_trayectoria


def simular_gbm_capm(S0, drift_anual, vol_anual, dias, n_sim):
    """Simulador Monte Carlo para GBM Estándar."""
    dt = 1 / 252
    drift_diario = (drift_anual - 0.5 * vol_anual**2) * dt
    vol_diaria = vol_anual * np.sqrt(dt)

    Z = np.random.normal(0, 1, size=(dias, n_sim))
    incrementos = np.exp(drift_diario + vol_diaria * Z)
    precios_trayectoria = S0 * np.cumprod(incrementos, axis=0)

    return precios_trayectoria

def simular_gbm_capm_momentum(
    S0, 
    rf_annual, 
    beta, 
    market_premium, 
    vol_anual, 
    momentum_reciente, 
    dias, 
    n_sim, 
    half_life_dias=63
):
    """
    Simulación GBM combinando CAPM (Largo Plazo) y Momentum (Corto Plazo).
    
    - momentum_reciente: Retorno anualizado reciente de la acción (ej. 0.35 para +35% en el último año).
    - half_life_dias: Días para que el exceso de momentum pierda la mitad de su fuerza 
                      (63 días = ~3 meses de persistencia del momentum).
    """
    dt = 1 / 252
    
    # 1. Drift de equilibrio a largo plazo vía CAPM
    drift_capm = rf_annual + beta * market_premium
    
    # 2. Exceso de rendimiento actual respecto al CAPM
    exceso_momentum = momentum_reciente - drift_capm
    
    # 3. Constante de decaimiento (lambda) basada en el tiempo de vida media (half-life)
    lambda_decay = np.log(2) / (half_life_dias / 252)
    
    # 4. Vector temporal para decaimiento del momentum
    t = np.arange(1, dias + 1)[:, np.newaxis]  # Shape: (dias, 1)
    
    # 5. Drift variable: empieza reflejando el momentum y converge hacia el CAPM
    drift_temporal = drift_capm + exceso_momentum * np.exp(-lambda_decay * (t * dt))
    
    # 6. Cálculo de incrementos GBM
    drift_diario = (drift_temporal - 0.5 * vol_anual**2) * dt
    vol_diaria = vol_anual * np.sqrt(dt)

    Z = np.random.normal(0, 1, size=(dias, n_sim))
    incrementos = np.exp(drift_diario + vol_diaria * Z)
    
    precios_trayectoria = S0 * np.cumprod(incrementos, axis=0)

    return precios_trayectoria

def simular_proyeccion_adaptativa(
    ticker_symbol, n_simulaciones=10000, dias_proyeccion=126, periodo_historial="2y"
):
    """Analiza la serie temporal y aplica GBM o Merton Jump-Diffusion según la volatilidad."""
    #print(f"Descargando datos históricos para {ticker_symbol.upper()}...")
    tk = yf.Ticker(ticker_symbol)
    df = tk.history(period=periodo_historial)

    if df.empty:
        print(f"No hay datos para {ticker_symbol} continuo con otras empresas...")
        return 0, 0, None

    precio_actual = df["Close"].iloc[-1]
    log_returns = np.log(df["Close"] / df["Close"].shift(1)).dropna()

    # 1. Obtener Parámetros de Mercado y Beta
    rf_annual, market_premium = obtener_parametros_mercado()
    beta = tk.info.get("beta", 1.0)
    beta = 1.0 if beta is None else beta

    # Drift mediante CAPM para evitar sesgo histórico de tendencia
    drift_anual_capm = rf_annual + beta * market_premium
    vol_anual = log_returns.std() * np.sqrt(252)

    # 2. Diagnóstico Estadístico de la Serie
    usar_jumps, prop_saltos, curtosis = evaluar_necesidad_jump_diffusion(log_returns)

    print("\n" + "=" * 55)
    print(f" DIAGNÓSTICO DE VOLATILIDAD Y SELECCIÓN DE MODELO: {ticker_symbol.upper()}")
    print("=" * 55)
    print(f"Exceso de Curtosis: {curtosis:.2f} (Ref Normal: 0.00)")
    print(f"Proporción de días con saltos extremos (>2.5σ): {prop_saltos * 100:.2f}%")

    # 3. Ejecución del Modelo Seleccionado
    if usar_jumps:
        print("\n[ESTADO]: Detectada alta frecuencia de colas pesadas / saltos bruscos.")
        print(" -> Modelo Seleccionado: MERTON JUMP-DIFFUSION (MJD)")

        # Estimación heurística de parámetros del salto
        std_diaria = log_returns.std()
        media_diaria = log_returns.mean()
        mask_saltos = np.abs(log_returns - media_diaria) > (2.0 * std_diaria)

        retornos_saltos = log_returns[mask_saltos]
        lambda_jumps = len(retornos_saltos) / (len(log_returns) / 252)  # Frecuencia anual
        mu_j = retornos_saltos.mean() if len(retornos_saltos) > 0 else -0.02
        sigma_j = retornos_saltos.std() if len(retornos_saltos) > 0 else 0.05
        modelo = "merton_jump_diffusion"

        trayectorias = simular_merton_jump_diffusion(
            S0=precio_actual,
            drift_anual=drift_anual_capm,
            vol_anual=vol_anual,
            dias=dias_proyeccion,
            n_sim=n_simulaciones,
            lambda_jumps=lambda_jumps,
            mu_j=mu_j,
            sigma_j=sigma_j,
        )
    else:
        print("\n[ESTADO]: Comportamiento de precios relativamente continuo.")
        print(" -> Modelo Seleccionado: GEOMETRIC BROWNIAN MOTION (GBM + CAPM)")
        modelo = "gbm_capm_momentum"

        #trayectorias = simular_gbm_capm(
         #   S0=precio_actual,
         #   drift_anual=drift_anual_capm,
         #   vol_anual=vol_anual,
         #   dias=dias_proyeccion,
         #   n_sim=n_simulaciones,
        #)

        retorno_6m = (df["Close"].iloc[-1] / df["Close"].iloc[-126]) - 1
        momentum_reciente = (1 + retorno_6m)**(252 / 126) - 1 # 6 meses ultimos

        trayectorias = simular_gbm_capm_momentum(
          S0=precio_actual, 
          rf_annual=rf_annual, 
          beta=beta, 
          market_premium=market_premium, 
          vol_anual=vol_anual, 
          momentum_reciente=momentum_reciente, 
          dias=dias_proyeccion, 
          n_sim=n_simulaciones,           
        )

    # 4. Cálculo de Resultados
    precios_finales = trayectorias[-1]
    p_medio = np.mean(precios_finales)
    mediana = np.median(precios_finales)
    p5 = np.percentile(precios_finales, 5)
    p95 = np.percentile(precios_finales, 95)
    p15 = 0.95*precio_actual
    pprecio = (p_medio - precio_actual) / precio_actual

    print("-" * 55)
    print(f"Precio Actual (S0): ${precio_actual:.2f}")
    print(f"Precio Objetivo Medio (E[S_T]): ${p_medio:.2f}")
    print(f"Expectativa de subida/bajada: {pprecio*100:.2f} %")
    print(f"Mediana Esperada: ${mediana:.2f}")
    print(f"Intervalo de Confianza 90% (P5 - P95): ${p5:.2f} - ${p95:.2f}")
    print(f"Precio de salida (5% perdida): ${p15:.2f}") 

    resumen = {
        "ticker": ticker_symbol.upper(),
        "dias_proyeccion": dias_proyeccion,
        "n_simulaciones": n_simulaciones,
        "modelo": modelo,
        "curtosis_exceso": curtosis,
        "proporcion_saltos": prop_saltos,
        "beta": beta,
        "rf_anual": rf_annual,
        "drift_anual_capm": drift_anual_capm,
        "vol_anual": vol_anual,
        "precio_actual": precio_actual,
        "precio_medio": p_medio,
        "mediana": mediana,
        "p5": p5,
        "p95": p95,
        "expectativa_pct": pprecio * 100,
        "precio_salida_stop": p15,
    }
    return precios_finales, trayectorias, resumen

def _fila(df, nombres):
  """Devuelve la primera fila disponible de un estado financiero, ordenada
  cronológicamente (antigua -> reciente) y sin NaN. None si no existe."""
  if df is None or df.empty:
    return None
  for n in nombres:
    if n in df.index:
      serie = pd.to_numeric(df.loc[n], errors="coerce").dropna()
      if not serie.empty:
        return serie.sort_index()
  return None


def evaluar_calidad_fundamental(ticker):
  """Checks de calidad de negocio sobre los estados financieros anuales
  (yfinance suele dar 4-5 ejercicios).

  Retorna (puntos, n_criterios).
  """
  n_criterios = 5
  puntos = 0
  criterios = []
  print("\n--- Calidad del negocio (histórico anual) ---")

  try:
    inc = ticker.income_stmt
    cf = ticker.cashflow
    bs = ticker.balance_sheet
  except Exception as e:
    print(f"• Estados financieros no disponibles ({e}). 0/{n_criterios}")
    return 0, n_criterios, criterios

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

  # 13. ¿Vende más cada año y aguanta en los años malos?
  #     CAGR > 5%, como mucho 1 año de caída y ninguna caída peor del -10%.
  if revenue is not None and len(revenue) >= 3:
    anios = len(revenue) - 1
    cagr = (revenue.iloc[-1] / revenue.iloc[0]) ** (1 / anios) - 1 if revenue.iloc[0] > 0 else np.nan
    var = revenue.pct_change().dropna()
    caidas = int((var < 0).sum())
    peor = var.min()
    cond = cagr > 0.05 and caidas <= 1 and peor > -0.10
    puntos += cond
    print(
        f"• Ventas crecientes y resilientes: {cond} (CAGR {anios}a: {cagr*100:.1f}%"
        f" | Años en caída: {caidas}/{anios} | Peor año: {peor*100:.1f}%)"
    )
    _criterio(criterios, "Ventas crecientes y resilientes", cond,
              cagr=cagr, anios_caida=caidas, anios=anios, peor_anio=peor)
  else:
    print("• Ventas crecientes: datos insuficientes")
    _criterio(criterios, "Ventas crecientes y resilientes", False, nota="datos insuficientes")

  # 14. ¿Convierte ventas en EBIT sólido y estable?
  #     Margen EBIT medio >= 15%, mínimo >= 10% y desviación <= 5 p.p.
  if revenue is not None and ebit is not None:
    margen = (ebit / revenue).dropna()
    if len(margen) >= 3:
      cond = margen.mean() >= 0.15 and margen.min() >= 0.10 and margen.std() <= 0.05
      puntos += cond
      print(
          f"• Margen EBIT sólido y estable: {cond} (Medio: {margen.mean()*100:.1f}%"
          f" | Mín: {margen.min()*100:.1f}% | Desv: {margen.std()*100:.1f} p.p.)"
      )
      _criterio(criterios, "Margen EBIT sólido y estable", cond,
                medio=margen.mean(), minimo=margen.min(), desviacion=margen.std())
    else:
      print("• Margen EBIT estable: datos insuficientes")
      _criterio(criterios, "Margen EBIT sólido y estable", False, nota="datos insuficientes")
  else:
    print("• Margen EBIT estable: datos no disponibles")
    _criterio(criterios, "Margen EBIT sólido y estable", False, nota="datos no disponibles")

  # 15. ¿Entra dinero de verdad en la caja?
  #     OCF y FCF (OCF - CAPEX) positivos todos los años y
  #     conversión FCF acumulado / Beneficio Neto acumulado >= 80%.
  if ocf is not None and len(ocf) >= 3:
    capex_al = capex.reindex(ocf.index).fillna(0) if capex is not None else 0
    fcf = ocf + capex_al  # CAPEX viene con signo negativo en yfinance
    ocf_ok = bool((ocf > 0).all())
    fcf_ok = bool((fcf > 0).all())
    if net_income is not None:
      ni = net_income.reindex(fcf.index).dropna()
      conversion = fcf.loc[ni.index].sum() / ni.sum() if ni.sum() > 0 else np.nan
    else:
      conversion = np.nan
    cond = ocf_ok and fcf_ok and (np.isnan(conversion) or conversion >= 0.8)
    puntos += cond
    print(
        f"• Caja real (OCF y FCF > 0 todos los años, FCF/BN >= 80%): {cond}"
        f" (OCF+: {int((ocf > 0).sum())}/{len(ocf)} | FCF+: {int((fcf > 0).sum())}/{len(fcf)}"
        f" | Conversión FCF/BN: {conversion*100:.0f}%)"
    )
    _criterio(criterios, "Caja real (OCF y FCF > 0, FCF/BN >= 80%)", cond,
              anios_ocf_positivo=int((ocf > 0).sum()), anios_fcf_positivo=int((fcf > 0).sum()),
              anios=len(ocf), conversion_fcf_bn=conversion)
  else:
    print("• Caja real (OCF/FCF): datos insuficientes")
    _criterio(criterios, "Caja real (OCF y FCF > 0, FCF/BN >= 80%)", False, nota="datos insuficientes")

  # 16. ROIC = NOPAT / Capital Invertido (Deuda + Patrimonio - Caja)
  #     >15% sistemáticamente = calidad; <10% = crecer destruye valor.
  if ebit is not None and debt is not None and equity is not None:
    tasa = (tax / pretax).clip(0, 0.35) if (tax is not None and pretax is not None) else None
    capital = debt.add(equity, fill_value=np.nan)
    if cash is not None:
      capital = capital - cash.reindex(capital.index).fillna(0)
    capital = capital.where(capital > 0)  # patrimonio negativo -> ROIC no fiable
    fechas = ebit.index.intersection(capital.dropna().index)
    if len(fechas) >= 2:
      t = tasa.reindex(fechas).fillna(0.21) if tasa is not None else 0.21
      roic = (ebit.loc[fechas] * (1 - t) / capital.loc[fechas]).dropna()
      anios_15 = int((roic > 0.15).sum())
      cond = anios_15 >= len(roic) - 1 and roic.min() > 0.10
      puntos += cond
      roic_txt = " | ".join(f"{d.year}: {v*100:.1f}%" for d, v in roic.items())
      print(f"• ROIC > 15% sistemático: {cond} ({roic_txt})")
      _criterio(criterios, "ROIC > 15% sistemático", cond,
                roic_por_anio={str(d.year): v for d, v in roic.items()})
      if roic.median() < 0.10:
        print("  ⚠️  ROIC mediano < 10%: cuanto más crezca, más valor destruye.")
    else:
      print("• ROIC: capital invertido no fiable (patrimonio negativo o sin datos)")
      _criterio(criterios, "ROIC > 15% sistemático", False, nota="capital invertido no fiable")
  else:
    print("• ROIC: datos no disponibles")
    _criterio(criterios, "ROIC > 15% sistemático", False, nota="datos no disponibles")

  # 17. Dilución: nº de acciones no debe crecer > 1% anual (CAGR)
  if shares is not None and len(shares) >= 2 and shares.iloc[0] > 0:
    anios = len(shares) - 1
    dil = (shares.iloc[-1] / shares.iloc[0]) ** (1 / anios) - 1
    cond = dil <= 0.01
    puntos += cond
    sbc_txt = ""
    if sbc is not None and revenue is not None:
      sbc_rev = (sbc / revenue.reindex(sbc.index)).dropna()
      if not sbc_rev.empty:
        sbc_txt = f" | SBC/Ventas último año: {sbc_rev.iloc[-1]*100:.1f}%"
    print(
        f"• Sin dilución (acciones CAGR <= 1%): {cond}"
        f" (Variación anual acciones: {dil*100:+.2f}%{sbc_txt})"
    )
    _criterio(criterios, "Sin dilución (acciones CAGR <= 1%)", cond, variacion_anual_acciones=dil)
  else:
    print("• Dilución: datos no disponibles")
    _criterio(criterios, "Sin dilución (acciones CAGR <= 1%)", False, nota="datos no disponibles")

  return puntos, n_criterios, criterios


def evaluar_estrategia(ticker_symbol):
  print(f"\n{'='*40}\nAnalizando ticker: {ticker_symbol}\n{'='*40}")
  try:
    ticker = yf.Ticker(ticker_symbol)
    info = ticker.info
  except Exception as e:
    print(f"Error al obtener información de {ticker_symbol}: {e}")
    return {"ticker": ticker_symbol.upper(), "error": f"No se pudo obtener información: {e}"}

  criterios = []
  puntuacion = 0
  total_criterios = (
      14  # Criterios automatizables cuantitativamente vía yfinance
  )

  # 1. Market Cap > 2B
  market_cap = info.get("marketCap", 0)
  cond_market_cap = market_cap and market_cap > 2e9
  if cond_market_cap:
    puntuacion += 1
  print(
      f"• Market Cap > 2B: {cond_market_cap} (Actual:"
      f" {market_cap/1e9:.2f}B USD)"
  )
  _criterio(criterios, "Market Cap > 2B", cond_market_cap, valor=market_cap)

  # 2. PER entre 30 y 50
  per = info.get("trailingPE", None)
  cond_per = per is not None and 30 <= per <= 50
  if cond_per:
    puntuacion += 1
  print(f"• PER (30-50): {cond_per} (Actual: {per})")
  _criterio(criterios, "PER (30-50)", cond_per, valor=per)

  # Descarga de datos históricos para análisis técnico
  df = ticker.history(period="2y")
  if df.empty:
    print("❌ No hay suficientes datos históricos para análisis técnico.")
    return {"ticker": ticker_symbol.upper(), "error": "No hay datos históricos de precios",
            "criterios": criterios}

  # 3. SMA50 por encima de SMA200 (Tendencia alcista / Golden Cross)
  df["SMA50"] = df["Close"].rolling(window=50).mean()
  df["SMA200"] = df["Close"].rolling(window=200).mean()
  ultimo = df.iloc[-1]
  cond_sma = ultimo["SMA50"] > ultimo["SMA200"]
  if cond_sma:
    puntuacion += 1
  print(
      f"• SMA50 > SMA200: {cond_sma} (SMA50: {ultimo['SMA50']:.2f} | SMA200:"
      f" {ultimo['SMA200']:.2f})"
  )
  _criterio(criterios, "SMA50 > SMA200", cond_sma, sma50=ultimo["SMA50"], sma200=ultimo["SMA200"])

  # 4. RSI entre 40 y 75
  df["RSI"] = calcular_rsi(df["Close"])
  rsi_actual = df["RSI"].iloc[-1]
  cond_rsi = 40 < rsi_actual < 75
  if cond_rsi:
    puntuacion += 1
  print(f"• RSI (40-75): {cond_rsi} (Actual: {rsi_actual:.2f})")
  _criterio(criterios, "RSI (40-75)", cond_rsi, valor=rsi_actual)

  # 5. Rendimiento a 3 meses fuerte (Momentum)
  if len(df) >= 63:
    rend_3m = (df["Close"].iloc[-1] - df["Close"].iloc[-63]) / df[
        "Close"
    ].iloc[-63]
    cond_mom = rend_3m > 0
    if cond_mom:
      puntuacion += 1
    print(f"• Rendimiento 3M positivo: {cond_mom} ({rend_3m*100:.2f}%)")
    _criterio(criterios, "Rendimiento 3M positivo", cond_mom, valor=rend_3m)
  else:
    print("• Rendimiento 3M: Datos insuficientes")
    _criterio(criterios, "Rendimiento 3M positivo", False, nota="datos insuficientes")

  # 5.B Rendimiento a 1 mes fuerte (Momentum)
  if len(df) >= 31:
    rend_1m = (df["Close"].iloc[-1] - df["Close"].iloc[-31]) / df[
        "Close"
    ].iloc[-31]
    cond_mom1 = rend_1m > 0
    if cond_mom1:
      puntuacion += 1
    print(f"• Rendimiento 1M positivo: {cond_mom1} ({rend_1m*100:.2f}%)")
    _criterio(criterios, "Rendimiento 1M positivo", cond_mom1, valor=rend_1m)
  else:
    print("• Rendimiento 1M: Datos insuficientes")
    _criterio(criterios, "Rendimiento 1M positivo", False, nota="datos insuficientes")

# 5.C Fuerza Relativa vs Índice (S&P 500 / STOXX 600) > 80% de su rango anual
  try:
    divisa = info.get("currency", "USD")
    es_eeuu = (divisa == "USD") and ("." not in ticker_symbol)
    bench_symbol = "^GSPC" if es_eeuu else "^STOXX"

    # Descarga el historial del índice para el mismo periodo
    bench_df = yf.Ticker(bench_symbol).history(period="1y")

    if not df.empty and not bench_df.empty:
      # Alineamos ambas series por fecha para evitar descalces de días festivos
      # (se normaliza a fecha sin zona horaria: acción e índice pueden cotizar en husos distintos)
      stock_close = df["Close"].copy()
      bench_close = bench_df["Close"].copy()
      stock_close.index = stock_close.index.tz_localize(None).normalize()
      bench_close.index = bench_close.index.tz_localize(None).normalize()
      df_ratio = pd.DataFrame({
          "Stock": stock_close,
          "Bench": bench_close,
      }).dropna()

      if len(df_ratio) >= 126:  # Al menos 6 meses de datos
        # Cálculo del Ratio RS (Precio Acción / Precio Índice)
        ratio_rs = df_ratio["Stock"] / df_ratio["Bench"]

        rs_actual = ratio_rs.iloc[-1]
        rs_min = ratio_rs.min()
        rs_max = ratio_rs.max()

        # Posición porcentual del ratio en su rango histórico de 1 año
        if rs_max > rs_min:
          percentil_rs = ((rs_actual - rs_min) / (rs_max - rs_min)) * 100
        else:
          percentil_rs = 0.0

        cond_rs = percentil_rs >= 80.0
        if cond_rs:
          puntuacion += 1
        print(
            f"• Fuerza Relativa vs {bench_symbol} (>80% Rango 1Y): {cond_rs}"
            f" (Nivel Actual: {percentil_rs:.1f}%)"
        )
        _criterio(criterios, "Fuerza Relativa (>80% rango 1Y)", cond_rs,
                  benchmark=bench_symbol, valor=percentil_rs)
      else:
        print("• Fuerza Relativa: Datos insuficientes para alinear con índice")
        _criterio(criterios, "Fuerza Relativa (>80% rango 1Y)", False,
                  benchmark=bench_symbol, nota="datos insuficientes")
    else:
      print(f"• Fuerza Relativa: No se pudieron descargar datos de {bench_symbol}")
      _criterio(criterios, "Fuerza Relativa (>80% rango 1Y)", False,
                benchmark=bench_symbol, nota="sin datos del índice")

  except Exception as e:
    print(f"• Fuerza Relativa: No disponible ({e})")
    _criterio(criterios, "Fuerza Relativa (>80% rango 1Y)", False, nota=f"no disponible: {e}")

  # 6. Deuda Neta / EBITDA < 4 (por encima de 4x = zona de peligro)
  total_debt = info.get("totalDebt", 0) or 0
  total_cash = info.get("totalCash", 0) or 0
  ebitda = info.get("ebitda", None)
  deuda_neta = total_debt - total_cash
  if deuda_neta <= 0:
    deuda_neta_ebitda = deuda_neta / ebitda if ebitda and ebitda > 0 else 0.0
  else:
    deuda_neta_ebitda = (
        deuda_neta / ebitda if ebitda and ebitda > 0 else float("inf")
    )
  cond_deuda = deuda_neta_ebitda < 4
  if cond_deuda:
    puntuacion += 1
  print(
      f"• Deuda Neta / EBITDA < 4: {cond_deuda} (Ratio: {deuda_neta_ebitda:.2f}"
      f" | Deuda Neta: {deuda_neta/1e9:.2f}B)"
  )
  _criterio(criterios, "Deuda Neta / EBITDA < 4", cond_deuda,
            valor=deuda_neta_ebitda, deuda_neta=deuda_neta)

  # 7. ROE y ROA altos (ROE > 10%, ROA > 5%)
  roe = info.get("returnOnEquity", 0) or 0
  roa = info.get("returnOnAssets", 0) or 0
  cond_rentabilidad = roe > 0.10 and roa > 0.05
  if cond_rentabilidad:
    puntuacion += 1
  print(
      f"• ROE (>10%) y ROA (>5%): {cond_rentabilidad} (ROE: {roe*100:.2f}% |"
      f" ROA: {roa*100:.2f}%)"
  )
  _criterio(criterios, "ROE > 10% y ROA > 5%", cond_rentabilidad, roe=roe, roa=roa)

  # 8. Presencia de Cash (Free Cash Flow positivo)
  fcf = info.get("freeCashflow", 0)
  cond_cash = fcf is not None and fcf > 0
  if cond_cash:
    puntuacion += 1
  print(f"• Cash / FCF positivo: {cond_cash} (FCF: {fcf})")
  _criterio(criterios, "FCF positivo", cond_cash, valor=fcf)

  # 9. Analistas recomiendan compra
  rec_key = info.get("recommendationKey", "")
  cond_analistas = rec_key in ["buy", "strong_buy"]
  if cond_analistas:
    puntuacion += 1
  print(
      f"• Recomendación de analistas (Compra): {cond_analistas} (Consenso:"
      f" {rec_key})"
  )
  _criterio(criterios, "Analistas recomiendan compra", cond_analistas, valor=rec_key)

# 10. Sin resultados inminentes (Próximos 14 días)
  try:
    calendar = ticker.calendar
    inminente = False
    fechas_earnings = []

    if calendar is not None:
      # 1. Si yfinance devuelve un diccionario
      if isinstance(calendar, dict):
        fechas_earnings = calendar.get("Earnings Date", [])

      # 2. Si yfinance devuelve un DataFrame
      elif isinstance(calendar, pd.DataFrame) and not calendar.empty:
        if "Earnings Date" in calendar.index:
          fechas_earnings = calendar.loc["Earnings Date"].tolist()
        elif "Earnings Date" in calendar.columns:
          fechas_earnings = calendar["Earnings Date"].tolist()

      # Aseguramos que sea una lista itenable
      if not isinstance(fechas_earnings, (list, pd.Series, np.ndarray)):
        fechas_earnings = [fechas_earnings]

      # Comprobación de fechas
      hoy = pd.Timestamp.today().normalize()
      for f in fechas_earnings:
        if pd.notna(f):
          # Convertimos a timestamp, eliminamos zona horaria y quitamos la hora
          d_ts = pd.to_datetime(f).tz_localize(None).normalize()
          dias_restantes = (d_ts - hoy).days
          if 0 <= dias_restantes <= 14:
            inminente = True
            break

    cond_earnings = not inminente
  except Exception:
    # Si no hay datos (muy común en empresas europeas o chinas), asumimos True
    cond_earnings = True

  if cond_earnings:
    puntuacion += 1
  print(f"• Sin resultados inminentes (<14 días): {cond_earnings}")
  _criterio(criterios, "Sin resultados inminentes (<14 días)", cond_earnings)

  # 11. Crecimiento de Ingresos constante (últimos 2 años vía info o financiales)
  rev_growth = info.get("revenueGrowth", 0) or 0
  cond_rev = rev_growth > 0.10
  if cond_rev:
    puntuacion += 1
  print(f"• Crecimiento de ingresos YoY > 10%: {cond_rev} ({rev_growth*100:.2f}%)")
  _criterio(criterios, "Crecimiento de ingresos YoY > 10%", cond_rev, valor=rev_growth)

# 12. Margen Operativo Fuerte (>15%)
  op_margin = info.get("operatingMargins", 0) or 0
  cond_margin = op_margin > 0.15
  if cond_margin:
    puntuacion += 1
  print(f"• Margen Operativo > 15%: {cond_margin} (Actual: {op_margin*100:.2f}%)")
  _criterio(criterios, "Margen Operativo > 15%", cond_margin, valor=op_margin)

  # 13-17. Calidad fundamental plurianual (estados financieros anuales)
  puntos_fund, n_fund, criterios_fund = evaluar_calidad_fundamental(ticker)
  puntuacion += puntos_fund
  total_criterios += n_fund

  # Evaluación del umbral
  porcentaje = (puntuacion / total_criterios) * 100
  print(f"\n--- Resultado Cuantitativo ---")
  print(f"Puntuación: {puntuacion}/{total_criterios} ({porcentaje:.1f}%)")

  if porcentaje >= 80:
    print(
        "✅ Supera el umbral del 80%. Apto para profundizar en la revisión"
        " cualitativa (liderazgo de sector, cambios gerenciales, compras de"
        " insiders)."
    )
  elif porcentaje >= 70:
    print(
        "🟠 Alcanza el 70% : posible candidato, hacer un estudio"
        " cuantitativas."
    )    
  else:
    print(
        "❌ No alcanza el 80% requerido por la estrategia en métricas"
        " cuantitativas."
    )

  if porcentaje >= 80:
    veredicto = "apto"
  elif porcentaje >= 70:
    veredicto = "posible_candidato"
  else:
    veredicto = "no_apto"

  return {
      "ticker": ticker_symbol.upper(),
      "nombre": info.get("longName") or info.get("shortName"),
      "divisa": info.get("currency"),
      "puntuacion": puntuacion,
      "total_criterios": total_criterios,
      "porcentaje": porcentaje,
      "veredicto": veredicto,
      "criterios": criterios,
      "calidad_fundamental": criterios_fund,
  }


if __name__ == "__main__":
  # Ejemplos de prueba (ASML en Euronext Amsterdam, LVMH en París, Microsoft en EEUU)
#  lista_tickers = ["ASML.AS", "MC.PA", "MSFT", "BC.MI", "MONC.MI"]
#  lista_tickers = ["TTE.PA", "NESTE.HE","REP.MC"]
#  lista_tickers = ["REP.MC"]
#  lista_tickers = ["ANET", "NVDA", "GOOGL", "FLEX"]
  
#  lista_tickers = ["NET", "FCX", "SNOW", "MRVL", "DELL", "CRWD", "TER", "SMTC", "RBRK"]
  lista_tickers = ["DELL", "TER", "SMTC"]

  
  for t in lista_tickers:
    evaluar_estrategia(t)
    print("\n" + "=" * 55)
    print(f"PREVISIÓN A 6 MESES:") 
    print("=" * 55)
    precios_finales, trayectorias, _ = simular_proyeccion_adaptativa(t)
    print("\n" + "=" * 55)
    print(f"PREVISIÓN A 1 AÑO:") 
    print("=" * 55)
    precios_finales, trayectorias, _ = simular_proyeccion_adaptativa(t,dias_proyeccion=252)
