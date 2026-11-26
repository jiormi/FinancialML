# Informe de investigación cuantitativa — volatilidad, eventos e incertidumbre

Muestra 2014-01-01 → 2025-07-01 (3000 días). Train hasta 2022-01-18, test desde 2022-01-19. Objetivo: log de la varianza realizada media de los próximos 5 días.

**Backends usados:** volatility → `fallback-scipy`, hawkes → `fallback-mle`, symbolic → `fallback-stlsq`, uncertainty → `mapie.SplitConformalRegressor`

## 1. Volatilidad (arch)

Parámetros GJR-GARCH-t (rentabilidades en %): mu=0.02999, omega=0.169, alpha=0.1883, gamma=0.03431, beta=0.7679, nu=2.495.
Persistencia 0.973, vida media de un shock 25.7 días.

- Volatilidad anualizada 18.5% (IC95% bootstrap estacionario 16.4% – 20.5%)
- Sharpe anualizado -0.67 (IC95% -1.31 – -0.02)

![](fig1_volatility_events.png)

## 2. Clustering de eventos (tick / Hawkes)

Decaimiento elegido β=0.1 /día (vida media del núcleo 6.9 días). Ratio de ramificación (endogeneidad) **0.24**: fracción de eventos extremos explicada por eventos previos.

Matriz de excitación a_ij: down<-down=0.2156, down<-up=0.1133, up<-down=0.0572, up<-up=0.0.
Bondad de ajuste (KS del compensador vs Exp(1)): down p=0.7227, up p=0.5622.

## 3. Relación funcional descubierta (PySR)

`-12.56 - 10.69·log(1+|log_rv5|) - 0.1286·log_rv22^2 + 13.52·log(1+|log_rv22|) + 0.08639·log_rv5*log_rv22`

## 4. Comparación de modelos fuera de muestra

| modelo | mse_log | qlike | r2_log |
|---|---|---|---|
| symbolic | 0.9210 | 0.6918 | 0.2589 |
| garch | 0.9557 | 0.7741 | 0.2310 |
| gbm | 0.9666 | 0.7921 | 0.2222 |
| har_garch_hawkes | 0.9711 | 0.7908 | 0.2186 |
| har | 0.9752 | 0.7887 | 0.2153 |

Test de superioridad frente a GARCH (fallback-DM-Bonferroni): p-valor consistente **0.402** → ningún modelo bate al GARCH de forma significativa.

![](fig2_forecasts_intervals.png)

![](fig3_models_pareto.png)

## 5. Incertidumbre (MAPIE)

| método | cobertura | anchura media |
|---|---|---|
| gbm_split | 95.4% | 4.23 |
| linear_split | 95.6% | 4.41 |
| symbolic_split | 95.8% | 4.35 |
| linear_aci | 90.8% | 3.59 |
| gbm_aci | 90.2% | 3.51 |

Nivel nominal 90%. El split conformal asume intercambiabilidad entre calibración y test; ACI corrige online la deriva de régimen.
