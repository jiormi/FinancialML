# quantlab — pipeline de research cuantitativo (arch · tick · PySR · MAPIE)

Un único flujo que encadena las cuatro librerías sobre una pregunta concreta:
**¿se puede prever la varianza realizada de los próximos *h* días mejor que con un GARCH, y con qué incertidumbre?**

| Bloque | Librería | Qué hace en el pipeline | Fallback si no está instalada |
|---|---|---|---|
| Volatilidad | `arch` | GJR-GARCH-t ajustado solo en train; filtra σ²(t+1\|t) y la previsión media a *h* días en toda la muestra con parámetros congelados. ADF/KPSS, ARCH-LM, IC por bootstrap estacionario, **test SPA de Hansen** contra el GARCH | MLE propio con scipy; Diebold-Mariano HAC + Bonferroni |
| Eventos | `tick` | Eventos = \|r/σ_GARCH(t\|t-1)\| > umbral, separados en caídas/subidas. Hawkes bivariante con núcleo exponencial (β elegido por verosimilitud), ratio de ramificación, test KS del compensador, intensidad diaria como predictor | MLE propio con gradiente analítico |
| Forma funcional | `PySR` | Busca una fórmula cerrada `log RV(t+1..t+h) = f(GARCH, HAR, Hawkes)` y devuelve el frente de Pareto complejidad/pérdida | Regresión dispersa STLSQ sobre una biblioteca de términos (solo para probar; no es búsqueda simbólica real) |
| Incertidumbre | `MAPIE` | Intervalos split conformal (GBM, lineal, fórmula simbólica) y **ACI** online con block bootstrap; cobertura y anchura fuera de muestra | Split conformal y ACI propios |

Modelos comparados fuera de muestra: GARCH (benchmark), HAR-log, HAR+GARCH+Hawkes lineal, GBM monótono y fórmula simbólica. Pérdidas: MSE en log y QLIKE.

## Instalación

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"          # arch, tick, pysr, mapie, yfinance
python -c "import pysr"          # la primera vez descarga e instala Julia (~minutos)
python -m quantlab doctor        # comprueba qué backends están activos
```

`tick` publica ruedas para Python 3.11–3.14 en la 0.8.x; en macOS ARM, si no hubiera rueda, usa Python 3.11/3.12.

## Uso

```bash
# Datos sintéticos (GARCH + saltos auto-excitados) para validar el montaje
python -m quantlab run --synthetic --out results_demo -v

# Tus datos: CSV con columnas de fecha y precio
python -m quantlab run --csv precios.csv --date-col date --price-col close --out results_spx

# Yahoo Finance
python -m quantlab run --ticker ^GSPC --start 2005-01-01 --horizon 5 --threshold 2.5 --pysr-iterations 100

# Forzar implementaciones propias (p. ej. para comparar con la librería)
python -m quantlab run --synthetic --force-fallback pysr tick
```

Desde Python:

```python
from quantlab import PipelineConfig, ResearchPipeline
from quantlab.data import load_yahoo
from quantlab.report import write_report

cfg = PipelineConfig(horizon=5)
cfg.symbolic.unary_operators = ("log", "sqrt", "exp")
res = ResearchPipeline(cfg).run(load_yahoo("^GSPC"))
res.summary["spa_vs_garch"], res.summary["hawkes"]["branching_ratio"]
write_report(res, "results_spx")
```

Salidas en `--out`: `report.html` (autocontenido), `report.md`, `results.json`, `oos_predictions.csv` (objetivo, predicciones y bandas), `daily_features.csv`, `symbolic_equations.csv` y tres figuras.

## Decisiones de diseño (anti look-ahead)

- Un único corte temporal `cut`: el GARCH se estima con `last_obs=cut`, el Hawkes con eventos `< cut`, y las filas de train son las que tienen el objetivo completamente antes de `cut` (embargo de *h* días).
- Los predictores del día *t* solo usan información hasta el cierre de *t* (σ²(t+1\|t), RV pasadas, intensidad con eventos ≤ t).
- La fórmula simbólica se ajusta en la parte "fit" del train y se calibra con la parte final, sin reutilizar datos.
- En ACI, la actualización con la etiqueta de *t* se retrasa *h* días (no se conoce antes).
- El GBM lleva restricción monótona creciente: sin ella usaba la cola casi constante de la intensidad de Hawkes como reloj de régimen y su MSE fuera de muestra se duplicaba.

## Tests

```bash
pip install -e ".[dev]" && pytest -q
```

Comprueban que los fallbacks recuperan parámetros simulados (Hawkes por Ogata, GARCH) y el pipeline de punta a punta con y sin las librerías.

## Extensiones naturales

- Datos intradía: pasar timestamps reales de eventos (órdenes, trades) a `HawkesModel` en lugar de días con jitter; probar `HawkesSumExpKern` o `HawkesEM` de tick.
- Sustituir el objetivo por rentabilidades o spreads y reutilizar los bloques PySR + MAPIE.
- Añadir el MCS (`arch.bootstrap.MCS`) para el conjunto de modelos superiores.
