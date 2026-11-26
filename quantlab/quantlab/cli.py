"""CLI:  python -m quantlab run [--csv precios.csv | --ticker SPY | --synthetic] --out resultados/

       python -m quantlab doctor     # qué librerías están disponibles
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from . import backends
from .config import PipelineConfig


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="quantlab", description="Pipeline de research cuantitativo")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="estado de arch / tick / PySR / MAPIE")

    run = sub.add_parser("run", help="ejecuta el pipeline completo")
    src = run.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", help="CSV/Parquet con columnas de fecha y precio")
    src.add_argument("--ticker", help="descarga con yfinance (opcional)")
    src.add_argument("--synthetic", action="store_true", help="datos sintéticos GARCH + saltos Hawkes")
    run.add_argument("--date-col", default="date")
    run.add_argument("--price-col", default="close")
    run.add_argument("--start", default="2005-01-01", help="inicio para --ticker")
    run.add_argument("--n", type=int, default=3000, help="días para --synthetic")
    run.add_argument("--out", default="results")
    run.add_argument("--horizon", type=int, default=5)
    run.add_argument("--test-fraction", type=float, default=0.3)
    run.add_argument("--threshold", type=float, default=2.0, help="umbral |z| de evento extremo")
    run.add_argument("--confidence", type=float, default=0.9)
    run.add_argument("--pysr-iterations", type=int, default=40)
    run.add_argument("--force-fallback", nargs="*", default=[], choices=["arch", "tick", "pysr", "mapie"],
                     help="fuerza la implementación propia de estos bloques")
    run.add_argument("-v", "--verbose", action="store_true")

    a = ap.parse_args(argv)
    if a.cmd == "doctor":
        for b in backends.report():
            flag = "OK " if b["available"] else "-- "
            print(f"{flag} {b['package']:<6} {b['version'] or 'no instalado':<14} {b['role']}")
        return 0

    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    from .data import load_prices, load_yahoo, synthetic_returns
    from .pipeline import ResearchPipeline
    from .report import write_report

    if a.csv:
        r = load_prices(a.csv, a.date_col, a.price_col)
    elif a.ticker:
        r = load_yahoo(a.ticker, a.start)
    else:
        r = synthetic_returns(a.n)

    cfg = PipelineConfig(horizon=a.horizon, test_fraction=a.test_fraction)
    cfg.events.threshold = a.threshold
    cfg.uncertainty.confidence_level = a.confidence
    cfg.symbolic.niterations = a.pysr_iterations
    res = ResearchPipeline(cfg, force_fallback=tuple(a.force_fallback)).run(r)
    paths = write_report(res, a.out)
    s = res.summary
    print(json.dumps({"backends_used": s["backends_used"],
                      "oos_mse_log": {k: v["mse_log"] for k, v in s["forecast_oos"].items()},
                      "spa_pvalue": s["spa_vs_garch"]["pvalue_consistent"],
                      "hawkes_branching_ratio": s["hawkes"]["branching_ratio"],
                      "symbolic": s["symbolic"]["expression"],
                      "report": str(paths["html"])}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
