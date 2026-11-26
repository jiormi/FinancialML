"""Figuras e informe (Markdown + HTML autocontenido + JSON)."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .pipeline import ResearchResults  # noqa: E402
from .uncertainty import rolling_coverage  # noqa: E402

# Paleta categórica validada (orden fijo) + tintas de texto
C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100",
     "magenta": "#e87ba4", "green": "#008300", "violet": "#6250d6", "red": "#e34948"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
MODEL_COLORS = {"garch": C["blue"], "har": C["orange"], "har_garch_hawkes": C["aqua"],
                "gbm": C["yellow"], "symbolic": C["violet"]}

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.4, "font.size": 9.5,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.dpi": 150, "savefig.bbox": "tight",
})


def _fig_volatility(res: ResearchResults, out: Path) -> Path:
    d = res.daily
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True, height_ratios=[1.3, 1])
    a1.plot(d.index, d["ret"] * 100, color=INK2, lw=0.6, alpha=0.8, label="Rentabilidad diaria (%)")
    a1.plot(d.index, 2 * d["sigma_t"] * 100, color=C["blue"], lw=1.2, label="±2σ GARCH (t|t-1)")
    a1.plot(d.index, -2 * d["sigma_t"] * 100, color=C["blue"], lw=1.2)
    dn, up = d[d["event_down"]], d[d["event_up"]]
    a1.scatter(dn.index, dn["ret"] * 100, s=16, color=C["red"], zorder=3, label="Evento caída", edgecolor=SURF, lw=0.8)
    a1.scatter(up.index, up["ret"] * 100, s=16, color=C["green"], zorder=3, label="Evento subida", edgecolor=SURF, lw=0.8)
    a1.set_title("Rentabilidades, banda GARCH y eventos extremos")
    a1.set_ylabel("%")
    a1.legend(loc="lower left", ncol=4, fontsize=8.5)
    a2.plot(d.index, d["hawkes_down"], color=C["red"], label="λ caídas")
    a2.plot(d.index, d["hawkes_up"], color=C["green"], label="λ subidas")
    a2.set_title("Intensidad de Hawkes (eventos/día)")
    a2.legend(loc="upper left", ncol=2)
    test_start = pd.Timestamp(res.summary["sample"]["test_start"])
    for a in (a1, a2):
        a.axvline(test_start, color=INK2, ls="--", lw=0.9)
    a2.annotate("inicio test", (test_start, a2.get_ylim()[1]), xytext=(4, -12),
                textcoords="offset points", color=INK2, fontsize=8.5)
    p = out / "fig1_volatility_events.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def _fig_forecasts(res: ResearchResults, out: Path) -> Path:
    o = res.oos
    band = res.bands["gbm_aci"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True, height_ratios=[1.4, 1])
    a1.fill_between(band.index, band["lo"], band["hi"], color=C["yellow"], alpha=0.22, lw=0,
                    label="Intervalo 90% GBM + ACI (MAPIE)")
    a1.plot(o.index, o["target"], color=INK2, lw=0.7, label="log RV realizada (t+1..t+h)")
    a1.plot(o.index, o["garch"], color=C["blue"], label="GARCH")
    a1.plot(o.index, o["symbolic"], color=C["violet"], label="Simbólico")
    a1.set_title("Previsión fuera de muestra de la varianza realizada")
    a1.set_ylabel("log varianza")
    a1.legend(loc="upper left", ncol=4, fontsize=8.5)
    cl = res.summary["config"]["uncertainty"]["confidence_level"]
    for name, col in (("gbm_split", C["orange"]), ("gbm_aci", C["yellow"]), ("linear_aci", C["aqua"])):
        a2.plot(o.index, rolling_coverage(o["target"], res.bands[name]), color=col, label=name)
    a2.axhline(cl, color=INK, lw=0.9, ls="--")
    a2.annotate(f"nominal {cl:.0%}", (o.index[-1], cl), xytext=(4, 0), textcoords="offset points",
                fontsize=8.5, color=INK2, va="center")
    a2.set_ylim(0.5, 1.02)
    a2.set_title("Cobertura móvil (60 días) de los intervalos conformales")
    a2.legend(loc="lower left", ncol=3)
    p = out / "fig2_forecasts_intervals.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def _fig_models(res: ResearchResults, out: Path) -> Path:
    tbl = pd.DataFrame(res.summary["forecast_oos"]).T.sort_values("mse_log")
    eq = res.equations
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    y = np.arange(len(tbl))
    # gráfico de puntos: las diferencias son pequeñas y una barra recortada engañaría
    a1.hlines(y, tbl["mse_log"].min() * 0.97, tbl["mse_log"], color=GRID, lw=1.2)
    a1.scatter(tbl["mse_log"], y, s=60, color=[MODEL_COLORS.get(m, INK2) for m in tbl.index],
               zorder=3, edgecolor=SURF, lw=1.5)
    a1.set_yticks(y, tbl.index)
    a1.invert_yaxis()
    for yi, v in zip(y, tbl["mse_log"]):
        a1.annotate(f"{v:.3f}", (v, yi), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK)
    a1.set_title("MSE fuera de muestra (log RV) — menor es mejor")
    lo, hi = tbl["mse_log"].min(), tbl["mse_log"].max()
    a1.set_xlim(lo * 0.97, hi + (hi - lo) * 0.25)
    a1.grid(axis="y", visible=False)
    a2.plot(eq["complexity"], eq["loss"], marker="o", ms=5, color=C["violet"], label="mejor ecuación por complejidad")
    sel = eq[eq["complexity"] == res.summary["symbolic"]["complexity"]]
    if len(sel):
        a2.scatter(sel["complexity"], sel["loss"], s=110, facecolor="none", edgecolor=INK, lw=1.4,
                   zorder=4, label="seleccionada")
    a2.set_title(f"Frente de Pareto simbólico ({res.summary['symbolic']['backend']})")
    a2.set_xlabel("complejidad")
    a2.set_ylabel("pérdida (validación)")
    a2.legend(loc="upper left", fontsize=8.5)
    p = out / "fig3_models_pareto.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def _md_table(d: dict, cols: list[str]) -> str:
    rows = ["| modelo | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for k, v in d.items():
        rows.append(f"| {k} | " + " | ".join(f"{v[c]:.4f}" for c in cols) + " |")
    return "\n".join(rows)


def build_markdown(res: ResearchResults, figs: list[Path]) -> str:
    s = res.summary
    vol, hk, spa, unc = s["volatility"], s["hawkes"], s["spa_vs_garch"], s["uncertainty"]
    b = vol["bootstrap"]
    used = s["backends_used"]
    lines = [
        "# Informe de investigación cuantitativa — volatilidad, eventos e incertidumbre", "",
        f"Muestra {s['sample']['start']} → {s['sample']['end']} ({s['sample']['n_days']} días). "
        f"Train hasta {s['sample']['train_end']}, test desde {s['sample']['test_start']}. "
        f"Objetivo: log de la varianza realizada media de los próximos {s['sample']['horizon_days']} días.", "",
        "**Backends usados:** " + ", ".join(f"{k} → `{v}`" for k, v in used.items()), "",
        "## 1. Volatilidad (arch)", "",
        "Parámetros GJR-GARCH-t (rentabilidades en %): "
        + ", ".join(f"{k}={v:.4g}" for k, v in vol["params"].items()) + ".",
        f"Persistencia {vol['diagnostics']['persistence']:.3f}, vida media de un shock "
        f"{vol['diagnostics']['half_life_days']:.1f} días.", "",
        f"- Volatilidad anualizada {b['ann_vol']['estimate']:.1%} "
        f"(IC95% bootstrap estacionario {b['ann_vol']['ci_low']:.1%} – {b['ann_vol']['ci_high']:.1%})",
        f"- Sharpe anualizado {b['sharpe']['estimate']:.2f} "
        f"(IC95% {b['sharpe']['ci_low']:.2f} – {b['sharpe']['ci_high']:.2f})", "",
        f"![]({figs[0].name})", "",
        "## 2. Clustering de eventos (tick / Hawkes)", "",
        f"Decaimiento elegido β={hk['decay_beta_per_day']} /día (vida media del núcleo "
        f"{hk['kernel_half_life_days']:.1f} días). Ratio de ramificación (endogeneidad) "
        f"**{hk['branching_ratio']:.2f}**: fracción de eventos extremos explicada por eventos previos.", "",
        "Matriz de excitación a_ij: " + ", ".join(f"{k}={v}" for k, v in hk["adjacency"].items()) + ".",
        "Bondad de ajuste (KS del compensador vs Exp(1)): "
        + ", ".join(f"{k} p={v['ks_pvalue']}" for k, v in hk["goodness_of_fit"].items()) + ".", "",
        "## 3. Relación funcional descubierta (PySR)", "",
        f"`{s['symbolic']['expression']}`", "",
        "## 4. Comparación de modelos fuera de muestra", "",
        _md_table(s["forecast_oos"], ["mse_log", "qlike", "r2_log"]), "",
        f"Test de superioridad frente a GARCH ({spa['backend']}): p-valor consistente "
        f"**{spa['pvalue_consistent']:.3f}**"
        + (" → ningún modelo bate al GARCH de forma significativa." if spa["pvalue_consistent"] > 0.05
           else " → al menos un modelo mejora al GARCH de forma significativa."), "",
        f"![]({figs[1].name})", "", f"![]({figs[2].name})", "",
        "## 5. Incertidumbre (MAPIE)", "",
        "| método | cobertura | anchura media |", "|---|---|---|",
        *[f"| {k} | {v['coverage']:.1%} | {v['mean_width']:.2f} |" for k, v in unc.items()], "",
        f"Nivel nominal {s['config']['uncertainty']['confidence_level']:.0%}. El split conformal "
        "asume intercambiabilidad entre calibración y test; ACI corrige online la deriva de régimen.", "",
    ]
    return "\n".join(lines)


def write_report(res: ResearchResults, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    figs = [_fig_volatility(res, out), _fig_forecasts(res, out), _fig_models(res, out)]
    md = build_markdown(res, figs)
    (out / "report.md").write_text(md, encoding="utf-8")
    (out / "results.json").write_text(json.dumps(res.summary, indent=2, default=str), encoding="utf-8")
    res.oos.join(pd.concat({k: v for k, v in res.bands.items()}, axis=1).set_axis(
        [f"{a}_{b}" for a, b in pd.concat(res.bands, axis=1).columns], axis=1)).to_csv(out / "oos_predictions.csv")
    res.daily.to_csv(out / "daily_features.csv")
    res.equations.to_csv(out / "symbolic_equations.csv", index=False)
    html = _to_html(md, out)
    (out / "report.html").write_text(html, encoding="utf-8")
    return {"markdown": out / "report.md", "html": out / "report.html", "json": out / "results.json"}


def _to_html(md: str, out: Path) -> str:
    import re

    body = []
    in_table = False
    for line in md.splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if set("".join(cells)) <= set("-"):
                continue
            tag = "th" if not in_table else "td"
            if not in_table:
                body.append("<table>")
                in_table = True
            body.append("<tr>" + "".join(f"<{tag}>{_inline(c)}</{tag}>" for c in cells) + "</tr>")
            continue
        if in_table:
            body.append("</table>")
            in_table = False
        if m := re.match(r"!\[\]\((.+)\)", line):
            b64 = base64.b64encode((out / m.group(1)).read_bytes()).decode()
            body.append(f'<img alt="{m.group(1)}" src="data:image/png;base64,{b64}">')
        elif line.startswith("# "):
            body.append(f"<h1>{_inline(line[2:])}</h1>")
        elif line.startswith("## "):
            body.append(f"<h2>{_inline(line[3:])}</h2>")
        elif line.startswith("- "):
            body.append(f"<p class='li'>• {_inline(line[2:])}</p>")
        elif line.strip():
            body.append(f"<p>{_inline(line)}</p>")
    if in_table:
        body.append("</table>")
    css = ("body{font:15px/1.55 system-ui,sans-serif;max-width:980px;margin:32px auto;padding:0 16px;"
           f"color:{INK};background:{SURF}}}h1{{font-size:24px}}h2{{margin-top:32px;font-size:18px}}"
           "img{max-width:100%;margin:12px 0}table{border-collapse:collapse;margin:12px 0}"
           f"td,th{{padding:4px 12px;border-bottom:1px solid {GRID};text-align:right}}"
           "td:first-child,th:first-child{text-align:left}code{background:#f0efec;padding:2px 5px;border-radius:4px}"
           "p.li{margin:2px 0}")
    return f"<!doctype html><meta charset='utf-8'><title>Quant research report</title><style>{css}</style>" + "\n".join(body)


def _inline(t: str) -> str:
    import html
    import re

    t = html.escape(t)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    return t
