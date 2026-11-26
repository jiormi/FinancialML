# Stock Screener

A web app that screens listed companies against a 19-criterion quantitative strategy and projects their price with Monte Carlo simulation. Data comes from Yahoo Finance via [yfinance](https://github.com/ranaroussi/yfinance).

> **Disclaimer:** personal, educational project. Nothing it shows is financial advice.

![Ranking and projection](docs/summary.png)

## What it does

For every ticker you give it (e.g. `DELL, ASML.AS, MC.PA`):

- **Scores 19 criteria** and returns a verdict: *pass* (≥ 80%), *candidate* (≥ 70%) or *fail*.
  - **Market and technicals:** market cap > 2B, P/E between 30 and 50, SMA50 > SMA200, RSI between 40 and 75, positive 1- and 3-month returns, relative strength vs the S&P 500 / STOXX 600.
  - **Balance sheet and profitability:** net debt / EBITDA < 4, ROE > 10% and ROA > 5%, positive FCF, analyst consensus, no earnings in the next 14 days, revenue growth > 10%, operating margin > 15%.
  - **Business quality (annual history):** growing and resilient revenue, stable EBIT margin, real cash conversion, ROIC consistently > 15%, and no share dilution.
- **Projects the price** 3, 6 or 12 months out with 2,000–50,000 simulations. The model is picked automatically: Merton jump-diffusion if the series has fat tails or jumps, otherwise GBM with a CAPM drift plus momentum.
- **Charts every criterion against its threshold:** price and moving averages, RSI, relative strength, revenue, margins, cash, ROIC, dilution…

| Technical charts | Fundamental charts |
|---|---|
| ![](docs/technical-charts.png) | ![](docs/fundamental-charts.png) |

## Getting started

All you need is [Docker](https://www.docker.com/products/docker-desktop/).

**Option A: pre-built image** (fastest):

```bash
docker run -d -p 8001:8001 --name screener ghcr.io/jiormi/stock-screener:latest
```

**Option B: build from source:**

```bash
git clone https://github.com/jiormi/FinancialML.git
cd FinancialML/Investing
docker compose up -d --build
```

Either way, open **http://localhost:8001**. If the port is taken, use another one: `-p 9000:8001` with option A, or `HOST_PORT=9000 docker compose up -d` with option B.

**Without Docker** (Python 3.11+):

```bash
pip install -r requirements.txt
python api.py            # http://127.0.0.1:8001
```

## Stop, update and uninstall

With `-d` the app keeps running in the background even if you close the terminal or the browser. When idle it uses little (about 200 MB of RAM and almost no CPU), but you will usually want to stop it when you are not using it.

| I want to… | Option A (`docker run`) | Option B (`docker compose`, from `Investing/`) |
|---|---|---|
| Stop it for now | `docker stop screener` | `docker compose stop` |
| Use it again (no download) | `docker start screener` | `docker compose start` |
| Remove the container | `docker rm -f screener` | `docker compose down` |
| Uninstall completely (frees ~700 MB) | `docker rm -f screener`<br>`docker rmi ghcr.io/jiormi/stock-screener` | `docker compose down --rmi all` |

**Update to the latest version:**

```bash
# Option A
docker rm -f screener
docker pull ghcr.io/jiormi/stock-screener
docker run -d -p 8001:8001 --name screener ghcr.io/jiormi/stock-screener

# Option B
git pull
docker compose up -d --build
```

**Good to know:**

- Quitting Docker Desktop stops all containers, so that is another way to shut the app down.
- With option A the app **does not start by itself** after a reboot: run `docker start screener`. If you want it to always start with Docker, add `--restart unless-stopped` to `docker run`. Option B already does this by default: it restarts on its own until you stop it with `docker compose stop` or `down`.

## API

The web UI is built on a REST API that you can also call directly. Interactive docs live at `http://localhost:8001/docs`.

| Method | Path | Description |
|---|---|---|
| `GET` | `/analysis?tickers=DELL,TER&horizons=126,252&n_simulations=10000` | Analyse a group of companies and return a ranking |
| `POST` | `/analysis` with `{"tickers": [...], "horizons": [126], "n_simulations": 5000}` | Same thing, with a JSON body |
| `GET` | `/analysis/{ticker}` | A single company |
| `GET` | `/charts/{ticker}` | Historical series of every criterion |

Results are kept in memory for 15 minutes to avoid repeated downloads.

You can also share a specific query as a link: `http://localhost:8001/?tickers=DELL,TER&hz=126,252&open=DELL&tab=technical`.

## Project layout

| File | Contents |
|---|---|
| `screener.py` | Strategy criteria and Monte Carlo simulations. Also runs standalone: `python screener.py` |
| `charts.py` | Historical series of each criterion, for the charts |
| `api.py` | FastAPI API and web UI server |
| `static/index.html` | Web UI (HTML + JS, no dependencies) |
| `portfolio_analyzer.py` | Standalone script: portfolio VaR, Sharpe optimisation and Monte Carlo (not part of the app) |

## Limitations

- yfinance is not an official Yahoo API and is meant for personal use. Data is sometimes missing, especially financial statements for non-US companies; in that case the criterion counts as failed and the app shows why.
- The projections are simulations of stochastic models calibrated on 2 years of history. They are not forecasts.
