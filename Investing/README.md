# Screener de Inversión

Aplicación web para filtrar empresas cotizadas con una estrategia cuantitativa de 19 criterios y proyectar su precio con simulación Monte Carlo. Los datos se descargan de Yahoo Finance mediante [yfinance](https://github.com/ranaroussi/yfinance).

> **Aviso:** proyecto personal y educativo. Nada de lo que muestra es asesoramiento financiero.

![Ranking y proyección](docs/resumen.png)

## Qué hace

Para cada ticker que le pases (por ejemplo `DELL, ASML.AS, MC.PA`):

- **Puntúa 19 criterios** y da un veredicto: *apto* (≥ 80 %), *posible candidato* (≥ 70 %) o *no apto*.
  - **Mercado y técnico:** capitalización > 2B, PER entre 30 y 50, SMA50 > SMA200, RSI entre 40 y 75, rendimiento positivo a 1 y 3 meses, fuerza relativa frente al S&P 500 / STOXX 600.
  - **Balance y rentabilidad:** deuda neta / EBITDA < 4, ROE > 10 % y ROA > 5 %, FCF positivo, consenso de analistas, sin resultados en los próximos 14 días, crecimiento de ingresos > 10 %, margen operativo > 15 %.
  - **Calidad del negocio (histórico anual):** ventas crecientes y resilientes, margen EBIT estable, conversión real a caja, ROIC > 15 % sostenido y ausencia de dilución.
- **Proyecta el precio** a 3, 6 o 12 meses con 2.000–50.000 simulaciones. El modelo se elige automáticamente: Merton jump-diffusion si la serie tiene colas pesadas o saltos, y GBM con drift CAPM + momentum si no.
- **Dibuja cada criterio frente a su umbral:** precio y medias móviles, RSI, fuerza relativa, ventas, márgenes, caja, ROIC, dilución…

| Gráficos técnicos | Gráficos fundamentales |
|---|---|
| ![](docs/graficos-tecnicos.png) | ![](docs/graficos-fundamentales.png) |

## Cómo arrancarla

Solo necesitas [Docker](https://www.docker.com/products/docker-desktop/).

**Opción A: imagen ya construida** (la más rápida):

```bash
docker run -d -p 8001:8001 --name screener ghcr.io/jiormi/screener-inversion:latest
```

**Opción B: construir desde el código:**

```bash
git clone https://github.com/jiormi/FinancialML.git
cd FinancialML/Investing
docker compose up -d --build
```

En ambos casos, abre **http://localhost:8001**. Si el puerto está ocupado, usa otro: `-p 9000:8001` en la opción A, o `HOST_PORT=9000 docker compose up -d` en la B.

**Sin Docker** (Python 3.11+):

```bash
pip install -r requirements.txt
python api.py            # http://127.0.0.1:8001
```

## Parar, actualizar y desinstalar

Con `-d` la app sigue funcionando en segundo plano aunque cierres la terminal o el navegador. Sin hacer nada consume poco (unos 200 MB de RAM y casi nada de CPU), pero lo normal es pararla cuando no la uses.

| Quiero… | Opción A (`docker run`) | Opción B (`docker compose`, desde `Investing/`) |
|---|---|---|
| Pararla por ahora | `docker stop screener` | `docker compose stop` |
| Volver a usarla (sin descargar nada) | `docker start screener` | `docker compose start` |
| Borrar el contenedor | `docker rm -f screener` | `docker compose down` |
| Desinstalarla del todo (libera ~700 MB) | `docker rm -f screener`<br>`docker rmi ghcr.io/jiormi/screener-inversion` | `docker compose down --rmi all` |

**Actualizar a la última versión:**

```bash
# Opción A
docker rm -f screener
docker pull ghcr.io/jiormi/screener-inversion
docker run -d -p 8001:8001 --name screener ghcr.io/jiormi/screener-inversion

# Opción B
git pull
docker compose up -d --build
```

**Ten en cuenta:**

- Cerrar Docker Desktop detiene todos los contenedores, así que también es una forma de apagar la app.
- Con la opción A, al reiniciar el ordenador la app **no arranca sola**: usa `docker start screener`. Si quieres que arranque siempre con Docker, añade `--restart unless-stopped` al `docker run`. La opción B ya lo hace por defecto: vuelve a arrancar sola hasta que la pares con `docker compose stop` o `down`.

## API

La interfaz web usa una API REST que también puedes llamar directamente. La documentación interactiva está en `http://localhost:8001/docs`.

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/analisis?tickers=DELL,TER&horizontes=126,252&n_simulaciones=10000` | Analiza un grupo de empresas y devuelve un ranking |
| `POST` | `/analisis` con `{"tickers": [...], "horizontes": [126], "n_simulaciones": 5000}` | Lo mismo, con el cuerpo en JSON |
| `GET` | `/analisis/{ticker}` | Una sola empresa |
| `GET` | `/graficos/{ticker}` | Series históricas de cada criterio |

Los resultados se guardan 15 minutos en memoria para no repetir descargas.

También se puede compartir una consulta concreta con un enlace: `http://localhost:8001/?tickers=DELL,TER&hz=126,252&abrir=DELL&tab=tecnico`.

## Estructura

| Archivo | Contenido |
|---|---|
| `Inversion.py` | Criterios de la estrategia y simulaciones Monte Carlo. También se ejecuta solo: `python Inversion.py` |
| `graficos.py` | Series históricas de cada criterio para los gráficos |
| `api.py` | API FastAPI y servidor de la interfaz |
| `static/index.html` | Interfaz web (HTML + JS, sin dependencias) |

## Limitaciones

- yfinance no es una API oficial de Yahoo y está pensada para uso personal. A veces faltan datos, sobre todo estados financieros de empresas fuera de EE. UU.; en ese caso el criterio cuenta como no cumplido y la app muestra el motivo.
- Las proyecciones son simulaciones de modelos estocásticos calibrados con el histórico de 2 años. No son predicciones.
