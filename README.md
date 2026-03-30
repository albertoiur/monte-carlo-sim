## Monte Carlo Simulation (Finance)

Aplicação Python para simular trajetórias de preços e estimar métricas de risco (VaR/CVaR, probabilidades, drawdown e rácios) usando modelos estocásticos:

- `gbm`: Geometric Brownian Motion (volatilidade constante)
- `jump`: Jump-Diffusion (Merton) para caudas pesadas e eventos extremos
- `garch`: GARCH(1,1) para volatilidade condicional e clusterização

Dados de mercado são obtidos via `yfinance` e retornos log são usados como base para estimação e simulação.

---

## Pré-requisitos

- Python 3.11+
- Dependências em `requirements.txt`

---

## Instalação

```bash
cd /home/albertoiur/codigo/monte_carlo_sim
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## Uso (CLI)

### Simulação (single asset)

```bash
python main.py simulate \
  --ticker AAPL \
  --horizon 252 \
  --simulations 10000 \
  --model gbm \
  --confidence 0.90 --confidence 0.95 --confidence 0.99 \
  --lookback 3y \
  --drift-method historical \
  --seed 42 \
  --output-dir ./results/AAPL \
  --interactive
```

Arquivos gerados em `--output-dir`:

- `charts_<TICKER>_<MODEL>.png`: grelha 2x3 (fan chart, distribuições, Q-Q, VaR/CVaR, volatilidade GARCH se aplicável)
- `dashboard_<TICKER>_<MODEL>.html` (se `--interactive`): dashboard Plotly self-contained
- `report_<TICKER>_<MODEL>.md`: relatório Markdown com imagem embebida em base64

Opcionalmente podes controlar o drift anualizado (μ):

- `--drift-method historical` (default): estima μ a partir do histórico no `--lookback`
- `--drift-method zero`: fixa μ=0.0 (simulação mais conservadora)
- `--drift-method riskfree`: usa uma taxa risk-free (fallback ~2.5%/ano, configurável)
- `--drift-method manual --drift-override 0.05`: fixa μ manualmente (ex: 5%/ano)

Opcionalmente, podes simular também **retorno total** (preço + dividendos/buybacks):

- `--dividends/--no-dividends`: inclui/exclui o layer de total return (por defeito, inclui)
- `--dividend-yield FLOAT`: fixa o yield anual de dividendos (ex: `0.06` para 6%/ano)
- `--buyback-yield FLOAT`: fixa o yield anual de buybacks (ex: `0.02` para 2%/ano)

### Ações (exemplos)

```bash
python main.py simulate --ticker MSFT --model gbm --horizon 126 --simulations 20000
python main.py simulate --ticker NVDA --model jump --horizon 252 --confidence 0.95 --confidence 0.99
```

### ETFs

```bash
python main.py simulate --ticker SPY --model gbm --lookback 5y --horizon 252
python main.py simulate --ticker QQQ --model garch --horizon 252 --interactive
```

### Commodities (futuros)

```bash
python main.py simulate --ticker GC=F --model jump --horizon 63 --simulations 15000
python main.py simulate --ticker CL=F --model garch --horizon 126 --lookback 3y
```

### Crypto

```bash
python main.py simulate --ticker BTC-USD --model jump --horizon 252 --simulations 20000
python main.py simulate --ticker ETH-USD --model gbm --horizon 126
```

---

## Modo de comparação (`--compare`)

Compara múltiplos tickers side-by-side, gera:

- tabela comparativa (normalizada e ranking por score)
- correlação empírica entre retornos finais simulados
- fan chart combinado (1 subplot por ativo)

```bash
python main.py simulate \
  --compare AAPL MSFT GLD \
  --model gbm \
  --horizon 252 \
  --simulations 10000 \
  --confidence 0.90 --confidence 0.95 --confidence 0.99
```

---

## Modelos: quando usar

### `gbm` (Geometric Brownian Motion)

Ideal como baseline quando:

- quer uma referência simples e rápida
- assume volatilidade aproximadamente constante
- está a analisar um horizonte curto-médio

### `jump` (Jump-Diffusion, Merton)

Recomendado quando:

- há evidência de caudas pesadas (eventos extremos, “black swans”)
- quer capturar assimetria e ocorrências raras de retornos muito fora do padrão

Parâmetros (automáticos):

- `lambda` (intensidade): estimado a partir da frequência de “jumps” detectados por threshold (por defeito: retornos além de ±`3` desvios-padrão)
- `mu_J` e `sigma_J`: estimados a partir dos retornos identificados como jumps

### `garch` (GARCH(1,1))

Recomendado quando:

- observa clusterização de volatilidade (períodos calmos e turbulentos)
- quer que a simulação reaja a mudanças de volatilidade ao longo do horizonte

Parâmetros são ajustados via MLE (log-likelihood) para `omega`, `alpha` e `beta`.

---

## Interpretação dos outputs

### Fan chart

Mostra trajetórias simuladas e quantis ao longo do tempo:

- linhas/intervalos indicam a incerteza do caminho futuro
- a linha horizontal em `S0` indica o preço atual

### Percentis do preço final

Percentis resumem cenários possíveis para `S_T`.

### VaR (Value at Risk) e CVaR (Expected Shortfall)

Para um nível de confiança `c`:

- `VaR_c`: perda máxima estimada que não é excedida com probabilidade aproximadamente `c`
- `CVaR_c`: perda média nos cenários piores do que o `VaR_c`

Em termos de unidades:

- `abs`: perda em preço (valor monetário)
- `pct`: perda relativa a `S0` (percentagem)

### Probabilidades

- `Prob. de lucro`: probabilidade simulada de `S_T > S0`
- `Prob. de perda > X%`: probabilidade de perder mais do que `X` percentagem (por defeito, `X = 5%`)

### Sharpe / Sortino (simulados)

- `Sharpe` e `Sortino` são estimativas a partir dos retornos simulados do horizonte, anualizadas por composição.
- `Sortino` usa downside deviation (penaliza apenas retornos abaixo da referência).

### Max Drawdown (drawdown máximo)

Distribuição do pior “tombo” acumulado ao longo do horizonte em cada path.

---

## Nota sobre dados e limitações

- Esta aplicação usa modelos paramétricos e assume formas específicas para drift e distribuição de incerteza.
- VaR/CVaR aqui são aproximações Monte Carlo baseadas no histórico e não substituem validação regulatória ou backtesting formal.

