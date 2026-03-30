from __future__ import annotations

import logging
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import click
import numpy as np
import pandas as pd
from rich.console import Console
from rich.progress import track
from rich.table import Table

from analysis.diagnostics import run_diagnostics
from analysis.statistics import compute_risk_metrics
from config import AppConfig, DataFetchError, InsufficientDataError
from data.fetcher import fetch_ohlcv, fetch_dividend_data
from reports.generator import generate_markdown_report
from simulation.engine import fit_model_params, run_monte_carlo, simulate_with_fitted_params
from visualization.interactive import create_interactive_dashboard
from visualization.plots import plot_comparison_fan_chart, save_static_plot_grid


MODELS = ["gbm", "jump", "garch"]


def _configure_logging(config: AppConfig) -> None:
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _rich_summary(
    *,
    sim,
    metrics,
    confidence_levels: list[float],
    drift_mu_annual: float | None,
    drift_method: str,
    console: Console,
    exec_time_s: float,
) -> None:
    table = Table(title="Resumo Monte Carlo")
    table.add_column("Campo", style="bold")
    table.add_column("Valor")

    table.add_row("Ticker", sim.ticker)
    table.add_row("Modelo", sim.model_used)
    table.add_row("Horizonte", f"{sim.horizon_days} dias")
    table.add_row("N Simulações", str(sim.n_simulations))
    table.add_row("Preço atual (S0)", f"{sim.S0:.4f}")
    table.add_row("Preço esperado (E[S_T])", f"{metrics.expected_price:.4f}")
    table.add_row("Preço mediano (S_T 50%)", f"{metrics.price_percentiles['50']:.4f}")

    table.add_row("Prob. de lucro (S_T > S0)", f"{metrics.probability_profit*100:.2f}%")

    if drift_mu_annual is not None:
        table.add_row(
            "Drift anualizado (μ)",
            f"{drift_mu_annual*100:.2f}%/ano  [método: {drift_method}]",
        )
    else:
        table.add_row("Drift anualizado (μ)", f"[método: {drift_method}]")

    # Intervalos de confiança (preço, dois lados).
    for c in confidence_levels:
        c_key = f"{float(c):.2f}"
        band = metrics.price_confidence_intervals[c_key]
        table.add_row(
            f"Preço CI {c_key}",
            f"[{band['lower']:.2f}, {band['upper']:.2f}]",
        )

    # VaR/CVaR.
    for c in confidence_levels:
        c_key = f"{float(c):.2f}"
        var_band = metrics.value_at_risk[c_key]
        cvar_band = metrics.conditional_value_at_risk[c_key]
        table.add_row(
            f"VaR {c_key}",
            f"{var_band['pct']*100:.2f}% ({var_band['abs']:.4f})",
        )
        table.add_row(
            f"CVaR {c_key}",
            f"{cvar_band['pct']*100:.2f}% ({cvar_band['abs']:.4f})",
        )

    table.add_row("Prob. de perda > X%", f"{metrics.probability_loss_over_threshold*100:.2f}% (X={metrics.loss_threshold_pct*100:.2f}%)")

    # ── Retorno Total (preço + dividends/buybacks) ───────────────────────────
    total_expected = float(metrics.total_return_expected)
    price_expected = float(metrics.expected_price)
    rel_vs_price = (total_expected / price_expected - 1.0) * 100.0 if price_expected != 0 else 0.0

    table.add_row("── Retorno Total (preço + dividends) ──", "")
    table.add_row("Dividend yield usado", f"{metrics.annual_dividend_yield_used*100:.2f}%/ano")
    table.add_row("Buyback yield usado", f"{metrics.annual_buyback_yield_used*100:.2f}%/ano")
    table.add_row(
        "Valor total esperado (E[V_T])",
        f"{total_expected:.4f}  (+{rel_vs_price:.2f}% vs preço puro)",
    )
    table.add_row("Mediana retorno total", f"{metrics.total_return_median:.4f}")
    table.add_row("Prob. de lucro (retorno total)", f"{metrics.probability_total_profit*100:.2f}%")
    table.add_row("Tempo (simulação)", f"{exec_time_s:.3f}s")
    console.print(table)


def _annualized_mean_simple_return(final_prices: np.ndarray, S0: float, horizon_days: int, td: int) -> float:
    simple_returns = final_prices / S0 - 1.0
    mean_simple = float(np.mean(simple_returns))
    exponent = td / max(1, int(horizon_days))
    return float((1.0 + mean_simple) ** exponent - 1.0)


@click.group()
def cli() -> None:
    """Aplicação de simulação Monte Carlo para ativos financeiros."""


@cli.command()
@click.option("--ticker", type=str, default=None, help="Ticker (ex: AAPL).")
@click.option("--compare", "do_compare", is_flag=True, default=False, help="Comparar tickers usando argumentos posicionais.")
@click.argument("compare_tickers", nargs=-1, required=False)
@click.option("--horizon", type=int, default=None, help="Horizonte (dias de trading).")
@click.option("--simulations", type=int, default=None, help="Número de caminhos simulados.")
@click.option("--model", type=click.Choice(MODELS), default="gbm", show_default=True, help="Modelo.")
@click.option(
    "--confidence",
    "confidence_levels",
    multiple=True,
    type=float,
    default=(),
    help="Níveis de confiança. Repita a opção (ex: --confidence 0.90 --confidence 0.95).",
)
@click.option(
    "--lookback",
    type=click.Choice(["1y", "2y", "3y", "5y"], case_sensitive=True),
    default="3y",
    show_default=True,
    help="Janela histórica para estimação (affeta o drift histórico e o ajuste do modelo).",
)
@click.option("--drift-method", type=click.Choice(["historical", "zero", "riskfree", "manual"]), default="historical", show_default=True, help="Como determinar o drift anualizado (μ).")
@click.option("--drift-override", type=float, default=None, help="Valor manual de μ anualizado (ex: 0.05 para 5%/ano).")
@click.option(
    "--dividends/--no-dividends",
    "dividends_enabled",
    default=True,
    show_default=True,
    help="Incluir total return (price + dividends/buybacks).",
)
@click.option("--dividend-yield", type=float, default=None, help="Override anual dividend yield (ex: 0.06 para 6%/ano).")
@click.option("--buyback-yield", type=float, default=None, help="Override anual buyback yield (ex: 0.02 para 2%/ano).")
@click.option("--seed", type=int, default=None, help="Seed para reprodutibilidade.")
@click.option("--output-dir", type=click.Path(file_okay=False, dir_okay=True, path_type=Path), default=None, help="Diretório de output.")
@click.option("--interactive", is_flag=True, default=False, help="Gerar dashboard Plotly.")
@click.option("--no-diagnostics", is_flag=True, default=False, help="Pular diagnósticos estatísticos.")
def simulate(
    ticker: str | None,
    do_compare: bool,
    compare_tickers: tuple[str, ...],
    horizon: int | None,
    simulations: int | None,
    model: str,
    confidence_levels: tuple[float, ...],
    lookback: str,
    drift_method: str,
    drift_override: float | None,
    dividends_enabled: bool,
    dividend_yield: float | None,
    buyback_yield: float | None,
    seed: int | None,
    output_dir: Path | None,
    interactive: bool,
    no_diagnostics: bool,
) -> None:
    """Simula evolução de preços e calcula métricas de risco."""

    config = AppConfig()
    _configure_logging(config)
    console = Console()

    td = config.TRADING_DAYS_PER_YEAR

    horizon_days = int(config.DEFAULT_HORIZON if horizon is None else horizon)
    n_sim = int(config.DEFAULT_SIMULATIONS if simulations is None else simulations)
    conf_levels = list(config.DEFAULT_CONFIDENCE_LEVELS if len(confidence_levels) == 0 else list(confidence_levels))
    # A tabela de sensibilidade no report exige VaR/CVaR a 0.95.
    if not any(abs(float(c) - 0.95) < 1e-9 for c in conf_levels):
        conf_levels.append(0.95)

    if do_compare:
        if output_dir is None:
            output_dir = Path("./results/compare")
        output_dir.mkdir(parents=True, exist_ok=True)

        tickers = [t.strip().upper() for t in compare_tickers if t.strip()]
        if len(tickers) < 2:
            raise click.ClickException("Ao usar --compare, indique pelo menos 2 tickers como argumentos posicionais.")

        model_used = model
        start_all = time.perf_counter()
        sims = []
        metrics_by_ticker: dict[str, Any] = {}
        diag_by_ticker: dict[str, Any] = {}

        for t in track(tickers, description="Simulando múltiplos ativos..."):
            t_out = output_dir / t
            t_out.mkdir(parents=True, exist_ok=True)
            res = _simulate_single_asset(
                ticker=t,
                model=model_used,
                horizon_days=horizon_days,
                n_sim=n_sim,
                conf_levels=conf_levels,
                lookback=lookback,
                drift_method=drift_method,
                drift_override=drift_override,
                dividends_enabled=dividends_enabled,
                dividend_yield=dividend_yield,
                buyback_yield=buyback_yield,
                seed=seed,
                output_dir=t_out,
                interactive=interactive,
                no_diagnostics=no_diagnostics,
                config=config,
                console=console,
            )
            sims.append(res["sim"])
            metrics_by_ticker[t] = res["metrics"]
            diag_by_ticker[t] = res.get("diagnostics")

        # Correlação entre retornos finais.
        returns_matrix = np.vstack([s.final_returns for s in sims])
        corr = np.corrcoef(returns_matrix)
        corr_df = pd.DataFrame(corr, index=[s.ticker for s in sims], columns=[s.ticker for s in sims])

        console.print("\n[bold]Correlação empírica (retornos finais simulados)[/bold]")
        console.print(corr_df.round(4))

        # Tabela comparativa com métricas normalizadas.
        rows = []
        td_year = td
        for s in sims:
            m = metrics_by_ticker[s.ticker]
            expected_ann = _annualized_mean_simple_return(s.final_prices, s.S0, s.horizon_days, td_year)
            var95_pct = float(m.value_at_risk["0.95"]["pct"])  # perda / S0
            sharpe = float(m.annualized_sharpe)
            risk_adj = sharpe  # proxy risk-adjusted
            rows.append(
                {
                    "Ticker": s.ticker,
                    "ExpectedAnnReturn": expected_ann,
                    "VaR95_pctLoss": var95_pct,
                    "Sharpe": sharpe,
                    "RiskAdjScore": risk_adj,
                }
            )

        comp_df = pd.DataFrame(rows)
        # Normalização min-max (para leitura).
        for col in ["ExpectedAnnReturn", "VaR95_pctLoss", "RiskAdjScore"]:
            x = comp_df[col].to_numpy(dtype=float)
            denom = np.max(x) - np.min(x)
            if denom > 0:
                comp_df[col + "_norm"] = (x - np.min(x)) / denom
            else:
                comp_df[col + "_norm"] = 0.0

        comp_df = comp_df.sort_values("RiskAdjScore", ascending=False)
        comp_table = Table(title="Comparação (normalizada, ranking por score)")
        comp_table.add_column("Ticker", style="bold")
        comp_table.add_column("E[Retorno Anual] (norm)")
        comp_table.add_column("VaR95% (perda, norm)")
        comp_table.add_column("Sharpe (proxy)")
        comp_table.add_column("Score (norm)")
        for _, r in comp_df.iterrows():
            comp_table.add_row(
                str(r["Ticker"]),
                f"{r['ExpectedAnnReturn_norm']:.3f}",
                f"{r['VaR95_pctLoss_norm']:.3f}",
                f"{r['Sharpe']:.3f}",
                f"{r['RiskAdjScore_norm']:.3f}",
            )
        console.print(comp_table)

        # Fan chart combinado (PNG).
        comparison_png = output_dir / "comparison_fan_chart.png"
        plot_comparison_fan_chart(sims, metrics_by_ticker=metrics_by_ticker, config=config, output_path=comparison_png)

        # Gerar sumário Markdown comparativo (simples).
        md = output_dir / "comparison_report.md"
        md.write_text(
            f"# Comparação Monte Carlo\n\n"
            f"- Modelo: {model_used}\n"
            f"- Horizonte: {horizon_days} dias\n"
            f"- N simulações: {n_sim}\n\n"
            f"## Tabela (ordenada por Sharpe/score)\n\n"
            f"{comp_df[['Ticker','ExpectedAnnReturn','VaR95_pctLoss','Sharpe']].to_markdown(index=False)}\n\n"
            f"## Correlação (retornos finais)\n\n"
            f"{corr_df.round(4).to_markdown()}\n",
            encoding="utf-8",
        )

        elapsed = time.perf_counter() - start_all
        console.print(f"\nTempo total (compare): {elapsed:.2f}s")
        return

    # Single-asset.
    if ticker is None:
        raise click.ClickException("--ticker é obrigatório quando não usar --compare.")

    ticker = ticker.strip().upper()
    if output_dir is None:
        output_dir = Path(f"./results/{ticker}")

    output_dir.mkdir(parents=True, exist_ok=True)

    _simulate_single_asset(
        ticker=ticker,
        model=model,
        horizon_days=horizon_days,
        n_sim=n_sim,
        conf_levels=conf_levels,
        lookback=lookback,
        drift_method=drift_method,
        drift_override=drift_override,
        dividends_enabled=dividends_enabled,
        dividend_yield=dividend_yield,
        buyback_yield=buyback_yield,
        seed=seed,
        output_dir=output_dir,
        interactive=interactive,
        no_diagnostics=no_diagnostics,
        config=config,
        console=console,
    )


def _simulate_single_asset(
    *,
    ticker: str,
    model: str,
    horizon_days: int,
    n_sim: int,
    conf_levels: list[float],
    lookback: str,
    drift_method: str,
    drift_override: float | None,
    dividends_enabled: bool,
    dividend_yield: float | None,
    buyback_yield: float | None,
    seed: int | None,
    output_dir: Path,
    interactive: bool,
    no_diagnostics: bool,
    config: AppConfig,
    console: Console,
) -> dict[str, Any]:
    """Executa simulação e gera artefactos no `output_dir`."""

    start = time.perf_counter()

    try:
        fetch_res = fetch_ohlcv(ticker, period=lookback, interval="1d", config=config, use_cache=True)
    except (DataFetchError, InsufficientDataError) as e:
        raise click.ClickException(f"Falha ao obter dados para {ticker}: {e}") from e
    df = fetch_res.df
    returns = df["log_returns"].to_numpy(dtype=float)
    S0 = float(df["close"].iloc[-1])

    diagnostics = None
    if not no_diagnostics:
        diagnostics = run_diagnostics(returns, config=config)

    # Drift handling (override para mu_annual nos parâmetros ajustados)
    drift_mu_annual: float | None = None
    method = drift_method.lower()
    if method == "historical":
        drift_mu_annual = None
    elif method == "zero":
        drift_mu_annual = 0.0
    elif method == "riskfree":
        # Placeholder/fallback: config may be overridden via env, default to ~2.5%.
        drift_mu_annual = float(config.RISK_FREE_RATE_ANNUAL) if config.RISK_FREE_RATE_ANNUAL > 0 else 0.025
    elif method == "manual":
        if drift_override is None:
            raise click.ClickException("--drift-method manual requer --drift-override.")
        drift_mu_annual = float(drift_override)
    else:
        raise click.ClickException(f"Método de drift inválido: {drift_method}")

    # Para sensibilidade, queremos aleatoriedade igual em todos os cenários.
    # Se seed=None, geramos uma seed determinística para esta execução.
    base_seed = seed if seed is not None else int((start * 1000) % 2**32)

    # Fit uma vez para reutilizar em cenários de drift.
    model_cls, fitted_params = fit_model_params(returns_log=returns, model=model, config=config)  # type: ignore[arg-type]

    drift_mu_annual_used = drift_mu_annual
    if drift_mu_annual_used is None:
        # Para historical, reportamos o valor ajustado.
        drift_mu_annual_used = float(getattr(fitted_params, "mu_annual"))

    # Dividendos / buybacks: estimativa do yield anual (ou overrides).
    include_dividends_eff = bool(dividends_enabled) and bool(config.INCLUDE_DIVIDENDS)
    annual_div_yield_used: float = 0.0
    annual_buyback_yield_used: float = 0.0
    if include_dividends_eff:
        annual_buyback_yield_used = float(config.BUYBACK_YIELD_ESTIMATE if buyback_yield is None else buyback_yield)
        if dividend_yield is not None:
            annual_div_yield_used = float(dividend_yield)
        else:
            div_df = fetch_dividend_data(ticker, period=lookback)
            if not div_df.empty and "Date" in div_df.columns and "Dividend" in div_df.columns:
                div_df = div_df.copy()
                div_df["Date"] = pd.to_datetime(div_df["Date"], errors="coerce")
                div_df = div_df.dropna(subset=["Date"])
                if len(div_df) > 0:
                    last_date = div_df["Date"].max()
                    cutoff = last_date - timedelta(days=365)
                    recent = div_df[div_df["Date"] >= cutoff]
                    total_div = float(recent["Dividend"].sum())
                    annual_div_yield_used = total_div / S0 if S0 != 0 else 0.0

    # Simulação principal (drift conforme user).
    sim = simulate_with_fitted_params(
        ticker=ticker,
        S0=S0,
        model_cls=model_cls,
        fitted_params=fitted_params,
        n_simulations=n_sim,
        horizon_days=horizon_days,
        seed=base_seed,
        config=config,
        drift_annual_override=drift_mu_annual,
        include_dividends=include_dividends_eff,
        annual_dividend_yield=annual_div_yield_used,
        annual_buyback_yield=annual_buyback_yield_used,
        reinvest_dividends=config.DIVIDEND_REINVESTMENT,
    )
    metrics = compute_risk_metrics(sim, confidence_levels=conf_levels, config=config)

    # Drift sensitivity scenarios para relatório.
    drift_scenarios: list[tuple[str, float | None]] = [
        ("mu=0%", 0.0),
        ("mu=2.5%", 0.025),
        ("mu=5%", 0.05),
        ("mu=histórico", None),
    ]

    drift_metrics: dict[str, Any] = {}
    for label, mu in drift_scenarios:
        sim_s = simulate_with_fitted_params(
            ticker=ticker,
            S0=S0,
            model_cls=model_cls,
            fitted_params=fitted_params,
            n_simulations=n_sim,
            horizon_days=horizon_days,
            seed=base_seed,
            config=config,
            drift_annual_override=mu,
            include_dividends=include_dividends_eff,
            annual_dividend_yield=annual_div_yield_used,
            annual_buyback_yield=annual_buyback_yield_used,
            reinvest_dividends=config.DIVIDEND_REINVESTMENT,
        )
        drift_metrics[label] = compute_risk_metrics(sim_s, confidence_levels=conf_levels, config=config)

    # Artefactos.
    charts_png = output_dir / f"charts_{ticker}_{model}.png"
    save_static_plot_grid(sim, metrics, config=config, output_path=charts_png)

    interactive_html_path = None
    if interactive:
        interactive_html_path = output_dir / f"dashboard_{ticker}_{model}.html"
        create_interactive_dashboard(
            sim,
            metrics,
            confidence_levels=conf_levels,
            config=config,
            output_path=interactive_html_path,
        )

    generate_markdown_report(
        sim=sim,
        metrics=metrics,
        diagnostics=diagnostics,
        config=config,
        confidence_levels=conf_levels,
        output_dir=output_dir,
        interactive_html_path=interactive_html_path,
        drift_sensitivity_metrics=drift_metrics,
    )

    exec_time = time.perf_counter() - start
    _rich_summary(
        sim=sim,
        metrics=metrics,
        confidence_levels=conf_levels,
        drift_mu_annual=drift_mu_annual_used,
        drift_method=drift_method,
        console=console,
        exec_time_s=exec_time,
    )

    return {"sim": sim, "metrics": metrics, "diagnostics": diagnostics, "charts_png": charts_png}


if __name__ == "__main__":
    cli()

