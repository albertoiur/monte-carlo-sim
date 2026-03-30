from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.stats import norm, probplot

from config import AppConfig
from analysis.statistics import RiskMetrics
from models.garch import GARCHModel
from simulation.engine import SimulationResult


def _var_price_levels(sim: SimulationResult, metrics: RiskMetrics) -> dict[str, float]:
    """Converte VaR em níveis de preço (percentis) para desenhar linhas."""
    out: dict[str, float] = {}
    for c, band in metrics.value_at_risk.items():
        out[c] = sim.S0 - band["abs"]
    return out


def _figure_to_base64_png(fig: plt.Figure) -> str:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def make_static_plot_grid(
    sim: SimulationResult,
    metrics: RiskMetrics,
    *,
    config: AppConfig,
) -> plt.Figure:
    """
    Cria a grelha 2x3 de visualizações solicitada.
    """

    sns.set_theme(style="whitegrid")
    paths = sim.all_paths
    S0 = sim.S0
    T = paths.shape[1]
    x = np.arange(1, T + 1)

    q10 = np.quantile(paths, 0.10, axis=0) if T > 0 else np.array([])
    q50 = np.quantile(paths, 0.50, axis=0) if T > 0 else np.array([])
    q90 = np.quantile(paths, 0.90, axis=0) if T > 0 else np.array([])
    q05 = np.quantile(paths, 0.05, axis=0) if T > 0 else np.array([])
    q95 = np.quantile(paths, 0.95, axis=0) if T > 0 else np.array([])

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    ax1, ax2, ax3 = axes[0]
    ax4, ax5, ax6 = axes[1]

    # 1) Simulation Fan Chart
    n_plot = min(int(paths.shape[0]), int(config.MAX_FAN_PLOT_PATHS))
    for i in range(n_plot):
        ax1.plot(x, paths[i, :], color="steelblue", alpha=0.05, linewidth=0.8)

    if T > 0:
        ax1.plot(x, q50, color="blue", linewidth=2, label="Mediana")
        ax1.fill_between(x, q10, q90, color="dodgerblue", alpha=0.18, label="10-90")
        ax1.fill_between(x, q05, q95, color="dodgerblue", alpha=0.10, label="5-95")

    ax1.axhline(S0, color="black", linestyle="--", linewidth=1, label="S0")
    ax1.set_title(f"Fan Chart - {sim.ticker} ({sim.model_used})")
    ax1.set_xlabel("Passos (dias de trading)")
    ax1.set_ylabel("Preço")
    ax1.legend(loc="best")

    # 2) Final Price Distribution
    final_prices = sim.final_prices
    sns.histplot(final_prices, kde=True, ax=ax2, stat="density", color="lightblue", edgecolor=None)
    mu = float(np.mean(final_prices))
    sd = float(np.std(final_prices, ddof=1)) if final_prices.size > 1 else 0.0
    xx = np.linspace(float(np.min(final_prices)), float(np.max(final_prices)), 300) if final_prices.size > 1 else np.array([S0])
    if sd > 0:
        ax2.plot(xx, norm.pdf(xx, loc=mu, scale=sd), "r-", linewidth=1.8, label="Fit Normal")

    for c, level in _var_price_levels(sim, metrics).items():
        alpha = float(c)
        alpha_pct = alpha * 100.0
        label = f"VaR {alpha_pct:.0f}% (max loss in {alpha_pct:.0f}% of scenarios)"
        ax2.axvline(level, linestyle="--", linewidth=1.6, label=label)
    ax2.set_title("Distribuição do Preço Final")
    ax2.set_xlabel("Preço Final")
    ax2.legend(loc="best")
    ax2.grid(True, alpha=0.25)

    # 3) Return Distribution
    final_rets = sim.final_returns
    sns.histplot(final_rets, kde=True, ax=ax3, stat="density", color="lavender", edgecolor=None)
    mu_r = float(np.mean(final_rets))
    sd_r = float(np.std(final_rets, ddof=1)) if final_rets.size > 1 else 0.0
    xx_r = np.linspace(float(np.min(final_rets)), float(np.max(final_rets)), 300) if final_rets.size > 1 else np.array([0.0])
    if sd_r > 0:
        ax3.plot(xx_r, norm.pdf(xx_r, loc=mu_r, scale=sd_r), "r-", linewidth=1.8, label="Normal (teórica)")
    ax3.set_title("Distribuição do Log Retorno Final")
    ax3.set_xlabel("Log retorno (ln(S_T/S0))")
    ax3.legend(loc="best")
    ax3.grid(True, alpha=0.25)

    # 4) Q-Q plot
    ax4.set_title("Q-Q Plot (Retornos vs Normal)")
    if final_rets.size > 2:
        (osm, osr), (slope, intercept, r) = probplot(final_rets, dist="norm")
        ax4.scatter(osm, osr, s=10, alpha=0.6)
        xs = np.array([np.min(osm), np.max(osm)])
        ys = slope * xs + intercept
        ax4.plot(xs, ys, "r-", linewidth=1.8)
        ax4.set_xlabel("Quantis Normal")
        ax4.set_ylabel("Quantis Simulados")
    else:
        ax4.text(0.5, 0.5, "Poucos dados para Q-Q.", ha="center", va="center")

    # 5) VaR/CVaR Summary Bar Chart
    # Requerido: 90%,95%,99% para ambos VaR e CVaR.
    confs = sorted([float(c) for c in metrics.value_at_risk.keys()])
    # Priorizar 0.90/0.95/0.99 quando existem.
    preferred = [0.90, 0.95, 0.99]
    confs_ordered = [c for c in preferred if any(abs(c - x) < 1e-9 for x in confs)]
    for c in confs:
        if c not in confs_ordered:
            confs_ordered.append(c)

    labels = []
    for c in confs_ordered:
        alpha = float(c)
        alpha_pct = alpha * 100.0
        worst_pct = (1.0 - alpha) * 100.0
        labels.append(
            f"VaR {alpha_pct:.0f}% (max loss in {alpha_pct:.0f}% of scenarios) | "
            f"CVaR {alpha_pct:.0f}% / Expected Shortfall (avg loss in worst {worst_pct:.0f}%)"
        )
    var_vals = [metrics.value_at_risk[f"{c:.2f}"]["abs"] for c in confs_ordered]
    cvar_vals = [metrics.conditional_value_at_risk[f"{c:.2f}"]["abs"] for c in confs_ordered]

    y = np.arange(len(labels))
    ax5.barh(y - 0.18, var_vals, height=0.35, color="tomato", alpha=0.85, label="VaR (max loss)")
    ax5.barh(y + 0.18, cvar_vals, height=0.35, color="orange", alpha=0.85, label="CVaR / Expected Shortfall (avg loss)")
    ax5.set_yticks(y)
    ax5.set_yticklabels(labels)
    ax5.set_xlabel("Perda (abs.) em unidades monetárias")
    ax5.set_title("VaR/CVaR (Perdas)")
    ax5.legend(loc="best")
    ax5.grid(True, axis="x", alpha=0.25)

    # 6) Volatility Term Structure (GARCH)
    ax6.set_title("Estrutura Temporal da Volatilidade (GARCH)")
    ax6.set_xlabel("Passos (dias)")
    ax6.set_ylabel("Volatilidade anualizada")
    if sim.model_used == "garch" and sim.horizon_days > 0:
        p = sim.parameters
        sigma2_fwd = GARCHModel._forecast_sigma2(
            omega=float(p["omega"]),
            alpha=float(p["alpha"]),
            beta=float(p["beta"]),
            last_eps=float(p["last_eps"]),
            last_sigma2=float(p["last_sigma2"]),
            horizon_days=sim.horizon_days,
        )
        sigma_daily = np.sqrt(np.maximum(sigma2_fwd, 0.0))
        sigma_annual = sigma_daily * np.sqrt(config.TRADING_DAYS_PER_YEAR)
        ax6.plot(np.arange(1, sim.horizon_days + 1), sigma_annual, color="purple", linewidth=2)
    else:
        ax6.text(0.5, 0.5, "Disponível apenas para GARCH.", ha="center", va="center")
        ax6.set_xticks([])
        ax6.set_yticks([])

    fig.tight_layout()
    return fig


def save_static_plot_grid(
    sim: SimulationResult,
    metrics: RiskMetrics,
    *,
    config: AppConfig,
    output_path: Path,
) -> Path:
    """Gera e guarda a grelha 2x3 em PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = make_static_plot_grid(sim, metrics, config=config)
    fig.savefig(output_path, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def static_plot_grid_to_base64(
    sim: SimulationResult,
    metrics: RiskMetrics,
    *,
    config: AppConfig,
) -> str:
    """Gera a grelha 2x3 e devolve base64 PNG (para report embebido)."""
    fig = make_static_plot_grid(sim, metrics, config=config)
    b64 = _figure_to_base64_png(fig)
    plt.close(fig)
    return b64


def plot_comparison_fan_chart(
    sims: list[SimulationResult],
    *,
    metrics_by_ticker: dict[str, RiskMetrics],
    config: AppConfig,
    output_path: Path,
) -> Path:
    """Cria um fan chart combinado com um subplot por ativo."""

    n = len(sims)
    if n == 0:
        raise ValueError("sims vazio.")

    # Layout: até 3 linhas para não explodir verticalmente.
    ncols = 1
    nrows = n
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(14, 4.2 * nrows), sharex=True)
    if n == 1:
        axes = [axes]  # type: ignore[assignment]

    for ax, sim in zip(axes, sims):
        paths = sim.all_paths
        S0 = sim.S0
        T = paths.shape[1]
        x = np.arange(1, T + 1)

        n_plot = min(int(paths.shape[0]), int(config.MAX_FAN_PLOT_PATHS))
        for i in range(n_plot):
            ax.plot(x, paths[i, :], color="steelblue", alpha=0.03, linewidth=0.8)

        if T > 0:
            q10 = np.quantile(paths, 0.10, axis=0)
            q50 = np.quantile(paths, 0.50, axis=0)
            q90 = np.quantile(paths, 0.90, axis=0)
            q05 = np.quantile(paths, 0.05, axis=0)
            q95 = np.quantile(paths, 0.95, axis=0)
            ax.plot(x, q50, color="blue", linewidth=2)
            ax.fill_between(x, q10, q90, color="dodgerblue", alpha=0.14)
            ax.fill_between(x, q05, q95, color="dodgerblue", alpha=0.08)

        ax.axhline(S0, color="black", linestyle="--", linewidth=1)
        ax.set_title(f"{sim.ticker} ({sim.model_used})")
        ax.set_ylabel("Preço")
        ax.grid(True, alpha=0.25)

    axes[-1].set_xlabel("Passos (dias de trading)")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=config.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path

