from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from config import AppConfig
from simulation.engine import SimulationResult


def _quantiles_to_dict(values: np.ndarray, quantiles: list[float]) -> dict[str, float]:
    qs = np.quantile(values, quantiles)
    out: dict[str, float] = {}
    for q, v in zip(quantiles, qs):
        out[str(int(round(q * 100)))] = float(v)
    return out


def _max_drawdown_per_path(paths: np.ndarray, S0: float) -> np.ndarray:
    """
    Calcula maximum drawdown por path usando o nível de `S0` como base inicial.
    """

    if paths.ndim != 2:
        raise ValueError("paths deve ser 2D (n_simulations, T_steps).")
    if paths.shape[1] == 0:
        return np.zeros(paths.shape[0], dtype=float)

    # Incluir S0 no running max.
    prices_full = np.concatenate([np.full((paths.shape[0], 1), S0, dtype=float), paths], axis=1)
    running_max = np.maximum.accumulate(prices_full, axis=1)
    drawdowns = (running_max - prices_full) / running_max
    return drawdowns.max(axis=1)


@dataclass(frozen=True)
class RiskMetrics:
    """Métricas de risco calculadas a partir do resultado da simulação."""

    price_percentiles: dict[str, float]
    expected_price: float
    price_confidence_intervals: dict[str, dict[str, float]]  # confidence -> {lower, upper}

    value_at_risk: dict[str, dict[str, float]]  # confidence -> {abs, pct}
    conditional_value_at_risk: dict[str, dict[str, float]]  # confidence -> {abs, pct}

    probability_profit: float
    probability_loss_over_threshold: float
    loss_threshold_pct: float

    max_drawdown: dict[str, float]  # percentiles and mean

    annualized_sharpe: float
    annualized_sortino: float

    # Total return metrics (price + dividends/buybacks)
    price_return_expected: float  # (mantém compatibilidade semântica; "price only")
    total_return_expected: float  # incluindo dividendos/buybacks
    total_return_median: float
    probability_total_profit: float
    total_value_at_risk: dict[str, dict[str, float]]  # confidence -> {abs, pct} para total return
    total_conditional_value_at_risk: dict[str, dict[str, float]]  # confidence -> {abs, pct}
    annual_dividend_yield_used: float
    annual_buyback_yield_used: float


def compute_risk_metrics(
    sim: SimulationResult,
    *,
    confidence_levels: list[float],
    config: AppConfig,
    loss_threshold_pct: float | None = None,
) -> RiskMetrics:
    """
    Calcula métricas de risco a partir do resultado da simulação.
    """

    final_prices = np.asarray(sim.final_prices, dtype=float)
    final_total_prices = np.asarray(sim.final_total_prices, dtype=float)

    n = final_prices.size
    if n == 0:
        raise ValueError("final_prices vazio.")

    S0 = float(sim.S0)
    horizon_days = max(1, int(sim.horizon_days))
    td = config.TRADING_DAYS_PER_YEAR

    # Percentis de preço (fixos como requerido).
    price_percentiles = _quantiles_to_dict(
        final_prices,
        [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99],
    )
    expected_price = float(np.mean(final_prices))
    price_return_expected = expected_price
    expected_total_price = float(np.mean(final_total_prices))
    total_return_median = float(np.quantile(final_total_prices, 0.50))

    # Intervalos de confiança (dois lados) - interpretação central.
    price_confidence_intervals: dict[str, dict[str, float]] = {}
    for c in confidence_levels:
        c = float(c)
        if not (0.0 < c < 1.0):
            continue
        alpha = 1.0 - c
        lower_q = alpha / 2.0
        upper_q = 1.0 - alpha / 2.0
        lower = float(np.quantile(final_prices, lower_q))
        upper = float(np.quantile(final_prices, upper_q))
        price_confidence_intervals[f"{c:.2f}"] = {"lower": lower, "upper": upper}

    # VaR/CVaR com definições financeiras corretas (cauda à esquerda):
    # - Para confiança alpha (ex: 0.95), VaR usa o percentile (1-alpha) de ST.
    # - Perda por cenário: L = S0 - ST.
    # - Para ativos sem alavancagem (ST>0), VaR/CVaR de "perda" deve ser >= 0.
    # - Hard rule: CVaR >= VaR.
    value_at_risk: dict[str, dict[str, float]] = {}
    conditional_value_at_risk: dict[str, dict[str, float]] = {}

    losses = S0 - final_prices  # perdas (podem ser <=0 se houver lucro no cenário)
    for alpha in confidence_levels:
        alpha = float(alpha)
        if not (0.0 < alpha < 1.0):
            continue

        # Percentil do preço no ponto VaR (cauda pior (1-alpha)%).
        tail_price_level = float(np.percentile(final_prices, (1.0 - alpha) * 100.0))

        # VaR como perda não-excedida: max(0, S0 - price_at_var)
        var_abs_raw = S0 - tail_price_level
        var_abs = float(max(0.0, var_abs_raw))
        var_pct = float((var_abs / S0) if S0 != 0 else np.nan)  # fração (0..1)

        # Tail para CVaR: preços abaixo/iguais ao threshold.
        tail_mask = final_prices <= tail_price_level
        tail_prices = final_prices[tail_mask]
        if tail_prices.size == 0:
            cvar_abs = var_abs
        else:
            cvar_abs_raw = S0 - float(np.mean(tail_prices))
            cvar_abs = float(max(0.0, cvar_abs_raw))

        # Hard rule: CVaR >= VaR (worse or equal)
        if cvar_abs + 1e-12 < var_abs:
            cvar_abs = var_abs

        cvar_pct = float((cvar_abs / S0) if S0 != 0 else np.nan)

        value_at_risk[f"{alpha:.2f}"] = {"abs": float(var_abs), "pct": float(var_pct)}
        conditional_value_at_risk[f"{alpha:.2f}"] = {"abs": float(cvar_abs), "pct": float(cvar_pct)}

    # Total-return VaR/CVaR (para o mesmo nível de confiança).
    total_value_at_risk: dict[str, dict[str, float]] = {}
    total_conditional_value_at_risk: dict[str, dict[str, float]] = {}
    for alpha in confidence_levels:
        alpha = float(alpha)
        if not (0.0 < alpha < 1.0):
            continue

        tail_total_price_level = float(np.percentile(final_total_prices, (1.0 - alpha) * 100.0))
        var_abs_raw = S0 - tail_total_price_level
        var_abs = float(max(0.0, var_abs_raw))
        var_pct = float((var_abs / S0) if S0 != 0 else np.nan)

        tail_mask = final_total_prices <= tail_total_price_level
        tail_prices = final_total_prices[tail_mask]
        if tail_prices.size == 0:
            cvar_abs = var_abs
        else:
            cvar_abs_raw = S0 - float(np.mean(tail_prices))
            cvar_abs = float(max(0.0, cvar_abs_raw))

        if cvar_abs + 1e-12 < var_abs:
            cvar_abs = var_abs

        cvar_pct = float((cvar_abs / S0) if S0 != 0 else np.nan)
        total_value_at_risk[f"{alpha:.2f}"] = {"abs": float(var_abs), "pct": float(var_pct)}
        total_conditional_value_at_risk[f"{alpha:.2f}"] = {"abs": float(cvar_abs), "pct": float(cvar_pct)}

    probability_profit = float(np.mean(final_prices > S0))
    probability_total_profit = float(np.mean(final_total_prices > S0))

    loss_threshold_pct = float(config.LOSS_PROB_THRESHOLD_PCT if loss_threshold_pct is None else loss_threshold_pct)
    loss_threshold_price = S0 * (1.0 - loss_threshold_pct)
    probability_loss_over_threshold = float(np.mean(final_prices < loss_threshold_price))

    # Maximum drawdown distribution.
    mdd = _max_drawdown_per_path(sim.all_paths, S0=S0)
    max_drawdown = {
        "p01": float(np.quantile(mdd, 0.01)),
        "p05": float(np.quantile(mdd, 0.05)),
        "p10": float(np.quantile(mdd, 0.10)),
        "p50": float(np.quantile(mdd, 0.50)),
        "p90": float(np.quantile(mdd, 0.90)),
        "mean": float(np.mean(mdd)),
    }

    # Sharpe/Sortino com retornos simples e anualização por composição.
    # Para horizon_days>=1, anualização via (1+R)^(TD/h)-1.
    simple_return = final_prices / S0 - 1.0
    exponent = td / horizon_days
    annualized_returns = (1.0 + simple_return) ** exponent - 1.0
    rf = float(config.RISK_FREE_RATE_ANNUAL)

    excess = annualized_returns - rf
    vol = float(np.std(excess, ddof=1)) if n > 1 else 0.0
    annualized_sharpe = float(np.mean(excess) / (vol + 1e-12))

    downside = np.minimum(annualized_returns - rf, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside**2)))
    annualized_sortino = float((np.mean(excess)) / (downside_dev + 1e-12))

    return RiskMetrics(
        price_percentiles=price_percentiles,
        expected_price=expected_price,
        price_confidence_intervals=price_confidence_intervals,
        value_at_risk=value_at_risk,
        conditional_value_at_risk=conditional_value_at_risk,
        probability_profit=probability_profit,
        probability_loss_over_threshold=probability_loss_over_threshold,
        loss_threshold_pct=loss_threshold_pct,
        max_drawdown=max_drawdown,
        annualized_sharpe=annualized_sharpe,
        annualized_sortino=annualized_sortino,
        price_return_expected=float(price_return_expected),
        total_return_expected=float(expected_total_price),
        total_return_median=float(total_return_median),
        probability_total_profit=probability_total_profit,
        total_value_at_risk=total_value_at_risk,
        total_conditional_value_at_risk=total_conditional_value_at_risk,
        annual_dividend_yield_used=float(sim.annual_dividend_yield_used),
        annual_buyback_yield_used=float(sim.annual_buyback_yield_used),
    )

