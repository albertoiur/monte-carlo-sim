from __future__ import annotations

import time
from dataclasses import dataclass, replace as dc_replace
from typing import Any, Literal

import numpy as np

from config import AppConfig, InsufficientDataError
from models.gbm import GBMModel
from models.garch import GARCHModel
from models.jump_diffusion import JumpDiffusionModel


ModelName = Literal["gbm", "jump", "garch"]


@dataclass(frozen=True)
class SimulationResult:
    """Resultado completo da simulação de Monte Carlo."""

    all_paths: np.ndarray  # (n_simulations, T_steps)
    final_prices: np.ndarray  # (n_simulations,)
    final_returns: np.ndarray  # (n_simulations,) log-return sobre o horizonte
    final_total_prices: np.ndarray  # (n_simulations,) total return (preço + dividends/buyback)
    final_total_returns: np.ndarray  # (n_simulations,) log-return total vs S0
    model_used: str
    parameters: dict[str, Any]
    ticker: str
    S0: float
    horizon_days: int
    n_simulations: int
    simulation_seconds: float
    annual_dividend_yield_used: float
    annual_buyback_yield_used: float


def apply_dividend_total_return(
    price_paths: np.ndarray,  # shape (n_sims, T)
    S0: float,
    annual_dividend_yield: float,
    annual_buyback_yield: float,
    horizon_days: int,
    reinvest: bool = True,
) -> np.ndarray:
    """
    Convert price-only paths to total return paths.

    Uses continuous compounding:
      total_yield = annual_dividend_yield + annual_buyback_yield
      V_t = P_t * exp(total_yield * t)            (reinvest=True)
      V_t = P_t + S0 * (exp(total_yield*t) - 1)   (reinvest=False)
    """
    td = AppConfig().TRADING_DAYS_PER_YEAR
    dt = 1.0 / float(td)
    T = int(horizon_days)
    if T <= 0:
        return price_paths.copy()
    t = np.arange(1, T + 1, dtype=float) * dt  # (T,)
    total_yield = float(annual_dividend_yield) + float(annual_buyback_yield)

    factor = np.exp(total_yield * t)[np.newaxis, :]  # (1, T)
    if reinvest:
        return price_paths * factor
    # Cash dividends / non-reinvest: add accumulated value assuming yield applies to value.
    return price_paths + S0 * (factor - 1.0)


def _final_total_from_prices(
    *,
    final_prices: np.ndarray,
    S0: float,
    annual_dividend_yield: float,
    annual_buyback_yield: float,
    horizon_days: int,
    reinvest: bool,
    trading_days_per_year: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute only the final total-return values (saves memory vs full paths)."""
    if horizon_days <= 0:
        final_total_prices = final_prices.copy()
        final_total_returns = np.zeros_like(final_prices, dtype=float)
        return final_total_prices, final_total_returns

    dt = 1.0 / float(trading_days_per_year)
    t_final = float(horizon_days) * dt
    total_yield = float(annual_dividend_yield) + float(annual_buyback_yield)
    factor = float(np.exp(total_yield * t_final))

    if reinvest:
        final_total_prices = final_prices * factor
    else:
        final_total_prices = final_prices + S0 * (factor - 1.0)
    final_total_returns = np.log(final_total_prices / S0)
    return final_total_prices, final_total_returns


def _get_model(model: str) -> type[Any]:
    m = model.strip().lower()
    if m == "gbm":
        return GBMModel
    if m == "jump":
        return JumpDiffusionModel
    if m == "garch":
        return GARCHModel
    raise ValueError(f"Modelo inválido: {model}. Use um de: ['gbm','jump','garch'].")


def run_monte_carlo(
    *,
    ticker: str,
    returns_log: np.ndarray,
    S0: float,
    model: ModelName,
    n_simulations: int,
    horizon_days: int,
    seed: int | None,
    config: AppConfig,
    drift_annual_override: float | None = None,
    include_dividends: bool | None = None,
    annual_dividend_yield: float = 0.0,
    annual_buyback_yield: float | None = None,
    reinvest_dividends: bool | None = None,
) -> SimulationResult:
    """
    Executa Monte Carlo e devolve `SimulationResult`.

    Geração é vetorizada (sem loops sobre simulações).
    """

    if n_simulations <= 0:
        raise ValueError("n_simulations deve ser positivo.")
    if horizon_days < 0:
        raise ValueError("horizon_days deve ser >= 0.")
    if S0 <= 0:
        raise ValueError("S0 deve ser > 0.")

    returns_log = np.asarray(returns_log, dtype=float)
    if returns_log.size < 30:
        raise InsufficientDataError(f"Retornos insuficientes para simulação (n={returns_log.size}).")
    if not np.isfinite(returns_log).all():
        returns_log = returns_log[np.isfinite(returns_log)]
        if returns_log.size < 30:
            raise InsufficientDataError("Retornos contém muitos não-finitos; insuficiente para simulação.")

    rng = np.random.default_rng(seed)
    model_cls = _get_model(model)

    start = time.perf_counter()
    params = model_cls.fit(returns_log, config=config)

    if drift_annual_override is not None:
        # Atualiza o parâmetro mu_annual preservando o resto do ajuste.
        params = dc_replace(params, mu_annual=float(drift_annual_override))

    all_paths = model_cls.simulate_paths(
        S0=S0,
        n_simulations=n_simulations,
        horizon_days=horizon_days,
        params=params,
        rng=rng,
        config=config,
    )
    final_prices = all_paths[:, -1] if horizon_days > 0 else np.full((n_simulations,), S0, dtype=float)
    final_returns = np.log(final_prices / S0) if horizon_days > 0 else np.zeros((n_simulations,), dtype=float)

    include_dividends_eff = config.INCLUDE_DIVIDENDS if include_dividends is None else bool(include_dividends)
    reinvest_eff = config.DIVIDEND_REINVESTMENT if reinvest_dividends is None else bool(reinvest_dividends)
    buyback_eff = config.BUYBACK_YIELD_ESTIMATE if annual_buyback_yield is None else float(annual_buyback_yield)

    if include_dividends_eff:
        total_div_yield = float(annual_dividend_yield)
        total_buy_yield = float(buyback_eff)
    else:
        total_div_yield = 0.0
        total_buy_yield = 0.0

    final_total_prices, final_total_returns = _final_total_from_prices(
        final_prices=final_prices,
        S0=S0,
        annual_dividend_yield=total_div_yield,
        annual_buyback_yield=total_buy_yield,
        horizon_days=horizon_days,
        reinvest=reinvest_eff,
        trading_days_per_year=config.TRADING_DAYS_PER_YEAR,
    )

    elapsed = time.perf_counter() - start

    return SimulationResult(
        all_paths=all_paths,
        final_prices=final_prices,
        final_returns=final_returns,
        final_total_prices=final_total_prices,
        final_total_returns=final_total_returns,
        model_used=model_cls.model_name(),
        parameters=model_cls.serialize_parameters(params),
        ticker=ticker,
        S0=float(S0),
        horizon_days=int(horizon_days),
        n_simulations=int(n_simulations),
        simulation_seconds=float(elapsed),
        annual_dividend_yield_used=float(total_div_yield),
        annual_buyback_yield_used=float(total_buy_yield),
    )


def fit_model_params(
    *,
    returns_log: np.ndarray,
    model: ModelName,
    config: AppConfig,
) -> tuple[type[Any], Any]:
    """
    Ajusta o processo estocástico (mu/sigma e outros parâmetros) a partir do histórico.

    Returns
    -------
    (model_cls, fitted_params)
    """
    returns_log = np.asarray(returns_log, dtype=float)
    model_cls = _get_model(model)
    params = model_cls.fit(returns_log, config=config)
    return model_cls, params


def simulate_with_fitted_params(
    *,
    ticker: str,
    S0: float,
    model_cls: type[Any],
    fitted_params: Any,
    n_simulations: int,
    horizon_days: int,
    seed: int | None,
    config: AppConfig,
    drift_annual_override: float | None = None,
    include_dividends: bool | None = None,
    annual_dividend_yield: float = 0.0,
    annual_buyback_yield: float | None = None,
    reinvest_dividends: bool | None = None,
) -> SimulationResult:
    """
    Simula a partir de parâmetros já ajustados.

    Permite override de `mu_annual` para cenários de sensibilidade de drift.
    """
    rng = np.random.default_rng(seed)
    start = time.perf_counter()

    params = fitted_params
    if drift_annual_override is not None:
        params = dc_replace(params, mu_annual=float(drift_annual_override))

    all_paths = model_cls.simulate_paths(
        S0=S0,
        n_simulations=n_simulations,
        horizon_days=horizon_days,
        params=params,
        rng=rng,
        config=config,
    )
    final_prices = all_paths[:, -1] if horizon_days > 0 else np.full((n_simulations,), S0, dtype=float)
    final_returns = np.log(final_prices / S0) if horizon_days > 0 else np.zeros((n_simulations,), dtype=float)

    include_dividends_eff = config.INCLUDE_DIVIDENDS if include_dividends is None else bool(include_dividends)
    reinvest_eff = config.DIVIDEND_REINVESTMENT if reinvest_dividends is None else bool(reinvest_dividends)
    buyback_eff = config.BUYBACK_YIELD_ESTIMATE if annual_buyback_yield is None else float(annual_buyback_yield)

    if include_dividends_eff:
        total_div_yield = float(annual_dividend_yield)
        total_buy_yield = float(buyback_eff)
    else:
        total_div_yield = 0.0
        total_buy_yield = 0.0

    final_total_prices, final_total_returns = _final_total_from_prices(
        final_prices=final_prices,
        S0=S0,
        annual_dividend_yield=total_div_yield,
        annual_buyback_yield=total_buy_yield,
        horizon_days=horizon_days,
        reinvest=reinvest_eff,
        trading_days_per_year=config.TRADING_DAYS_PER_YEAR,
    )

    elapsed = time.perf_counter() - start

    return SimulationResult(
        all_paths=all_paths,
        final_prices=final_prices,
        final_returns=final_returns,
        final_total_prices=final_total_prices,
        final_total_returns=final_total_returns,
        model_used=model_cls.model_name(),
        parameters=model_cls.serialize_parameters(params),
        ticker=ticker,
        S0=float(S0),
        horizon_days=int(horizon_days),
        n_simulations=int(n_simulations),
        simulation_seconds=float(elapsed),
        annual_dividend_yield_used=float(total_div_yield),
        annual_buyback_yield_used=float(total_buy_yield),
    )

