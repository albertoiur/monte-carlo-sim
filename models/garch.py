from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize

from config import AppConfig, InsufficientDataError, ModelFittingError


@dataclass(frozen=True)
class GARCHParameters:
    """Parâmetros ajustados para GARCH(1,1)."""

    omega: float
    alpha: float
    beta: float
    mean_daily: float
    sigma_annual_uncond: float
    mu_annual: float
    last_eps: float
    last_sigma2: float


class GARCHModel:
    """
    GARCH(1,1) com volatilidade condicional para simulação.

    Modelo:
        eps_t = r_t - mean
        sigma^2_t = omega + alpha*eps^2_{t-1} + beta*sigma^2_{t-1}

    Para simulação, fazemos forecast 1D de sigma^2 para o horizonte, e usamos
    a série de volatilidade forecast para gerar increments log-normal.
    """

    @staticmethod
    def _forecast_sigma2(
        *,
        omega: float,
        alpha: float,
        beta: float,
        last_eps: float,
        last_sigma2: float,
        horizon_days: int,
    ) -> np.ndarray:
        T = int(horizon_days)
        sigma2_fwd = np.zeros(T, dtype=float)
        if T == 0:
            return sigma2_fwd

        # Primeiro passo usa eps real do último dia ajustado.
        sigma2_fwd[0] = omega + alpha * (last_eps**2) + beta * last_sigma2
        # Próximos passos usam sigma^2 condicional esperado (eps^2 ~ sigma^2).
        for t in range(1, T):
            sigma2_fwd[t] = omega + (alpha + beta) * sigma2_fwd[t - 1]
        return sigma2_fwd

    @staticmethod
    def fit(returns_log: np.ndarray, config: AppConfig) -> GARCHParameters:
        r = np.asarray(returns_log, dtype=float)
        if r.size < 120:
            raise InsufficientDataError(f"GARCH: pouco histórico para estimar parâmetros (n={r.size}).")

        mean_daily = float(np.nanmean(r))
        eps = r - mean_daily

        # Inicialização (diagonal da variância).
        sigma2_0 = float(np.nanvar(eps, ddof=1))
        if not np.isfinite(sigma2_0) or sigma2_0 <= 0:
            raise InsufficientDataError("GARCH: variância inicial inválida.")

        td = config.TRADING_DAYS_PER_YEAR

        def neg_log_likelihood(theta: np.ndarray) -> float:
            omega, alpha, beta = float(theta[0]), float(theta[1]), float(theta[2])
            if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.999:
                return 1e30
            T = eps.size
            sigma2 = np.empty(T, dtype=float)
            sigma2[0] = sigma2_0
            for t in range(1, T):
                sigma2[t] = omega + alpha * eps[t - 1] ** 2 + beta * sigma2[t - 1]
                if sigma2[t] <= 0 or not np.isfinite(sigma2[t]):
                    return 1e30
            ll = -0.5 * np.sum(np.log(2.0 * np.pi) + np.log(sigma2) + (eps**2) / sigma2)
            return -float(ll)

        # Chute inicial razoável para estabilizar.
        # - omega pequeno (ordem da variância)
        # - alpha e beta com alpha+beta<1
        var_eps = sigma2_0
        x0 = np.array([0.1 * var_eps, 0.05, 0.90], dtype=float)

        bounds = [(1e-12, None), (0.0, 0.999), (0.0, 0.999)]
        try:
            res = minimize(
                neg_log_likelihood,
                x0=x0,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 500},
            )
        except Exception as e:  # pragma: no cover
            raise ModelFittingError(f"GARCH: falha na otimização: {e}") from e

        if not res.success or res.x is None:
            raise ModelFittingError(f"GARCH: otimização falhou: success={res.success}, msg={res.message}")

        omega, alpha, beta = float(res.x[0]), float(res.x[1]), float(res.x[2])
        if alpha + beta >= 0.999 or omega <= 0:
            raise ModelFittingError("GARCH: parâmetros finais violam restrições de estacionaridade.")

        # Reconstruir sigma2 final para armazenar last_eps/last_sigma2.
        sigma2 = np.empty(eps.size, dtype=float)
        sigma2[0] = sigma2_0
        for t in range(1, eps.size):
            sigma2[t] = omega + alpha * eps[t - 1] ** 2 + beta * sigma2[t - 1]
        last_eps = float(eps[-1])
        last_sigma2 = float(sigma2[-1])

        # Unconditional variance: Var(eps) = omega / (1 - alpha - beta)
        uncond_var_daily = omega / max(1e-12, (1.0 - alpha - beta))
        sigma_annual_uncond = float(np.sqrt(uncond_var_daily) * np.sqrt(td))

        # Estimativa de mu_annual compatível com o uso do termo -sigma^2/2 no exponent log.
        # Ver GBM: mu_annual = mean_daily*td + 0.5*sigma_annual^2.
        mu_annual = mean_daily * td + 0.5 * (sigma_annual_uncond**2)

        return GARCHParameters(
            omega=omega,
            alpha=alpha,
            beta=beta,
            mean_daily=mean_daily,
            sigma_annual_uncond=sigma_annual_uncond,
            mu_annual=mu_annual,
            last_eps=last_eps,
            last_sigma2=last_sigma2,
        )

    @staticmethod
    def simulate_paths(
        *,
        S0: float,
        n_simulations: int,
        horizon_days: int,
        params: GARCHParameters,
        rng: np.random.Generator,
        config: AppConfig,
    ) -> np.ndarray:
        """Gera paths com volatilidade condicional forecast 1D (vetorizado por simulação)."""

        td = config.TRADING_DAYS_PER_YEAR
        dt = 1.0 / td
        T = int(horizon_days)

        if T <= 0:
            return np.full((n_simulations, 0), S0, dtype=float)

        sigma2_daily_forecast = GARCHModel._forecast_sigma2(
            omega=params.omega,
            alpha=params.alpha,
            beta=params.beta,
            last_eps=params.last_eps,
            last_sigma2=params.last_sigma2,
            horizon_days=T,
        )
        sigma_daily_forecast = np.sqrt(np.maximum(sigma2_daily_forecast, 0.0))
        sigma_annual_forecast = sigma_daily_forecast * np.sqrt(td)

        z = rng.standard_normal(size=(n_simulations, T))

        # dt por passo; sigma_annual_forecast é por passo (annualized).
        drift_term = (params.mu_annual - 0.5 * (sigma_annual_forecast**2)) * dt  # (T,)
        diffusion_term = sigma_annual_forecast * np.sqrt(dt)  # (T,)

        log_increments = drift_term[None, :] + diffusion_term[None, :] * z
        log_paths = np.log(S0) + np.cumsum(log_increments, axis=1)
        return np.exp(log_paths)

    @staticmethod
    def model_name() -> str:
        return "garch"

    @staticmethod
    def serialize_parameters(params: GARCHParameters) -> dict[str, Any]:
        return {
            "omega": params.omega,
            "alpha": params.alpha,
            "beta": params.beta,
            "mean_daily": params.mean_daily,
            "sigma_annual_uncond": params.sigma_annual_uncond,
            "mu_annual": params.mu_annual,
            "last_eps": params.last_eps,
            "last_sigma2": params.last_sigma2,
        }

