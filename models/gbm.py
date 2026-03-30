from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from config import AppConfig, InsufficientDataError


@dataclass(frozen=True)
class GBMParameters:
    """Parâmetros estimados para GBM."""

    mu_annual: float
    sigma_annual: float


class GBMModel:
    """
    Geometric Brownian Motion (GBM) em discretização por passos.

    Modelo (em termos de preço):
        S_{t+dt} = S_t * exp((mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z)
    onde Z ~ N(0,1).
    """

    @staticmethod
    def fit(returns_log: np.ndarray, config: AppConfig) -> GBMParameters:
        """
        Estima drift e volatilidade a partir de retornos log.

        Notas:
        - Estimamos `sigma_annual = std(returns_log) * sqrt(TRADING_DAYS_PER_YEAR)`.
        - Para compatibilidade com o uso do termo `-sigma^2/2` no exponent,
          definimos `mu_annual` de modo que o valor esperado de retorno log por ano
          coincida com a média histórica anualizada.
        """

        r = np.asarray(returns_log, dtype=float)
        if r.size < 30:
            raise InsufficientDataError(f"GBM: pouco histórico para estimar parâmetros (n={r.size}).")

        mean_daily = float(np.nanmean(r))
        std_daily = float(np.nanstd(r, ddof=1))
        if std_daily <= 0 or not np.isfinite(std_daily):
            raise InsufficientDataError("GBM: volatilidade estimada inválida (std_daily<=0).")

        td = config.TRADING_DAYS_PER_YEAR
        sigma_annual = std_daily * np.sqrt(td)
        # Para que E[log return] anual ~ mean_daily*td:
        # E[Δlog S] = (mu_annual - 0.5*sigma_annual^2)*dt, com dt=1/td.
        # Então (mu_annual - 0.5*sigma_annual^2)/td = mean_daily => mu_annual = mean_daily*td + 0.5*sigma_annual^2
        mu_annual = mean_daily * td + 0.5 * sigma_annual**2
        return GBMParameters(mu_annual=mu_annual, sigma_annual=sigma_annual)

    @staticmethod
    def simulate_paths(
        *,
        S0: float,
        n_simulations: int,
        horizon_days: int,
        params: GBMParameters,
        rng: np.random.Generator,
        config: AppConfig,
    ) -> np.ndarray:
        """Gera paths de preço com operações vetorizadas."""

        td = config.TRADING_DAYS_PER_YEAR
        dt = 1.0 / td
        T = int(horizon_days)

        z = rng.standard_normal(size=(n_simulations, T))
        drift = (params.mu_annual - 0.5 * params.sigma_annual**2) * dt
        diffusion = params.sigma_annual * np.sqrt(dt)
        log_increments = drift + diffusion * z
        log_paths = np.log(S0) + np.cumsum(log_increments, axis=1)
        return np.exp(log_paths)

    @staticmethod
    def model_name() -> str:
        return "gbm"

    @staticmethod
    def serialize_parameters(params: GBMParameters) -> dict[str, Any]:
        return {"mu_annual": params.mu_annual, "sigma_annual": params.sigma_annual}

