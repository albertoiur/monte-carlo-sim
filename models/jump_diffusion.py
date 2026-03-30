from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from config import AppConfig, InsufficientDataError


@dataclass(frozen=True)
class JumpDiffusionParameters:
    """Parâmetros estimados para Jump-Diffusion."""

    mu_annual: float
    sigma_annual: float
    lambda_jumps: float  # intensidade anual (jumps/year)
    mu_j: float  # média do log-jump
    sigma_j: float  # desvio padrão do log-jump
    kappa: float  # E[exp(Y)-1] para Y~N(mu_j, sigma_j^2)


class JumpDiffusionModel:
    """
    Jump-Diffusion tipo Merton.

    Aproximação discreta:
        log_inc = (mu - lambda*kappa - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z + JumpLog

    JumpLog:
        N ~ Poisson(lambda*dt)
        Y_i ~ Normal(mu_j, sigma_j^2)
        JumpLog = sum_{i=1..N} Y_i

    Em forma compacta:
        JumpLog = N*mu_j + sqrt(N)*sigma_j*Z_jump
    """

    @staticmethod
    def fit(returns_log: np.ndarray, config: AppConfig) -> JumpDiffusionParameters:
        r = np.asarray(returns_log, dtype=float)
        if r.size < 60:
            raise InsufficientDataError(f"Jump-Diffusion: pouco histórico para estimar parâmetros (n={r.size}).")

        td = config.TRADING_DAYS_PER_YEAR
        mean_daily = float(np.nanmean(r))
        std_daily = float(np.nanstd(r, ddof=1))
        if std_daily <= 0 or not np.isfinite(std_daily):
            raise InsufficientDataError("Jump-Diffusion: volatilidade estimada inválida (std_daily<=0).")

        sigma_annual = std_daily * np.sqrt(td)
        mu_annual = mean_daily * td + 0.5 * sigma_annual**2

        # Identificação de jumps: retornos além do threshold em termos de z-score.
        z = (r - mean_daily) / std_daily
        mask = np.abs(z) >= float(config.JUMP_DETECTION_THRESHOLD)
        jump_returns = r[mask]

        if jump_returns.size < 5:
            # Fallback: se a cauda não tem exemplos suficientes, degenera para GBM.
            lambda_jumps = 0.0
            mu_j = 0.0
            sigma_j = 1e-8
            kappa = 0.0
        else:
            mu_j = float(np.nanmean(jump_returns))
            sigma_j = float(np.nanstd(jump_returns, ddof=1))
            sigma_j = max(sigma_j, 1e-8)
            n_jumps = int(jump_returns.size)
            lambda_jumps = (n_jumps * td) / r.size

            # Para Y~N(mu_j,sigma_j^2): kappa=E[exp(Y)-1]
            kappa = float(np.exp(mu_j + 0.5 * sigma_j**2) - 1.0)

        return JumpDiffusionParameters(
            mu_annual=mu_annual,
            sigma_annual=sigma_annual,
            lambda_jumps=lambda_jumps,
            mu_j=mu_j,
            sigma_j=sigma_j,
            kappa=kappa,
        )

    @staticmethod
    def simulate_paths(
        *,
        S0: float,
        n_simulations: int,
        horizon_days: int,
        params: JumpDiffusionParameters,
        rng: np.random.Generator,
        config: AppConfig,
    ) -> np.ndarray:
        """Gera paths de preço sem loops sobre simulações (vetorizado)."""

        td = config.TRADING_DAYS_PER_YEAR
        dt = 1.0 / td
        T = int(horizon_days)

        z_diff = rng.standard_normal(size=(n_simulations, T))
        z_jump = rng.standard_normal(size=(n_simulations, T))

        # Número de jumps por passo.
        expected_jumps_per_step = params.lambda_jumps * dt
        n_jumps = rng.poisson(lam=expected_jumps_per_step, size=(n_simulations, T)).astype(float)

        jump_log = n_jumps * params.mu_j + np.sqrt(n_jumps) * params.sigma_j * z_jump

        drift = (params.mu_annual - params.lambda_jumps * params.kappa - 0.5 * params.sigma_annual**2) * dt
        diffusion = params.sigma_annual * np.sqrt(dt)

        log_increments = drift + diffusion * z_diff + jump_log
        log_paths = np.log(S0) + np.cumsum(log_increments, axis=1)
        return np.exp(log_paths)

    @staticmethod
    def model_name() -> str:
        return "jump"

    @staticmethod
    def serialize_parameters(params: JumpDiffusionParameters) -> dict[str, Any]:
        return {
            "mu_annual": params.mu_annual,
            "sigma_annual": params.sigma_annual,
            "lambda_jumps": params.lambda_jumps,
            "mu_j": params.mu_j,
            "sigma_j": params.sigma_j,
            "kappa": params.kappa,
        }

