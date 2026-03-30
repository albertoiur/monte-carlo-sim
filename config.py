from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppConfig(BaseSettings):
    """
    Configuração central da aplicação.

    Utiliza Pydantic v2 para validação e defaults.
    """

    # Quantidade de dias úteis num ano (para anualização).
    TRADING_DAYS_PER_YEAR: int = 252

    # Defaults de execução (CLI).
    DEFAULT_SIMULATIONS: int = 10_000
    DEFAULT_HORIZON: int = 252
    DEFAULT_CONFIDENCE_LEVELS: list[float] = Field(default_factory=lambda: [0.90, 0.95, 0.99])
    DEFAULT_LOOKBACK: str = "3y"

    # Detecção de jumps (para Jump-Diffusion).
    # Interpretação: múltiplos de desvio padrão (sobre o z-score dos retornos log).
    JUMP_DETECTION_THRESHOLD: float = 3.0

    # Cache de dados (yfinance) em disco.
    CACHE_TTL_HOURS: int = 24
    CACHE_DIR: Path = Path(__file__).resolve().parent / "cache"

    # Robustez do yfinance (para falhas temporárias/rate-limit).
    YFINANCE_MAX_RETRIES: int = 3
    YFINANCE_RETRY_BACKOFF_SEC: float = 2.0

    # Logging.
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Métricas/risco.
    RISK_FREE_RATE_ANNUAL: float = 0.0
    LOSS_PROB_THRESHOLD_PCT: float = 0.05

    # Plot/report.
    PLOT_DPI: int = 300
    MAX_FAN_PLOT_PATHS: int = 500

    # Dividendos / total return.
    INCLUDE_DIVIDENDS: bool = True
    DIVIDEND_REINVESTMENT: bool = True  # DRIP: dividendos reinvestidos continuamente
    BUYBACK_YIELD_ESTIMATE: float = 0.0  # yield anual de buybacks (override manual via CLI)

    # Modelos suportados.
    SUPPORTED_MODELS: list[str] = Field(default_factory=lambda: ["gbm", "jump", "garch"])

    # Pydantic config.
    model_config = SettingsConfigDict(env_prefix="MCS_", extra="ignore")

    @property
    def logger(self) -> logging.Logger:
        return logging.getLogger("monte_carlo_sim")


class DataFetchError(RuntimeError):
    """Falha ao obter dados (ex: yfinance)."""


class InsufficientDataError(RuntimeError):
    """Dados insuficientes para estimar parâmetros ou rodar simulação."""


class ModelFittingError(RuntimeError):
    """Falha ao ajustar parâmetros do modelo (ex: GARCH)."""

