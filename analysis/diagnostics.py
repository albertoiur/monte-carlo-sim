from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table
from scipy.stats import jarque_bera, kurtosis, shapiro, skew
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller

from config import AppConfig


@dataclass(frozen=True)
class DiagnosticsResult:
    """Resultados agregados dos testes estatísticos."""

    jarque_bera_stat: float
    jarque_bera_p: float
    shapiro_stat: float | None
    shapiro_p: float | None
    adf_stat: float
    adf_p: float
    ljung_box_stat: float
    ljung_box_p: float
    arch_stat: float
    arch_p: float
    skewness: float
    excess_kurtosis: float
    n_obs: int


def _interpret(p_value: float, *, null_rejected_if_small: bool = True) -> str:
    if p_value is None or not np.isfinite(p_value):
        return "indefinido"
    if null_rejected_if_small:
        return "rejeitar H0" if p_value < 0.05 else "não rejeitar H0"
    return "aceitar H0" if p_value >= 0.05 else "não aceitar H0"


def run_diagnostics(
    returns_log: np.ndarray,
    *,
    config: AppConfig,
    console: Console | None = None,
) -> DiagnosticsResult:
    """
    Executa diagnósticos estatísticos obrigatórios sobre a série de retornos.

    Inclui:
    - Jarque-Bera (normalidade)
    - Shapiro-Wilk (normalidade, se n<5000)
    - Augmented Dickey-Fuller (estacionaridade)
    - Ljung-Box (autocorrelação)
    - ARCH effects test (clusterização de volatilidade)
    - assimetria e curtose (excesso)
    """

    r = np.asarray(returns_log, dtype=float)
    r = r[np.isfinite(r)]
    n_obs = int(r.size)
    if n_obs < 30:
        raise ValueError(f"Série demasiado curta para diagnósticos (n={n_obs}).")

    # Normalidade.
    jb_stat, jb_p = jarque_bera(r)

    shapiro_stat: float | None = None
    shapiro_p: float | None = None
    if n_obs < 5000:
        shapiro_stat, shapiro_p = shapiro(r)

    # Estacionaridade.
    adf_stat, adf_p, *_ = adfuller(r, autolag="AIC")

    # Autocorrelação.
    # Selecionar um conjunto conservador de lags (padrão em muitos usos).
    ljung_lags = 10
    lb = acorr_ljungbox(r, lags=[ljung_lags], return_df=True)
    ljung_box_stat = float(lb["lb_stat"].iloc[0])
    ljung_box_p = float(lb["lb_pvalue"].iloc[0])

    # Clusterização de volatilidade (ARCH effects).
    arch_lags = 10
    arch_stat, arch_p, *_ = het_arch(r, nlags=arch_lags)
    arch_stat = float(arch_stat)
    arch_p = float(arch_p)

    skewness = float(skew(r, bias=False))
    excess_kurtosis = float(kurtosis(r, fisher=True, bias=False))

    result = DiagnosticsResult(
        jarque_bera_stat=float(jb_stat),
        jarque_bera_p=float(jb_p),
        shapiro_stat=None if shapiro_stat is None else float(shapiro_stat),
        shapiro_p=None if shapiro_p is None else float(shapiro_p),
        adf_stat=float(adf_stat),
        adf_p=float(adf_p),
        ljung_box_stat=ljung_box_stat,
        ljung_box_p=ljung_box_p,
        arch_stat=arch_stat,
        arch_p=arch_p,
        skewness=skewness,
        excess_kurtosis=excess_kurtosis,
        n_obs=n_obs,
    )

    # Output em rich.
    if console is None:
        console = Console()

    table = Table(title=f"Diagnósticos Estatísticos (n={n_obs})")
    table.add_column("Teste", style="bold")
    table.add_column("Estatística", justify="right")
    table.add_column("p-value", justify="right")
    table.add_column("Interpretação", style="italic")

    table.add_row(
        "Jarque-Bera (normalidade)",
        f"{result.jarque_bera_stat:.4f}",
        f"{result.jarque_bera_p:.4g}",
        _interpret(result.jarque_bera_p),
    )
    if result.shapiro_p is not None:
        table.add_row(
            "Shapiro-Wilk (normalidade)",
            f"{float(result.shapiro_stat):.4f}",
            f"{float(result.shapiro_p):.4g}",
            _interpret(float(result.shapiro_p)),
        )
    else:
        table.add_row("Shapiro-Wilk (normalidade)", "-", "-", "skip (n>=5000)")

    table.add_row(
        "ADF (estacionaridade)",
        f"{result.adf_stat:.4f}",
        f"{result.adf_p:.4g}",
        "rejeitar H0" if result.adf_p < 0.05 else "não rejeitar H0",
    )
    table.add_row(
        f"Ljung-Box (lags={10}) (autocorr.)",
        f"{result.ljung_box_stat:.4f}",
        f"{result.ljung_box_p:.4g}",
        _interpret(result.ljung_box_p),
    )
    table.add_row(
        f"ARCH LM (lags={10}) (vol-clustering)",
        f"{result.arch_stat:.4f}",
        f"{result.arch_p:.4g}",
        _interpret(result.arch_p),
    )

    table.add_row(
        "Assimetria (skewness)",
        "-",
        "-",
        f"{result.skewness:+.4f} (excesso: 0=simétrico)",
    )
    table.add_row(
        "Curtose (excesso)",
        "-",
        "-",
        f"{result.excess_kurtosis:+.4f} (0=normal)",
    )

    console.print(table)

    return result

