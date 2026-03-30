from __future__ import annotations

import base64
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import AppConfig
from analysis.diagnostics import DiagnosticsResult
from analysis.statistics import RiskMetrics
from simulation.engine import SimulationResult
from visualization.plots import static_plot_grid_to_base64


def _markdown_table(rows: list[list[str]], headers: list[str]) -> str:
    header_row = "| " + " | ".join(headers) + " |\n"
    sep = "| " + " | ".join(["---"] * len(headers)) + " |\n"
    body = ""
    for r in rows:
        body += "| " + " | ".join(r) + " |\n"
    return header_row + sep + body


def _interpret_diagnostics(diag: DiagnosticsResult | None) -> str:
    if diag is None:
        return "Sem diagnósticos (flag `--no-diagnostics`)."

    lines: list[str] = []
    if diag.jarque_bera_p < 0.05 or (diag.shapiro_p is not None and diag.shapiro_p < 0.05):
        lines.append(
            f"- Normalidade parece rejeitada (Jarque-Bera p={diag.jarque_bera_p:.3g}"
            + (f", Shapiro p={diag.shapiro_p:.3g}" if diag.shapiro_p is not None else "")
            + "). Isto sugere caudas mais pesadas e potencial benefício de modelos com jumps/GARCH."
        )
    else:
        lines.append("- Normalidade não é claramente rejeitada pelos testes (p>=0.05).")

    if diag.adf_p < 0.05:
        lines.append("- ADF indica estacionaridade (p<0.05).")
    else:
        lines.append("- ADF não rejeita a hipótese de não-estacionaridade (p>=0.05).")

    if diag.ljung_box_p < 0.05:
        lines.append("- Ljung-Box sugere autocorrelação significativa nos retornos.")
    else:
        lines.append("- Ljung-Box não detecta autocorrelação relevante (p>=0.05).")

    if diag.arch_p < 0.05:
        lines.append("- Teste ARCH detecta efeitos de clusterização de volatilidade (p<0.05).")
    else:
        lines.append("- Teste ARCH não detecta clusterização forte (p>=0.05).")

    lines.append(f"- Assimetria: {diag.skewness:+.4f}. Curtose (excesso): {diag.excess_kurtosis:+.4f}.")
    return "\n".join(lines)


def generate_markdown_report(
    *,
    sim: SimulationResult,
    metrics: RiskMetrics,
    diagnostics: DiagnosticsResult | None,
    config: AppConfig,
    confidence_levels: list[float],
    output_dir: Path,
    interactive_html_path: Path | None = None,
    drift_sensitivity_metrics: dict[str, RiskMetrics] | None = None,
) -> Path:
    """
    Gera um relatório Markdown completo e auto-contido (via base64).
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / f"report_{sim.ticker}_{sim.model_used}.md"

    # Base64 do gráfico principal.
    b64_png = static_plot_grid_to_base64(sim, metrics, config=config)
    asset_info = [
        ["Ticker", sim.ticker],
        ["Modelo", sim.model_used],
        ["Horizonte", f"{sim.horizon_days} dias de trading"],
        ["N Simulações", str(sim.n_simulations)],
        ["S0 (preço atual)", f"{sim.S0:.4f}"],
    ]

    model_params_rows: list[list[str]] = []
    for k, v in sim.parameters.items():
        model_params_rows.append([str(k), str(v)])

    risk_percentile_rows: list[list[str]] = []
    for k in sorted(metrics.price_percentiles.keys(), key=lambda s: int(s)):
        risk_percentile_rows.append([k + "%", f"{metrics.price_percentiles[k]:.4f}"])

    # VaR/CVaR table (labels unambiguous sobre "perda vs S0").
    var_rows: list[list[str]] = []
    for c in confidence_levels:
        alpha = float(c)
        alpha_key = f"{alpha:.2f}"
        alpha_pct = alpha * 100.0
        worst_pct = (1.0 - alpha) * 100.0

        var_abs = float(metrics.value_at_risk[alpha_key]["abs"])
        var_pct_loss_vs_s0 = float(metrics.value_at_risk[alpha_key]["pct"] * 100.0)

        cvar_abs = float(metrics.conditional_value_at_risk[alpha_key]["abs"])
        cvar_pct_loss_vs_s0 = float(metrics.conditional_value_at_risk[alpha_key]["pct"] * 100.0)

        var_label = (
            f"VaR {alpha_pct:.0f}% (max loss in {alpha_pct:.0f}% of scenarios)"
        )
        cvar_label = (
            f"CVaR {alpha_pct:.0f}% / Expected Shortfall (avg loss in worst {worst_pct:.0f}%)"
        )

        var_rows.append(
            [
                var_label,
                f"{var_pct_loss_vs_s0:.2f}% loss vs S0",
                f"{var_abs:.4f}",
                cvar_label,
                f"{cvar_pct_loss_vs_s0:.2f}% loss vs S0",
                f"{cvar_abs:.4f}",
            ]
        )

    interpretation = _interpret_diagnostics(diagnostics)

    risk_summary_rows = [
        ["Preço esperado (E[S_T])", f"{metrics.expected_price:.4f}"],
        ["Mediana (S_T 50%)", f"{metrics.price_percentiles['50']:.4f}"],
        ["Prob. de lucro (S_T > S0)", f"{metrics.probability_profit*100:.2f}%"],
        [
            "── Retorno Total (preço + dividends) ──",
            "",
        ],
        ["Dividend yield usado", f"{metrics.annual_dividend_yield_used*100:.2f}%/ano"],
        ["Buyback yield usado", f"{metrics.annual_buyback_yield_used*100:.2f}%/ano"],
        [
            "Valor total esperado (E[V_T])",
            f"{metrics.total_return_expected:.4f}  (+{((metrics.total_return_expected/metrics.expected_price - 1.0)*100.0) if metrics.expected_price != 0 else 0.0:.2f}% vs preço puro)",
        ],
        ["Mediana retorno total", f"{metrics.total_return_median:.4f}"],
        ["Prob. de lucro (retorno total)", f"{metrics.probability_total_profit*100:.2f}%"],
        [f"Prob. de perda > {metrics.loss_threshold_pct*100:.2f}%", f"{metrics.probability_loss_over_threshold*100:.2f}%"],
        ["Sharpe anualizado (simulado)", f"{metrics.annualized_sharpe:.4f}"],
        ["Sortino anualizado (simulado)", f"{metrics.annualized_sortino:.4f}"],
        ["Max Drawdown (médio)", f"{metrics.max_drawdown['mean']:.4f}"],
    ]

    timestamp = datetime.now(timezone.utc).isoformat()

    plot_section = (
        "## Visualizações (base64 PNG)\n\n"
        f"![Simulation Charts](data:image/png;base64,{b64_png})\n"
    )

    confidence_str = ", ".join([f"{c:.2f}" for c in confidence_levels])
    interactive_link = ""
    if interactive_html_path is not None and interactive_html_path.exists():
        interactive_link = f"\n- Dashboard interativo: `{interactive_html_path.name}`\n"

    md = f"""# Relatório Monte Carlo - {sim.ticker}

**Geração (UTC):** {timestamp}

## Configuração

```text
TRADING_DAYS_PER_YEAR={config.TRADING_DAYS_PER_YEAR}
DEFAULT_HORIZON={config.DEFAULT_HORIZON}
CONFIDENCE_LEVELS={confidence_str}
LOOKBACK/Estimativa: {config.DEFAULT_LOOKBACK} (via CLI)
MODEL={sim.model_used}
```

{interactive_link}

## Informação do Ativo / Execução

{_markdown_table(asset_info, headers=["Campo", "Valor"])}

## Diagnósticos Estatísticos

{interpretation}

## Parâmetros do Modelo

{_markdown_table(model_params_rows, headers=["Parâmetro", "Valor"])}

## Métricas de Risco

### Resumo

{_markdown_table(risk_summary_rows, headers=["Métrica", "Valor"])}

### Percentis do Preço Final

{_markdown_table(risk_percentile_rows, headers=["Percentil", "Preço (S_T)"])}

### VaR e CVaR

{_markdown_table(var_rows, headers=["VaR label", "VaR %", "VaR abs", "CVaR label", "CVaR %", "CVaR abs"])}

*Loss expressed as % of entry price (S0). Positive = loss.*

"""

    # Tabela de sensibilidade de drift (opcional).
    drift_section = ""
    if drift_sensitivity_metrics is not None:
        # Esperado: keys em {mu=0%, mu=2.5%, mu=5%, mu=histórico}
        key_order = ["mu=0%", "mu=2.5%", "mu=5%", "mu=histórico"]
        titles = {
            "mu=0%": "μ=0%",
            "mu=2.5%": "μ=2.5%",
            "mu=5%": "μ=5%",
            "mu=histórico": "μ=histórico",
        }

        def _fmt_prob(p: float) -> str:
            return f"{p*100:.2f}%"

        def _fmt_var(metric: RiskMetrics) -> str:
            # VaR 95% e CVaR 95% são exigidos no pedido (agora em retorno total).
            key = "0.95"
            var_pct = metric.total_value_at_risk[key]["pct"] * 100.0
            var_abs = metric.total_value_at_risk[key]["abs"]
            return f"{var_pct:.2f}% ({var_abs:.4f})"

        def _fmt_cvar(metric: RiskMetrics) -> str:
            key = "0.95"
            cvar_pct = metric.total_conditional_value_at_risk[key]["pct"] * 100.0
            cvar_abs = metric.total_conditional_value_at_risk[key]["abs"]
            return f"{cvar_pct:.2f}% ({cvar_abs:.4f})"

        rows = [
            ["Mediana retorno total (V_T 50%)"] + [f"{drift_sensitivity_metrics[k].total_return_median:.4f}" for k in key_order],
            ["Prob. lucro (retorno total > S0)"] + [_fmt_prob(drift_sensitivity_metrics[k].probability_total_profit) for k in key_order],
            ["VaR 95%"] + [_fmt_var(drift_sensitivity_metrics[k]) for k in key_order],
            ["CVaR 95%"] + [_fmt_cvar(drift_sensitivity_metrics[k]) for k in key_order],
        ]

        headers = ["Métrica"] + [titles[k] for k in key_order]
        drift_table = _markdown_table(rows=rows, headers=headers)

        drift_section = (
            "## Sensibilidade de Drift (μ)\n\n"
            f"{drift_table}\n"
        )

    plot_section = (
        "## Visualizações (base64 PNG)\n\n"
        f"![Simulation Charts](data:image/png;base64,{b64_png})\n"
    )

    # Reconstroi md final (intro/base) + drift_section (opcional) + secções de leitura/metodologia.
    md = md + drift_section + f"""
## Leitura e Conclusões (Plain-Language)

- A distribuição do preço final e os percentis resumem a incerteza do horizonte simulado.
- Os valores de **VaR** e **CVaR** representam perdas esperadas em cenários adversos:
  - **VaR**: perda que não é excedida com probabilidade aproximada ao nível de confiança.
  - **CVaR**: perda média condicionalmente aos cenários piores do que o VaR.
- Se a série de retornos rejeita normalidade e/ou mostra clusterização de volatilidade, isso pode motivar o uso de `jump` e/ou `garch`.

## Metodologia e Assunções (Limitações)

- Parâmetros são estimados a partir do histórico passado (via `yfinance`) usando o *lookback* definido na CLI.
- Os modelos assumem formas paramétricas específicas (GBM/jumps/GARCH) e normalidade para os termos estocásticos.
- VaR/CVaR neste contexto são aproximações Monte Carlo com base em distribuições estimadas, e não garantem cobertura em todos os regimes.

{plot_section}
"""

    md_path.write_text(md, encoding="utf-8")
    return md_path

