from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import norm

from analysis.statistics import RiskMetrics
from config import AppConfig
from simulation.engine import SimulationResult


def _central_interval_quantiles_for_confidence(final_values: np.ndarray, c: float) -> tuple[float, float]:
    alpha = 1.0 - float(c)
    lower_q = alpha / 2.0
    upper_q = 1.0 - alpha / 2.0
    return float(np.quantile(final_values, lower_q)), float(np.quantile(final_values, upper_q))


def create_interactive_dashboard(
    sim: SimulationResult,
    metrics: RiskMetrics,
    *,
    confidence_levels: list[float],
    config: AppConfig,
    output_path: Path,
) -> Path:
    """
    Cria um dashboard Plotly (single-page HTML) com fan chart, histograma e tabela.
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)

    paths = sim.all_paths
    T = paths.shape[1]
    x = np.arange(1, T + 1) if T > 0 else np.array([])
    median = np.quantile(paths, 0.50, axis=0) if T > 0 else np.array([])

    # Fan chart bandas por confiança (intervalo central).
    bands: dict[str, dict[str, np.ndarray]] = {}
    for c in confidence_levels:
        c = float(c)
        alpha = 1.0 - c
        lower_q = alpha / 2.0
        upper_q = 1.0 - alpha / 2.0
        lower = np.quantile(paths, lower_q, axis=0) if T > 0 else np.array([])
        upper = np.quantile(paths, upper_q, axis=0) if T > 0 else np.array([])
        bands[f"{c:.2f}"] = {"lower": lower, "upper": upper}

    subplot = make_subplots(
        rows=2,
        cols=2,
        specs=[[{"colspan": 2}, None], [{"colspan": 1}, {"type": "domain"}]],
        column_widths=[0.65, 0.35],
        row_heights=[0.55, 0.45],
        subplot_titles=("Fan Chart (percentis por confiança)", "Resumo"),
    )

    median_trace = go.Scatter(
        x=x.tolist(),
        y=median.tolist(),
        mode="lines",
        name="Mediana (50%)",
        line=dict(color="blue", width=3),
        hovertemplate="Passo %{x}<br>Mediana: %{y:.2f}<extra></extra>",
    )
    subplot.add_trace(median_trace, row=1, col=1)

    # Band traces (upper + lower) para cada confiança.
    trace_list: list[go.BaseTraceType] = [median_trace]
    initial_conf = f"{float(confidence_levels[0]):.2f}" if confidence_levels else "0.95"

    band_traces_by_conf: dict[str, tuple[go.Scatter, go.Scatter]] = {}
    for c_key, band in bands.items():
        upper = band["upper"]
        lower = band["lower"]
        is_initial = c_key == initial_conf
        color = "rgba(0, 123, 255, 0.20)"
        upper_trace = go.Scatter(
            x=x.tolist(),
            y=upper.tolist(),
            mode="lines",
            name=f"Upper {c_key}",
            visible=is_initial,
            line=dict(color="rgba(0, 123, 255, 0.6)", width=1),
            hovertemplate=f"Passo %{{x}}<br>Upper ({c_key}): %{{y:.2f}}<extra></extra>",
        )
        lower_trace = go.Scatter(
            x=x.tolist(),
            y=lower.tolist(),
            mode="lines",
            name=f"Band {c_key}",
            visible=is_initial,
            line=dict(color="rgba(0, 123, 255, 0.6)", width=1),
            fill="tonexty",
            fillcolor=color,
            hovertemplate=f"Passo %{{x}}<br>Lower ({c_key}): %{{y:.2f}}<extra></extra>",
        )
        band_traces_by_conf[c_key] = (upper_trace, lower_trace)
        subplot.add_trace(upper_trace, row=1, col=1)
        subplot.add_trace(lower_trace, row=1, col=1)
        trace_list.extend([upper_trace, lower_trace])

    # Controle de visibilidade por confiança (vamos parametrizar após todas as traces existirem).
    # As traces do fan chart serão as primeiras: [median] + (upper, lower)*len(conf)
    conf_keys_sorted = [f"{float(c):.2f}" for c in confidence_levels]
    n_extra = 2 * len(conf_keys_sorted)
    fan_trace_count = 1 + n_extra

    # Histograma com slider (bins).
    final_prices = sim.final_prices
    mu_p = float(np.mean(final_prices))
    sd_p = float(np.std(final_prices, ddof=1)) if final_prices.size > 1 else 0.0

    bin_options = [20, 30, 40, 60, 80]
    hist_traces = []
    for i, nbins in enumerate(bin_options):
        hist = go.Histogram(
            x=final_prices.tolist(),
            nbinsx=nbins,
            histnorm="probability density",
            name=f"bins={nbins}",
            visible=(nbins == bin_options[0]),
            marker=dict(color="rgba(99, 110, 250, 0.55)"),
        )
        hist_traces.append(hist)
        subplot.add_trace(hist, row=2, col=1)

    normal_line = go.Scatter(
        x=np.linspace(float(np.min(final_prices)), float(np.max(final_prices)), 250).tolist(),
        y=norm.pdf(
            np.linspace(float(np.min(final_prices)), float(np.max(final_prices)), 250), loc=mu_p, scale=sd_p if sd_p > 0 else 1.0
        ).tolist(),
        mode="lines",
        line=dict(color="crimson", width=2),
        name="Normal (fit)",
        hovertemplate="x=%{x:.2f}<br>pdf=%{y:.4g}<extra></extra>",
    )
    subplot.add_trace(normal_line, row=2, col=1)

    # Slider para bins: altera visibilidade dos histogramas.
    slider_steps = []
    n_hist = len(hist_traces)
    # índices de traces: após fan chart (median+band pairs) existem hist traces e normal line.
    # mas a função de update por "visible" usa lista tamanho total de traces no figure,
    # e aqui vamos apenas referenciar o "visible" diretamente via layout.slider.
    total_traces = len(subplot.data)
    fan_trace_count = 1 + n_extra
    # Para cada step: median+bands mantidos conforme confianca atual (deixamos igual ao estado inicial),
    # e apenas histogram trace visível muda.
    for nbins in bin_options:
        step_visibility = [True] * total_traces
        # Fan chart: manter a visibilidade definida inicialmente (depende do updatemenu).
        # Como o slider é independente do updatemenu, vamos considerar que o user muda primeiro
        # a confiança via buttons, e o fan chart continua "ok". Aqui mantemos fan traces tal como estão no estado inicial.
        # Por isso, reusamos a visibilidade atual do objeto subplot.data.
        step_visibility = [t.visible if getattr(t, "visible", None) is not None else True for t in subplot.data]

        # Hist traces: só um visível.
        for i in range(n_hist):
            step_visibility[fan_trace_count + i] = (bin_options[i] == nbins)
        # Normal line sempre visível.
        step_visibility[fan_trace_count + n_hist] = True
        slider_steps.append(
            dict(
                method="update",
                args=[{"visible": step_visibility}, {"title": f"{sim.ticker} - Histogram bins={nbins}"}],
                label=str(nbins),
            )
        )

    subplot.update_layout(
        sliders=[
            dict(
                active=0,
                currentvalue={"prefix": "Bins: "},
                pad={"t": 30},
                steps=slider_steps,
            )
        ]
    )

    subplot.update_xaxes(title_text="Preço Final", row=2, col=1)
    subplot.update_yaxes(title_text="Densidade", row=2, col=1)

    # Tabela de resumo (plotly Table).
    median_price = float(np.quantile(final_prices, 0.50))
    expected_price = float(np.mean(final_prices))
    prob_profit = float(metrics.probability_profit)

    # Montar linhas de VaR/CVaR.
    var_rows: list[str] = []
    for c in confidence_levels:
        c_key = f"{float(c):.2f}"
        var_rows.append(f"VaR {c_key}: {metrics.value_at_risk[c_key]['pct']*100:.2f}% ({metrics.value_at_risk[c_key]['abs']:.2f})")
        var_rows.append(
            f"CVaR {c_key}: {metrics.conditional_value_at_risk[c_key]['pct']*100:.2f}% ({metrics.conditional_value_at_risk[c_key]['abs']:.2f})"
        )

    table = go.Table(
        header=dict(
            values=["Métrica"],
            fill_color="lightslategray",
            align="left",
            font=dict(color="white"),
        ),
        cells=dict(
            values=[
                [
                    f"Esperado (E[S_T])",
                    f"Mediana (S_T 50%)",
                    f"Prob. de lucro (S_T > S0)",
                    *var_rows,
                    f"Prob. de perda > {metrics.loss_threshold_pct*100:.2f}%",
                    f"Max Drawdown (médio)",
                ]
            ],
            fill_color="lavender",
            align="left",
            font=dict(size=12),
        ),
    )

    subplot.add_trace(table, row=2, col=2)

    # Observação: Table usa apenas uma coluna em header; mantemos simples.
    # Ajustar valores manualmente em duas colunas seria mais elaborado; a UI já é legível.

    # Botões do fan chart (toggle confiança) - com array de visibilidade no tamanho total de traces.
    base_visibility = [
        (t.visible if getattr(t, "visible", None) is not None else True) for t in subplot.data
    ]
    buttons = []
    for c_key in conf_keys_sorted:
        visibility = base_visibility.copy()
        # Desligar todas as bandas e ligar apenas a banda da confiança selecionada.
        for idx in range(len(conf_keys_sorted)):
            upper_idx = 1 + 2 * idx
            lower_idx = 2 + 2 * idx
            visibility[upper_idx] = False
            visibility[lower_idx] = False
        selected_idx = conf_keys_sorted.index(c_key)
        visibility[1 + 2 * selected_idx] = True
        visibility[2 + 2 * selected_idx] = True

        buttons.append(
            dict(
                label=f"{c_key}",
                method="update",
                args=[
                    {"visible": visibility},
                    {"title": {"text": f"Fan Chart - {sim.ticker} ({sim.model_used}) - Confiança {c_key}", "x": 0.01}},
                ],
            )
        )

    subplot.update_layout(
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                active=conf_keys_sorted.index(initial_conf) if initial_conf in conf_keys_sorted else 0,
                buttons=buttons,
                x=0.0,
                y=1.12,
                xanchor="left",
                yanchor="top",
            )
        ],
        title=dict(text=f"Fan Chart - {sim.ticker} ({sim.model_used})", x=0.01),
        height=700,
    )

    subplot.write_html(output_path, include_plotlyjs=True)
    return output_path

