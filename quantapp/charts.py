"""Plotly figures. Colors are a colorblind-checked categorical palette assigned
in fixed order by series, so a series keeps its color across every chart."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#8a8a8a"
DIVERGING = [[0.0, "#ec4647"], [0.5, "#efefef"], [1.0, "#257de0"]]  # red - gray - blue
FACTOR_COLORS = {"Alpha": "#6a4ce2", "Alpha (ann.)": "#6a4ce2", "Mkt-RF": PALETTE[0], "SMB": PALETTE[1],
                 "HML": PALETTE[2], "Mom": PALETTE[3]}


def color_map(names) -> dict[str, str]:
    """Stable color per series name; benchmarks are drawn dashed, not recolored."""
    return {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(names)}


def _layout(fig: go.Figure, title: str, yfmt: str | None = None, height: int = 420) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left"),
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.2)", zerolinecolor="rgba(128,128,128,0.5)")
    if yfmt:
        fig.update_yaxes(tickformat=yfmt)
    return fig


def _lines(df: pd.DataFrame, colors: dict, benchmarks=(), fmt=".2%") -> go.Figure:
    fig = go.Figure()
    for c in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df[c], name=c, mode="lines",
            line=dict(width=2, color=colors.get(c, NEUTRAL), dash="dash" if c in benchmarks else "solid"),
            hovertemplate=f"%{{y:{fmt}}}",
        ))
    return fig


def growth_chart(equity: pd.DataFrame, colors, benchmarks=(), log=False, initial=10_000) -> go.Figure:
    fig = _lines(equity, colors, benchmarks, fmt="$,.0f")
    _layout(fig, f"Growth of ${initial:,.0f}", yfmt="$,.0f", height=460)
    if log:
        fig.update_yaxes(type="log")
    return fig


def drawdown_chart(dd: pd.DataFrame, colors, benchmarks=()) -> go.Figure:
    return _layout(_lines(dd, colors, benchmarks), "Drawdown from prior peak", yfmt=".0%", height=320)


def rolling_chart(df: pd.DataFrame, colors, title, benchmarks=(), fmt=".2f", yfmt=None, ref=None) -> go.Figure:
    fig = _lines(df.dropna(how="all"), colors, benchmarks, fmt=fmt)
    if ref is not None:
        fig.add_hline(y=ref, line=dict(color=NEUTRAL, width=1, dash="dot"))
    return _layout(fig, title, yfmt=yfmt, height=320)


def annual_returns_chart(yr: pd.DataFrame, colors) -> go.Figure:
    fig = go.Figure()
    for c in yr.columns:
        fig.add_trace(go.Bar(x=yr.index.astype(str), y=yr[c], name=c, marker_color=colors.get(c, NEUTRAL),
                             hovertemplate="%{y:.2%}"))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
    return _layout(fig, "Calendar-year returns", yfmt=".0%", height=360)


def risk_return_scatter(stats: pd.DataFrame, colors) -> go.Figure:
    fig = go.Figure()
    for c in stats.columns:
        fig.add_trace(go.Scatter(
            x=[stats.loc["Volatility (ann.)", c]], y=[stats.loc["CAGR", c]], name=c, mode="markers+text",
            text=[c], textposition="top center",
            marker=dict(size=12, color=colors.get(c, NEUTRAL), line=dict(width=2, color="white")),
            hovertemplate="Vol %{x:.2%}<br>CAGR %{y:.2%}<extra>" + c + "</extra>",
        ))
    _layout(fig, "Risk vs return", yfmt=".1%", height=380)
    fig.update_xaxes(tickformat=".1%", title="Annualized volatility")
    fig.update_yaxes(title="CAGR")
    fig.update_layout(hovermode="closest", showlegend=False)
    return fig


def weights_chart(weights: pd.DataFrame, title="Holding weights over time") -> go.Figure:
    w = weights.resample("W-FRI").last().dropna(how="all")
    colors = color_map(w.columns)
    fig = go.Figure()
    for c in w.columns:
        fig.add_trace(go.Scatter(x=w.index, y=w[c], name=c, mode="lines", stackgroup="one",
                                 line=dict(width=0.5, color="white"), fillcolor=colors[c],
                                 hovertemplate="%{y:.1%}"))
    return _layout(fig, title, yfmt=".0%", height=360)


def heatmap(df: pd.DataFrame, title: str, fmt=".2f", zmid=0.0, pct=False, height=None) -> go.Figure:
    z = df.to_numpy(dtype=float)
    text = [[("" if np.isnan(v) else (f"{v:.1%}" if pct else format(v, fmt))) for v in row] for row in z]
    lim = np.nanmax(np.abs(z)) if np.isfinite(z).any() else 1.0
    fig = go.Figure(go.Heatmap(
        z=z, x=[str(c) for c in df.columns], y=[str(i) for i in df.index], text=text, texttemplate="%{text}",
        colorscale=DIVERGING, zmid=zmid, zmin=-lim, zmax=lim, xgap=2, ygap=2,
        hovertemplate="%{y} · %{x}: %{text}<extra></extra>", showscale=False,
    ))
    fig.update_yaxes(autorange="reversed")
    _layout(fig, title, height=height or max(260, 28 * len(df) + 90))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(side="top")
    return fig


def coef_chart(coef: pd.DataFrame, title="Carhart loadings with 95% confidence intervals") -> go.Figure:
    c = coef.drop(index="Alpha", errors="ignore")
    fig = go.Figure(go.Bar(
        x=c.index, y=c["coef"],
        marker_color=[FACTOR_COLORS.get(i, NEUTRAL) for i in c.index],
        error_y=dict(type="data", symmetric=False, array=c["ci high"] - c["coef"],
                     arrayminus=c["coef"] - c["ci low"], color="#666666", thickness=1.5, width=6),
        customdata=np.stack([c["t"], c["p"]], axis=1),
        hovertemplate="%{x}: %{y:.3f}<br>t = %{customdata[0]:.2f}, p = %{customdata[1]:.3f}<extra></extra>",
    ))
    fig.add_hline(y=0, line=dict(color=NEUTRAL, width=1))
    _layout(fig, title, height=360)
    fig.update_layout(hovermode="closest", showlegend=False, bargap=0.45)
    return fig


def rolling_loadings_chart(p: pd.DataFrame, window: int, freq: str) -> go.Figure:
    unit = "months" if freq == "monthly" else "days"
    fig = go.Figure()
    for c in [c for c in p.columns if c != "Alpha (ann.)"]:
        fig.add_trace(go.Scatter(x=p.index, y=p[c], name=c, mode="lines",
                                 line=dict(width=2, color=FACTOR_COLORS.get(c, NEUTRAL)),
                                 hovertemplate="%{y:.2f}"))
    fig.add_hline(y=0, line=dict(color=NEUTRAL, width=1))
    fig.add_hline(y=1, line=dict(color=NEUTRAL, width=1, dash="dot"))
    return _layout(fig, f"Rolling factor loadings ({window} {unit} window)", height=380)


def rolling_alpha_chart(p: pd.DataFrame, window: int, freq: str) -> go.Figure:
    unit = "months" if freq == "monthly" else "days"
    fig = go.Figure(go.Scatter(x=p.index, y=p["Alpha (ann.)"], mode="lines", name="Alpha",
                               line=dict(width=2, color=FACTOR_COLORS["Alpha"]), hovertemplate="%{y:.2%}"))
    fig.add_hline(y=0, line=dict(color=NEUTRAL, width=1))
    return _layout(fig, f"Rolling annualized alpha ({window} {unit} window)", yfmt=".0%", height=300)


def attribution_chart(attr: pd.DataFrame) -> go.Figure:
    a = attr["contribution (ann.)"]
    parts = a.drop(index=["Total excess return", "Residual"], errors="ignore")
    fig = go.Figure(go.Waterfall(
        x=list(parts.index) + ["Total excess return"],
        y=list(parts.values) + [a["Total excess return"]],
        measure=["relative"] * len(parts) + ["total"],
        increasing=dict(marker=dict(color=PALETTE[0])),
        decreasing=dict(marker=dict(color=PALETTE[7])),
        totals=dict(marker=dict(color=NEUTRAL)),
        connector=dict(line=dict(color="rgba(128,128,128,0.4)", width=1)),
        texttemplate="%{y:.2%}", textposition="outside",
        hovertemplate="%{x}: %{y:.2%}<extra></extra>",
    ))
    _layout(fig, "Where the excess return came from (annualized)", yfmt=".1%", height=380)
    fig.update_layout(hovermode="closest", showlegend=False)
    return fig
