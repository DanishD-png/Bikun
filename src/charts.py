"""Pembuat visualisasi grafik interaktif tren kepadatan Bikun menggunakan Plotly."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from src.config import AMBANG_LENGANG, AMBANG_PADAT


def create_daily_trend_chart(
    trend_df: pd.DataFrame,
    selected_hour: int,
    dari: str,
    ke: str,
    hari: str,
    cuaca: str,
) -> go.Figure:
    """Bangun grafik garis Plotly untuk membandingkan kepadatan Bikun dari 07:00 hingga 21:00."""
    max_y = max(48, int(trend_df["banyak_penumpang"].max()) + 10)

    fig = go.Figure()

    # Zona latar ambang batas kepadatan (ditempatkan tenang tanpa menabrak data pagi)
    fig.add_hrect(
        y0=0,
        y1=AMBANG_LENGANG,
        fillcolor="rgba(21, 128, 61, 0.06)",
        line_width=0,
        annotation_text="Lengang (<20)",
        annotation_position="bottom right",
        annotation_font=dict(size=11, color="#15803D"),
    )
    fig.add_hrect(
        y0=AMBANG_LENGANG,
        y1=AMBANG_PADAT,
        fillcolor="rgba(180, 83, 9, 0.06)",
        line_width=0,
        annotation_text="Sedang (20–35)",
        annotation_position="top right",
        annotation_font=dict(size=11, color="#B45309"),
    )
    fig.add_hrect(
        y0=AMBANG_PADAT,
        y1=max_y,
        fillcolor="rgba(185, 28, 28, 0.06)",
        line_width=0,
        annotation_text="Padat (>35)",
        annotation_position="top right",
        annotation_font=dict(size=11, color="#B91C1C"),
    )

    # Garis utama tren sepanjang hari
    fig.add_trace(
        go.Scatter(
            x=trend_df["jam_label"],
            y=trend_df["banyak_penumpang"],
            mode="lines+markers",
            name="Perkiraan penumpang",
            line=dict(color="#18181B", width=2.75, shape="spline", smoothing=0.55),
            marker=dict(
                size=9,
                color=trend_df["warna"],
                line=dict(color="#FFFFFF", width=2),
            ),
            customdata=trend_df[["status"]],
            hovertemplate=(
                "<b>Pukul %{x}</b><br>"
                "Perkiraan: <b>%{y} penumpang</b><br>"
                "Status: <b>%{customdata[0]}</b>"
                "<extra></extra>"
            ),
        )
    )

    # Penanda jam keberangkatan pilihan pengguna
    selected_rows = trend_df.loc[trend_df["jam"] == selected_hour]
    if not selected_rows.empty:
        sel = selected_rows.iloc[0]
        fig.add_vline(
            x=sel["jam_label"],
            line_width=2,
            line_dash="dash",
            line_color="#CA8A04",
        )
        fig.add_trace(
            go.Scatter(
                x=[sel["jam_label"]],
                y=[sel["banyak_penumpang"]],
                mode="markers",
                name="Jam pilihanmu",
                marker=dict(
                    size=14,
                    color="#FACC15",
                    symbol="diamond",
                    line=dict(color="#18181B", width=2),
                ),
                hovertemplate=(
                    "<b>Jam pilihanmu (%{x})</b><br>"
                    "Perkiraan: <b>%{y} penumpang</b><br>"
                    f"Status: <b>{sel['status']}</b>"
                    "<extra></extra>"
                ),
            )
        )
        fig.add_annotation(
            x=sel["jam_label"],
            y=sel["banyak_penumpang"],
            text=f"<b>{int(sel['banyak_penumpang'])} org</b>",
            showarrow=False,
            yshift=18,
            font=dict(color="#18181B", size=12, family="Plus Jakarta Sans, sans-serif"),
            bgcolor="rgba(255, 255, 255, 0.85)",
            borderpad=2,
        )

    fig.update_layout(
        template="plotly_white",
        font=dict(color="#18181B", family="Plus Jakarta Sans, sans-serif"),
        xaxis=dict(
            title=dict(text="Jam operasional (WIB)", font=dict(color="#52525B", size=12)),
            showgrid=False,
            tickangle=-30,
            tickfont=dict(color="#52525B", size=11),
            linecolor="#E4E4E7",
        ),
        yaxis=dict(
            title=dict(text="Jumlah penumpang", font=dict(color="#52525B", size=12)),
            range=[0, max_y],
            gridcolor="rgba(113, 113, 122, 0.16)",
            zeroline=False,
            tickfont=dict(color="#52525B", size=11),
        ),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=16, r=16, t=42, b=76),
        height=410,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color="#18181B", size=12),
            bgcolor="rgba(255,255,255,0)",
        ),
        hovermode="x unified",
    )

    return fig
