"""Entry point aplikasi web Streamlit untuk BikunPredict."""

from __future__ import annotations

from html import escape

import streamlit as st

from src.charts import create_daily_trend_chart
from src.config import (
    CSS_PATH,
    CUACA_LIST,
    HALTE_LIST,
    HARI_LIST,
    JAM_MULAI,
    JAM_SELESAI,
)
from src.predictor import (
    classify_congestion,
    find_model_file,
    load_model_artifact,
    predict_passenger_count,
    recommend_alternative_hours,
    simulate_daily_trend,
)

st.set_page_config(
    page_title="BikunPredict — Perkiraan Kepadatan Bis Kuning UI",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_custom_css() -> None:
    """Muat dan terapkan Custom CSS dari assets/style.css."""
    if CSS_PATH.is_file():
        css_text = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def render_header(model_available: bool, model_filename: str | None) -> None:
    """Tampilkan header papan transit BikunPredict dan status sumber prediksi."""
    if model_available and model_filename:
        pill_html = (
            f'<span class="transit-source-pill is-model">'
            f"Model aktif: {escape(model_filename)}"
            f"</span>"
        )
    else:
        pill_html = (
            '<span class="transit-source-pill is-demo">'
            "Mode simulasi (model .joblib belum tersedia)"
            "</span>"
        )

    st.markdown(
        f"""
        <header class="transit-header">
            <div>
                <h1 class="transit-title">BikunPredict</h1>
                <p class="transit-lead">
                    Cek perkiraan kepadatan Bis Kuning UI dan bandingkan jam sibuk harian sebelum kamu berjalan ke halte.
                </p>
            </div>
            {pill_html}
        </header>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_guide() -> None:
    """Tampilkan panduan ambang kepadatan dan informasi tim di sidebar."""
    with st.sidebar:
        st.subheader("Panduan tingkat kepadatan")
        st.markdown(
            """
            - **Lengang**: di bawah `20` penumpang
            - **Sedang**: `20` hingga `35` penumpang
            - **Padat**: di atas `35` penumpang
            """
        )
        st.divider()
        st.caption(
            "Tugas Proyek Dasar-Dasar Pemrograman 1 (Python) — "
            "Athalia (Data), Labib (Machine Learning), Danish (Front-End)."
        )


def render_result_board(
    dari: str,
    ke: str,
    hari: str,
    jam: int,
    cuaca: str,
    passengers: int,
    insights: dict,
) -> None:
    """Tampilkan panel hasil prediksi utama beserta ringkasan jadwal alternatif."""
    status = classify_congestion(passengers)
    quietest = insights.get("quietest")
    peak = insights.get("peak")
    nearby = insights.get("nearby_quieter")
    avg_val = insights.get("avg_passengers", 0)

    if nearby:
        alt_label = "Alternatif terdekat (±2 jam)"
        alt_value = f"{nearby['jam_label']} WIB (lebih sepi {nearby['selisih']} org)"
    else:
        alt_label = "Rata-rata sepanjang hari"
        alt_value = f"~{avg_val} penumpang (jammu sudah optimal)"

    quietest_text = (
        f"{quietest['jam_label']} WIB (~{quietest['banyak_penumpang']} org)"
        if quietest
        else "-"
    )
    peak_text = (
        f"{peak['jam_label']} WIB (~{peak['banyak_penumpang']} org)"
        if peak
        else "-"
    )

    st.markdown(
        f"""
        <section class="result-board {status['level']}">
            <div class="result-context">
                {escape(dari)} ke {escape(ke)}, {escape(hari)} pukul {jam:02d}:00 WIB ({escape(cuaca)})
            </div>
            <div class="result-figure-row">
                <div class="result-figure-group">
                    <span class="result-number">{passengers}</span>
                    <span class="result-unit">penumpang</span>
                </div>
                <span class="status-tag {status['level']}">{escape(status['label'])}</span>
            </div>
            <p class="result-advice">{escape(status['description'])}</p>
            <div class="schedule-facts">
                <div class="fact-row">
                    <span class="fact-label">{alt_label}</span>
                    <span class="fact-value">{escape(alt_value)}</span>
                </div>
                <div class="fact-row">
                    <span class="fact-label">Jam paling lengang</span>
                    <span class="fact-value">{escape(quietest_text)}</span>
                </div>
                <div class="fact-row">
                    <span class="fact-label">Jam paling padat</span>
                    <span class="fact-value">{escape(peak_text)}</span>
                </div>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Fungsi utama aplikasi BikunPredict."""
    inject_custom_css()
    render_sidebar_guide()

    model_path = find_model_file()
    model_artifact = None
    model_load_error: str | None = None

    if model_path is not None:
        try:
            model_artifact = load_model_artifact(str(model_path))
        except Exception as exc:  # noqa: BLE001
            model_load_error = f"Model `{model_path.name}` tidak dapat dimuat: {exc}."

    render_header(
        model_available=model_artifact is not None,
        model_filename=model_path.name if model_path else None,
    )

    if model_load_error:
        st.warning(f"{model_load_error} Aplikasi memakai mode simulasi sementara.")

    # Strip input perjalanan di bagian atas agar grafik di bawah tampil lega
    with st.form("bikun_prediction_form"):
        r1_c1, r1_c2, r1_c3 = st.columns([1.2, 1.2, 1.0], gap="medium")
        with r1_c1:
            dari = st.selectbox(
                "Halte asal (dari)",
                options=HALTE_LIST,
                index=0,
                help="Halte tempat kamu naik Bikun.",
            )
        with r1_c2:
            ke = st.selectbox(
                "Halte tujuan (ke)",
                options=HALTE_LIST,
                index=3,
                help="Halte tempat kamu turun.",
            )
        with r1_c3:
            hari = st.selectbox(
                "Hari",
                options=HARI_LIST,
                index=0,
            )

        r2_c1, r2_c2, r2_c3 = st.columns([1.3, 1.2, 0.9], gap="medium", vertical_alignment="bottom")
        with r2_c1:
            jam = st.slider(
                "Jam keberangkatan",
                min_value=JAM_MULAI,
                max_value=JAM_SELESAI,
                value=8,
                step=1,
                format="%02d:00",
                help="Jam operasional Bikun (07:00 – 21:00).",
            )
        with r2_c2:
            cuaca = st.radio(
                "Cuaca saat ini",
                options=CUACA_LIST,
                index=0,
                horizontal=True,
            )
        with r2_c3:
            submitted = st.form_submit_button(
                "Cek Kepadatan",
                width="stretch",
            )

    if submitted:
        if dari == ke:
            st.session_state["validation_error"] = (
                "Halte asal dan halte tujuan masih sama. Pilih halte tujuan yang berbeda untuk mengecek rute."
            )
        else:
            st.session_state["validation_error"] = None
            st.session_state["last_query"] = {
                "dari": dari,
                "ke": ke,
                "hari": hari,
                "jam": int(jam),
                "cuaca": cuaca,
            }

    validation_error = st.session_state.get("validation_error")
    last_query = st.session_state.get("last_query")

    if validation_error:
        st.error(validation_error)

    if last_query:
        q_dari = last_query["dari"]
        q_ke = last_query["ke"]
        q_hari = last_query["hari"]
        q_jam = last_query["jam"]
        q_cuaca = last_query["cuaca"]

        pred_count, mode, runtime_warning = predict_passenger_count(
            dari=q_dari,
            ke=q_ke,
            hari=q_hari,
            jam=q_jam,
            cuaca=q_cuaca,
            artifact=model_artifact,
        )
        trend_df, _, _ = simulate_daily_trend(
            dari=q_dari,
            ke=q_ke,
            hari=q_hari,
            cuaca=q_cuaca,
            artifact=model_artifact,
        )
        insights = recommend_alternative_hours(trend_df, selected_hour=q_jam)

        if runtime_warning:
            st.warning(runtime_warning)

        col_result, col_chart = st.columns([1.0, 1.85], gap="large")

        with col_result:
            render_result_board(
                dari=q_dari,
                ke=q_ke,
                hari=q_hari,
                jam=q_jam,
                cuaca=q_cuaca,
                passengers=pred_count,
                insights=insights,
            )
            if mode == "simulasi":
                st.markdown(
                    '<p class="inline-note">'
                    "Angka di atas masih memakai data simulasi karena file model <code>.joblib</code> belum ditambahkan ke folder <code>models/</code>."
                    "</p>",
                    unsafe_allow_html=True,
                )

        with col_chart:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div class="chart-heading">Tren kepadatan sepanjang hari</div>
                    <p class="chart-sub">
                        Perbandingan perkiraan penumpang untuk rute {escape(q_dari)} ke {escape(q_ke)} pada hari {escape(q_hari)} ({escape(q_cuaca)}).
                    </p>
                    """,
                    unsafe_allow_html=True,
                )
                fig = create_daily_trend_chart(
                    trend_df=trend_df,
                    selected_hour=q_jam,
                    dari=q_dari,
                    ke=q_ke,
                    hari=q_hari,
                    cuaca=q_cuaca,
                )
                st.plotly_chart(fig, width="stretch", theme=None)
    else:
        st.markdown(
            """
            <section class="empty-prompt">
                <h3>Pilih rute dan jam keberangkatan di atas</h3>
                <p>
                    Tentukan halte asal, halte tujuan, hari, jam, dan kondisi cuaca, lalu tekan
                    <strong>Cek Kepadatan</strong> untuk melihat perkiraan jumlah penumpang dan jam alternatif yang lebih lengang.
                </p>
            </section>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
