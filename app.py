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
    JAM_OPERASIONAL_INFO,
    JAM_OPS_LABELS,
    KAPASITAS_BUS,
    WARNA_BIKUN_LIST,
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


def format_jam(jam: float) -> str:
    """Ubah jam desimal (8.5) menjadi label 08:30."""
    total_menit = int(round(float(jam) * 60))
    return f"{total_menit // 60:02d}:{total_menit % 60:02d}"


def render_result_board(
    dari: str,
    ke: str,
    hari: str,
    jam: float,
    cuaca: str,
    warna_bikun: str,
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
                Bikun {escape(warna_bikun)} · {escape(dari)} ke {escape(ke)}, {escape(hari)} pukul {format_jam(jam)} WIB ({escape(cuaca)})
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

    # Strip input perjalanan di bagian atas agar grafik di bawah tampil lega.
    # Halte asal tidak dipilih bebas: otomatis halte sebelumnya dari halte tujuan.
    r1_c1, r1_c2, r1_c3, r1_c4 = st.columns([0.9, 1.2, 1.2, 1.0], gap="medium")
    with r1_c1:
        warna_bikun = st.selectbox(
            "Lin Bikun",
            options=WARNA_BIKUN_LIST,
            index=0,
            help="Merah dan Biru melayani putaran rute yang berlawanan arah.",
        )
    with r1_c2:
        ke = st.selectbox(
            "Halte tujuan (ke)",
            options=HALTE_LIST,
            index=9,
            help="Halte tempat kamu turun.",
        )

    rute_aktif = HALTE_LIST if warna_bikun == "Merah" else list(reversed(HALTE_LIST))
    indeks_tujuan = rute_aktif.index(ke)
    dari_otomatis = rute_aktif[indeks_tujuan - 1]

    with r1_c3:
        dari = st.selectbox(
            "Halte asal (dari)",
            options=[dari_otomatis],
            index=0,
            disabled=True,
            help="Otomatis mengikuti halte sebelumnya pada urutan rute.",
            key=f"halte_asal_{warna_bikun}_{ke}",
        )
    with r1_c4:
        hari = st.selectbox(
            "Hari",
            options=HARI_LIST,
            index=0,
        )

    r2_c1, r2_c2, r2_c3 = st.columns([1.0, 1.5, 1.2], gap="medium")
    with r2_c1:
        jam_label = st.selectbox(
            "Jam keberangkatan",
            options=JAM_OPS_LABELS,
            index=2,
            help="Pilihan waktu tiap 30 menit pada jam operasional Bikun.",
        )
        jam = int(jam_label[:2]) + int(jam_label[3:]) / 60
        st.caption(JAM_OPERASIONAL_INFO)
    with r2_c2:
        mode_penumpang = st.radio(
            "Mode jumlah penumpang",
            options=["Isi manual", "Prediksi otomatis"],
            index=0,
            horizontal=True,
            help="Pilih otomatis kalau kamu tidak tahu jumlah penumpang sebelum turun.",
        )
    with r2_c3:
        cuaca = st.radio(
            "Cuaca saat ini",
            options=CUACA_LIST,
            index=0,
            horizontal=True,
        )

    pakai_penumpang = mode_penumpang == "Isi manual"
    r3_c1, r3_c2 = st.columns([3.0, 0.8], gap="medium", vertical_alignment="bottom")
    with r3_c1:
        if pakai_penumpang:
            penumpang_sebelum_turun = st.slider(
                "Penumpang sebelum turun",
                min_value=0,
                max_value=KAPASITAS_BUS,
                value=25,
                step=1,
                help="Perkiraan jumlah penumpang di bus sebelum sampai di halte tujuan.",
            )
        else:
            penumpang_sebelum_turun = 25
            st.caption(
                "Mode otomatis: jumlah penumpang tidak perlu diisi. "
                "Model memakai rute, jam, hari, cuaca, dan lin Bikun saja."
            )
    with r3_c2:
        submitted = st.button(
            "Cek Kepadatan",
            width="stretch",
        )

    if submitted:
        st.session_state["validation_error"] = None
        st.session_state["last_query"] = {
            "dari": dari,
            "ke": ke,
            "hari": hari,
            "jam": float(jam),
            "cuaca": cuaca,
            "warna_bikun": warna_bikun,
            "penumpang_sebelum_turun": int(penumpang_sebelum_turun),
            "pakai_penumpang": bool(pakai_penumpang),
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
        q_warna = last_query.get("warna_bikun", "Merah")
        q_sebelum = last_query.get("penumpang_sebelum_turun", 25)
        q_pakai_penumpang = last_query.get("pakai_penumpang", True)

        pred_count, mode, runtime_warning = predict_passenger_count(
            dari=q_dari,
            ke=q_ke,
            hari=q_hari,
            jam=q_jam,
            cuaca=q_cuaca,
            warna_bikun=q_warna,
            penumpang_sebelum_turun=q_sebelum,
            pakai_penumpang=q_pakai_penumpang,
            artifact=model_artifact,
        )
        trend_df, _, _ = simulate_daily_trend(
            dari=q_dari,
            ke=q_ke,
            hari=q_hari,
            cuaca=q_cuaca,
            warna_bikun=q_warna,
            penumpang_sebelum_turun=q_sebelum,
            pakai_penumpang=q_pakai_penumpang,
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
                warna_bikun=q_warna,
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
