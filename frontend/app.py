"""
SmartTransit AI — Streamlit Dashboard
Giao diện điều hành giao thông TP.HCM: tông xanh navy tối, thẻ kính mờ, Plotly + Folium.
Toàn bộ dữ liệu lấy từ FastAPI backend (không sửa endpoint hay logic model).
"""

import os
import sys
import base64
from datetime import datetime
from pathlib import Path

import requests
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import streamlit.components.v1 as components

# Đảm bảo import được theme.py / maps.py dù chạy từ thư mục gốc hay trong frontend/
sys.path.insert(0, str(Path(__file__).resolve().parent))

from theme import (
    CYAN, BLUE, MUTED, TEXT,
    LEVEL_LABELS, LEVEL_COLORS, LEVEL_SOFT,
    WEATHER_LABELS, WEATHER_ICONS, DOW_NAMES,
    icon, esc, hex_to_rgba,
    inject_css, page_header, chip, pill, kpi_card,
    panel_title, glass_panel, style_figure, render_chart,
)
from maps import build_segments_map, build_hotspots_map

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
# Dùng 127.0.0.1 thay vì localhost để tránh Windows thử IPv6 (::1) trước rồi mới fallback
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
API = f"{BACKEND_URL}/api/v1"

st.set_page_config(
    page_title="SmartTransit AI — Dự báo ùn tắc giao thông TP.HCM",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()


def _modern_streamlit() -> bool:
    """Streamlit >= 1.50 dùng width='stretch' thay cho use_container_width."""
    try:
        major, minor = (int(p) for p in st.__version__.split(".")[:2])
        return (major, minor) >= (1, 50)
    except Exception:
        return False


MODERN_ST = _modern_streamlit()


def action_button(label: str, key: str = None):
    if MODERN_ST:
        return st.button(label, key=key, width="stretch")
    return st.button(label, key=key, use_container_width=True)


def submit_button(label: str):
    if MODERN_ST:
        return st.form_submit_button(label, width="stretch")
    return st.form_submit_button(label, use_container_width=True)


def show_image(data, caption: str = None):
    if MODERN_ST:
        st.image(data, caption=caption, width="stretch")
    else:
        st.image(data, caption=caption, use_container_width=True)


# ─────────────────────────────────────────────────────────────
# API HELPERS
# ─────────────────────────────────────────────────────────────
@st.cache_data(ttl=30)
def fetch_realtime(district=None):
    params = {"district": district} if district else {}
    try:
        r = requests.get(f"{API}/realtime", params=params, timeout=5)
        return r.json() if r.ok else None
    except Exception:
        return None


@st.cache_data(ttl=300)
def fetch_segments():
    try:
        r = requests.get(f"{API}/segments", timeout=5)
        return r.json() if r.ok else None
    except Exception:
        return None


@st.cache_data(ttl=60)
def fetch_hotspots(limit=10):
    try:
        r = requests.get(f"{API}/hotspots", params={"limit": limit}, timeout=5)
        return r.json() if r.ok else None
    except Exception:
        return None


@st.cache_data(ttl=300)
def fetch_hourly_stats(dow=None):
    params = {"day_of_week": dow} if dow is not None else {}
    try:
        r = requests.get(f"{API}/stats/hourly", params=params, timeout=5)
        return r.json() if r.ok else None
    except Exception:
        return None


@st.cache_data(ttl=300)
def fetch_model_info():
    try:
        r = requests.get(f"{API}/model-info", timeout=5)
        return r.json() if r.ok else None
    except Exception:
        return None


@st.cache_data(ttl=15)
def check_backend():
    try:
        r = requests.get(f"{BACKEND_URL}/health", timeout=3)
        return r.ok
    except Exception:
        return False


def call_predict(payload: dict):
    try:
        r = requests.post(f"{API}/predict", json=payload, timeout=5)
        return r.json() if r.ok else {"error": r.text}
    except Exception as e:
        return {"error": str(e)}


@st.cache_data(ttl=300)
def fetch_model_comparison():
    """Lấy bảng so sánh model từ /api/v1/model-info."""
    try:
        r = requests.get(f"{API}/model-info", timeout=5)
        if r.ok:
            data = r.json()
            return data.get("metrics", {}).get("comparison", {})
    except Exception:
        pass
    return {}


# ─────────────────────────────────────────────────────────────
# SMALL HELPERS
# ─────────────────────────────────────────────────────────────
def format_snapshot_time(iso_str):
    if not iso_str:
        return "—"
    try:
        dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        return dt.strftime("%H:%M · %d/%m/%Y")
    except Exception:
        return str(iso_str)[:16].replace("T", " ")


def format_model_time(iso_str):
    if not iso_str:
        return "—"
    try:
        dt = datetime.fromisoformat(str(iso_str))
        return dt.strftime("%d/%m/%Y · %H:%M")
    except Exception:
        return str(iso_str)[:16].replace("T", " ")


def level_for_avg(value) -> int:
    """Gán màu theo mức kẹt trung bình 0–3 (dùng cho biểu đồ cột)."""
    try:
        v = float(value)
    except Exception:
        return 0
    if v < 0.75:
        return 0
    if v < 1.5:
        return 1
    if v < 2.25:
        return 2
    return 3


def get_segment_options(segments_data: dict) -> dict:
    options = {}
    if segments_data and segments_data.get("segments"):
        for seg in segments_data["segments"]:
            label = f"{seg['segment_id']} — {seg['street_name']} ({seg['district_code']})"
            options[label] = {
                "segment_id": seg["segment_id"],
                "lanes": seg.get("lanes") or 4,
                "street_name": seg.get("street_name", ""),
                "district_code": seg.get("district_code", ""),
            }
    if not options:
        options["Q1_NTH_001 — Nguyễn Trãi Q1"] = {
            "segment_id": "Q1_NTH_001",
            "lanes": 4,
            "street_name": "Nguyễn Trãi",
            "district_code": "Q1",
        }
    return options


def render_prediction_result(result: dict, context_rows: list) -> None:
    level = int(result.get("congestion_level", 0) or 0)
    color = LEVEL_COLORS.get(level, result.get("congestion_color", CYAN))
    soft = LEVEL_SOFT.get(level, LEVEL_SOFT[0])
    label = result.get("congestion_label", "")
    confidence = float(result.get("confidence", 0) or 0)
    speed = result.get("estimated_speed_kmh", 0)
    recommendation = result.get("recommendation", "")

    st.markdown(
        f"""
<div class="result-hero" style="--c:{color}; --soft:{soft}">
  <div>
    <div class="eyebrow" style="color:{color}">KẾT QUẢ DỰ BÁO</div>
    <div class="result-label">{esc(label)}</div>
    <div class="result-reco">{esc(recommendation)}</div>
  </div>
  <div class="result-metrics">
    <div class="rm"><span>Độ tin cậy</span><strong>{confidence * 100:.1f}%</strong></div>
    <div class="rm"><span>Tốc độ ước tính</span><strong>~{speed} km/h</strong></div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    col_prob, col_ctx = st.columns([1.35, 1], gap="medium")
    with col_prob:
        with glass_panel():
            panel_title("Phân tích xác suất", "4 mức ùn tắc")
            probs = result.get("probabilities", {}) or {}
            if probs:
                labels = list(probs.keys())
                values = [float(v) for v in probs.values()]
                colors = [LEVEL_COLORS.get(i, LEVEL_COLORS[0]) for i in range(len(labels))]
                fig = go.Figure(
                    go.Bar(
                        x=values,
                        y=labels,
                        orientation="h",
                        marker=dict(color=colors, line=dict(width=0)),
                        text=[f"{v * 100:.1f}%" for v in values],
                        textposition="outside",
                        textfont=dict(color=TEXT, size=11),
                        cliponaxis=False,
                        hovertemplate="%{y}: %{x:.1%}<extra></extra>",
                    )
                )
                style_figure(fig, height=230)
                fig.update_layout(margin=dict(l=8, r=48, t=8, b=8), bargap=0.35)
                fig.update_xaxes(range=[0, 1.15], tickformat=".0%", title_text="Xác suất")
                fig.update_yaxes(title_text="")
                render_chart(fig)

    with col_ctx:
        with glass_panel():
            panel_title("Thông số đầu vào", "Backend tự lấy lịch sử tốc độ")
            rows_html = "".join(
                f'<div class="info-row"><span>{esc(k)}</span><strong>{esc(v)}</strong></div>'
                for k, v in context_rows
            )
            st.markdown(f'<div class="info-list">{rows_html}</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# PAGES
# ─────────────────────────────────────────────────────────────
def page_overview(district, district_name):
    realtime = fetch_realtime(district)
    if not realtime:
        page_header(
            "TỔNG QUAN",
            "Trung tâm điều hành giao thông",
            "SmartTransit AI tổng hợp trạng thái mạng lưới, hiệu năng mô hình và các điểm cần chú ý.",
        )
        st.error("Không kết nối được Backend API. Hãy kiểm tra backend đang chạy ở cổng 8000.")
        return

    segments = realtime.get("segments", [])
    summary = realtime.get("summary", {})
    total = realtime.get("total_segments", 0) or len(segments)
    counts = [
        summary.get("thong_thoang", 0),
        summary.get("cham", 0),
        summary.get("ket_nhe", 0),
        summary.get("ket_nang", 0),
    ]
    speeds = [float(s["avg_speed_kmh"]) for s in segments if s.get("avg_speed_kmh") is not None]
    avg_speed = sum(speeds) / len(speeds) if speeds else 0.0
    severe = counts[2] + counts[3]
    districts = {s.get("district_code") for s in segments if s.get("district_code")}

    stamps = [s.get("recorded_at") for s in segments if s.get("recorded_at")]
    snapshot_iso = max(stamps) if stamps else realtime.get("timestamp")

    page_header(
        "TỔNG QUAN",
        "Trung tâm điều hành giao thông",
        "SmartTransit AI tổng hợp trạng thái mạng lưới, hiệu năng mô hình và các điểm cần chú ý.",
        [
            chip(f"Cập nhật {format_snapshot_time(snapshot_iso)}"),
            chip(f"Phạm vi: {esc(district_name)}"),
            chip("Dữ liệu mô phỏng", tone="ok"),
        ],
    )

    cols = st.columns(4, gap="small")
    pct = lambda c: (c / total * 100) if total else 0
    cards = [
        ("Đoạn đường giám sát", str(total), f"{len(districts)} quận · {pct(counts[0]):.0f}% thông thoáng", CYAN, "map"),
        ("Tốc độ trung bình", f"{avg_speed:.1f}", "km/h · toàn mạng lưới", BLUE, "gauge"),
        ("Kẹt nhẹ & nặng", str(severe), f"{pct(severe):.0f}% mạng lưới · mức 2–3", "#fb923c", "alert"),
        ("Thông thoáng", str(counts[0]), f"{pct(counts[0]):.0f}% mạng lưới · mức 0", "#2dd4a7", "activity"),
    ]
    for col, (label, value, sub, color, icon_name) in zip(cols, cards):
        col.markdown(kpi_card(label, value, sub, color, icon_name), unsafe_allow_html=True)

    st.markdown('<div style="height:.8rem"></div>', unsafe_allow_html=True)

    col_dist, col_model = st.columns([1.1, 1], gap="medium")

    with col_dist:
        with glass_panel():
            panel_title("Phân bổ mức ùn tắc", f"{total} đoạn đường")
            fig_dist = go.Figure(
                go.Pie(
                    labels=[f"{LEVEL_LABELS[i]} · {counts[i]}" for i in range(4)],
                    values=counts,
                    hole=0.68,
                    sort=False,
                    direction="clockwise",
                    marker=dict(
                        colors=[LEVEL_COLORS[i] for i in range(4)],
                        line=dict(color="#0c1526", width=2),
                    ),
                    textinfo="none",
                    hovertemplate="%{label} đoạn (%{percent})<extra></extra>",
                )
            )
            fig_dist.add_annotation(
                text=f"<b>{total}</b><br>đoạn đường",
                showarrow=False,
                font=dict(size=16, color=TEXT),
                y=0.5,
            )
            style_figure(fig_dist, height=272, legend=True)
            fig_dist.update_layout(
                margin=dict(l=6, r=6, t=10, b=6),
                legend=dict(
                    orientation="h", y=-0.14, x=0.5, xanchor="center",
                    font=dict(color="#c7d7f0", size=11),
                ),
            )
            render_chart(fig_dist)

    with col_model:
        with glass_panel():
            model = fetch_model_info()
            panel_title("Hiệu năng mô hình AI", "4 mức ùn tắc")
            if model and model.get("loaded"):
                metrics = model.get("metrics") or {}

                def fmt_pct(v):
                    return f"{v * 100:.1f}%" if isinstance(v, (int, float)) else "—"

                st.markdown(
                    f"""
<div class="stat-grid">
  <div class="stat-box">
    <div class="s-label">Accuracy</div>
    <div class="s-value">{fmt_pct(metrics.get("accuracy"))}</div>
    <div class="s-sub">Tập kiểm thử theo thời gian</div>
  </div>
  <div class="stat-box">
    <div class="s-label">F1 Weighted</div>
    <div class="s-value">{fmt_pct(metrics.get("f1_weighted"))}</div>
    <div class="s-sub">Cân bằng theo lớp</div>
  </div>
  <div class="stat-box">
    <div class="s-label">F1 Macro</div>
    <div class="s-value">{fmt_pct(metrics.get("f1_macro"))}</div>
    <div class="s-sub">Trung bình 4 mức kẹt</div>
  </div>
  <div class="stat-box">
    <div class="s-label">Cross-validation</div>
    <div class="s-value">{fmt_pct(metrics.get("cv_mean"))}</div>
    <div class="s-sub">5-fold · std {fmt_pct(metrics.get("cv_std"))}</div>
  </div>
</div>
<div class="info-list" style="margin-top:.65rem">
  <div class="info-row"><span>Thuật toán</span><strong>{esc(model.get("model_type", "—"))}</strong></div>
  <div class="info-row"><span>Số đặc trưng</span><strong>{esc(model.get("n_features", "—"))}</strong></div>
  <div class="info-row"><span>Huấn luyện lúc</span><strong>{esc(format_model_time(metrics.get("trained_at")))}</strong></div>
  <div class="info-row"><span>Model hiện tại</span><strong>{esc(model.get("current_model_display", "—"))}</strong></div>
</div>
""",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="road-meta">Chưa lấy được thông tin model từ /api/v1/model-info.</div>',
                    unsafe_allow_html=True,
                )
            
            # Model comparison chart
            comparison = fetch_model_comparison()
            if comparison:
                st.markdown('<div style="height:.5rem"></div>', unsafe_allow_html=True)
                with glass_panel():
                    panel_title("So sánh hiệu năng các Model", "Accuracy & F1 Score")
                    
                    model_names = []
                    accuracies = []
                    f1_weights = []
                    f1_macros = []
                    
                    for key, val in comparison.items():
                        display_name = {
                            "rf": "Random Forest",
                            "xgb": "XGBoost", 
                            "lgbm": "LightGBM",
                            "dl_lstm": "LSTM",
                            "dl_gru": "GRU",
                            "lstm": "LSTM",
                            "gru": "GRU",
                        }.get(key, key.upper())
                        
                        model_names.append(display_name)
                        accuracies.append(val.get("accuracy", 0) * 100)
                        f1_weights.append(val.get("f1_weighted", 0) * 100)
                        f1_macros.append(val.get("f1_macro", 0) * 100)
                    
                    if model_names:
                        fig_comp = go.Figure()
                        
                        fig_comp.add_trace(go.Bar(
                            name="Accuracy",
                            x=model_names,
                            y=accuracies,
                            marker_color=CYAN,
                            text=[f"{v:.1f}%" for v in accuracies],
                            textposition="outside",
                            hovertemplate="%{x}<br>Accuracy: %{y:.1f}%<extra></extra>",
                        ))
                        
                        fig_comp.add_trace(go.Bar(
                            name="F1 Weighted",
                            x=model_names,
                            y=f1_weights,
                            marker_color=BLUE,
                            text=[f"{v:.1f}%" for v in f1_weights],
                            textposition="outside",
                            hovertemplate="%{x}<br>F1 Weighted: %{y:.1f}%<extra></extra>",
                        ))
                        
                        fig_comp.add_trace(go.Bar(
                            name="F1 Macro",
                            x=model_names,
                            y=f1_macros,
                            marker_color="#fb923c",
                            text=[f"{v:.1f}%" for v in f1_macros],
                            textposition="outside",
                            hovertemplate="%{x}<br>F1 Macro: %{y:.1f}%<extra></extra>",
                        ))
                        
                        style_figure(fig_comp, height=300)
                        fig_comp.update_layout(
                            barmode="group",
                            bargap=0.25,
                            bargroupgap=0.1,
                            yaxis=dict(range=[0, 105], title="Score (%)"),
                            legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center"),
                            margin=dict(l=10, r=10, t=10, b=10),
                        )
                        render_chart(fig_comp)

    st.markdown('<div style="height:.8rem"></div>', unsafe_allow_html=True)

    col_hot, col_scope = st.columns([1, 1], gap="medium")

    with col_hot:
        with glass_panel():
            panel_title("Điểm cần chú ý", "Tốc độ thấp nhất")
            hs_data = fetch_hotspots(50)
            rows = (hs_data or {}).get("hotspots", []) or []
            if district:
                rows = [r for r in rows if r.get("district_code") == district]
            rows = rows[:5]
            if rows:
                items = []
                for i, row in enumerate(rows, start=1):
                    lvl = int(row.get("congestion_level") or 0)
                    color = LEVEL_COLORS.get(lvl, LEVEL_COLORS[0])
                    soft = LEVEL_SOFT.get(lvl, LEVEL_SOFT[0])
                    speed = row.get("avg_speed_kmh")
                    speed_txt = f"{float(speed):.1f} km/h" if speed is not None else "—"
                    items.append(
                        f"""
<div class="rank-row" style="grid-template-columns:34px 1fr auto 82px">
  <div class="rank-num" style="--c:{color}; --soft:{soft}">{i}</div>
  <div>
    <span class="road-name">{esc(row.get("street_name", ""))}</span>
    <span class="road-meta">{esc(row.get("district_code", ""))} · {speed_txt}</span>
  </div>
  {pill(lvl, row.get("status_label") or LEVEL_LABELS.get(lvl))}
  <div class="rank-speed">{float(speed):.1f}<span>km/h</span></div>
</div>
""" if speed is not None else f"""
<div class="rank-row" style="grid-template-columns:34px 1fr auto">
  <div class="rank-num" style="--c:{color}; --soft:{soft}">{i}</div>
  <div>
    <span class="road-name">{esc(row.get("street_name", ""))}</span>
    <span class="road-meta">{esc(row.get("district_code", ""))}</span>
  </div>
  {pill(lvl, row.get("status_label") or LEVEL_LABELS.get(lvl))}
</div>
"""
                    )
                st.markdown(f'<div class="rank-list">{"".join(items)}</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="road-meta">Không có dữ liệu điểm nóng.</div>', unsafe_allow_html=True)

    with col_scope:
        with glass_panel():
            panel_title("Phạm vi dữ liệu", "Snapshot")
            segs_all = (fetch_segments() or {}).get("segments", []) or []
            n_districts = len({s.get("district_code") for s in segs_all if s.get("district_code")})
            st.markdown(
                f"""
<div class="info-list">
  <div class="info-row"><span>Nguồn dữ liệu</span><strong>Mô phỏng 6 tháng · 30 phút/bản ghi</strong></div>
  <div class="info-row"><span>Mạng lưới</span><strong>{len(segs_all)} đoạn đường · {n_districts} quận</strong></div>
  <div class="info-row"><span>Backend</span><strong>FastAPI · /api/v1</strong></div>
  <div class="info-row"><span>Lưu trữ</span><strong>PostgreSQL</strong></div>
  <div class="info-row"><span>Đơn vị dự báo</span><strong>Random Forest · 18 đặc trưng</strong></div>
</div>
<div class="road-meta" style="margin-top:.65rem; line-height:1.55">
  Trạng thái hiển thị là ảnh chụp dữ liệu mô phỏng tại thời điểm ghi nhận, không phải luồng giao thông trực tiếp.
</div>
""",
                unsafe_allow_html=True,
            )


def page_map(district, district_name):
    realtime = fetch_realtime(district)
    page_header(
        "GIÁM SÁT",
        "Bản đồ giao thông TP.HCM",
        "Mỗi đoạn đường được tô màu theo mức ùn tắc trong ảnh chụp dữ liệu mới nhất. Bấm vào đường để xem chi tiết.",
        [chip(f"Phạm vi: {esc(district_name)}")],
    )
    if not realtime or not realtime.get("segments"):
        st.error("Không kết nối được Backend API hoặc chưa có dữ liệu. Hãy kiểm tra backend và chạy seeder.")
        return

    segments = realtime.get("segments", [])
    summary = realtime.get("summary", {})
    total = realtime.get("total_segments", 0) or len(segments)
    counts = [
        summary.get("thong_thoang", 0),
        summary.get("cham", 0),
        summary.get("ket_nhe", 0),
        summary.get("ket_nang", 0),
    ]
    icons = ["activity", "gauge", "alert", "pin"]
    cols = st.columns(4, gap="small")
    for i, col in enumerate(cols):
        pct = (counts[i] / total * 100) if total else 0
        col.markdown(
            kpi_card(LEVEL_LABELS[i], str(counts[i]), f"{pct:.0f}% mạng lưới · mức {i}", LEVEL_COLORS[i], icons[i]),
            unsafe_allow_html=True,
        )

    st.markdown('<div style="height:.75rem"></div>', unsafe_allow_html=True)

    col_map, col_list = st.columns([2.3, 1], gap="medium")
    with col_map:
        with glass_panel():
            panel_title("Mạng lưới đường", f"{total} đoạn · {district_name}")
            m = build_segments_map(segments)
            components.html(m.get_root().render(), height=540, scrolling=False)

    with col_list:
        with glass_panel():
            panel_title("Danh sách đoạn đường", f"{total} đoạn")
            items = []
            for seg in segments:
                lvl = int(seg.get("congestion_level") or 0)
                speed = seg.get("avg_speed_kmh")
                speed_txt = f"{float(speed):.1f} km/h" if speed is not None else "N/A"
                items.append(
                    f"""
<div class="road-row">
  <div>
    <span class="road-name">{esc(seg.get("street_name", ""))}</span>
    <span class="road-meta">{esc(seg.get("district_code", ""))} · {speed_txt}</span>
  </div>
  {pill(lvl, seg.get("status_label") or LEVEL_LABELS.get(lvl))}
</div>
"""
                )
            st.markdown(f'<div class="road-list">{"".join(items)}</div>', unsafe_allow_html=True)


def page_analytics():
    data = fetch_hourly_stats()
    page_header(
        "PHÂN TÍCH",
        "Phân tích ùn tắc theo thời gian",
        "Mẫu ùn tắc theo giờ và ngày trong tuần từ dữ liệu lịch sử mô phỏng.",
        [chip("Toàn mạng lưới"), chip("6 tháng dữ liệu")],
    )
    if not data or not data.get("stats"):
        st.warning("Chưa có dữ liệu thống kê. Đảm bảo đã chạy mock_data.py.")
        return

    df_all = pd.DataFrame(data["stats"])
    col_filter, col_note = st.columns([1, 2.2])
    with col_filter:
        selected_dow = st.selectbox(
            "Ngày trong tuần", range(7), format_func=lambda x: DOW_NAMES[x]
        )
    with col_note:
        st.markdown(
            '<div class="road-meta" style="margin-top:1.95rem">Số liệu tổng hợp toàn mạng lưới, không phụ thuộc bộ lọc quận.</div>',
            unsafe_allow_html=True,
        )

    df_day = df_all[df_all["day_of_week"] == selected_dow].sort_values("hour")
    if df_day.empty:
        st.warning(f"Không có dữ liệu cho {DOW_NAMES[selected_dow]}.")
        return

    peak_row = df_day.loc[df_day["avg_congestion"].idxmax()]
    slow_row = df_day.loc[df_day["avg_speed"].idxmin()]
    avg_c = float(df_day["avg_congestion"].mean())
    avg_s = float(df_day["avg_speed"].mean())

    cols = st.columns(4, gap="small")
    insights = [
        ("Giờ kẹt nhất", f"{int(peak_row['hour'])}:00", f"Mức TB {float(peak_row['avg_congestion']):.2f}/3 · {DOW_NAMES[selected_dow]}", "#fb5b6b", "clock"),
        ("Giờ chậm nhất", f"{int(slow_row['hour'])}:00", f"{float(slow_row['avg_speed']):.1f} km/h", "#fbbf24", "gauge"),
        ("Mức kẹt trung bình", f"{avg_c:.2f}", "thang 0–3", CYAN, "activity"),
        ("Tốc độ trung bình", f"{avg_s:.1f}", "km/h · cả ngày", BLUE, "chart"),
    ]
    for col, (label, value, sub, color, icon_name) in zip(cols, insights):
        col.markdown(kpi_card(label, value, sub, color, icon_name), unsafe_allow_html=True)

    st.markdown('<div style="height:.75rem"></div>', unsafe_allow_html=True)

    col_bar, col_line = st.columns(2, gap="medium")
    with col_bar:
        with glass_panel():
            bar_colors = [LEVEL_COLORS[level_for_avg(v)] for v in df_day["avg_congestion"]]
            fig_bar = go.Figure(
                go.Bar(
                    x=df_day["hour"],
                    y=df_day["avg_congestion"],
                    marker=dict(color=bar_colors, line=dict(width=0)),
                    opacity=0.92,
                    hovertemplate="Giờ %{x}:00<br>Mức kẹt TB: %{y:.2f}/3<extra></extra>",
                )
            )
            style_figure(fig_bar, title=f"Mức kẹt trung bình theo giờ · {DOW_NAMES[selected_dow]}", height=310)
            fig_bar.update_layout(bargap=0.28)
            fig_bar.update_xaxes(dtick=2, title_text="Giờ")
            fig_bar.update_yaxes(range=[0, 3.15], dtick=1, title_text="Mức kẹt (0–3)")
            render_chart(fig_bar)

    with col_line:
        with glass_panel():
            fig_speed = go.Figure()
            fig_speed.add_vrect(
                x0=6.5, x1=8.5, fillcolor="rgba(251,191,36,0.07)", line_width=0, layer="below",
                annotation_text="Cao điểm sáng", annotation_position="top left",
                annotation_font=dict(size=10, color="#fbbf24"),
            )
            fig_speed.add_vrect(
                x0=16, x1=19, fillcolor="rgba(251,146,60,0.07)", line_width=0, layer="below",
                annotation_text="Cao điểm chiều", annotation_position="top left",
                annotation_font=dict(size=10, color="#fb923c"),
            )
            fig_speed.add_trace(
                go.Scatter(
                    x=df_day["hour"],
                    y=df_day["avg_speed"],
                    mode="lines+markers",
                    line=dict(color=CYAN, width=3, shape="spline", smoothing=0.6),
                    marker=dict(size=5, color="#081120", line=dict(color=CYAN, width=2)),
                    fill="tozeroy",
                    fillcolor="rgba(34,211,238,0.08)",
                    hovertemplate="Giờ %{x}:00<br>Tốc độ TB: %{y:.1f} km/h<extra></extra>",
                )
            )
            style_figure(fig_speed, title=f"Tốc độ trung bình theo giờ · {DOW_NAMES[selected_dow]}", height=310)
            fig_speed.update_xaxes(dtick=2, title_text="Giờ")
            fig_speed.update_yaxes(title_text="km/h", rangemode="tozero")
            render_chart(fig_speed)

    st.markdown('<div style="height:.75rem"></div>', unsafe_allow_html=True)

    with glass_panel():
        panel_title("Heatmap cả tuần", "Mức kẹt trung bình theo giờ và ngày")
        pivot = df_all.pivot_table(values="avg_congestion", index="day_of_week", columns="hour")
        pivot = pivot.reindex(index=range(7), columns=range(24))
        fig_heat = go.Figure(
            go.Heatmap(
                z=pivot.values.tolist(),
                x=[f"{h}h" for h in pivot.columns],
                y=DOW_NAMES,
                colorscale=[[0.0, "#2dd4a7"], [0.33, "#fbbf24"], [0.66, "#fb923c"], [1.0, "#fb5b6b"]],
                zmin=0,
                zmax=3,
                xgap=3,
                ygap=3,
                hovertemplate="%{y} · %{x}<br>Mức kẹt TB: %{z:.2f}/3<extra></extra>",
                colorbar=dict(
                    title=dict(text="Mức kẹt", font=dict(color=MUTED, size=11)),
                    thickness=10,
                    outlinewidth=0,
                    len=0.9,
                    tickvals=[0, 1, 2, 3],
                    tickfont=dict(color=MUTED, size=10),
                ),
            )
        )
        style_figure(fig_heat, height=360)
        fig_heat.update_layout(margin=dict(l=12, r=10, t=12, b=10))
        fig_heat.update_xaxes(showgrid=False)
        fig_heat.update_yaxes(showgrid=False, autorange="reversed")
        render_chart(fig_heat)


def page_predict():
    page_header(
        "AI PREDICTION",
        "Dự báo mức ùn tắc",
        "Chọn bối cảnh chuyến đi và model AI để dự báo mức kẹt, xác suất từng mức và tốc độ ước tính.",
        [chip("Multi-Model"), chip("4 mức ùn tắc")],
    )
    
    # Load model info for dropdown
    model_info = fetch_model_info()
    available_models = {}
    if model_info and model_info.get("available_models"):
        available_models = model_info["available_models"]
    else:
        available_models = {
            "best": "🏆 Best (tự động chọn)",
            "rf": "🌳 Random Forest",
            "xgb": "🚀 XGBoost",
            "lgbm": "💡 LightGBM",
        }
    
    # Thêm LSTM nếu có
    if "lstm" in str(model_info).lower():
        available_models["lstm"] = "🧠 LSTM (ONNX)"

    seg_options = get_segment_options(fetch_segments())

    with st.form("predict_form"):
        st.markdown(
            '<div class="panel-title"><span class="panel-h">Thông số dự báo</span><span class="panel-meta">Bối cảnh chuyến đi</span></div>',
            unsafe_allow_html=True,
        )
        col1, col2, col3 = st.columns(3)
        with col1:
            selected_seg_label = st.selectbox("Đoạn đường", list(seg_options.keys()))
            selected_seg = seg_options[selected_seg_label]
        with col2:
            hour = st.slider("Giờ cần dự báo", 0, 23, datetime.now().hour)
            day_of_week = st.selectbox(
                "Ngày trong tuần", range(7), format_func=lambda x: DOW_NAMES[x]
            )
        with col3:
            weather = st.selectbox(
                "Thời tiết",
                ["clear", "rain", "heavy_rain", "fog"],
                format_func=lambda x: f"{WEATHER_ICONS[x]} {WEATHER_LABELS[x]}",
            )
            month = st.number_input("Tháng", 1, 12, datetime.now().month)
            is_holiday = st.checkbox("Ngày lễ / nghỉ")
            
            # Model selection
            model_key = st.selectbox(
                "Model AI",
                list(available_models.keys()),
                format_func=lambda x: available_models.get(x, x),
                help="Chọn model để dự báo. 'best' dùng model tốt nhất theo metrics."
            )

        submitted = submit_button("Dự báo ngay")

    if submitted:
        payload = {
            "segment_id": selected_seg["segment_id"],
            "hour": hour,
            "day_of_week": day_of_week,
            "month": int(month),
            "weather_condition": weather,
            "is_holiday": is_holiday,
            "lanes": int(selected_seg["lanes"]),
            "model_name": model_key,
        }
        with st.spinner(f"AI ({available_models.get(model_key, model_key)}) đang phân tích..."):
            result = call_predict(payload)

        if "error" in result:
            st.error(f"Lỗi: {result['error']}")
        else:
            context_rows = [
                ("Đoạn đường", f"{selected_seg['street_name']} · {selected_seg['district_code']}"),
                ("Thời điểm", f"{DOW_NAMES[day_of_week]} · {hour:02d}:00"),
                ("Thời tiết", WEATHER_LABELS.get(weather, weather)),
                ("Tháng", f"Tháng {int(month)}"),
                ("Ngày lễ", "Có" if is_holiday else "Không"),
                ("Làn xe", str(selected_seg["lanes"])),
                ("Model dùng", available_models.get(model_key, model_key)),
            ]
            render_prediction_result(result, context_rows)


def page_camera():
    page_header(
        "COMPUTER VISION",
        "Camera AI — đếm xe từ ảnh",
        "Thử nghiệm: YOLO nhận diện phương tiện trong ảnh camera giao thông, ước lượng mức kẹt và dùng số xe cho model dự báo.",
        [chip("Thử nghiệm"), chip("YOLOv8n"), chip("Ảnh JPG/PNG")],
    )

    with glass_panel():
        uploaded = st.file_uploader("Chọn ảnh giao thông (JPG/PNG)", type=["jpg", "jpeg", "png"])

    if uploaded is None:
        st.markdown(
            '<div class="road-meta">Chưa có ảnh. Hãy chọn một ảnh đường phố để bắt đầu.</div>',
            unsafe_allow_html=True,
        )
        return

    vision = None
    with st.spinner("YOLO đang phân tích ảnh..."):
        try:
            r = requests.post(
                f"{API}/vision/analyze",
                files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "image/jpeg")},
                timeout=120,
            )
            if r.ok:
                vision = r.json()
            else:
                is_json = r.headers.get("content-type", "").startswith("application/json")
                detail = r.json().get("detail", r.text) if is_json else r.text
                st.error(f"Lỗi phân tích ảnh: {detail}")
        except Exception as e:
            st.error(f"Không gọi được API Camera AI: {e}")

    if not vision:
        return

    lvl = int(vision.get("congestion_level", 0) or 0)
    color = LEVEL_COLORS.get(lvl, CYAN)
    soft = LEVEL_SOFT.get(lvl, LEVEL_SOFT[0])
    counts = vision.get("counts", {})

    col_img, col_info = st.columns([1.45, 1], gap="medium")
    with col_img:
        with glass_panel():
            panel_title("Ảnh nhận diện", "Khung màu theo loại xe")
            img_bytes = base64.b64decode(vision["annotated_image_base64"])
            show_image(img_bytes, caption="Kết quả nhận diện phương tiện")

    with col_info:
        with glass_panel():
            panel_title("Kết quả nhận diện", f"{vision.get('total_vehicles', 0)} phương tiện")
            st.markdown(
                f"""
<div class="result-hero" style="--c:{color}; --soft:{soft}; padding:.95rem 1.1rem; margin-top:0">
  <div>
    <div class="eyebrow" style="color:{color}">TỔNG XE TRONG ẢNH</div>
    <div class="result-label">{vision.get('total_vehicles', 0)}</div>
  </div>
  <div>{pill(lvl, vision.get('congestion_label', ''))}</div>
</div>
<div class="stat-grid">
  <div class="stat-box"><div class="s-label">Ô tô</div><div class="s-value">{counts.get("car", 0)}</div></div>
  <div class="stat-box"><div class="s-label">Xe máy</div><div class="s-value">{counts.get("motorcycle", 0)}</div></div>
  <div class="stat-box"><div class="s-label">Xe buýt</div><div class="s-value">{counts.get("bus", 0)}</div></div>
  <div class="stat-box"><div class="s-label">Xe tải</div><div class="s-value">{counts.get("truck", 0)}</div></div>
</div>
<div class="info-list" style="margin-top:.65rem">
  <div class="info-row"><span>Mật độ khung hình</span><strong>{vision.get('vehicle_density', 0) * 100:.1f}%</strong></div>
  <div class="info-row"><span>Số xe đưa vào model</span><strong>{vision.get('estimated_vehicle_count', 0)}</strong></div>
</div>
<div class="road-meta" style="margin-top:.55rem; line-height:1.5">{esc(vision.get('note', ''))}</div>
""",
                unsafe_allow_html=True,
            )

    st.markdown('<div style="height:.75rem"></div>', unsafe_allow_html=True)

    seg_options = get_segment_options(fetch_segments())
    with glass_panel():
        panel_title("Dùng số liệu camera để dự báo bằng AI", "Số xe quy đổi từ ảnh")
        c1, c2, c3 = st.columns(3)
        with c1:
            selected_seg_label = st.selectbox(
                "Đoạn đường", list(seg_options.keys()), key="cv_seg"
            )
            hour = st.slider("Giờ", 0, 23, datetime.now().hour, key="cv_hour")
        with c2:
            day_of_week = st.selectbox(
                "Ngày trong tuần", range(7), format_func=lambda x: DOW_NAMES[x], key="cv_dow"
            )
            weather = st.selectbox(
                "Thời tiết",
                ["clear", "rain", "heavy_rain", "fog"],
                format_func=lambda x: f"{WEATHER_ICONS[x]} {WEATHER_LABELS[x]}",
                key="cv_weather",
            )
        with c3:
            st.markdown(
                kpi_card(
                    "Số xe đưa vào model",
                    str(vision.get("estimated_vehicle_count", 0)),
                    "quy đổi từ 1 khung hình",
                    CYAN,
                    "car",
                ),
                unsafe_allow_html=True,
            )
        predict_clicked = action_button("Dự báo bằng AI", key="cv_predict")

    if predict_clicked:
        seg = seg_options[selected_seg_label]
        payload = {
            "segment_id": seg["segment_id"],
            "hour": hour,
            "day_of_week": day_of_week,
            "month": datetime.now().month,
            "weather_condition": weather,
            "vehicle_count": int(vision.get("estimated_vehicle_count", 300)),
            "lanes": int(seg["lanes"]),
        }
        with st.spinner("AI đang dự báo..."):
            result = call_predict(payload)
        if "error" in result:
            st.error(f"Lỗi: {result['error']}")
        else:
            context_rows = [
                ("Đoạn đường", f"{seg['street_name']} · {seg['district_code']}"),
                ("Thời điểm", f"{DOW_NAMES[day_of_week]} · {hour:02d}:00"),
                ("Thời tiết", WEATHER_LABELS.get(weather, weather)),
                ("Số xe camera", str(int(vision.get("estimated_vehicle_count", 0)))),
                ("Làn xe", str(seg["lanes"])),
            ]
            render_prediction_result(result, context_rows)


def page_hotspots(district, district_name):
    page_header(
        "ĐIỂM NÓNG",
        "Điểm kẹt xe nổi bật",
        "Xếp hạng đoạn đường theo mức ùn tắc và tốc độ thấp nhất trong ảnh chụp dữ liệu.",
        [chip(f"Phạm vi: {esc(district_name)}")],
    )
    col_slider, _ = st.columns([1, 2.4])
    with col_slider:
        top_n = st.slider("Số lượng điểm hiển thị", 5, 30, 10)

    data = fetch_hotspots(50)
    if not data or not data.get("hotspots"):
        st.warning("Không có dữ liệu hotspots. Kiểm tra backend API.")
        return

    rows = data["hotspots"]
    if district:
        rows = [r for r in rows if r.get("district_code") == district]
    rows = rows[:top_n]
    if not rows:
        st.info("Không có đoạn đường nào thuộc quận đã chọn.")
        return

    with glass_panel():
        panel_title("Bản đồ điểm nóng", f"Top {len(rows)} · {district_name}")
        m = build_hotspots_map(rows)
        components.html(m.get_root().render(), height=430, scrolling=False)

    st.markdown('<div style="height:.75rem"></div>', unsafe_allow_html=True)

    with glass_panel():
        panel_title("Bảng xếp hạng", "Mức kẹt · tốc độ trung bình")
        head = (
            '<div class="rank-row head">'
            '<span>#</span><span>Đoạn đường</span>'
            '<span>Tình trạng</span><span style="text-align:right">Tốc độ</span></div>'
        )
        items = []
        for i, row in enumerate(rows, start=1):
            lvl = int(row.get("congestion_level") or 0)
            color = LEVEL_COLORS.get(lvl, LEVEL_COLORS[0])
            soft = LEVEL_SOFT.get(lvl, LEVEL_SOFT[0])
            speed = row.get("avg_speed_kmh")
            speed_txt = f"{float(speed):.1f}<span>km/h</span>" if speed is not None else "—"
            items.append(
                f"""
<div class="rank-row">
  <div class="rank-num" style="--c:{color}; --soft:{soft}">{i}</div>
  <div>
    <span class="road-name">{esc(row.get("street_name", ""))}</span>
    <span class="road-meta">{esc(row.get("district_code", ""))} · {esc(row.get("segment_id", ""))}</span>
  </div>
  {pill(lvl, row.get("status_label") or LEVEL_LABELS.get(lvl))}
  <div class="rank-speed">{speed_txt}</div>
</div>
"""
            )
        st.markdown(f'<div class="rank-list">{head}{"".join(items)}</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
NAV = [
    ("overview", "Tổng quan"),
    ("map", "Bản đồ giám sát"),
    ("analytics", "Phân tích thống kê"),
    ("predict", "Dự báo AI"),
    ("hotspots", "Điểm kẹt xe"),
    ("camera", "Camera AI"),
]

with st.sidebar:
    st.markdown(
        f"""
<div class="brand">
  <div class="brand-mark">{icon("route", 21)}</div>
  <div>
    <div class="brand-title">SMARTTRANSIT <span>AI</span></div>
    <div class="brand-sub">Traffic Intelligence</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    status = check_backend()
    st.markdown(
        f'<div class="status-chip {"ok" if status else "bad"}"><i></i>'
        f'{"API trực tuyến" if status else "API ngoại tuyến"}</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-label">Điều hướng</div>', unsafe_allow_html=True)
    page_label = st.radio(
        "Điều hướng",
        [label for _, label in NAV],
        label_visibility="collapsed",
    )
    page = {label: key for key, label in NAV}[page_label]

    st.markdown('<div class="side-label">Phạm vi quận</div>', unsafe_allow_html=True)
    district_map = {"Tất cả": None}
    segments_data = fetch_segments()
    if segments_data and segments_data.get("segments"):
        for seg in segments_data["segments"]:
            district_map[seg["district_name"]] = seg["district_code"]
    else:
        district_map.update({
            "Quận 1": "Q1", "Quận 3": "Q3", "Quận 5": "Q5", "Bình Thạnh": "BT",
            "Tân Bình": "TB", "Gò Vấp": "GV", "Phú Nhuận": "PN", "Thủ Đức": "TD",
        })
    selected_district_name = st.selectbox(
        "Quận / huyện", list(district_map.keys()), label_visibility="collapsed"
    )
    selected_district = district_map[selected_district_name]
    scope_name = "Toàn TP.HCM" if selected_district is None else selected_district_name

    if st.button("Làm mới dữ liệu"):
        st.cache_data.clear()
        st.rerun()

    st.markdown('<div class="side-label">Chú thích mức kẹt</div>', unsafe_allow_html=True)
    legend_rows = "".join(
        f'<div class="legend-row"><i style="background:{LEVEL_COLORS[i]}; box-shadow:0 0 8px {LEVEL_COLORS[i]}"></i>'
        f'{LEVEL_LABELS[i]}<span>{range_txt}</span></div>'
        for i, range_txt in enumerate(["45–70 km/h", "20–45 km/h", "8–20 km/h", "2–8 km/h"])
    )
    st.markdown(f'<div class="legend-box">{legend_rows}</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="side-foot">SmartTransit AI v1.1<br>Random Forest · FastAPI · PostgreSQL<br>Dữ liệu mô phỏng + đồng bộ TomTom.</div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────
# ROUTER
# ─────────────────────────────────────────────────────────────
if page == "overview":
    page_overview(selected_district, scope_name)
elif page == "map":
    page_map(selected_district, scope_name)
elif page == "analytics":
    page_analytics()
elif page == "predict":
    page_predict()
elif page == "hotspots":
    page_hotspots(selected_district, scope_name)
elif page == "camera":
    page_camera()
