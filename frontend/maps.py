"""
SmartTransit AI — Bản đồ Folium cho giao diện tối.
Dùng tile OpenStreetMap miễn phí (không cần API key) + CSS đổi tông tối.
"""

import folium

from theme import LEVEL_COLORS, LEVEL_LABELS, esc

OSM_ATTR = "© OpenStreetMap contributors"

MAP_CSS = """
html, body { background: #081120; margin: 0; padding: 0; }
.leaflet-container {
    background: #081120;
    font-family: 'Be Vietnam Pro', 'Segoe UI', sans-serif;
}
/* Đảo màu tile OSM sang tông tối, giữ nguyên đường và nhãn */
.leaflet-tile-pane {
    filter: invert(1) hue-rotate(185deg) brightness(0.72) contrast(1.08) saturate(0.72);
}
.leaflet-control-zoom a {
    background: #0d1a30 !important;
    color: #cfe3ff !important;
    border-color: rgba(125, 180, 255, 0.2) !important;
}
.leaflet-control-zoom a:hover { background: #13243f !important; }
.leaflet-control-attribution {
    background: rgba(8, 17, 32, 0.78) !important;
    color: #7f98bd !important;
    font-size: 10px;
}
.leaflet-control-attribution a { color: #22d3ee !important; }
.leaflet-popup-content-wrapper, .leaflet-popup-tip {
    background: #0d1a30;
    color: #e8f0ff;
    box-shadow: 0 16px 40px rgba(0, 0, 0, 0.55);
}
.leaflet-popup-content-wrapper { border: 1px solid rgba(56, 189, 248, 0.28); border-radius: 12px; }
.leaflet-popup-content { margin: 12px 14px; font-size: 12px; line-height: 1.55; }
.leaflet-popup-content b { color: #ffffff; font-size: 13px; }
.leaflet-popup-close-button { color: #8ba3c7 !important; }
.leaflet-tooltip {
    background: #0d1a30;
    color: #e8f0ff;
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 8px;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.4);
    font-size: 11px;
    font-weight: 600;
}
.leaflet-tooltip-top:before { border-top-color: #0d1a30; }
.leaflet-div-icon { background: transparent; border: none; }
.rank-pin {
    width: 28px; height: 28px; border-radius: 50%;
    background: #0d1a30;
    border: 2px solid var(--c, #22d3ee);
    color: #ffffff;
    display: flex; align-items: center; justify-content: center;
    font-family: 'JetBrains Mono', monospace; font-size: 11px; font-weight: 700;
    box-shadow: 0 0 0 4px rgba(8, 17, 32, 0.65), 0 6px 16px rgba(0, 0, 0, 0.55);
}
.popup-status { display: inline-block; margin-top: 3px; padding: 1px 7px; border-radius: 99px; font-size: 10px; font-weight: 700; }
"""


def _base_map() -> folium.Map:
    m = folium.Map(
        location=[10.79, 106.70],
        zoom_start=13,
        tiles="OpenStreetMap",
        attr=OSM_ATTR,
        zoom_control=True,
        prefer_canvas=True,
    )
    m.get_root().html.add_child(folium.Element(f"<style>{MAP_CSS}</style>"))
    return m


def _popup_html(seg: dict) -> str:
    lvl = int(seg.get("congestion_level") or 0)
    color = LEVEL_COLORS.get(lvl, LEVEL_COLORS[0])
    status = LEVEL_LABELS.get(lvl, "")
    speed = seg.get("avg_speed_kmh")
    speed_str = f"{speed:.1f} km/h" if speed is not None else "N/A"
    vehicles = seg.get("vehicle_count")
    vehicle_html = f"<br>Phương tiện: {vehicles}" if vehicles is not None else ""
    return f"""
        <b>{esc(seg.get('street_name', ''))}</b><br>
        Khu vực: {esc(seg.get('district_code', ''))}<br>
        Tốc độ TB: {speed_str}{vehicle_html}<br>
        <span class="popup-status" style="background:{color}26;color:{color};border:1px solid {color}66">{esc(status)}</span>
    """


def build_segments_map(segments: list) -> folium.Map:
    """Bản đồ các đoạn đường: đường vẽ đầy đủ start → end + điểm giữa."""
    m = _base_map()
    bounds = []

    for seg in segments or []:
        lat, lon = seg.get("lat_start"), seg.get("lon_start")
        if lat is None or lon is None:
            continue
        lat_end, lon_end = seg.get("lat_end"), seg.get("lon_end")
        lvl = int(seg.get("congestion_level") or 0)
        color = LEVEL_COLORS.get(lvl, LEVEL_COLORS[0])
        popup_html = _popup_html(seg)
        tooltip = f"{seg.get('street_name', '')} — {LEVEL_LABELS.get(lvl, '')}"

        if lat_end is not None and lon_end is not None:
            path = [[lat, lon], [lat_end, lon_end]]
            # Lớp phát sáng mờ phía dưới
            folium.PolyLine(
                locations=path, color=color, weight=13, opacity=0.16,
                interactive=False,
            ).add_to(m)
            folium.PolyLine(
                locations=path, color=color, weight=5.5, opacity=0.92,
                popup=folium.Popup(popup_html, max_width=240),
                tooltip=tooltip,
            ).add_to(m)
            bounds.extend(path)
            folium.CircleMarker(
                location=[(lat + lat_end) / 2, (lon + lon_end) / 2],
                radius=5.5 + lvl * 1.3,
                color="#e8f0ff", weight=1.4,
                fill=True, fill_color=color, fill_opacity=0.95,
                popup=folium.Popup(popup_html, max_width=240),
                tooltip=tooltip,
            ).add_to(m)
        else:
            bounds.append([lat, lon])
            folium.CircleMarker(
                location=[lat, lon],
                radius=7 + lvl * 1.6,
                color="#e8f0ff", weight=1.4,
                fill=True, fill_color=color, fill_opacity=0.95,
                popup=folium.Popup(popup_html, max_width=240),
                tooltip=tooltip,
            ).add_to(m)

    if bounds:
        m.fit_bounds(bounds, padding=(24, 24))
    return m


def build_hotspots_map(hotspots: list) -> folium.Map:
    """Bản đồ điểm kẹt xe: đường + ghim số thứ hạng."""
    m = _base_map()
    bounds = []

    for i, row in enumerate(hotspots or []):
        lat, lon = row.get("lat_start"), row.get("lon_start")
        if lat is None or lon is None:
            continue
        lat_end, lon_end = row.get("lat_end"), row.get("lon_end")
        lvl = int(row.get("congestion_level") or 0)
        color = LEVEL_COLORS.get(lvl, LEVEL_COLORS[0])
        popup_html = _popup_html(row)
        tooltip = f"#{i + 1} {row.get('street_name', '')} — {row.get('status_label', '')}"

        if lat_end is not None and lon_end is not None:
            path = [[lat, lon], [lat_end, lon_end]]
            folium.PolyLine(
                locations=path, color=color, weight=12, opacity=0.16,
                interactive=False,
            ).add_to(m)
            folium.PolyLine(
                locations=path, color=color, weight=5, opacity=0.9,
                tooltip=tooltip,
                popup=folium.Popup(popup_html, max_width=240),
            ).add_to(m)
            bounds.extend(path)

        folium.Marker(
            location=[lat, lon],
            icon=folium.DivIcon(
                html=f'<div class="rank-pin" style="--c:{color}">{i + 1}</div>',
                icon_size=(28, 28), icon_anchor=(14, 14),
                class_name="rank-pin-wrap",
            ),
            popup=folium.Popup(popup_html, max_width=240),
            tooltip=tooltip,
        ).add_to(m)
        bounds.append([lat, lon])

    if bounds:
        m.fit_bounds(bounds, padding=(24, 24))
    return m
