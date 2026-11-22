import io
import os
import zipfile
import threading
import webbrowser
from http.server import HTTPServer, SimpleHTTPRequestHandler
import requests
import pandas as pd
import folium
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def lade_dwd_tagesregen(station_id: str) -> pd.DataFrame:
    """Lädt aktuelle Tageswerte direkt vom DWD Open Data Server."""
    basis = "https://" + "opendata" + ".dwd.de/climate_environment/CDC/observations_germany/climate/daily/more_precip/recent/"
    url = basis + f"tageswerte_RR_{station_id}_akt.zip"
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        produkt_datei = next(f for f in zf.namelist() if f.startswith("produkt_nieder_tag_"))
        with zf.open(produkt_datei) as f:
            df = pd.read_csv(f, sep=";", skipinitialspace=True)

    df["date"] = pd.to_datetime(df["MESS_DATUM"].astype(str), format="%Y%m%d")
    df["regen_mm"] = pd.to_numeric(df["RS"], errors="coerce")
    df = df[df["regen_mm"] >= 0][["date", "regen_mm"]].sort_values("date")
    return df


def _finde_messwerte(obj):
    """Sucht rekursiv in der NLWKN-JSON-Antwort nach der Messwert-Liste."""
    if isinstance(obj, list) and len(obj) > 0:
        erstes = next(iter(obj))
        if isinstance(erstes, dict):
            keys_lower = [k.lower() for k in erstes.keys()]
            if "wert" in keys_lower or "value" in keys_lower:
                return obj
    if isinstance(obj, dict):
        for v in obj.values():
            treffer = _finde_messwerte(v)
            if treffer:
                return treffer
    elif isinstance(obj, list):
        for item in obj:
            treffer = _finde_messwerte(item)
            if treffer:
                return treffer
    return []


def lade_nlwkn_pegel(pegel_id: int) -> dict:
    """Ruft den aktuellen Wasserstand vom NLWKN Pegelonline-Webservice (Niedersachsen) ab."""
    host = "https://" + "bis" + ".azure-api.net/PegelonlinePublic/REST/"
    pfad = f"station/{pegel_id}/datenspuren/parameter/1/tage/2"
    key = "?key=9dc05f4e3b4a43a9988d747825b39f43"
    url = host + pfad + key

    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        daten = resp.json()
        werte = _finde_messwerte(daten)

        if werte:
            letzter = werte[-1]
            vorher = next(iter(werte))
            # Schlüssel unabhängig von Groß-/Kleinschreibung finden
            wert_key = next(k for k in letzter.keys() if k.lower() in ("wert", "value"))
            zeit_key = next((k for k in letzter.keys() if k.lower() in ("datum", "zeitpunkt", "timestamp", "zeit")), None)

            wert = float(letzter[wert_key])
            diff = wert - float(vorher[wert_key])
            zeit_raw = letzter[zeit_key] if zeit_key else ""
            zeit = pd.to_datetime(zeit_raw).strftime("%d.%m.%Y %H:%M Uhr") if zeit_raw else "aktuell"
            trend = f"+{diff:.0f} cm" if diff > 0 else f"{diff:.0f} cm"
            print(f"   -> Pegel {pegel_id}: {wert:.0f} cm (48h: {trend}, {zeit})")
            return {"wert": f"{wert:.0f} cm", "trend": trend, "zeit": zeit, "daten": werte}
        else:
            # Falls die Liste leer ist (z. B. Station liefert keinen Parameter 1), Struktur anzeigen
            print(f"   [Info] Pegel {pegel_id} Inhalt: {str(daten)[:220]}")
    except Exception as e:
        print(f"   [Hinweis] NLWKN-Pegel {pegel_id} aktuell nicht erreichbar: {e}")
    return {"wert": "k. A.", "trend": "-", "zeit": "aktuell nicht abrufbar", "daten": []}



def erstelle_regen_chart(df: pd.DataFrame, titel: str) -> str:
    """Erzeugt ein kompaktes Plotly-Niederschlagsdiagramm als HTML."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(x=df["date"], y=df["regen_mm"], name="Regen/Tag (mm)", marker_color="#3b82f6"),
        secondary_y=False
    )
    fig.add_trace(
        go.Scatter(x=df["date"], y=df["vorregen_14d"], name="14-Tage-Summe (mm)",
                   line=dict(color="#1e3a8a", width=2)),
        secondary_y=True
    )
    fig.update_layout(
        title=titel,
        margin=dict(l=10, r=10, t=55, b=10),
        height=240,
        width=420,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig.to_html(full_html=False, include_plotlyjs="cdn")


def status_ampel(vorregen_14d: float):
    if vorregen_14d < 15:
        return "Trocken / Geringe Bodensättigung", "orange"
    elif vorregen_14d <= 50:
        return "Normaler Wasserhaushalt", "green"
    else:
        return "Hohe Bodensättigung / Schneller Abfluss", "red"


print("1. Lade DWD-Niederschlagsdaten (Einbeck, Moringen & Solling/Bevern)...")
df_einbeck = lade_dwd_tagesregen("02732").tail(60).copy()
df_solling = lade_dwd_tagesregen("02323").tail(60).copy()

for d in (df_einbeck, df_solling):
    d["vorregen_14d"] = d["regen_mm"].rolling(window=14, min_periods=1).sum()

print("2. Lade Live-Pegelstände vom NLWKN (Oldendorf, Leineturm, Salzderhelden)...")
pegel_ilme = lade_nlwkn_pegel(472)          # Ilme: Markoldendorf
pegel_leine = lade_nlwkn_pegel(400)         # Leine: Leineturm
pegel_salzderhelden = lade_nlwkn_pegel(639) # Speicher Salzderhelden

# Kennzahlen vorbereiten
datum_eb = df_einbeck["date"].max().strftime("%d.%m.%Y")
regen_eb = df_einbeck["regen_mm"].iloc[-1]
vorregen_eb = df_einbeck["vorregen_14d"].iloc[-1]
status_eb, farbe_eb = status_ampel(vorregen_eb)

datum_sol = df_solling["date"].max().strftime("%d.%m.%Y")
regen_sol = df_solling["regen_mm"].iloc[-1]
vorregen_sol = df_solling["vorregen_14d"].iloc[-1]
status_sol, farbe_sol = status_ampel(vorregen_sol)

chart_einbeck = erstelle_regen_chart(df_einbeck, f"Niederschlag Einbeck-Greene (bis {datum_eb})")
chart_solling = erstelle_regen_chart(df_solling, f"Niederschlag Solling / Bevern (bis {datum_sol})")

print("3. Erstelle interaktive Karte mit 3 Ebenen...")
esri_basis = "https://" + "server" + "://"

karte = folium.Map(location=[51.815, 9.885], zoom_start=12, tiles=None, control_scale=True)

folium.TileLayer(
    tiles=esri_basis + "Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
    attr="Tiles &copy; Esri",
    name="1. Übersichtskarte (Hell & Ruhig)",
    overlay=False,
    control=True
).add_to(karte)

folium.TileLayer(
    tiles=esri_basis + "World_Shaded_Relief/MapServer/tile/{z}/{y}/{x}",
    attr="Tiles &copy; Esri",
    name="2. Geländerelief (Solling & Leinetal)",
    overlay=False,
    control=True
).add_to(karte)

folium.TileLayer(
    tiles="https://" + "{s}" + ".tile.opentopomap.org/{z}/{x}/{y}.png",
    attr="OpenTopoMap (CC-BY-SA)",
    name="3. Topografische Karte (Details)",
    overlay=False,
    control=True
).add_to(karte)

# Die drei Gewässer mit jeweils eigenen Daten & Pegeln
gewaesser = [
    {
        "name": "Ilme (Pegel Markoldendorf & Solling-Einzugsgebiet)",
        "coords": [51.8125, 9.8450],
        "farbe": farbe_sol,
        "beschreibung": "Entspringt im Solling. Abfluss wird maßgeblich durch Steigungsregen im Solling bestimmt.",
        "kennzahlen": f"""
            <b>Live-Pegel Oldendorf (NLWKN):</b> {pegel_ilme['wert']} (48h-Trend: {pegel_ilme['trend']}, Stand: {pegel_ilme['zeit']})<br>
            <b>Solling-Status ({datum_sol}):</b> {status_sol}<br>
            <b>Letzter Tagesregen Solling:</b> {regen_sol:.1f} mm | <b>14-Tage-Summe:</b> {vorregen_sol:.1f} mm
        """,
        "chart": chart_solling
    },
    {
        "name": "Krummes Wasser (Einbecker Börde / Stadtgebiet)",
        "coords": [51.8175, 9.8680],
        "farbe": farbe_eb,
        "beschreibung": "Kein öffentlicher NLWKN-Livepegel. Zustand wird über lokalen Börde-Niederschlag & Bodensättigung modelliert.",
        "kennzahlen": f"""
            <b>Börde-Status ({datum_eb}):</b> {status_eb}<br>
            <b>Letzter Tagesregen Einbeck:</b> {regen_eb:.1f} mm | <b>14-Tage-Summe:</b> {vorregen_eb:.1f} mm<br>
            <span style="color:#64748b; font-size:12px;">Referenz: DWD Einbeck-Greene (02732)</span>
        """,
        "chart": chart_einbeck
    },
    {
        "name": "Leine & Speicher Salzderhelden",
        "coords": [51.8015, 9.9350],
        "farbe": "blue",
        "beschreibung": "Überregionaler Hauptfluss & Hochwasserrückhaltebecken Salzderhelden (inkl. Ilme-Mündung).",
        "kennzahlen": f"""
            <b>Pegel Leineturm (NLWKN):</b> {pegel_leine['wert']} (48h-Trend: {pegel_leine['trend']})<br>
            <b>Speicher Salzderhelden:</b> {pegel_salzderhelden['wert']} (Stand: {pegel_salzderhelden['zeit']})<br>
            <b>Lokaler Regen Einbeck:</b> {regen_eb:.1f} mm | <b>14-Tage-Summe:</b> {vorregen_eb:.1f} mm
        """,
        "chart": chart_einbeck
    }
]

for g in gewaesser:
    popup_inhalt = f"""
    <div style="font-family: Arial, sans-serif; width: 440px;">
        <h4 style="margin: 0 0 5px 0; color: #1e293b;">{g['name']}</h4>
        <p style="margin: 0 0 8px 0; font-size: 13px; color: #475569;">{g['beschreibung']}</p>
        <div style="background: #f1f5f9; padding: 8px; border-radius: 6px; font-size: 13px; margin-bottom: 8px;">
            {g['kennzahlen']}
        </div>
        {g['chart']}
    </div>
    """
    iframe = folium.IFrame(html=popup_inhalt, width=465, height=420)
    popup = folium.Popup(iframe, max_width=470)

    folium.Marker(
        location=g["coords"],
        popup=popup,
        tooltip=f"Klicken für Details: {g['name']}",
        icon=folium.Icon(color=g["farbe"], icon="tint", prefix="fa")
    ).add_to(karte)

folium.LayerControl(position="topright", collapsed=False).add_to(karte)

ausgabe_datei = os.path.abspath("index.html")
karte.save(ausgabe_datei)
print(f"4. Fertig! Datei gespeichert unter: {ausgabe_datei}")

os.chdir(os.path.dirname(ausgabe_datei))
server = HTTPServer(("127.0.0.1", 8000), SimpleHTTPRequestHandler)
threading.Thread(target=server.serve_forever, daemon=True).start()

lokale_adresse = "http://" + "127.0.0.1" + ":8000/index.html"
webbrowser.open(lokale_adresse)
input("Drücken Sie Enter im Terminal, um den lokalen Vorschau-Server wieder zu beenden...")
