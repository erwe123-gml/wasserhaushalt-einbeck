import io
import os
import zipfile
import threading
import webbrowser
from http.server import HTTPServer, SimpleHTTPRequestHandler
import requests
import pandas as pd
import numpy as np
import folium
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def lade_dwd_tagesregen(station_id: str) -> pd.DataFrame:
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
    return df[df["regen_mm"] >= 0][["date", "regen_mm"]].sort_values("date")


def lade_dwd_verdunstung(station_id: str = "03348") -> pd.DataFrame:
    basis = "https://" + "opendata" + ".dwd.de/climate_environment/CDC/derived_germany/soil/daily/recent/"
    url = basis + f"derived_germany_soil_daily_recent_{station_id}.txt.gz"
    try:
        df = pd.read_csv(url, sep=";", compression="gzip", skipinitialspace=True)
        df["date"] = pd.to_datetime(df["Datum"].astype(str), format="%Y%m%d")
        spalte = next(c for c in df.columns if "VPGB" in c.upper() or "VPGH" in c.upper())
        df["verdunstung_mm"] = pd.to_numeric(df[spalte], errors="coerce")
        return df[df["verdunstung_mm"] >= 0][["date", "verdunstung_mm"]].sort_values("date")
    except Exception:
        return pd.DataFrame(columns=["date", "verdunstung_mm"])


def berechne_quellenspeicher(df_regen: pd.DataFrame, df_verdunstung: pd.DataFrame) -> dict:
    """Berechnet den 3-Monats-Trend (Regen minus Verdunstung) für den Grundwasser-Basisabfluss."""
    df_90 = df_regen.tail(90).copy()
    if not df_verdunstung.empty:
        df_90 = pd.merge(df_90, df_verdunstung, on="date", how="left")
    else:
        df_90["verdunstung_mm"] = float("nan")

    monats_etp = {1: 0.4, 2: 0.7, 3: 1.4, 4: 2.4, 5: 3.3, 6: 3.8, 7: 3.9, 8: 3.4, 9: 2.2, 10: 1.2, 11: 0.5, 12: 0.3}
    df_90["etp_eff"] = df_90.apply(
        lambda r: r["verdunstung_mm"] if pd.notna(r["verdunstung_mm"]) else monats_etp[r["date"].month], axis=1
    )
    bilanz = float((df_90["regen_mm"] - df_90["etp_eff"]).sum())

    if bilanz < -60:
        return {"titel": f"Stark sinkend ({bilanz:+.0f} mm)", "farbe": "#dc2626",
                "text": "Mehr Verdunstung als Regen in 90 Tagen: Basisabfluss niedrig, Frischwasserzufluss wichtig."}
    elif bilanz < 0:
        return {"titel": f"Leicht sinkend ({bilanz:+.0f} mm)", "farbe": "#d97706",
                "text": "Leichtes Defizit über 3 Monate: Grundwasserspeicher gibt langsam nach."}
    elif bilanz <= 80:
        return {"titel": f"Ausgeglichen ({bilanz:+.0f} mm)", "farbe": "#16a34a",
                "text": "Ausgeglichene 3-Monats-Bilanz: stabiler Grundwasser-Basisabfluss."}
    else:
        return {"titel": f"Auffüllung aktiv ({bilanz:+.0f} mm)", "farbe": "#2563eb",
                "text": "Deutlicher Regenüberschuss über 3 Monate: Grundwasserspeicher füllt sich auf."}


def _finde_messwerte(obj):
    """Sucht in der NLWKN-JSON-Antwort gezielt nach der Zeitreihe (muss Wert UND Datum enthalten)."""
    if isinstance(obj, list) and len(obj) > 5:
        erstes = next(iter(obj))
        if isinstance(erstes, dict):
            keys_lower = [k.lower() for k in erstes.keys()]
            hat_wert = any(k in keys_lower for k in ("wert", "value"))
            hat_zeit = any(k in keys_lower for k in ("datum", "zeitpunkt", "timestamp", "zeit"))
            if hat_wert and hat_zeit:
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


def _parse_nlwkn_zeit(val):
    s = str(val)
    if "/Date(" in s:
        ms = int(s.split("(")[1].split(")")[0].split("+")[0].split("-")[0])
        return pd.to_datetime(ms, unit="ms", utc=True).tz_convert("Europe/Berlin").tz_localize(None)
    return pd.to_datetime(s, dayfirst=True, errors="coerce")


# Offizielle Hauptwerte (Mittelwasser in cm) als Fallback, falls die API das Feld nicht liefert
OFFIZIELLES_MW_FALLBACK = {
    472: 55.0,  # Ilme - Pegel Oldendorf (NLWKN Hauptwerte 2015-2024: MW = 55 cm)
    400: None,  # Leine - Pegel Leineturm (kein offizielles MW hinterlegt -> nutzt 30d-Mittel)
}


def lade_nlwkn_pegel_30d(pegel_id: int, pat_id: int = 1) -> dict:
    host = "https://" + "bis" + ".azure-api.net/PegelonlinePublic/REST/"
    key = "?key=9dc05f4e3b4a43a9988d747825b39f43"
    try:
        # 1. Stammdaten & aktuellen Live-Wert + DAS_ID holen
        st_resp = requests.get(host + "stammdaten/stationen/All" + key, timeout=20).json()
        stationen = st_resp.get("getStammdatenResult", [])
        station = next((s for s in stationen if s.get("STA_ID") == pegel_id), {})

        spur_info = {}
        for p in station.get("Parameter", []):
            if p.get("PAT_ID") == pat_id and p.get("Datenspuren"):
                spur_info = next(iter(p["Datenspuren"]))
                break

        aktuell_stamm = spur_info.get("AktuellerMesswert")
        mw_api = spur_info.get("StatistikMittelwasser")
        if mw_api is not None and float(mw_api) > 0:
            mw_offiziell = float(mw_api)
            mw_quelle = "API"
        elif OFFIZIELLES_MW_FALLBACK.get(pegel_id) is not None:
            mw_offiziell = float(OFFIZIELLES_MW_FALLBACK[pegel_id])
            mw_quelle = "Fallback"
        else:
            mw_offiziell = None
            mw_quelle = "30d-Schnitt"


        zeit_stamm = _parse_nlwkn_zeit(spur_info.get("AktuellerMesswert_Zeitpunkt")) if spur_info.get("AktuellerMesswert_Zeitpunkt") else pd.Timestamp.now()

        # 2. 30-Tage-Zeitreihe ("Pegelstaende") abrufen
        ts_url = host + f"station/{pegel_id}/datenspuren/parameter/{pat_id}/tage/-30" + key
        ts_resp = requests.get(ts_url, timeout=20).json()
        res = ts_resp.get("getPegelDatenspurenResult", {})

        werte = []
        for p in res.get("Parameter", []):
            for ds in p.get("Datenspuren", []):
                if ds.get("Pegelstaende"):
                    werte = ds["Pegelstaende"]
                    break

        if werte:
            erstes = next(iter(werte))
            wert_key = next(k for k in erstes.keys() if k.lower() in ("wert", "value"))
            zeit_key = next(k for k in erstes.keys() if k.lower() in ("datum", "zeitpunkt", "timestamp", "zeit"))

            df_p = pd.DataFrame(werte)
            df_p["wert_cm"] = pd.to_numeric(df_p[wert_key], errors="coerce")
            df_p["zeit"] = df_p[zeit_key].apply(_parse_nlwkn_zeit)
            df_p = df_p[(df_p["wert_cm"] > -50) & (df_p["wert_cm"] < 800)].dropna(subset=["zeit"]).sort_values("zeit")
            df_p = df_p.set_index("zeit")[["wert_cm"]].resample("1h").mean().dropna().reset_index()

            aktuell = float(aktuell_stamm) if aktuell_stamm is not None and aktuell_stamm > -50 else float(df_p["wert_cm"].iloc[-1])
            mittel_30d = float(mw_offiziell) if mw_offiziell is not None and mw_offiziell > 0 else float(df_p["wert_cm"].mean())
            mittel_label = "offizielles Mittelwasser (MW)" if (mw_offiziell is not None and mw_offiziell > 0) else "30d-Mittel"
            diff_mittel = aktuell - mittel_30d

            vor_24h = df_p[df_p["zeit"] <= df_p["zeit"].max() - pd.Timedelta(hours=24)]
            wert_24h = float(vor_24h["wert_cm"].iloc[-1]) if not vor_24h.empty else float(df_p["wert_cm"].iloc[0])
            diff_24h = aktuell - wert_24h

            if diff_24h >= 2:
                trend_str = f"&#8599; steigend ({diff_24h:+.0f} cm / 24h)"
            elif diff_24h <= -2:
                trend_str = f"&#8600; fallend ({diff_24h:+.0f} cm / 24h)"
            else:
                trend_str = "&#8594; gleichbleibend (24h)"

            mittel_text = f"{abs(diff_mittel):.0f} cm {'über' if diff_mittel >= 0 else 'unter'} {mittel_label} ({mittel_30d:.0f} cm)"
            zeit_str = zeit_stamm.strftime("%d.%m.%Y %H:%M")
            print(f"   -> Pegel {pegel_id}: {len(df_p)} Stundenwerte | aktuell {aktuell:.0f} cm | {mittel_label} [{mw_quelle}]: {mittel_30d:.0f} cm")

            return {"wert": f"{aktuell:.0f} cm", "mittel_text": mittel_text, "mittel_30d": mittel_30d, "trend": trend_str, "zeit": zeit_str, "df": df_p}

        # Fallback falls keine Zeitreihe, aber Stammdaten-Livewert vorhanden
        if aktuell_stamm is not None and aktuell_stamm > -50:
            einheit = spur_info.get("ParameterEinheit", "cm")
            return {"wert": f"{aktuell_stamm:.1f} {einheit}" if einheit == "m³/s" else f"{aktuell_stamm:.0f} {einheit}",
                    "mittel_text": "Live-Messwert NLWKN", "mittel_30d": None, "trend": spur_info.get("VeraenderungMesswert_Text", ""),
                    "zeit": zeit_stamm.strftime("%d.%m.%Y %H:%M"), "df": pd.DataFrame()}

    except Exception as e:
        print(f"   [Hinweis] NLWKN-Pegel {pegel_id}: {e}")
    return {"wert": "k. A.", "mittel_text": "keine Vergleichsdaten", "mittel_30d": None, "trend": "-", "zeit": "nicht abrufbar", "df": pd.DataFrame()}


def bewerte_boden_und_regen(vorregen_14d: float, tagesregen: float) -> dict:
    prozent = min(100, max(3, int((vorregen_14d / 60.0) * 100)))
    if vorregen_14d < 15 and tagesregen >= 15:
        return {"status": "Starkregen auf trockenen Boden", "farbe": "#d97706", "prozent": prozent,
                "text": "Verkrusteter Boden: Regen fließt kurzzeitig oberflächlich ab, speichert aber kaum."}
    elif vorregen_14d < 15:
        return {"status": "Trocken / Verkrustungsrisiko", "farbe": "#dc2626", "prozent": prozent,
                "text": "Niedrigwasser-Tendenz. Leichter Regen versickert; bei Starkregen schneller Abfluss."}
    elif tagesregen >= 20:
        return {"status": "Akuter Starkregen-Impuls", "farbe": "#2563eb", "prozent": prozent,
                "text": "Hohe Regenintensität führt zu raschem Pegel- und Frischwasseranstieg."}
    elif vorregen_14d <= 45:
        return {"status": "Ausgeglichen / Aufnahmefähig", "farbe": "#16a34a", "prozent": prozent,
                "text": "Normaler Wasserhaushalt. Böden sind feucht und puffern Niederschläge gut ab."}
    else:
        return {"status": "Hohe Bodensättigung", "farbe": "#2563eb", "prozent": prozent,
                "text": "Böden stark gesättigt: neuer Regen fließt rasch und anhaltend in die Gewässer ab."}

# ==============================================================================
# MODELLIERUNG KRUMMES WASSER (KALIBRIERT ÜBER ILME / PEGEL OLDENDORF)
# ==============================================================================
# Trage hier eigene manuelle Pegelablesungen (Datum "YYYY-MM-DD" und Wert in cm) ein.
# Sobald mindestens 2 Messungen bei unterschiedlichen Wasserständen vorliegen,
# rechnet das Dashboard den Abfluss automatisch in geschätzte Zentimeter (cm) um!
KRUMMES_WASSER_MESSUNGEN = [
    # Beispiel: ("2026-12-20", 38.0),
    # Beispiel: ("2027-01-15", 52.0),
]

# Einzugsgebietsflächen aus GIS-Abgrenzung (km²)
EZG_FLAECHE_ILME_KM2 = 150.0
EZG_FLAECHE_KRUMMES_WASSER_KM2 = 63.0


def berechne_krummes_wasser_modell(
    df_eimen_all: pd.DataFrame, df_greene_all: pd.DataFrame, df_verd: pd.DataFrame
) -> dict:
    """Berechnet 30-Tage-Abfluss (l/s) & optional Pegel (cm) für das Krumme Wasser (63 km²)."""
    monats_et = {1: 0.4, 2: 0.7, 3: 1.4, 4: 2.4, 5: 3.3, 6: 3.8, 7: 3.7, 8: 3.1, 9: 2.0, 10: 1.1, 11: 0.5, 12: 0.3}
    df = df_greene_all[["date", "regen_mm"]].rename(columns={"regen_mm": "r_greene"}).tail(365).copy()
    if not df_verd.empty and "verdunstung_mm" in df_verd.columns:
        df = df.merge(df_verd[["date", "verdunstung_mm"]], on="date", how="left")
        df["verdunstung_mm"] = df["verdunstung_mm"].fillna(df["date"].dt.month.map(monats_et))
    else:
        df["verdunstung_mm"] = df["date"].dt.month.map(monats_et)

    if not df_eimen_all.empty:
        df = df.merge(df_eimen_all[["date", "regen_mm"]].rename(columns={"regen_mm": "r_eimen"}), on="date", how="left")
        df["r_eimen"] = df["r_eimen"].fillna(df["r_greene"])
        df["regen_mm"] = 0.60 * df["r_eimen"] + 0.40 * df["r_greene"]
    else:
        df["regen_mm"] = df["r_greene"]

    df = df.sort_values("date").reset_index(drop=True)
    df["vorregen_14d"] = df["regen_mm"].rolling(14, min_periods=1).sum()

    # Kalibrierte HBV-Parameter (Ilme NSE=0.86, angepasst auf kleineres Börde-Einzugsgebiet)
    fc, beta, k1, k0, perc, verkrustung = 230.0 * 0.80, 3.8, 0.18, 0.038, 1.2, 0.05
    s_soil, s_uz, s_lz = fc * 0.55, 4.0, 25.0

    regen = df["regen_mm"].to_numpy()
    et_pot = df["verdunstung_mm"].to_numpy()
    q_mm = np.zeros(len(df))

    for t in range(len(df)):
        p, etp = regen[t], et_pot[t]
        direkt_kruste = 0.0
        direkt_kruste = 0.0
        if p > 2.0:
            direkt_kruste += p * 0.04
        if s_soil < 35.0 and p >= 12.0:
            direkt_kruste += p * verkrustung
        p_boden = max(0.0, p - direkt_kruste)
        rel_feuchte = min(1.0, max(0.0, s_soil / fc))
        eff_regen = p * (rel_feuchte ** beta)
        s_soil = min(fc, s_soil + (p - eff_regen))
        et_akt = etp * min(1.0, s_soil / (fc * 0.65))
        s_soil = max(0.0, s_soil - et_akt)

        s_uz += eff_regen + direkt_kruste
        echte_perc = min(s_uz, perc)
        s_uz -= echte_perc
        s_lz += echte_perc

        q1 = k1 * s_uz
        s_uz -= q1
        q0 = k0 * s_lz
        s_lz -= q0
        q_mm[t] = q1 + q0

        # 1 mm/Tag auf 63 km² Einzugsgebiet = (63 * 1000) / 86.4 = 729.17 l/s
    faktor_ls = (EZG_FLAECHE_KRUMMES_WASSER_KM2 * 1000.0) / 86.4
    df["abfluss_ls"] = q_mm * faktor_ls
    df["q_mm"] = q_mm

    # Optionale Umrechnung in cm anhand eigener Handmessungen (W = W0 + c * Q^0.65)
    hat_pegel_cm = False
    if len(KRUMMES_WASSER_MESSUNGEN) >= 2:
        df_m = pd.DataFrame(KRUMMES_WASSER_MESSUNGEN, columns=["date_str", "obs_cm"])
        df_m["date"] = pd.to_datetime(df_m["date_str"])
        df_fit = df.merge(df_m, on="date")
        if len(df_fit) >= 2 and df_fit["q_mm"].nunique() >= 2:
            x = np.power(np.maximum(df_fit["q_mm"].to_numpy(), 0.01), 0.65)
            c, w0 = np.polyfit(x, df_fit["obs_cm"].to_numpy(), 1)
            if c > 0:
                df["pegel_cm"] = w0 + c * np.power(np.maximum(df["q_mm"].to_numpy(), 0.01), 0.65)
                hat_pegel_cm = True

    df_30 = df.tail(30).copy().reset_index(drop=True)
    akt_ls = float(df_30["abfluss_ls"].iloc[-1])
    vor24_ls = float(df_30["abfluss_ls"].iloc[-2]) if len(df_30) >= 2 else akt_ls
    mittel_ls = float(df["abfluss_ls"].mean())

    diff_ls = akt_ls - vor24_ls
    trend_schwelle = 42  # Skaliert von 30 l/s (45 km²) auf 63 km²
    if diff_ls >= trend_schwelle:
        trend = f"↗ steigend ({diff_ls:+.0f} l/s / 24h)"
    elif diff_ls <= -trend_schwelle:
        trend = f"↘ fallend ({diff_ls:+.0f} l/s / 24h)"
    else:
        trend = "→ gleichbleibend (24h)"


    df_30 = df.tail(30).copy().reset_index(drop=True)
    akt_ls = float(df_30["abfluss_ls"].iloc[-1])
    vor24_ls = float(df_30["abfluss_ls"].iloc[-2]) if len(df_30) >= 2 else akt_ls
    mittel_ls = float(df["abfluss_ls"].mean())

    diff_ls = akt_ls - vor24_ls
    if diff_ls >= 30:
        trend = f"&#8599; steigend ({diff_ls:+.0f} l/s / 24h)"
    elif diff_ls <= -30:
        trend = f"&#8600; fallend ({diff_ls:+.0f} l/s / 24h)"
    else:
        trend = "&#8594; gleichbleibend (24h)"

    if hat_pegel_cm:
        akt_cm = float(df_30["pegel_cm"].iloc[-1])
        mittel_cm = float(df["pegel_cm"].mean())
        wert_str = f"~{akt_cm:.0f} cm <span style='font-size:13px;font-weight:normal'>({akt_ls:.0f} l/s)</span>"
        mittel_text = f"Modell-Mittel: {mittel_cm:.0f} cm ({mittel_ls:.0f} l/s)"
    else:
        wert_str = f"~{akt_ls:.0f} l/s"
        mittel_text = f"Jahresmittel (Modell): {mittel_ls:.0f} l/s • Pegel-cm nach Handmessung"

    return {
        "df_30": df_30,
        "wert": wert_str,
        "trend": trend,
        "mittel_text": mittel_text,
        "hat_pegel_cm": hat_pegel_cm,
        "vorregen_14d": float(df_30["vorregen_14d"].iloc[-1]),
        "tagesregen": float(df_30["regen_mm"].iloc[-1])
    }

def erstelle_30d_diagramm(df_regen_30d: pd.DataFrame, titel: str, pegel_info: dict) -> str:
    """Erzeugt immer ein 2-zeiliges 30-Tage-Diagramm: Oben Regen, unten Pegelverlauf."""
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.48, 0.52], vertical_spacing=0.14,
        specs=[[{"secondary_y": True}], [{"secondary_y": False}]],
        subplot_titles=("Niederschlag & Bodensättigung (30 Tage)", "Wasserstand / Pegelverlauf (30 Tage)")
    )

    fig.add_trace(
        go.Bar(x=df_regen_30d["date"], y=df_regen_30d["regen_mm"], name="Tagesregen (mm)", marker_color="#60a5fa"),
        row=1, col=1, secondary_y=False
    )
    fig.add_trace(
        go.Scatter(x=df_regen_30d["date"], y=df_regen_30d["vorregen_14d"], name="14-Tage-Regensumme (mm)",
                   line=dict(color="#1e3a8a", width=2.5)),
        row=1, col=1, secondary_y=True
    )

    df_p = pegel_info.get("df", pd.DataFrame()) if pegel_info else pd.DataFrame()
    y_range = None
    y_label = "Pegel (cm)"

    if not df_p.empty:
        ref_wert = pegel_info["mittel_30d"]
        ref_name = "Offizielles MW" if "offizielles" in pegel_info["mittel_text"] else "30d-Mittel"

        # Y-Achse dynamisch zuschneiden: 10 cm unter Minimum bis 15 cm über Maximum
        werte_alle = list(df_p["wert_cm"])
        if ref_wert is not None:
            werte_alle.append(ref_wert)
        y_min = max(0, min(werte_alle) - 10)
        y_max = max(werte_alle) + 15
        y_range = [y_min, y_max]

        fig.add_trace(
            go.Scatter(x=df_p["zeit"], y=df_p["wert_cm"], name="Pegel (cm)",
                       line=dict(color="#0d9488", width=2.5)),
            row=2, col=1
        )
        if ref_wert is not None:
            fig.add_hline(
                y=ref_wert, line_dash="dash", line_color="#64748b",
                annotation_text=f"{ref_name} ({ref_wert:.0f} cm)",
                annotation_position="top left", row=2, col=1
            )

    elif pegel_info and "df_30" in pegel_info:
        df_m = pegel_info["df_30"]
        if pegel_info.get("hat_pegel_cm"):
            y_col, y_label, trace_name = "pegel_cm", "Pegel (cm, Modell)", "Pegel modelliert (cm)"
        else:
            y_col, y_label, trace_name = "abfluss_ls", "Abfluss (l/s, Modell)", "Abfluss modelliert (l/s)"

        ref_wert = float(df_m[y_col].mean())
        y_min = max(0, float(df_m[y_col].min()) * 0.85)
        y_max = float(df_m[y_col].max()) * 1.15 + 5
        y_range = [y_min, y_max]

        fig.add_trace(
            go.Scatter(x=df_m["date"], y=df_m[y_col], name=trace_name,
                       line=dict(color="#2563eb", width=2.5, dash="dot")),
            row=2, col=1
        )
        fig.add_hline(
            y=ref_wert, line_dash="dash", line_color="#64748b",
            annotation_text=f"30d-Modellmittel ({ref_wert:.0f})",
            annotation_position="top left", row=2, col=1
        )

    fig.update_yaxes(title_text="Regen (mm)", title_font=dict(size=11), tickfont=dict(size=10), fixedrange=True, row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="14d (mm)", title_font=dict(size=11), tickfont=dict(size=10), fixedrange=True, row=1, col=1, secondary_y=True)
    fig.update_yaxes(title_text=y_label, title_font=dict(size=11), tickfont=dict(size=10), range=y_range, fixedrange=True, row=2, col=1)
    x_ende = pd.Timestamp.now().ceil("h")
    x_start = df_regen_30d["date"].min()
    fig.update_xaxes(tickfont=dict(size=10), range=[x_start, x_ende], fixedrange=True)

    for ann in fig.layout.annotations:
        if ann.text in ("Niederschlag & Bodensättigung (30 Tage)", "Wasserstand / Pegelverlauf (30 Tage)"):
            ann.font.size = 12

    fig.update_layout(
        height=360,
        margin=dict(l=30, r=30, t=42, b=20),
        template="plotly_white",
        font=dict(size=11),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.05,
            xanchor="left",
            x=0,
            font=dict(size=10),
            itemwidth=30
        )
    )
    return fig.to_html(
        full_html=False,
        include_plotlyjs="cdn",
        config={"displayModeBar": False, "responsive": True}
    )


print("1. Lade DWD-Niederschlag & Verdunstung...")
df_eb_all = lade_dwd_tagesregen("02732")
df_sol_all = lade_dwd_tagesregen("02323")
df_eim_all = lade_dwd_tagesregen("01170")  # Eimen-Vorwohle (oberes Krummes Wasser)
df_verd = lade_dwd_verdunstung("03348")

for d in (df_eb_all, df_sol_all):
    d["vorregen_14d"] = d["regen_mm"].rolling(window=14, min_periods=1).sum()

speicher_eb = berechne_quellenspeicher(df_eb_all, df_verd)
speicher_sol = berechne_quellenspeicher(df_sol_all, df_verd)

df_eb_30 = df_eb_all.tail(30).copy()
df_sol_30 = df_sol_all.tail(30).copy()

kw_modell = berechne_krummes_wasser_modell(df_eim_all, df_eb_all, df_verd)
bew_kw = bewerte_boden_und_regen(kw_modell["vorregen_14d"], kw_modell["tagesregen"])
chart_krummes = erstelle_30d_diagramm(kw_modell["df_30"], "Krummes Wasser", kw_modell)

print("2. Lade 30-Tage-Pegelverläufe vom NLWKN...")
pegel_ilme = lade_nlwkn_pegel_30d   (472, pat_id=1)   # Oldendorf Wasserstand (cm)
pegel_leine = lade_nlwkn_pegel_30d(400, pat_id=1)  # Leineturm Wasserstand (cm)
pegel_salz = lade_nlwkn_pegel_30d(639, pat_id=2)   # Salzderhelden Durchfluss (m³/s)

datum_eb = df_eb_30["date"].max().strftime("%d.%m.%Y")
regen_eb, vorregen_eb = df_eb_30["regen_mm"].iloc[-1], df_eb_30["vorregen_14d"].iloc[-1]
bew_eb = bewerte_boden_und_regen(vorregen_eb, regen_eb)

datum_sol = df_sol_30["date"].max().strftime("%d.%m.%Y")
regen_sol, vorregen_sol = df_sol_30["regen_mm"].iloc[-1], df_sol_30["vorregen_14d"].iloc[-1]
bew_sol = bewerte_boden_und_regen(vorregen_sol, regen_sol)

print("3. Erstelle 30-Tage-Diagramme & Orientierungskarte...")
chart_ilme = erstelle_30d_diagramm(df_sol_30, "Ilme", pegel_ilme)
# chart_krummes = erstelle_30d_diagramm(df_eb_30, "Krummes Wasser", None)
chart_leine = erstelle_30d_diagramm(df_eb_30, "Leine", pegel_leine)

# Bewährte OpenTopoMap als Orientierungskarte unten
topo_url = "https://" + "{s}" + ".tile.opentopomap.org/{z}/{x}/{y}.png"
karte = folium.Map(
    location=[51.835, 9.8],
    zoom_start=11,
    tiles=topo_url,
    width="100%",
    height=640,
    attr="OpenTopoMap (CC-BY-SA)",
)

# 1. Layer-Gruppen anlegen (hilft später auch für die Einzugsgebiete)
gruppe_pegel = folium.FeatureGroup(name="Pegel & Messstellen (Gewässer)")
gruppe_dwd = folium.FeatureGroup(name="DWD Wetterstationen (Regen)")
# gruppe_ezg = folium.FeatureGroup(name="Watershed (area)")

# 2. Pegel-Marker definieren: (Name, [Lat, Lon], Farbe, Info-Text)
pegel_punkte = [
    (
        "Ilme – NLWKN Pegel Oldendorf (472)",
        [51.81199, 9.77234],
        "blue",
        "Gemessener Referenzpegel der Ilme (Solling-Zulauf).",
    ),
    (
        "Krummes Wasser – Lattenpegel / Modellpunkt",
        [51.84467, 9.84693],
        "blue",
        "Modellierter Abfluss (HBV) & manueller Lattenpegel.",
    ),
    (
        "Leine – Salzderhelden (639)",
        [51.797512, 9.918423],
        "blue",
        "Gemessener Hauptvorfluter vor Speicher Salzderhelden.",
    ),
 (
        "Leine – NLWKN Leineturm (400)",
        [51.7062, 9.9645],
        "blue",
        "Gemessener Hauptvorfluter vor Speicher Salzderhelden.",
    ),    
]

for name, coords, farbe, beschreibung in pegel_punkte:
    folium.Marker(
        location=coords,
        tooltip=name,
        popup=folium.Popup(f"<b>{name}</b><br>{beschreibung}", max_width=240),
        icon=folium.Icon(color=farbe, icon="tint", prefix="fa"),
    ).add_to(gruppe_pegel)

# 3. DWD-Stationen definieren: (Name, [Lat, Lon], Info-Text)
dwd_punkte = [
    (
        "DWD Einbeck-Greene (02732)",
        [51.8619, 9.9395],
        "Tagesniederschlag Einbecker Börde (40% Gewicht Krummes Wasser).",
    ),
    (
        "DWD Eimen-Vorwohle (01170)",
        [51.8873, 9.728],
        "Tagesniederschlag oberes Einzugsgebiet (60% Gewicht Krummes Wasser).",
    ),
    (
        "DWD Bevern / Solling (02323)",
        [51.8529, 9.4953],
        "Tagesniederschlag Bevern-Holzminden (Ilme-Einzugsgebiet).",
    ),
    (
        "DWD Heinade (00923)",
        [51.8122, 9.6175],
        "Tagesniederschlag Solling-Hochlagen (Ilme-Einzugsgebiet).",
    ),
    (
        "DWD Uslar (05180)",
        [51.6544, 9.6481],
        "Tagesniederschlag Solling-Hochlagen (Ilme-Einzugsgebiet).",
    ),
]

for name, coords, beschreibung in dwd_punkte:
    folium.Marker(
        location=coords,
        tooltip=name,
        popup=folium.Popup(f"<b>{name}</b><br>{beschreibung}", max_width=240),
        icon=folium.Icon(color="gray", icon="cloud", prefix="fa"),
    ).add_to(gruppe_dwd)

# 3b. Einzugsgebiete (GeoJSON-Polygone) laden und einfärben
gruppe_ezg = folium.FeatureGroup(name="Einzugsgebiete (Wasserscheiden)")

einzugsgebiete = [
    (
        "geo/watershed_ilme.json",
        "Einzugsgebiet Ilme (Pegel Oldendorf)",
        "#2563eb",  # Blau
    ),
    (
        "geo/watershed_krummes.json",
        "Einzugsgebiet Krummes Wasser (Kuventhal)",
        "#2563eb",  # Blau
    ),
]

for pfad, titel, hex_farbe in einzugsgebiete:
    if os.path.exists(pfad):
        folium.GeoJson(
            pfad,
            name=titel,
            tooltip=titel,
            style_function=lambda feature, f=hex_farbe: {
                "fillColor": f,
                "color": f,
                "weight": 2.5,
                "opacity": 0.75,
                "fillOpacity": 0.1,
            },
        ).add_to(gruppe_ezg)
    else:
        print(f"Hinweis: GeoJSON-Datei nicht gefunden: {pfad}")

# 4. Gruppen zur Karte hinzufügen & Layer-Auswahl aktivieren
gruppe_ezg.add_to(karte)
gruppe_pegel.add_to(karte)
gruppe_dwd.add_to(karte)
folium.LayerControl(collapsed=True).add_to(karte)

karten_html = karte.get_root().render()


def baue_regen_skala(vorregen: float, prozent: int, farbe: str) -> str:
    return (
        f"<div style='margin:6px 0 8px 0'>"
        f"<div style='display:flex;justify-content:space-between;font-size:11px;color:#64748b;margin-bottom:2px'>"
        f"<span>Trocken (&lt;15)</span><span>Normal (15–45 mm)</span><span>Nass (&gt;45)</span></div>"
        f"<div style='background:#e2e8f0;height:8px;border-radius:4px;overflow:hidden'>"
        f"<div style='background:{farbe};width:{prozent}%;height:100%'></div></div></div>"
    )


seite_inhalt = (
    f"<div style='font-family:Segoe UI,Arial,sans-serif;max-width:1280px;margin:0 auto;padding:18px;color:#0f172a'>"
    # Kopfbereich
    f"<div style='display:flex;justify-content:space-between;align-items:baseline;border-bottom:2px solid #e2e8f0;padding-bottom:10px;margin-bottom:18px;flex-wrap:wrap'>"
    f"<h1 style='margin:0;font-size:22px'>Wasserhaushalt Region Einbeck – Ilme, Krummes Wasser &amp; Leine</h1>"
    f"<span style='font-size:13px;color:#475569'>DWD-Wetterdaten bis {datum_eb} &bull; NLWKN-Livepegel ({pegel_ilme['zeit']})</span></div>"

    # 1. Obere 3 Übersichtskacheln
     f"<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:16px;margin-bottom:24px'>"
    
    # Kachel Ilme
    f"<div style='background:#fff;border:1px solid #e2e8f0;border-left:6px solid {bew_sol['farbe']};border-radius:8px;padding:14px'>"
    f"<div style='font-size:12px;font-weight:bold;color:#64748b'>1. ILME (ZULAUF AUS DEM SOLLING)</div>"
    f"<div style='font-size:20px;font-weight:bold;margin:4px 0'>{pegel_ilme['wert']} <span style='font-size:13px;font-weight:normal;color:#334155'>{pegel_ilme['trend']}</span></div>"
    f"<div style='font-size:12.5px;color:#475569;margin-bottom:8px'>{pegel_ilme['mittel_text']}</div>"
    f"<div style='font-size:13px'><b>Bodenfeuchte (14d-Regen):</b> {vorregen_sol:.1f} mm &ndash; {bew_sol['status']}</div>"
    f"{baue_regen_skala(vorregen_sol, bew_sol['prozent'], bew_sol['farbe'])}"
    f"<div style='font-size:12.5px;background:#f8fafc;padding:7px;border-radius:5px;margin-top:6px'>"
    f"<b>Grundwasser- &amp; Quellenspeicher (3 Mon.):</b> <span style='color:{speicher_sol['farbe']};font-weight:bold'>{speicher_sol['titel']}</span><br>"
    f"<span style='color:#475569'>{speicher_sol['text']}</span></div></div>"

    # Kachel Krummes Wasser
    f"<div style='background:#fff;border:1px solid #e2e8f0;border-left:6px solid {bew_kw['farbe']};border-radius:8px;padding:14px'>"
    f"<div style='display:flex;justify-content:space-between;align-items:center'>"
    f"<span style='font-size:12px;font-weight:bold;color:#64748b'>2. KRUMMES WASSER (EINBECKER BÖRDE)</span>"
    f"<span style='font-size:10.5px;font-weight:bold;background:#eff6ff;color:#1d4ed8;padding:2px 6px;border-radius:4px'>MODELLWERT</span></div>"
    f"<div style='font-size:20px;font-weight:bold;margin:4px 0'>{kw_modell['wert']} <span style='font-size:13px;font-weight:normal;color:#334155'>{kw_modell['trend']}</span></div>"
    f"<div style='font-size:12.5px;color:#475569;margin-bottom:8px'>{kw_modell['mittel_text']}</div>"
    f"<div style='font-size:13px'><b>Einzugsgebiet:</b> {bew_kw['status']}</div>"
    f"{baue_regen_skala(kw_modell['vorregen_14d'], bew_kw['prozent'], bew_kw['farbe'])}"
    f"<div style='font-size:12.5px;background:#f8fafc;padding:7px;border-radius:5px;margin-top:6px'>"
    f"<b>Modellhinweis:</b> Kalibriert über Ilme (NSE 0,86); 60% DWD Eimen-Vorwohle + 40% Greene.</div></div>"


    # Kachel Leine
    f"<div style='background:#fff;border:1px solid #e2e8f0;border-left:6px solid #2563eb;border-radius:8px;padding:14px'>"
    f"<div style='font-size:12px;font-weight:bold;color:#64748b'>3. LEINE &amp; SPEICHER SALZDERHELDEN</div>"
    f"<div style='font-size:20px;font-weight:bold;margin:4px 0'>{pegel_leine['wert']} <span style='font-size:13px;font-weight:normal;color:#334155'>{pegel_leine['trend']}</span></div>"
    f"<div style='font-size:12.5px;color:#475569;margin-bottom:8px'>{pegel_leine['mittel_text']}</div>"
    f"<div style='font-size:13px'><b>Speicher Salzderhelden:</b> {pegel_salz['wert']} ({pegel_salz['trend']})</div>"
    f"{baue_regen_skala(vorregen_eb, bew_eb['prozent'], '#2563eb')}"
    f"<div style='font-size:12.5px;background:#f8fafc;padding:7px;border-radius:5px;margin-top:6px'>"
    f"<b>Bedeutung:</b> Überregionaler Hauptvorfluter. Nimmt bei Salzderhelden das Wasser der Ilme auf.</div></div>"
    f"</div>"

    # 2. Mittlerer Bereich: Große 30-Tage-Diagramme mit Erklärung & Quellen
    f"<h2 style='font-size:18px;margin:0 0 12px 0'>30-Tage-Verlauf: Niederschlag, Bodensättigung &amp; Basispegel</h2>"
    f"<div style='display:grid;grid-template-columns:1fr;gap:20px;margin-bottom:24px'>"

    f"<div style='background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:14px'>"
    f"<h3 style='margin:0 0 6px 0;font-size:16px'>Ilme – Solling-Regen &amp; Pegel Markoldendorf</h3>"
    f"{chart_ilme}"
    f"<div style='font-size:12px;color:#475569;background:#f8fafc;padding:8px;border-radius:5px;margin-top:6px'>"
    f"<b>Lesehilfe:</b> Blaue Balken = Tagesregen (mm). Dunkelblaue Linie = 14-Tage-Regensumme. Grüne Kurve = Wasserstand im Vergleich zum 30d-Mittel (gestrichelt).<br>"
    f"<b>Datenquellen:</b> Gemessen: DWD Bevern/Solling (02323) &amp; NLWKN Pegel Oldendorf (472). Berechnet: 14d-Summe &amp; 90d-Bilanz."
    f"</div></div>"

    f"<div style='background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:14px'>"
    f"<h3 style='margin:0 0 6px 0;font-size:16px'>Krummes Wasser – Börde-Regen &amp; Modellierter Abfluss</h3>"
    f"{chart_krummes}"
    f"<div style='font-size:12px;color:#475569;background:#f8fafc;padding:8px;border-radius:5px;margin-top:6px'>"
    f"<b>Lesehilfe:</b> Blaue Balken = Gebietsregen (60% Eimen-Vorwohle + 40% Greene). Gepunktete blaue Linie = modellierter Abfluss (l/s) bzw. Pegel (cm).<br>"
    f"<b>Datenquellen:</b> Gemessen: DWD Eimen-Vorwohle (01170) &amp; Einbeck-Greene (02732). Modelliert: HBV-Bodenspeichermodell (kalibriert an Pegel Oldendorf)."
    f"</div></div>"

    f"<div style='background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:14px'>"
    f"<h3 style='margin:0 0 6px 0;font-size:16px'>Leine (Pegel Leineturm) &amp; Einbecker Börde</h3>"
    f"{chart_leine}"
    f"<div style='font-size:12px;color:#475569;background:#f8fafc;padding:8px;border-radius:5px;margin-top:6px'>"
    f"<b>Lesehilfe:</b> Zeigt den lokalen Niederschlag in der Einbecker Börde im Vergleich zum Wasserstand der Leine vor Salzderhelden.<br>"
    f"<b>Datenquellen:</b> Gemessen: DWD Einbeck-Greene (02732) &amp; NLWKN Pegel Leineturm (400). Berechnet: 14d-Summe &amp; 90d-Bilanz."
    f"</div></div>"

    f"</div>"
    f"<h2 style='font-size:18px;margin:0 0 10px 0'>Räumliche Orientierung: Messstellen &amp; Gewässer</h2>"
    f"</div>"
)

# Karte auf eine kompakte Höhe von 340px unterhalb der Diagramme setzen
mobile_css = """
<style>
  html, body {
    max-width: 100%;
    overflow-x: hidden;
    margin: 0;
    padding: 0;
  }
  .folium-map {
    width: 92% !important;
    max-width: 1240px !important;
    height: 350px !important;
    margin: 0 auto 40px auto !important;
    border-radius: 8px;
    border: 1px solid #cbd5e1;
    box-sizing: border-box;
  }
</style>
"""

fertiges_html = karten_html.replace("</head>", mobile_css + "\n</head>", 1)
fertiges_html = fertiges_html.replace("<body>", "<body>\n" + seite_inhalt, 1)

def aktualisiere_pegel_archiv(pegel_ilme: dict, pegel_leine: dict, pegel_salz: dict, archiv_pfad: str = "pegel_archiv.csv") -> None:
    """Hängt neue Tagesmittelwerte der NLWKN-Pegel an eine lokale CSV-Datei an (ohne Duplikate)."""
    def zu_tagesmittel(pegel_dict: dict, spaltenname: str) -> pd.DataFrame:
        df_p = pegel_dict.get("df", pd.DataFrame())
        if df_p.empty:
            return pd.DataFrame(columns=["date", spaltenname])
        tmp = df_p.copy()
        tmp["date"] = tmp["zeit"].dt.strftime("%Y-%m-%d")
        # Nur abgeschlossene Tage (vor heute) speichern, damit kein unvollständiger Tag gespeichert wird
        heute_str = pd.Timestamp.now().strftime("%Y-%m-%d")
        tmp = tmp[tmp["date"] < heute_str]
        return tmp.groupby("date", as_index=False)["wert_cm"].mean().round(1).rename(columns={"wert_cm": spaltenname})

    df_neu = zu_tagesmittel(pegel_ilme, "ilme_472_cm")
    df_neu = df_neu.merge(zu_tagesmittel(pegel_leine, "leine_400_cm"), on="date", how="outer")
    df_neu = df_neu.merge(zu_tagesmittel(pegel_salz, "salzderhelden_639_cm"), on="date", how="outer")

    if df_neu.empty:
        return

    if os.path.exists(archiv_pfad):
        df_alt = pd.read_csv(archiv_pfad)
        df_gesamt = pd.concat([df_alt, df_neu], ignore_index=True)
        df_gesamt = df_gesamt.drop_duplicates(subset=["date"], keep="last").sort_values("date")
    else:
        df_gesamt = df_neu.sort_values("date")

    df_gesamt.to_csv(archiv_pfad, index=False)
    print(f"Pegel-Archiv '{archiv_pfad}' aktualisiert ({len(df_gesamt)} Tage gespeichert).")

aktualisiere_pegel_archiv(pegel_ilme, pegel_leine, pegel_salz)

ausgabe_datei = os.path.abspath("index.html")
ausgabe = "index.html"
with open(ausgabe_datei, "w", encoding="utf-8") as f:
    f.write(fertiges_html)
print(f"Fertig! '{ausgabe_datei}' wurde erfolgreich erstellt.")

    # Lokale Vorschau nur starten, wenn wir NICHT auf GitHub Actions laufen
if not os.environ.get("GITHUB_ACTIONS"):
        import http.server, socketserver, threading, webbrowser
        port = 8765
        handler = http.server.SimpleHTTPRequestHandler
        httpd = socketserver.TCPServer(("127.0.0.1", port), handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        url_lokal = f"http://127.0.0.1:{port}/{ausgabe}"
        print(f"Öffne Dashboard unter {url_lokal} ...")
        webbrowser.open(url_lokal)
        input("Drücke Enter im Terminal, um den lokalen Vorschau-Server zu beenden...\n")
        httpd.shutdown()
