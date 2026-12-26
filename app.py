"""Tableau de bord d'aide à la navigation aérienne.
Graphe de connaissances Neo4j + plus court chemin pondéré (Dijkstra, NetworkX)."""
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import networkx as nx
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

st.set_page_config(page_title="Aide à la navigation aérienne", page_icon="✈️", layout="wide")
RACINE = Path(__file__).parent
DATA = RACINE / "data"

# Valeurs utilisées seulement si une propriété manque sur l'avion (un avertissement s'affiche).
DEFAUTS = dict(range_nm=3300, cruise_kt=450, fuel_kg_per_nm=5.97, fuel_fixed_kg=1000,
               co2_factor=3.16, min_runway_m=2000)
SOL_H = 1.0          # hypothèse : 1 h au sol (roulage, décollage, montée) par vol
MARGE = 0.9          # une route est retenue si distance <= 90 % de l'autonomie
SCENARIOS = {        # poids : (carburant, durée, risque météo)
    "Économique": (0.7, 0.2, 0.1),
    "Rapide": (0.1, 0.8, 0.1),
    "Confort": (0.1, 0.2, 0.7),
}


# ------------------------------------------------------------------ données
@st.cache_data(ttl=900, show_spinner="Lecture de la base Neo4j…")
def depuis_neo4j():
    from neo4j import GraphDatabase
    driver = GraphDatabase.driver(st.secrets["NEO4J_URI"],
                                  auth=(st.secrets["NEO4J_USER"], st.secrets["NEO4J_PASSWORD"]))
    try:
        with driver.session() as s:
            ap = pd.DataFrame(s.run(
                "MATCH (a:Airport) RETURN a.icao AS icao, a.iata AS iata, a.name AS name, "
                "a.country AS country, a.location.latitude AS lat, a.location.longitude AS lon").data())
            rt = pd.DataFrame(s.run(
                "MATCH (a:Airport)-[r:FLIGHT_ROUTE]->(b:Airport) RETURN a.icao AS src, b.icao AS dst, "
                "r.distance_nm AS distance_nm, r.aircraft AS aircraft").data())
            ac = pd.DataFrame(s.run(
                "MATCH (a:Aircraft) RETURN a.id AS id, a.name AS name, a.range_nm AS range_nm, "
                "a.cruise_kt AS cruise_kt, a.fuel_kg_per_nm AS fuel_kg_per_nm, a.fuel_fixed_kg AS fuel_fixed_kg, "
                "a.co2_factor AS co2_factor, a.min_runway_m AS min_runway_m").data())
    finally:
        driver.close()
    if ap.empty or rt.empty or ac.empty:
        raise ValueError("Base Neo4j vide ou incomplète")
    return ap, rt, ac


@st.cache_data(show_spinner="Lecture des fichiers CSV…")
def depuis_csv():
    return (pd.read_csv(DATA / "airports.csv"), pd.read_csv(DATA / "routes.csv"),
            pd.read_csv(DATA / "aircraft.csv"))


def charger():
    try:
        _ = st.secrets["NEO4J_URI"]
        return (*depuis_neo4j(), "Neo4j (AuraDB)")
    except Exception:
        pass
    try:
        return (*depuis_csv(), "copie CSV (Neo4j indisponible)")
    except Exception:
        return None


# ------------------------------------------------------------------ météo réelle
def _meteo_un(point):
    icao, lat, lon = point
    try:
        r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=30, params=dict(
            latitude=lat, longitude=lon, start_date="2025-01-01", end_date="2025-12-31",
            daily="wind_gusts_10m_max,precipitation_sum", timezone="UTC"))
        r.raise_for_status()
        d = r.json()["daily"]
        g = [x for x in d["wind_gusts_10m_max"] if x is not None]
        p = [x for x in d["precipitation_sum"] if x is not None]
        # part des jours avec rafales >= 60 km/h et pluie >= 20 mm, moyennées 50/50
        return icao, 0.5 * sum(x >= 60 for x in g) / len(g) + 0.5 * sum(x >= 20 for x in p) / len(p)
    except Exception:
        return icao, None


@st.cache_data(ttl=86400, show_spinner="Récupération de la météo réelle (Open-Meteo, ERA5 2025)…")
def meteo(points):
    with ThreadPoolExecutor(8) as ex:
        return dict(ex.map(_meteo_un, points))


# ------------------------------------------------------------------ calcul
def parametres(ac_row):
    p, manquants = {}, []
    for k, v in DEFAUTS.items():
        val = ac_row.get(k)
        if val is None or pd.isna(val):
            p[k], _ = v, manquants.append(k)
        else:
            p[k] = float(val)
    return p, manquants


def routes_avion(rt, ac_id, p):
    def ok(x):
        return ac_id in x if isinstance(x, (list, tuple, set)) else ac_id in str(x)
    df = rt[rt["aircraft"].apply(ok)].copy()
    df = df[df["distance_nm"] <= MARGE * p["range_nm"]]
    return df


def construire(df, p, risque, w):
    df = df.copy()
    df["fuel"] = df["distance_nm"] * p["fuel_kg_per_nm"] + p["fuel_fixed_kg"]
    df["time"] = df["distance_nm"] / p["cruise_kt"] + SOL_H
    df["risk"] = (df["src"].map(risque).fillna(0) + df["dst"].map(risque).fillna(0)) / 2
    mf, mt, mr = df["fuel"].max(), df["time"].max(), (df["risk"].max() or 1)
    df["w"] = w[0] * df["fuel"] / mf + w[1] * df["time"] / mt + w[2] * df["risk"] / mr
    G = nx.DiGraph()
    for r in df.itertuples():
        G.add_edge(r.src, r.dst, w=r.w, fuel=r.fuel, time=r.time, risk=r.risk, d=r.distance_nm)
    return G


def meilleurs(G, dep, arr, max_vols, k=3):
    if dep == arr or dep not in G or arr not in G:
        return []
    out = []
    try:
        for chemin in islice(nx.shortest_simple_paths(G, dep, arr, weight="w"), 500):
            if len(chemin) - 1 <= max_vols:
                out.append(chemin)
                if len(out) >= k:
                    break
    except nx.NetworkXNoPath:
        pass
    return out


def bilan(G, chemin, p):
    legs = list(zip(chemin, chemin[1:]))
    fuel = sum(G[a][b]["fuel"] for a, b in legs)
    return dict(vols=len(legs), distance_nm=sum(G[a][b]["d"] for a, b in legs), fuel=fuel,
                co2=fuel * p["co2_factor"], duree=sum(G[a][b]["time"] for a, b in legs),
                risque=sum(G[a][b]["risk"] for a, b in legs) / len(legs))


# ------------------------------------------------------------------ interface
donnees = charger()
st.title("✈️ Aide à la navigation aérienne")
st.caption("Graphe de connaissances (Neo4j) et optimisation du trajet : quel est le meilleur chemin pour un avion ?")

if donnees is None:
    st.error("Aucune donnée disponible : ni connexion Neo4j (secrets), ni fichiers CSV dans le dossier data/.")
    st.stop()
ap, rt, acs, source = donnees
ap = ap.dropna(subset=["lat", "lon"]).drop_duplicates("icao").reset_index(drop=True)
ap["iata"] = ap["iata"].fillna(ap["icao"])
etiquette = {r.icao: f"{r.iata} – {r.name}" for r in ap.itertuples()}
pts = ap.set_index("icao")

with st.sidebar:
    st.header("Paramètres")
    ac_id = st.selectbox("Avion", list(acs["id"]))
    ligne = acs[acs["id"] == ac_id].iloc[0].to_dict()
    p, manquants = parametres(ligne)
    icaos = sorted(ap["icao"], key=lambda i: etiquette[i])
    dep = st.selectbox("Départ", icaos, format_func=etiquette.get,
                       index=icaos.index("WSSS") if "WSSS" in icaos else 0)
    arr_def = icaos.index("LFPG") if "LFPG" in icaos else (1 if len(icaos) > 1 else 0)
    arr = st.selectbox("Arrivée", icaos, format_func=etiquette.get, index=arr_def)
    objectif = st.radio("Objectif", list(SCENARIOS), horizontal=True)
    max_vols = st.slider("Nombre maximal de vols", 1, 5, 3)
    avec_meteo = st.toggle("Météo réelle (Open-Meteo)", value=True,
                           help="Risque par aéroport : jours de 2025 avec rafales ≥ 60 km/h ou pluie ≥ 20 mm.")
    st.caption(f"Données : {source}")

if manquants:
    st.warning("Valeurs par défaut utilisées pour l'avion : " + ", ".join(manquants))

risque, meteo_ok = {i: 0.0 for i in ap["icao"]}, False
if avec_meteo:
    res = meteo(tuple(zip(ap["icao"], ap["lat"], ap["lon"])))
    valides = {k: v for k, v in res.items() if v is not None}
    if len(valides) >= 0.5 * len(ap):
        risque.update(valides)
        meteo_ok = True
    else:
        st.warning("Météo indisponible pour le moment : le risque météo est ignoré dans le calcul.")

df_ac = routes_avion(rt, ac_id, p)
tab1, tab2, tab3, tab4 = st.tabs(["Trajet optimal", "Comparaison des scénarios", "Graphe de connaissances", "Sources et limites"])

with tab1:
    G = construire(df_ac, p, risque, SCENARIOS[objectif]) if not df_ac.empty else nx.DiGraph()
    trajets = meilleurs(G, dep, arr, max_vols)
    if dep == arr:
        st.info("Choisis deux aéroports différents.")
    elif not trajets:
        st.warning(f"Aucun trajet possible entre ces deux aéroports avec l'{ac_id} en {max_vols} vol(s) maximum. "
                   "Augmente le nombre de vols ou change d'aéroport.")
    else:
        best = trajets[0]
        b = bilan(G, best, p)
        c = st.columns(5)
        c[0].metric("Vols", b["vols"])
        c[1].metric("Distance", f"{b['distance_nm']:,.0f} NM".replace(",", " "), f"{b['distance_nm'] * 1.852:,.0f} km".replace(",", " "), delta_color="off")
        c[2].metric("Carburant", f"{b['fuel']:,.0f} kg".replace(",", " "))
        c[3].metric("CO₂", f"{b['co2']:,.0f} kg".replace(",", " "))
        c[4].metric("Durée", f"{b['duree']:.1f} h")
        st.markdown("**Trajet :** " + " → ".join(f"**{pts.loc[i, 'iata']}**" for i in best))

        sur_chemin = ap[ap["icao"].isin(best)].copy()
        arcs = pd.DataFrame([{"lo1": pts.loc[a, "lon"], "la1": pts.loc[a, "lat"],
                              "lo2": pts.loc[z, "lon"], "la2": pts.loc[z, "lat"]}
                             for a, z in zip(best, best[1:])])
        lon_c, lat_c = ap["lon"].mean(), ap["lat"].mean()
        st.pydeck_chart(pdk.Deck(
            layers=[
                pdk.Layer("ScatterplotLayer", ap, get_position="[lon, lat]", get_radius=45000,
                          get_fill_color=[150, 160, 175], pickable=True),
                pdk.Layer("ArcLayer", arcs, get_source_position="[lo1, la1]", get_target_position="[lo2, la2]",
                          get_width=5, get_source_color=[11, 37, 69], get_target_color=[242, 140, 40]),
                pdk.Layer("ScatterplotLayer", sur_chemin, get_position="[lon, lat]", get_radius=90000,
                          get_fill_color=[242, 140, 40], pickable=True),
                pdk.Layer("TextLayer", sur_chemin, get_position="[lon, lat]", get_text="iata", get_size=18,
                          get_color=[11, 37, 69], get_pixel_offset=[0, -22]),
            ],
            initial_view_state=pdk.ViewState(latitude=lat_c, longitude=lon_c, zoom=1.7),
            tooltip={"text": "{name} ({iata})"}))

        if len(trajets) > 1:
            st.subheader("Autres trajets possibles")
            alt = []
            for t in trajets[1:]:
                x = bilan(G, t, p)
                alt.append({"Trajet": " → ".join(pts.loc[i, "iata"] for i in t), "Vols": x["vols"],
                            "Distance (NM)": round(x["distance_nm"]), "Carburant (kg)": round(x["fuel"]),
                            "CO₂ (kg)": round(x["co2"]), "Durée (h)": round(x["duree"], 1)})
            st.dataframe(pd.DataFrame(alt), hide_index=True, width="stretch")
    st.caption(f"Objectif « {objectif} » : poids carburant {SCENARIOS[objectif][0]}, durée {SCENARIOS[objectif][1]}, "
               f"risque météo {SCENARIOS[objectif][2]}." + ("" if meteo_ok else " (météo non utilisée)"))

with tab2:
    st.subheader(f"Trois objectifs pour {etiquette[dep]} → {etiquette[arr]}")
    lignes = []
    for nom, w in SCENARIOS.items():
        Gs = construire(df_ac, p, risque, w) if not df_ac.empty else nx.DiGraph()
        t = meilleurs(Gs, dep, arr, max_vols, k=1)
        if t:
            x = bilan(Gs, t[0], p)
            lignes.append({"Objectif": nom, "Trajet": " → ".join(pts.loc[i, "iata"] for i in t[0]),
                           "Vols": x["vols"], "Distance (NM)": round(x["distance_nm"]),
                           "Carburant (kg)": round(x["fuel"]), "CO₂ (kg)": round(x["co2"]),
                           "Durée (h)": round(x["duree"], 1), "Risque météo moyen": round(x["risque"], 3)})
    if lignes:
        tab = pd.DataFrame(lignes)
        st.dataframe(tab, hide_index=True, width="stretch")
        g1, g2 = st.columns(2)
        g1.markdown("**Carburant (kg)**")
        g1.bar_chart(tab.set_index("Objectif")["Carburant (kg)"])
        g2.markdown("**Durée (h)**")
        g2.bar_chart(tab.set_index("Objectif")["Durée (h)"])
        if tab["Trajet"].nunique() == 1:
            st.info("Les trois objectifs donnent le même trajet : le réseau offre peu d'alternatives entre ces deux aéroports.")
    else:
        st.warning("Aucun trajet possible pour cette paire d'aéroports.")

with tab3:
    st.subheader("Le graphe de connaissances")
    st.write(f"Réseau étudié : **{len(ap)} aéroports**, **{len(rt)} routes réelles**, dont **{len(df_ac)}** volables par l'{ac_id} "
             f"(distance ≤ {int(MARGE * 100)} % de l'autonomie).")
    schema = RACINE / "assets" / "schema_modele.png"
    if schema.exists():
        st.image(str(schema), caption="Modèle : types de nœuds et de relations (Neo4j)", width="stretch")
    st.markdown("""
| Nœud | Il représente |
|---|---|
| **Aircraft** | le type d'avion étudié |
| **Airport** | un lieu de décollage ou d'atterrissage |
| **Route / Leg** | un trajet complet / un vol entre deux aéroports |
| **WeatherZone** | la météo autour d'un aéroport |
| **Regulation** | une règle à respecter (ex. CORSIA, compensation du CO₂) |
""")
    sortantes = df_ac[df_ac["src"] == dep]
    st.markdown(f"**Routes directes de {etiquette[dep]} pour l'{ac_id} :** {len(sortantes)}")
    if len(sortantes):
        t = sortantes.assign(Arrivée=sortantes["dst"].map(etiquette))[["Arrivée", "distance_nm"]]
        st.dataframe(t.rename(columns={"distance_nm": "Distance (NM)"}).sort_values("Distance (NM)"),
                     hide_index=True, width="stretch")

with tab4:
    st.subheader("Sources")
    st.markdown("""
- **Aéroports et routes** : OpenFlights (routes de 2014), coordonnées et codes IATA/OACI.
- **Pistes** : OurAirports.
- **Avion** : documentation technique Airbus (*Aircraft Characteristics*).
- **Carburant** : modèle OpenAP (estimation en croisière, pas des mesures).
- **CO₂** : 3,16 kg de CO₂ par kg de carburant (valeur standard de l'OACI).
- **Météo** : Open-Meteo, réanalyse ERA5 (année 2025), conditions au sol.
- **Distances** : formule du grand cercle, en milles nautiques (1 NM = 1,852 km).
""")
    st.subheader("Hypothèses et limites")
    st.markdown(f"""
- Une route est retenue si sa distance ne dépasse pas **{int(MARGE * 100)} %** de l'autonomie et si les pistes sont assez longues.
- Chaque vol ajoute **{p['fuel_fixed_kg']:.0f} kg** de carburant (décollage et montée) et **{SOL_H:.0f} h** de temps au sol.
- Le coût d'un vol combine carburant, durée et risque météo avec des **poids choisis** (économique, rapide, confort).
- Le risque météo est calculé **par aéroport** (rafales ≥ 60 km/h, pluie ≥ 20 mm) : il ne décrit ni les turbulences ni les vents en altitude.
- Les routes datent de 2014 et ne représentent pas le trafic actuel.
- L'outil est une démonstration du couplage graphe de connaissances + optimisation, pas un outil opérationnel.
""")
