"""Calcule le meilleur trajet pour plusieurs destinations et trois objectifs, météo réelle comprise."""
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
import networkx as nx
import pandas as pd
import requests

AVION = "A320"
DEPART = "WSSS"
DESTINATIONS = ["VTBS", "VHHH", "VIDP", "OMDB", "OTHH", "LTFM", "LFPG", "EGLL"]   # adapte à tes aéroports
MAX_VOLS = 3
MARGE, SOL_H = 0.9, 1.0
SCENARIOS = {"Économique": (0.7, 0.2, 0.1), "Rapide": (0.1, 0.8, 0.1), "Confort": (0.1, 0.2, 0.7)}

D = Path("data")
ap, rt, acs = (pd.read_csv(D / f) for f in ("airports.csv", "routes.csv", "aircraft.csv"))
p = acs[acs["id"] == AVION].iloc[0].to_dict()
iata = dict(zip(ap["icao"], ap["iata"].fillna(ap["icao"])))


def meteo_un(pt):
    icao, lat, lon = pt
    try:
        r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=30, params=dict(
            latitude=lat, longitude=lon, start_date="2025-01-01", end_date="2025-12-31",
            daily="wind_gusts_10m_max,precipitation_sum", timezone="UTC"))
        r.raise_for_status()
        d = r.json()["daily"]
        g = [x for x in d["wind_gusts_10m_max"] if x is not None]
        q = [x for x in d["precipitation_sum"] if x is not None]
        return icao, 0.5 * sum(x >= 60 for x in g) / len(g) + 0.5 * sum(x >= 20 for x in q) / len(q)
    except Exception as e:
        print("météo indisponible pour", icao, e)
        return icao, None


with ThreadPoolExecutor(8) as ex:
    res = dict(ex.map(meteo_un, zip(ap["icao"], ap["lat"], ap["lon"])))
risque = {k: v for k, v in res.items() if v is not None}
print(f"Météo réelle obtenue pour {len(risque)}/{len(ap)} aéroports")
if len(risque) < 0.5 * len(ap):
    print("ATTENTION : météo insuffisante, risque ignoré dans ce calcul.")
    risque = {}
pd.DataFrame({"icao": list(risque), "risque_meteo": list(risque.values())}).to_csv("risque_meteo.csv", index=False)

df = rt[rt["aircraft"].astype(str).str.contains(AVION)].copy()
df = df[df["distance_nm"] <= MARGE * p["range_nm"]]
df["fuel"] = df["distance_nm"] * p["fuel_kg_per_nm"] + p["fuel_fixed_kg"]
df["time"] = df["distance_nm"] / p["cruise_kt"] + SOL_H
df["risk"] = (df["src"].map(risque).fillna(0) + df["dst"].map(risque).fillna(0)) / 2
mf, mt, mr = df["fuel"].max(), df["time"].max(), (df["risk"].max() or 1)

lignes = []
for nom, w in SCENARIOS.items():
    df["w"] = w[0] * df["fuel"] / mf + w[1] * df["time"] / mt + w[2] * df["risk"] / mr
    G = nx.DiGraph()
    for r in df.itertuples():
        G.add_edge(r.src, r.dst, w=r.w, fuel=r.fuel, time=r.time, risk=r.risk, d=r.distance_nm)
    for dest in DESTINATIONS:
        if dest not in G or DEPART not in G:
            continue
        try:
            chemins = [c for c in islice(nx.shortest_simple_paths(G, DEPART, dest, weight="w"), 500)
                       if len(c) - 1 <= MAX_VOLS][:1]
        except nx.NetworkXNoPath:
            chemins = []
        if not chemins:
            lignes.append({"Objectif": nom, "Destination": iata.get(dest, dest), "Trajet": "aucun trajet"})
            continue
        c = chemins[0]
        legs = list(zip(c, c[1:]))
        fuel = sum(G[a][b]["fuel"] for a, b in legs)
        lignes.append({"Objectif": nom, "Destination": iata.get(dest, dest),
                       "Trajet": " > ".join(iata.get(i, i) for i in c), "Vols": len(legs),
                       "Distance_NM": round(sum(G[a][b]["d"] for a, b in legs)),
                       "Carburant_kg": round(fuel), "CO2_kg": round(fuel * p["co2_factor"]),
                       "Duree_h": round(sum(G[a][b]["time"] for a, b in legs), 1),
                       "Risque_meteo_moyen": round(sum(G[a][b]["risk"] for a, b in legs) / len(legs), 3)})
out = pd.DataFrame(lignes)
out.to_csv("resultats_scenarios.csv", index=False)
print(out.to_string(index=False))
print("\nFichier créé : resultats_scenarios.csv")
