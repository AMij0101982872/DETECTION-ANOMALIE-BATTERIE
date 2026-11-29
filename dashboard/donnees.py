"""Couche données du dashboard : fonctions pures, testables sans Streamlit."""
import pandas as pd

from src.config import (CLEAN_PARQUET, ECART_TENSION_ALERTE, RESULTATS_PARQUET,
                        SESSIONS_PARQUET, TEMP_ALERTE)
from src.models.fusion import ORDRE, score_vehicules

PASTILLES = {"normal": "🟢", "à surveiller": "🟠", "critique": "🔴"}
SEUIL_ZHANG = 0.084   # part des sessions > 60 mV : seuil F2 validé sur les vraies pannes (cellule_zhang.valider)
SEUILS = {"temp": TEMP_ALERTE, "ecart_mv": round(ECART_TENSION_ALERTE * 1000)}


def charger_resultats(resultats=RESULTATS_PARQUET, sessions=SESSIONS_PARQUET):
    """Résultats de la fusion + contexte des sessions (dates, durée, courant...)."""
    res = pd.read_parquet(resultats)
    ses = pd.read_parquet(sessions)
    contexte = ses[["session_id"] + [c for c in ses.columns if c not in res.columns]]
    return res.merge(contexte, on="session_id", how="left", validate="one_to_one")


def filtrer(df, vehicules=None, debut=None, fin=None, niveaux=None):
    """Filtre par véhicules, période [debut, fin] (dates) et niveaux d'alerte."""
    masque = pd.Series(True, index=df.index)
    if vehicules:
        masque &= df["vehicle_id"].isin(vehicules)
    if debut is not None:
        masque &= df["debut"] >= pd.Timestamp(debut)
    if fin is not None:
        masque &= df["debut"] < pd.Timestamp(fin) + pd.Timedelta(days=1)
    if niveaux:
        masque &= df["niveau_alerte"].isin(niveaux)
    return df[masque]


def part_sup_60(df):
    """Par véhicule : part des sessions dont l'écart dépasse 60 mV (indicateur validé sur Zhang)."""
    return df.groupby("vehicle_id")["vote_seuils_cellule"].mean().rename("part_sup_60")


def indicateurs(df):
    """Chiffres clés affichés en haut des pages."""
    n = df["niveau_alerte"].value_counts().reindex(ORDRE, fill_value=0)
    return {"sessions": len(df), "critique": int(n["critique"]),
            "surveiller": int(n["à surveiller"]),
            "vehicules_defaillants": int((part_sup_60(df) >= SEUIL_ZHANG).sum())}


def evolution_mensuelle(df):
    """Nombre de sessions par mois et par niveau (pour le graphique d'historique)."""
    mois = df["debut"].dt.to_period("M").dt.to_timestamp()
    return pd.crosstab(mois, df["niveau_alerte"]).reindex(columns=ORDRE, fill_value=0)


def raisons(ligne):
    """Explication lisible d'une session : quelles approches ont voté et pourquoi."""
    r = []
    if ligne.get("raison_seuils"):
        r.append(f"Seuils : {ligne['raison_seuils']}")
    if ligne.get("vote_regression_surchauffe") == 1:
        r.append(f"Régression : {ligne['residu_temp_max']:+.1f} °C au-dessus du prévu")
    if ligne.get("vote_regression_cellule") == 1:
        r.append(f"Régression : écart {ligne['residu_ecart_v_max'] * 1000:+.0f} mV au-dessus du prévu")
    if ligne.get("vote_alerte_precoce_surchauffe") == 1:
        r.append(f"Alerte précoce : {ligne['raison_alerte_precoce']}")
    if ligne.get("vote_isolation_forest") == 1:
        r.append(f"Isolation Forest : session atypique ({ligne['raison_isolation_forest']})")
    return r


def mesures_session(vehicle_id, debut, fin, chemin=CLEAN_PARQUET):
    """Mesures brutes (8 s) d'une session : lecture filtrée, sans charger les 16 M de lignes."""
    df = pd.read_parquet(chemin, filters=[("vehicle_id", "==", int(vehicle_id)),
                                          ("time", ">=", pd.Timestamp(debut)),
                                          ("time", "<=", pd.Timestamp(fin))])
    df["ecart_mv"] = ((df["cell_v_max"] - df["cell_v_min"]) * 1000).round()
    return df.sort_values("time")