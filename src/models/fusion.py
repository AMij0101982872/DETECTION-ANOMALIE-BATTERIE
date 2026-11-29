"""Fusion par vote (option D) : surchauffe = 4 votes, cellule = 3 votes.

Surchauffe : seuils, régression (M1), alerte précoce (M2), Isolation Forest (M3)
Cellule    : seuils, régression (M1), Isolation Forest (M3)
Lancer : python -m src.models.fusion   (après les 4 scripts de votes)
"""
import pandas as pd

from src.config import (NIVEAUX_ALERTE, NIVEAUX_ALERTE_CELLULE, PROCESSED_DIR,
                        RESULTATS_PARQUET)

FICHIERS_VOTES = ["votes_seuils", "votes_regression",
                  "votes_alerte_precoce", "votes_isolation_forest"]

# Le modèle 3 donne UN vote : on l'attribue à l'anomalie indiquée par sa raison.
RAISONS_IF = {"température": "surchauffe", "montée rapide": "surchauffe",
              "cellule": "cellule"}

VOTES_SURCHAUFFE = ["vote_seuils_surchauffe", "vote_regression_surchauffe",
                    "vote_alerte_precoce_surchauffe", "vote_if_surchauffe"]
VOTES_CELLULE = ["vote_seuils_cellule", "vote_regression_cellule", "vote_if_cellule"]

ORDRE = ["normal", "à surveiller", "critique"]


def charger_votes(dossier=PROCESSED_DIR):
    """Joint les 4 fichiers de votes sur session_id (une ligne par session)."""
    votes = None
    for nom in FICHIERS_VOTES:
        chemin = dossier / f"{nom}.parquet"
        if not chemin.exists():
            raise FileNotFoundError(f"{chemin} manquant : lancer python -m src.models.{nom[6:]}")
        df = pd.read_parquet(chemin)
        if votes is None:
            votes = df
        else:
            votes = votes.merge(df.drop(columns="vehicle_id"), on="session_id",
                                how="inner", validate="one_to_one")
    return votes


def _repartir_isolation_forest(votes):
    cible = votes["raison_isolation_forest"].map(RAISONS_IF)
    vote = votes["vote_isolation_forest"] == 1
    votes["vote_if_surchauffe"] = (vote & (cible == "surchauffe")).astype(int)
    votes["vote_if_cellule"] = (vote & (cible == "cellule")).astype(int)
    return votes


def _pire(a, b):
    rang = {n: i for i, n in enumerate(ORDRE)}
    return pd.concat([a.map(rang), b.map(rang)], axis=1).max(axis=1).map(dict(enumerate(ORDRE)))


def fusionner(votes):
    """Ajoute nb de votes, niveau par anomalie et niveau global."""
    v = _repartir_isolation_forest(votes.copy())
    v["nb_votes_surchauffe"] = v[VOTES_SURCHAUFFE].sum(axis=1).astype(int)
    v["nb_votes_cellule"] = v[VOTES_CELLULE].sum(axis=1).astype(int)

    v["niveau_surchauffe"] = v["nb_votes_surchauffe"].map(NIVEAUX_ALERTE)
    v["niveau_cellule"] = v["nb_votes_cellule"].map(NIVEAUX_ALERTE_CELLULE)

    # Garde-fou : un dépassement critique des seuils impose le niveau critique.
    v.loc[v["critique_seuils_surchauffe"] == 1, "niveau_surchauffe"] = "critique"
    v.loc[v["critique_seuils_cellule"] == 1, "niveau_cellule"] = "critique"

    v["niveau_alerte"] = _pire(v["niveau_surchauffe"], v["niveau_cellule"])
    return v


def score_vehicules(resultats):
    """Par véhicule : part des sessions critiques / à surveiller (en %)."""
    t = pd.crosstab(resultats["vehicle_id"], resultats["niveau_alerte"], normalize="index") * 100
    t = t.reindex(columns=ORDRE, fill_value=0).round(1)
    t.columns = ["pct_normal", "pct_surveiller", "pct_critique"]
    return t.sort_values(["pct_critique", "pct_surveiller"], ascending=False)


if __name__ == "__main__":
    resultats = fusionner(charger_votes())
    resultats.to_parquet(RESULTATS_PARQUET, index=False)
    print(f"{len(resultats):,} sessions | résultats : {RESULTATS_PARQUET}\n")
    for col in ["nb_votes_surchauffe", "nb_votes_cellule"]:
        print(col, resultats[col].value_counts().sort_index().to_dict())
    print("\nNiveau global :", resultats["niveau_alerte"].value_counts().reindex(ORDRE).to_dict())
    print("\n=== Classement des véhicules (top 6) ===")
    print(score_vehicules(resultats).head(6).to_string())