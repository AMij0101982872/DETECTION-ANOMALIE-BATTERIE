"""Approche 0 — Seuils (sans apprentissage) : « ça dépasse maintenant ».

Sert aussi à fabriquer les étiquettes du modèle 2 (rapport §3.4).
"""
import pandas as pd

from src.config import (ECART_TENSION_ALERTE, ECART_TENSION_MAX,
                        FENETRE_CONFIRMATION, PROCESSED_DIR,
                        SESSIONS_PARQUET, TEMP_ALERTE, TEMP_CRITIQUE)

VOTES_PARQUET = PROCESSED_DIR / "votes_seuils.parquet"


def _confirme(df, col):
    """Anomalie confirmée = N mesures consécutives (écarte les pics de bruit)."""
    n = FENETRE_CONFIRMATION
    return (df.groupby("vehicle_id")[col]
              .transform(lambda s: s.astype(int).rolling(n).sum() == n))


def detecter_mesures(df):
    """Indicateurs au niveau de chaque mesure (8 s)."""
    df = df.copy()
    df["ecart_tension"] = df["cell_v_max"] - df["cell_v_min"]
    df["surchauffe_alerte"] = df["temp_max"] > TEMP_ALERTE
    df["surchauffe_critique"] = df["temp_max"] >= TEMP_CRITIQUE
    df["cellule_defaillante"] = df["ecart_tension"] > ECART_TENSION_MAX
    df["surchauffe_confirmee"] = _confirme(df, "surchauffe_alerte")
    df["cellule_confirmee"] = _confirme(df, "cellule_defaillante")
    return df


def resume_par_vehicule(df):
    return df.groupby("vehicle_id").agg(
        mesures=("time", "size"),
        temp_max=("temp_max", "max"),
        surchauffe_45=("surchauffe_alerte", "sum"),
        surchauffe_48=("surchauffe_critique", "sum"),
        surchauffe_conf=("surchauffe_confirmee", "sum"),
        ecart_v_max=("ecart_tension", "max"),
        ecart_v_moyen=("ecart_tension", "mean"),
        cellule_0_1V=("cellule_defaillante", "sum"),
        cellule_conf=("cellule_confirmee", "sum"),
    )

def _en_mv(volts):
    """Volts -> millivolts entiers (le BMS mesure au mV : évite le piège 0.06000000000000005)."""
    return (volts * 1000).round().astype(int)

def vote_sessions(sessions):
    """Vote 0/1 des seuils, par session et par anomalie (option D).

    Surchauffe : alerte si temp_max > 45 °C, critique si >= 48 °C.
    Cellule    : alerte si écart max > 60 mV, critique si > 100 mV.
    label_surchauffe = étiquette du modèle 2 (même définition que l'alerte).
    """
    ecart_mv = _en_mv(sessions["ecart_v_max"])
    seuil_alerte_mv = round(ECART_TENSION_ALERTE * 1000)
    seuil_critique_mv = round(ECART_TENSION_MAX * 1000)

    votes = sessions[["vehicle_id", "session_id"]].copy()
    votes["vote_seuils_surchauffe"] = (sessions["temp_max"] > TEMP_ALERTE).astype(int)
    votes["critique_seuils_surchauffe"] = (sessions["temp_max"] >= TEMP_CRITIQUE).astype(int)
    votes["vote_seuils_cellule"] = (ecart_mv > seuil_alerte_mv).astype(int)
    votes["critique_seuils_cellule"] = (ecart_mv > seuil_critique_mv).astype(int)
    votes["label_surchauffe"] = votes["vote_seuils_surchauffe"]
    votes["ecart_v_max_mv"] = ecart_mv

    raisons = []
    for temp, mv, v_s, v_c in zip(sessions["temp_max"], ecart_mv,
                                  votes["vote_seuils_surchauffe"], votes["vote_seuils_cellule"]):
        r = []
        if v_s:
            r.append(f"temp {temp:.0f} °C > {TEMP_ALERTE}")
        if v_c:
            r.append(f"écart {mv} mV > {seuil_alerte_mv}")
        raisons.append(" ; ".join(r))
    votes["raison_seuils"] = raisons
    return votes


if __name__ == "__main__":
    sessions = pd.read_parquet(SESSIONS_PARQUET)
    votes = vote_sessions(sessions)
    votes.to_parquet(VOTES_PARQUET, index=False)
    print(f"{len(votes):,} sessions | votes enregistrés : {VOTES_PARQUET}")
    for col in ["vote_seuils_surchauffe", "critique_seuils_surchauffe",
                "vote_seuils_cellule", "critique_seuils_cellule"]:
        print(f"  {col:<28} {votes[col].sum():>5} sessions ({votes[col].mean():.2%})")
    print("\nSessions cellule > 60 mV par véhicule :")
    print(votes.loc[votes["vote_seuils_cellule"] == 1, "vehicle_id"].value_counts().to_string())
