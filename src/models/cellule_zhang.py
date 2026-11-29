"""Validation de l'indicateur « cellule défaillante » sur le dataset Zhang et al. (2023) (membre 3, Ivan Jr).

Question : l'écart de tension entre la cellule la plus haute et la plus basse (cell_v_max − cell_v_min)
permet-il de reconnaître une batterie réellement défaillante ?

BAIC n'a pas d'étiquette de panne : on ne peut pas y vérifier l'indicateur. Le dataset Zhang (Nature
Communications 2023, CC BY 4.0) en a : 347 véhicules de 3 marques, dont 55 défaillants. On y calcule
le même indicateur et on mesure s'il sépare les véhicules défaillants des véhicules sains.

- Unité d'analyse : le véhicule (l'étiquette est donnée par véhicule, pas par extrait).
- Un extrait Zhang (128 mesures, ≈ 21 min) joue le rôle d'une session de charge BAIC.
- Indicateurs candidats par véhicule : écart moyen, 95e centile et maximum de l'écart max,
  part des extraits au-delà de 60 mV (alerte, option D) et de 100 mV (critique).
- Indicateur validé, fixé à l'avance : la part des extraits au-delà de 60 mV (la règle BAIC).
- Protocole : seuil de cette part choisi (F2) sur les véhicules « train » des marques 1 et 2, évalué
  sur leurs véhicules « test » et, à part, sur la marque 3 (jamais vue, autre constructeur).
- Transposition : les mêmes indicateurs sont calculés pour les 20 véhicules BAIC.
- Suivi : chaque règle évaluée est un run MLflow de l'expérience « cellule_zhang ».

Les deux datasets ne sont jamais fusionnés : Zhang sert uniquement de référence étiquetée.

Utilisation : python -m src.models.cellule_zhang
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix, f1_score, fbeta_score, precision_score, recall_score,
                             roc_auc_score)

from src.config import DATA_DIR, FIGURES_DIR, RANDOM_STATE, SESSIONS_PARQUET

ZHANG_PARQUET = DATA_DIR / "external" / "zhang_extraits.parquet"
SEUIL_ALERTE_MV = 60      # option D : alerte
SEUIL_CRITIQUE_MV = 100   # option D : critique (= ECART_TENSION_MAX de config.py)
BETA = 2                  # F2 : rater une batterie défaillante coûte plus cher qu'une fausse alerte
MARQUES_APPRENTISSAGE = ["brand1", "brand2"]
MARQUE_EXTERNE = "brand3"

INDICATEURS = {
    "ecart_moyen": "moyenne de l'écart de tension moyen des extraits (mV)",
    "ecart_p95": "95e centile de l'écart maximal des extraits (mV)",
    "ecart_max": "écart maximal jamais atteint (mV)",
    "part_sup_60": "part des extraits dont l'écart dépasse 60 mV",
    "part_sup_100": "part des extraits dont l'écart dépasse 100 mV",
}
# Indicateur validé, fixé avant de regarder les résultats : c'est la règle BAIC de l'option D
# (une session est en alerte si son écart dépasse 60 mV) ramenée au véhicule. L'écart moyen,
# meilleur sur les marques 1-2, ne se transpose pas : son niveau normal dépend du constructeur.
INDICATEUR_VALIDE = "part_sup_60"


def charger(chemin=ZHANG_PARQUET):
    """Extraits Zhang avec une clé véhicule unique (les numéros de voiture se répètent entre marques)."""
    extraits = pd.read_parquet(chemin)
    extraits["marque"] = extraits["marque"].astype(str)
    extraits["split"] = extraits["split"].astype(str)
    extraits["label"] = extraits["label"].astype(int)
    extraits["vehicule"] = extraits["marque"] + "_" + extraits["car"].astype(str)
    return extraits


def agreger(df, cle, ecart_moy, ecart_max, colonnes_fixes=()):
    """Indicateurs par véhicule à partir d'un écart moyen et d'un écart max par extrait/session (en mV)."""
    g = df.groupby(cle)
    vehicules = pd.DataFrame({
        "nb_extraits": g.size(),
        "ecart_moyen": g[ecart_moy].mean(),
        "ecart_p95": g[ecart_max].quantile(0.95),
        "ecart_max": g[ecart_max].max(),
        "part_sup_60": g[ecart_max].apply(lambda s: (s > SEUIL_ALERTE_MV).mean()),
        "part_sup_100": g[ecart_max].apply(lambda s: (s > SEUIL_CRITIQUE_MV).mean()),
    })
    for colonne in colonnes_fixes:
        vehicules[colonne] = g[colonne].first()
    return vehicules.reset_index()


def vehicules_zhang(extraits):
    """Une ligne par véhicule Zhang : marque, split, étiquette et indicateurs."""
    return agreger(extraits, "vehicule", "ecart_moy_mV", "ecart_max_mV", ("marque", "car", "split", "label"))


def vehicules_baic(sessions):
    """Mêmes indicateurs pour les véhicules BAIC (les écarts y sont en volts)."""
    sessions = sessions.assign(ecart_moy_mV=1000 * sessions["ecart_v_moyen"],
                               ecart_max_mV=1000 * sessions["ecart_v_max"])
    return agreger(sessions, "vehicle_id", "ecart_moy_mV", "ecart_max_mV")


def groupes(vehicules):
    """Trois groupes de véhicules : apprentissage, test (mêmes marques) et marque externe."""
    connue = vehicules["marque"].isin(MARQUES_APPRENTISSAGE)
    return {"apprentissage": vehicules[connue & vehicules["split"].eq("train")],
            "test": vehicules[connue & vehicules["split"].eq("test")],
            "marque_externe": vehicules[vehicules["marque"].eq(MARQUE_EXTERNE)]}


def auroc_par_marque(vehicules, indicateurs=INDICATEURS):
    """AUROC de chaque indicateur, par marque et toutes marques confondues (0,5 = hasard)."""
    lignes = {}
    for marque, d in [*vehicules.groupby("marque"), ("toutes", vehicules)]:
        lignes[marque] = {i: roc_auc_score(d["label"], d[i]) for i in indicateurs}
    return pd.DataFrame(lignes).T


def auroc_intervalle(y, score, n=2000, seed=RANDOM_STATE):
    """AUROC et intervalle de confiance à 95 % par bootstrap (rééchantillonnage des véhicules)."""
    y, score = np.asarray(y), np.asarray(score)
    rng = np.random.default_rng(seed)
    valeurs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():
            valeurs.append(roc_auc_score(y[idx], score[idx]))
    bas, haut = np.percentile(valeurs, [2.5, 97.5])
    return roc_auc_score(y, score), bas, haut


def seuil_f2(y, score):
    """Seuil de l'indicateur qui maximise le F2 (seuils candidats : valeurs observées)."""
    candidats = np.unique(score)
    f2 = [fbeta_score(y, score >= s, beta=BETA) for s in candidats]
    return float(candidats[int(np.argmax(f2))])


def evaluer_regle(vehicules, indicateur, seuil):
    """Règle « indicateur ≥ seuil → batterie défaillante » évaluée au niveau véhicule."""
    y, pred = vehicules["label"], (vehicules[indicateur] >= seuil).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"indicateur": indicateur, "seuil": seuil, "rappel": recall_score(y, pred, zero_division=0),
            "precision": precision_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "f2": fbeta_score(y, pred, beta=BETA, zero_division=0),
            "taux_fausses_alertes": fp / max(fp + tn, 1),
            "vp": int(tp), "fn": int(fn), "fp": int(fp), "vn": int(tn)}


def valider(vehicules, indicateur=INDICATEUR_VALIDE, verbose=True):
    """Valide l'indicateur fixé à l'avance : seuil choisi (F2) sur l'apprentissage, puis évalué.

    L'indicateur n'est pas choisi parmi les candidats : c'est la règle BAIC de l'option D
    (session > 60 mV) agrégée par véhicule. L'écart moyen sert de comparaison.

    Renvoie (choix, resultats) :
    - choix     : {"indicateur", "seuil", "auroc_apprentissage"}
    - resultats : une ligne par (groupe, règle) avec rappel, précision, F2, fausses alertes…
    """
    g = groupes(vehicules)
    appr = g["apprentissage"]
    seuils = {i: seuil_f2(appr["label"], appr[i].to_numpy()) for i in (indicateur, "ecart_moyen")}
    if verbose:
        aurocs = {i: roc_auc_score(appr["label"], appr[i]) for i in INDICATEURS}
        print("AUROC sur l'apprentissage : " + ", ".join(f"{i} {a:.3f}" for i, a in aurocs.items()))
        print(f"→ indicateur validé : {indicateur}, seuil F2 = {seuils[indicateur]:.3f}")

    regles = {"validée (part > 60 mV)": (indicateur, seuils[indicateur]),
              "comparaison : écart moyen": ("ecart_moyen", seuils["ecart_moyen"]),
              "écart max > 60 mV une fois": ("ecart_max", SEUIL_ALERTE_MV + 1e-9),
              "écart max > 100 mV une fois": ("ecart_max", SEUIL_CRITIQUE_MV + 1e-9)}
    lignes = []
    for groupe, d in g.items():
        for nom, (ind, s) in regles.items():
            lignes.append({"groupe": groupe, "regle": nom, **evaluer_regle(d, ind, s)})
    choix = {"indicateur": indicateur, "seuil": seuils[indicateur],
             "auroc_apprentissage": roc_auc_score(appr["label"], appr[indicateur])}
    return choix, pd.DataFrame(lignes)


def journaliser(choix, resultats, baic=None, figures=()):
    """Enregistre la validation dans MLflow (expérience « cellule_zhang »), si mlflow est installé.

    Pas de modèle à inscrire : le résultat est une règle (indicateur + seuil). Un run par règle,
    avec ses métriques sur chaque groupe ; le run de la règle validée porte aussi la position BAIC.
    """
    try:
        from src.mlops import log_run
    except ImportError:
        return {}
    run_ids = {}
    for regle, d in resultats.groupby("regle", sort=False):
        metriques = {f"{m}_{g}": float(v) for g, ligne in d.set_index("groupe").iterrows()
                     for m, v in ligne.items() if m not in ("regle", "indicateur", "seuil")}
        validee = regle.startswith("validée")
        if validee:
            metriques["auroc_apprentissage"] = choix["auroc_apprentissage"]
            if baic is not None:
                metriques["baic_vehicules_signales"] = int(baic["ressemble_defaillant"].sum())
                metriques["baic_part_sup_60_max"] = float(baic[choix["indicateur"]].max())
        nom_run = "regle_validee" if validee else "comparaison_" + d["indicateur"].iloc[0]
        if regle.startswith("écart max"):
            nom_run = f"ecart_max_sup_{int(round(d['seuil'].iloc[0]))}"
        run_ids[regle] = log_run(
            experience="cellule_zhang", nom_run=nom_run,
            params={"regle": regle, "indicateur": d["indicateur"].iloc[0], "seuil": float(d["seuil"].iloc[0]),
                    "beta": BETA, "marques_apprentissage": MARQUES_APPRENTISSAGE,
                    "marque_externe": MARQUE_EXTERNE},
            metriques=metriques, artefacts=[str(f) for f in figures if f.exists()] if validee else None,
            tags={"membre": "Ivan Jr", "anomalie": "cellule", "dataset": "Zhang et al. 2023"})
    return run_ids


def positionner_baic(baic, choix):
    """Applique la règle retenue sur Zhang aux 20 véhicules BAIC."""
    baic = baic.copy()
    baic["ressemble_defaillant"] = baic[choix["indicateur"]] >= choix["seuil"]
    return baic.sort_values(choix["indicateur"], ascending=False)


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    zhang = vehicules_zhang(charger())
    print(f"Zhang : {len(zhang)} véhicules, {int(zhang.label.sum())} défaillants\n")
    print("=== AUROC par marque ===")
    print(auroc_par_marque(zhang).round(3).to_string(), "\n")

    choix, resultats = valider(zhang)
    print("\n=== Règles évaluées ===")
    print(resultats.round(3).to_string(index=False))

    baic = positionner_baic(vehicules_baic(pd.read_parquet(SESSIONS_PARQUET)), choix)
    print("\n=== Véhicules BAIC (règle retenue sur Zhang) ===")
    print(baic.round(3).head(8).to_string(index=False))

    run_ids = journaliser(choix, resultats, baic, sorted(FIGURES_DIR.glob("zhang_*.png")))
    if run_ids:
        print(f"\n{len(run_ids)} runs enregistrés dans MLflow (expérience « cellule_zhang »)")
