import numpy as np
import pandas as pd
import pytest

from src.models.cellule_zhang import (agreger, evaluer_regle, groupes, positionner_baic, valider,
                                      vehicules_baic, vehicules_zhang)


def _extraits(seed=0):
    """Extraits synthétiques : les véhicules défaillants dépassent souvent 60 mV, les sains jamais."""
    rng = np.random.default_rng(seed)
    lignes = []
    for marque, splits in [("brand1", ["train", "test"]), ("brand2", ["train", "test"]), ("brand3", ["data"])]:
        for car in range(40):
            label = int(car % 5 == 0)
            split = splits[car % len(splits)]
            for _ in range(50):
                pic = rng.random() < 0.3 if label else False
                ecart_max = rng.uniform(70, 120) if pic else rng.uniform(15, 45)
                lignes.append({"marque": marque, "split": split, "car": car, "label": label,
                               "ecart_moy_mV": ecart_max * 0.8, "ecart_max_mV": ecart_max})
    df = pd.DataFrame(lignes)
    df["vehicule"] = df["marque"] + "_" + df["car"].astype(str)
    return df


def test_une_ligne_par_vehicule_et_cle_unique_entre_marques():
    v = vehicules_zhang(_extraits())
    assert len(v) == 120                                  # même numéro de voiture dans 3 marques
    assert v[["marque", "car"]].duplicated().sum() == 0
    assert v["part_sup_60"].between(0, 1).all()


def test_groupes_disjoints():
    g = groupes(vehicules_zhang(_extraits()))
    assert set(g["apprentissage"]["split"]) == {"train"} and set(g["test"]["split"]) == {"test"}
    assert set(g["marque_externe"]["marque"]) == {"brand3"}
    assert sum(len(d) for d in g.values()) == 120


def test_evaluer_regle_comptes():
    v = pd.DataFrame({"label": [1, 1, 0, 0], "x": [0.9, 0.1, 0.8, 0.0]})
    r = evaluer_regle(v, "x", 0.5)
    assert (r["vp"], r["fn"], r["fp"], r["vn"]) == (1, 1, 1, 1)
    assert r["rappel"] == 0.5 and r["taux_fausses_alertes"] == 0.5


def test_validation_detecte_les_defaillants_et_transpose_sur_baic():
    choix, resultats = valider(vehicules_zhang(_extraits()), verbose=False)
    assert choix["indicateur"] == "part_sup_60"
    validee = resultats[resultats.regle.str.startswith("validée")].set_index("groupe")
    assert validee.loc["test", "rappel"] >= 0.8 and validee.loc["test", "fp"] == 0

    # BAIC : écarts en volts ; le véhicule 2 dépasse 60 mV sur 30 % de ses sessions
    sessions = pd.DataFrame({"vehicle_id": [1] * 10 + [2] * 10,
                             "ecart_v_moyen": 0.03, "ecart_v_max": [0.04] * 10 + [0.08] * 3 + [0.04] * 7})
    baic = positionner_baic(vehicules_baic(sessions), choix).set_index("vehicle_id")
    assert baic.loc[2, "ressemble_defaillant"] and not baic.loc[1, "ressemble_defaillant"]
    assert abs(baic.loc[2, "part_sup_60"] - 0.3) < 1e-9


def test_journalisation_mlflow(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    from src import mlops
    from src.models.cellule_zhang import journaliser
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.setattr(mlops, "ARTIFACTS_DIR", tmp_path / "mlartifacts")

    choix, resultats = valider(vehicules_zhang(_extraits()), verbose=False)
    run_ids = journaliser(choix, resultats)
    assert len(run_ids) == 4
    runs = mlflow.search_runs(experiment_names=["cellule_zhang"])
    assert set(runs["tags.mlflow.runName"]) == {"regle_validee", "comparaison_ecart_moyen",
                                                 "ecart_max_sup_60", "ecart_max_sup_100"}
    validee = runs[runs["tags.mlflow.runName"] == "regle_validee"].iloc[0]
    assert validee["params.indicateur"] == "part_sup_60"
    assert validee["metrics.rappel_test"] >= 0.8
