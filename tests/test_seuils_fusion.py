"""Tests automatiques (lancés par GitHub Actions, étape 9) : python -m pytest"""
import pandas as pd

from src.cleaning import nettoyer
import pytest

from src.models.fusion import charger_votes, fusionner, score_vehicules
from src.models.seuils import detecter_mesures
from src.models.seuils import detecter_mesures, vote_sessions


def _df(temps, ecart=0.02):
    n = len(temps)
    return pd.DataFrame({
        "vehicle_id": [1] * n,
        "time": pd.date_range("2020-01-01", periods=n, freq="8s"),
        "current": [-50.0] * n,
        "cell_v_max": [3.9 + ecart] * n,
        "cell_v_min": [3.9] * n,
        "temp_max": temps,
        "temp_min": [t - 2 for t in temps],
    })


def test_surchauffe_confirmee_apres_3_mesures():
    df = detecter_mesures(_df([40, 46, 46, 46]))
    assert df["surchauffe_confirmee"].tolist() == [False, False, False, True]


def test_pic_isole_non_confirme():
    df = detecter_mesures(_df([40, 46, 40, 40]))
    assert not df["surchauffe_confirmee"].any()


def test_cellule_defaillante():
    df = detecter_mesures(_df([30, 30], ecart=0.15))
    assert df["cellule_defaillante"].all()


def test_nettoyage_retire_erreurs_capteur():
    df = _df([30, 30, 30])
    df.loc[1, "cell_v_min"] = 0.0
    assert len(nettoyer(df)) == 2


def _sessions(temps, ecarts_v):
    n = len(temps)
    return pd.DataFrame({"vehicle_id": [1] * n, "session_id": range(n),
                         "temp_max": temps, "ecart_v_max": ecarts_v})


def test_vote_surchauffe_frontieres():
    v = vote_sessions(_sessions([45, 46, 48], [0.03] * 3))
    assert v["vote_seuils_surchauffe"].tolist() == [0, 1, 1]
    assert v["critique_seuils_surchauffe"].tolist() == [0, 0, 1]


def test_vote_cellule_60mV_exact_ne_vote_pas():
    # 3.962 - 3.902 vaut 0.06000000000000005 en flottant : doit rester « pas au-delà »
    v = vote_sessions(_sessions([30, 30, 30], [3.962 - 3.902, 0.061, 0.101]))
    assert v["vote_seuils_cellule"].tolist() == [0, 1, 1]
    assert v["critique_seuils_cellule"].tolist() == [0, 0, 1]


def test_label_surchauffe_egal_vote():
    v = vote_sessions(_sessions([40, 47], [0.03, 0.03]))
    assert (v["label_surchauffe"] == v["vote_seuils_surchauffe"]).all()


def test_contrat_une_ligne_par_session():
    s = _sessions([40, 47, 30], [0.03, 0.07, 0.02])
    v = vote_sessions(s)
    assert len(v) == len(s) and v["session_id"].is_unique
    assert {"vehicle_id", "session_id", "vote_seuils_surchauffe",
            "vote_seuils_cellule"} <= set(v.columns)


def _votes(**cols):
    n = len(next(iter(cols.values())))
    base = {"vehicle_id": [1] * n, "session_id": list(range(n)),
            "vote_seuils_surchauffe": [0] * n, "critique_seuils_surchauffe": [0] * n,
            "vote_seuils_cellule": [0] * n, "critique_seuils_cellule": [0] * n,
            "vote_regression_surchauffe": [0] * n, "vote_regression_cellule": [0] * n,
            "vote_alerte_precoce_surchauffe": [0] * n,
            "vote_isolation_forest": [0] * n, "raison_isolation_forest": [None] * n}
    base.update(cols)
    return pd.DataFrame(base)


def test_fusion_niveaux_surchauffe():
    r = fusionner(_votes(vote_seuils_surchauffe=[0, 1, 1, 1],
                         vote_regression_surchauffe=[0, 0, 1, 1],
                         vote_alerte_precoce_surchauffe=[0, 0, 0, 1]))
    assert r["nb_votes_surchauffe"].tolist() == [0, 1, 2, 3]
    assert r["niveau_alerte"].tolist() == ["normal", "normal", "à surveiller", "critique"]


def test_fusion_niveaux_cellule_sur_3_votes():
    r = fusionner(_votes(vote_seuils_cellule=[1, 1, 1],
                         vote_regression_cellule=[0, 1, 1],
                         vote_isolation_forest=[0, 0, 1],
                         raison_isolation_forest=[None, None, "cellule"]))
    assert r["niveau_cellule"].tolist() == ["normal", "à surveiller", "critique"]


def test_isolation_forest_reparti_selon_sa_raison():
    r = fusionner(_votes(vote_isolation_forest=[1, 1, 1],
                         raison_isolation_forest=["cellule", "température", "montée rapide"]))
    assert r["vote_if_cellule"].tolist() == [1, 0, 0]
    assert r["vote_if_surchauffe"].tolist() == [0, 1, 1]


def test_critique_seuils_impose_critique():
    r = fusionner(_votes(vote_seuils_surchauffe=[1], critique_seuils_surchauffe=[1]))
    assert r["nb_votes_surchauffe"].item() == 1
    assert r["niveau_alerte"].item() == "critique"


def test_niveau_global_est_le_pire_des_deux():
    r = fusionner(_votes(vote_seuils_cellule=[1], vote_regression_cellule=[1]))
    assert r["niveau_surchauffe"].item() == "normal"
    assert r["niveau_alerte"].item() == "à surveiller"


def test_score_vehicules_trie_par_part_critique():
    r = fusionner(_votes(vehicle_id=[1, 1, 2, 2],
                         vote_seuils_surchauffe=[1, 1, 0, 0],
                         critique_seuils_surchauffe=[1, 0, 0, 0]))
    s = score_vehicules(r)
    assert s.index[0] == 1 and s.loc[1, "pct_critique"] == 50.0


def test_charger_votes_fichier_manquant(tmp_path):
    with pytest.raises(FileNotFoundError):
        charger_votes(tmp_path)