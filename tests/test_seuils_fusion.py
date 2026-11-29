"""Tests automatiques (lancés par GitHub Actions, étape 9) : python -m pytest"""
import pandas as pd

from src.cleaning import nettoyer
from src.models.fusion import fusionner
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


def test_fusion_niveaux():
    s = pd.DataFrame({"vote_seuils": [0, 1, 1], "vote_regression": [0, 1, 1],
                      "vote_alerte_precoce": [0, 0, 1], "vote_isolation_forest": [1, 0, 0]})
    assert fusionner(s)["niveau_alerte"].tolist() == ["normal", "à surveiller", "critique"]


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
