"""Tests de la couche données du dashboard (sans lancer Streamlit)."""
import pandas as pd

from dashboard.donnees import (SEUIL_ZHANG, evolution_mensuelle, filtrer, indicateurs,
                               part_sup_60, raisons)


def _resultats():
    return pd.DataFrame({
        "vehicle_id": [1, 1, 2, 2],
        "session_id": [0, 1, 2, 3],
        "debut": pd.to_datetime(["2021-01-10", "2021-02-10", "2021-02-15", "2021-03-01"]),
        "niveau_alerte": ["normal", "critique", "à surveiller", "critique"],
        "vote_seuils_cellule": [0, 1, 0, 0],
    })


def test_filtrer_vehicule_et_periode():
    df = _resultats()
    assert filtrer(df, vehicules=[1])["session_id"].tolist() == [0, 1]
    # la date de fin est incluse (jusqu'à 23:59 le 15/02)
    assert filtrer(df, debut="2021-02-01", fin="2021-02-15")["session_id"].tolist() == [1, 2]


def test_filtrer_sans_filtre_rend_tout():
    assert len(filtrer(_resultats())) == 4


def test_indicateurs():
    k = indicateurs(_resultats())
    assert (k["sessions"], k["critique"], k["surveiller"]) == (4, 2, 1)
    # véhicule 1 : 1 session > 60 mV sur 2 = 50 % >= 8,4 % ; véhicule 2 : 0 %
    assert k["vehicules_defaillants"] == 1


def test_part_sup_60_et_seuil_zhang():
    p = part_sup_60(_resultats())
    assert p.loc[1] == 0.5 and p.loc[2] == 0.0
    assert SEUIL_ZHANG == 0.084


def test_evolution_mensuelle_toutes_colonnes():
    evo = evolution_mensuelle(_resultats())
    assert list(evo.columns) == ["normal", "à surveiller", "critique"]
    assert evo.to_numpy().sum() == 4


def test_raisons_session_normale_vide():
    ligne = pd.Series({"raison_seuils": "", "vote_regression_surchauffe": 0,
                       "vote_regression_cellule": 0, "vote_alerte_precoce_surchauffe": 0,
                       "vote_isolation_forest": 0})
    assert raisons(ligne) == []


def test_raisons_cite_chaque_approche():
    ligne = pd.Series({"raison_seuils": "écart 87 mV > 60", "vote_regression_surchauffe": 0,
                       "vote_regression_cellule": 1, "residu_ecart_v_max": 0.028,
                       "vote_alerte_precoce_surchauffe": 0,
                       "vote_isolation_forest": 1, "raison_isolation_forest": "cellule"})
    r = raisons(ligne)
    assert len(r) == 3 and r[1] == "Régression : écart +28 mV au-dessus du prévu"