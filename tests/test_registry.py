"""Tests de l'inscription au Model Registry (MLflow dans un dossier temporaire)."""
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from src import mlops, registry


@pytest.fixture
def mlflow_temporaire(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.setattr(mlops, "ARTIFACTS_DIR", tmp_path / "mlartifacts")


def test_inscription_avec_seuil_et_rechargement(mlflow_temporaire):
    X = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
    modele = LinearRegression().fit(X, [0.0, 1.0, 2.0, 3.0])
    mlops.log_run("regression", "xgboost_temp_max", params={"features": ["x"]},
                  metriques={"seuil_residu": 1.5}, modele=modele, exemple_entree=X,
                  tags={"membre": "Ivan Jr"})

    versions = registry.inscrire_modeles_finaux(
        {"xgboost_temp_max": registry.MODELES_FINAUX["xgboost_temp_max"]})

    assert versions == {"xgboost_temp_max": 1}
    assert registry.seuil_vote("xgboost_temp_max") == 1.5
    recharge = mlops.charger_modele("xgboost_temp_max")
    assert recharge.predict(X).tolist() == modele.predict(X).tolist()


def test_run_absent_erreur_claire(mlflow_temporaire):
    with pytest.raises(LookupError, match="introuvable"):
        registry.inscrire_modeles_finaux(
            {"xgboost_temp_max": registry.MODELES_FINAUX["xgboost_temp_max"]})
