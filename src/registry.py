"""Étape 7 — Model Registry : inscription des modèles finaux de l'équipe (membre 4, Stevy).

Les scripts des modèles enregistrent déjà chaque entraînement dans MLflow (src.mlops.log_run).
Ce module retrouve le run du modèle **retenu** et l'inscrit au Model Registry, sans modifier
le code des autres membres. Le modèle 3 (Isolation Forest) s'inscrit lui-même
(python -m src.models.isolation_forest).

Un modèle seul ne suffit pas pour voter : il faut aussi son **seuil de vote** (résidu pour le
modèle 1, probabilité pour le modèle 2). Il est copié du run vers les tags de la version
inscrite, avec les colonnes d'entrée et le run d'origine.

Le registry est celui de MLFLOW_TRACKING_URI, sinon mlflow.db à la racine (local à chaque PC).

Lancer, après les scripts des modèles :
    python -m src.models.regression
    python -m src.models.alerte_precoce
    python -m src.registry
"""
import mlflow
from mlflow import MlflowClient

from src.mlops import configurer_mlflow

# Modèles retenus par Ivan Jr (TACHE.md, notebooks/07_synthese_ivan.ipynb).
# Le nom inscrit est le nom du run créé par son script.
MODELES_FINAUX = {
    "xgboost_temp_max": {
        "experience": "regression", "metrique_seuil": "seuil_residu",
        "description": "Modèle 1 (Ivan Jr) : temp_max prévue ; vote si réel − prévu > seuil_vote (°C).",
    },
    "xgboost_ecart_v_max": {
        "experience": "regression", "metrique_seuil": "seuil_residu",
        "description": "Modèle 1 (Ivan Jr) : ecart_v_max prévu ; vote si réel − prévu > seuil_vote (V).",
    },
    "regression_logistique_surchauffe": {
        "experience": "alerte_precoce", "metrique_seuil": "seuil_proba",
        "description": "Modèle 2 (Ivan Jr) : probabilité de surchauffe à partir des 15 premières "
                       "minutes ; vote si probabilité ≥ seuil_vote.",
    },
}


def dernier_run(client, experience, nom_run):
    """Run le plus récent portant ce nom dans l'expérience (erreur claire s'il n'existe pas)."""
    exp = client.get_experiment_by_name(experience)
    if exp is None:
        raise LookupError(f"Expérience MLflow « {experience} » introuvable : lancer d'abord le script du modèle.")
    runs = client.search_runs([exp.experiment_id], filter_string=f"attributes.run_name = '{nom_run}'",
                              order_by=["attributes.start_time DESC"], max_results=1)
    if not runs:
        raise LookupError(f"Aucun run « {nom_run} » dans l'expérience « {experience} ».")
    return runs[0]


def inscrire(nom, experience, metrique_seuil, description=""):
    """Inscrit le modèle du dernier run `nom` au registry ; renvoie la version créée."""
    client = MlflowClient()
    run = dernier_run(client, experience, nom)
    # MLflow 3 : le modèle enregistré pendant le run est un « LoggedModel » relié au run
    modeles = mlflow.search_logged_models(experiment_ids=[run.info.experiment_id],
                                          filter_string=f"source_run_id = '{run.info.run_id}'",
                                          output_format="list")
    if not modeles:
        raise LookupError(f"Le run « {nom} » ({run.info.run_id}) n'a pas enregistré de modèle.")
    version = mlflow.register_model(f"models:/{modeles[0].model_id}", nom)
    tags = {
        "seuil_vote": run.data.metrics[metrique_seuil],
        "features": run.data.params.get("features", ""),
        "membre": run.data.tags.get("membre", ""),
        "experience": experience,
        "run_id": run.info.run_id,
    }
    for cle, valeur in tags.items():
        client.set_model_version_tag(nom, version.version, cle, str(valeur))
    if description:
        client.update_registered_model(nom, description=description)
    return version


def inscrire_modeles_finaux(modeles=MODELES_FINAUX):
    """Inscrit tous les modèles finaux ; renvoie {nom: numéro de version}."""
    configurer_mlflow()
    return {nom: inscrire(nom, **infos).version for nom, infos in modeles.items()}


def seuil_vote(nom, version="latest"):
    """Seuil de vote enregistré avec une version du registry (pour main.py ou le dashboard)."""
    configurer_mlflow()
    client = MlflowClient()
    if version == "latest":
        version = max(int(v.version) for v in client.search_model_versions(f"name = '{nom}'"))
    return float(client.get_model_version(nom, str(version)).tags["seuil_vote"])


if __name__ == "__main__":
    for nom, version in inscrire_modeles_finaux().items():
        print(f"{nom:34s} version {version}  (seuil de vote {seuil_vote(nom, version):.4g})")
