# Détection d'anomalies des batteries de véhicules électriques

Projet 3pH · PIC — Filière Big Data & IA, HESTIM (2026-2027)

**Problématique :** comment détecter, expliquer et anticiper automatiquement la **surchauffe** et la **cellule défaillante** d'une batterie de véhicule électrique, à partir de millions de mesures réelles et sans étiquettes de panne ?

👉 **Qui fait quoi, et par où commencer : [TACHE.md](TACHE.md)**

## Les deux datasets (utilisés côte à côte, jamais fusionnés)

| | **BAIC** — dataset principal | **Zhang et al.** — validation |
|---|---|---|
| Rôle | Tout le pipeline : 9 étapes, 4 approches, vote, dashboard | Prouver que l'indicateur « cellule » détecte de **vraies pannes** |
| Source | Deng et al., *Applied Energy*, 2023 | Zhang et al., *Nature Communications*, 2023 (CC BY 4.0) |
| Contenu | 16,1 M de mesures, 20 véhicules BAIC EU500, 2019 → 2021 | 700 582 extraits, 347 véhicules (3 marques), **55 en panne** |
| Étiquettes | Aucune (fabriquées par les seuils) | Vraies pannes, par véhicule |
| Fichier | `data/raw/#1.csv … #20.csv` (Git LFS) | `data/external/zhang_extraits.parquet` (10 Mo, dans le dépôt) |
| Anomalies | Surchauffe **et** cellule | **Cellule uniquement** (la température n'y sépare pas les pannes) |

**Pourquoi on ne les fusionne pas :** unités différentes (session complète vs extrait de 21 min), marques et capteurs différents (écart moyen normal ≈ 33 mV chez BAIC, 15 à 29 mV selon la marque chez Zhang). Un modèle entraîné sur le mélange apprendrait à reconnaître *le dataset*, pas *la panne*. Le lien entre les deux est **l'indicateur** (part des sessions où l'écart de tension entre cellules dépasse 60 mV) : validé sur Zhang, appliqué aux BAIC.

## Les 9 étapes du pipeline (sur BAIC)

| # | Étape | Statut | Code | Qui |
|---|---|---|---|---|
| 1 | Collecte des données | ✅ Réalisé | `data/raw/` | — |
| 2 | Fusion et stockage | ✅ Réalisé | `src/data_loading.py` | Kevin |
| 3 | Contrôle qualité et nettoyage | ✅ Réalisé | `src/quality.py`, `src/cleaning.py` | Kevin |
| 4 | Analyse exploratoire | ✅ Réalisé | `notebooks/02_exploration.ipynb` | Mohamed |
| 5 | Sessions de charge et features | ✅ Réalisé | `src/sessions.py` | Kevin |
| 6 | Modèles de machine learning | ✅ Seuils, modèles 1, 2, 3, fusion par vote, validation Zhang | `src/models/` | Ivan Jr, Stevy, Mohamed |
| 7 | Sauvegarde et intégration (MLflow, Model Registry, Docker) | ✅ Réalisé | `src/mlops.py`, `src/registry.py`, `Dockerfile` | Stevy |
| 8 | Dashboard de supervision | ✅ Réalisé (Flotte, Véhicule, Session, Validation) | `dashboard/` | Mohamed |
| 9 | Supervision et amélioration continue | 🟠 Tests et CI ✅ ; Evidently à faire | `tests/`, `.github/workflows/`, Evidently | Stevy |

## Les 4 approches de détection + fusion par vote

| Approche | Type | Surchauffe | Cellule | Fichier |
|---|---|---|---|---|
| Seuils — « ça dépasse maintenant » | Règles | 45 °C / 48 °C | 60 mV / 100 mV ¹ | `src/models/seuils.py` |
| Modèle 1 : Régression — « elle chauffe plus que prévu » | Supervisé | ✅ | ✅ | `src/models/regression.py` |
| Modèle 2 : Alerte précoce — « ça va arriver » | Supervisé | ✅ | ❌ ¹ | `src/models/alerte_precoce.py` |
| Modèle 3 : Atypique — « cette charge est bizarre » | Non supervisé | ✅ | ✅ | `src/models/isolation_forest.py` |
| **Fusion par vote** | — | 0-1 normal · 2 à surveiller · 3-4 critique | 3 votes ¹ | `src/models/fusion.py` |
| Validation sur vraies pannes (Zhang) | Validation de l'indicateur | — | ✅ ¹ | `src/models/cellule_zhang.py` |

¹ **[Décision sur le seuil de la cellule](DECISION_SEUIL_CELLULE.md) : option D retenue.** À 0,1 V aucune session BAIC n'est anormale, et 90 % des cas à 60 mV viennent du véhicule 9 → deux niveaux (alerte 60 mV / critique 100 mV), pas de modèle 2 pour la cellule, validation sur les vraies pannes de Zhang.

**Résultat clé (Zhang, [notebook 06](notebooks/06_validation_cellule_zhang.ipynb)) :** la **part des sessions au-delà de 60 mV** (notre règle, ramenée au véhicule) sépare les batteries défaillantes des saines sur les 3 marques — AUROC 0,69 / 0,86 / 0,78. Seuil choisi sur l'apprentissage : **8,4 %** des sessions → sur le test, **15 défaillants sur 22** pour 3 fausses alertes. Une alerte **isolée** n'est pas un diagnostic (« > 60 mV une fois » signale la moitié des véhicules sains). Sur BAIC, le **véhicule 9** (11,5 %) a le profil des défaillants ; tous les autres restent sous 1 %.

## Démarrer

```bash
git lfs install                         # une seule fois, avant le clone (CSV de data/raw/)
git clone https://github.com/AMij0101982872/DETECTION-ANOMALIE-BATTERIE.git
cd DETECTION-ANOMALIE-BATTERIE
git checkout <ma-branche>               # kevin, MOHAMED, IVANJR ou STEVY
git pull origin main                    # récupérer le dernier état commun
pip install -r requirements.txt

python main.py                          # fusion → nettoyage → sessions (crée data/processed/)
python -m pytest                        # tests
```

Chaîne complète de détection (dans cet ordre) :

```bash
python -m src.models.seuils             # votes des seuils
python -m src.models.regression         # modèle 1 (+ MLflow)
python -m src.models.alerte_precoce     # modèle 2 (+ MLflow)
python -m src.models.isolation_forest   # modèle 3 (+ MLflow)
python -m src.models.fusion             # fusion par vote → resultats_sessions.parquet
python -m src.models.cellule_zhang      # validation sur vraies pannes (+ MLflow)
python -m src.registry                  # modèles finaux au Model Registry
streamlit run dashboard/app.py          # dashboard (Streamlit ≥ 1.50)
mlflow ui --backend-store-uri sqlite:///mlflow.db   # suivi des expériences
```

Autre commande : `python -m src.quality` (rapport qualité par véhicule).

**Résultat de la fusion :** sur 30 855 sessions, 30 345 normales, 288 à surveiller, 222 critiques ; le **véhicule 9** est en tête (8,8 % de sessions critiques).

Lire les données dans Python :

```python
import pandas as pd
sessions = pd.read_parquet("data/processed/sessions_features.parquet")    # BAIC, 1 ligne = 1 session
zhang = pd.read_parquet("data/external/zhang_extraits.parquet")           # Zhang, 1 ligne = 1 extrait
```

## Équipe

| Membre | Branche | Rôle | Étapes |
|---|---|---|---|
| **1 — Kabre Yann Kevin** | `kevin` | Données | 2, 3, 5 |
| **2 — Traore Mohamed** | `MOHAMED` | Analyse, seuils, vote, dashboard | 4, 8 |
| **3 — Mobio Ivan Junior** | `IVANJR` | ML supervisé (modèles 1, 2, validation Zhang) | 6 |
| **4 — Gatsoundou Junior Stevy** | `STEVY` | Isolation Forest et MLOps | 6, 7, 9 |

## Règles d'évaluation (à respecter par tous)

- **Séparation par véhicule** : entraînement sur 16 véhicules, test sur 4 jamais vus (`config.TEST_VEHICLES` = 17, 18, 19, 20). Sur Zhang : `split` train/test fourni.
- **Anomalie confirmée** : au moins 3 mesures consécutives.
- **Modèle 2** : ne voit que les 15 premières minutes de la session (sinon raisonnement circulaire).
- **Erreurs capteur** : retirées au nettoyage, jamais comptées comme anomalies.
- **Déséquilibre (~1 % d'anomalies)** : pas d'accuracy ; rappel, F1, PR-AUC, `class_weight="balanced"`.

## Architecture

```
Dataset_automobile/
├── data/raw/              # BAIC : #1.csv … #20.csv (Git LFS)
├── data/processed/        # parquet fusionné, nettoyé, sessions (régénérés par main.py, non versionnés)
├── data/external/         # Zhang : zhang_extraits.parquet + LISEZMOI.md (source, licence)
├── notebooks/             # exploration et présentation des résultats
├── src/
│   ├── config.py          # chemins, seuils, paramètres
│   ├── data_loading.py    # étape 2
│   ├── quality.py         # étape 3 : rapport qualité
│   ├── cleaning.py        # étape 3 : nettoyage des erreurs capteur
│   ├── sessions.py        # étape 5
│   └── models/            # étape 6 : seuils, régression, alerte précoce, Isolation Forest, fusion
├── dashboard/app.py       # étape 8 (Streamlit)
├── tests/                 # étape 9 (pytest, lancé par GitHub Actions)
├── main.py                # pipeline complet en une commande
├── DECISION_SEUIL_CELLULE.md
├── TACHE.md
├── reports/figures/
└── requirements.txt
```

## Travail en équipe (Git)

Chaque membre travaille sur **sa** branche, jamais directement sur `main` :

```bash
git add .
git commit -m "description du changement"
git push
git pull origin main                    # régulièrement : récupérer le travail fusionné des autres
```

Quand une partie est terminée : **Pull Request** de sa branche vers `main` sur GitHub, relue par un autre membre, `python -m pytest` doit passer.
