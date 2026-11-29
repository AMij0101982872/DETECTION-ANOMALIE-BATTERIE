# Répartition des tâches

Projet PIC — Détection d'anomalies des batteries de véhicules électriques.
Chaque membre retrouve ici **ce qu'il doit faire**, **sur quelle branche** et **ce qu'il doit livrer aux autres**.

| Membre | Branche | Rôle | Étapes du rapport |
|---|---|---|---|
| Kabre Yann Kevin | `kevin` | Données | 2, 3, 5 |
| Traore Mohamed | `MOHAMED` | Analyse, seuils, vote, dashboard | 4, 8 |
| Mobio Ivan Junior | `IVANJR` | ML supervisé (modèles 1, 2, validation Zhang) | 6 |
| Gatsoundou Junior Stevy | `STEVY` | Isolation Forest et MLOps | 6, 7, 9 |

---

## 🚀 Par où commencer (maintenant)

| Ordre | Qui | Action | Pourquoi |
|---|---|---|---|
| ✅ | Kevin | Pull Request `kevin` → `main` **fusionnée** : nettoyage + sessions sur `main` | — |
| ✅ | Ivan Jr | **Modèles 1 et 2 + validation Zhang sur `main`** | — |
| ✅ | Stevy | Pull Request `STEVY` → `main` **fusionnée** (`log_run`, Isolation Forest, Docker, CI) | — |
| ✅ | Kevin | Branche `kevin` **fusionnée** : lecteur sécurisé Zhang (`src/external_zhang.py`) + filtre des sessions courtes | — |
| ✅ | Stevy | Pull Request #4 **fusionnée** : modèles d'Ivan Jr au Model Registry (`src/registry.py`) | — |
| ✅ | Mohamed | Branche `MOHAMED` **fusionnée** : exploration, seuils, fusion par vote, dashboard | — |
| **1** | **Tous** | `git pull origin main`, `pip install -r requirements.txt` (**Streamlit ≥ 1.50** pour le dashboard), puis la chaîne complète ci-dessous | Crée les sessions, les 4 fichiers de votes et la fusion chez chacun |
| **2** | **Chacun** | Sa **partie du rapport** + les dernières tâches ⬜ ci-dessous | Le code est terminé |
| **3** | **Stevy** | Bonus Evidently | — |

Chaîne complète (dans cet ordre) :

```bash
python main.py                          # sessions
python -m src.models.seuils             # votes des seuils (Mohamed)
python -m src.models.regression         # modèle 1 (Ivan Jr)
python -m src.models.alerte_precoce     # modèle 2 (Ivan Jr)
python -m src.models.isolation_forest   # modèle 3 (Stevy)
python -m src.models.fusion             # fusion par vote → resultats_sessions.parquet
python -m src.models.cellule_zhang      # validation Zhang (MLflow « cellule_zhang »)
python -m src.registry                  # Model Registry (Stevy)
streamlit run dashboard/app.py          # dashboard
```

> ✅ **Décision prise : option D** ([DECISION_SEUIL_CELLULE.md](DECISION_SEUIL_CELLULE.md)) : seuils cellule à deux niveaux (alerte 60 mV / critique 100 mV), **pas de modèle 2 pour la cellule**, validation sur les vraies pannes de Zhang. Les tâches marquées **🅳** viennent de cette décision.

---

## Démarrage (tout le monde)

```bash
git lfs install                       # une seule fois, pour télécharger les CSV
git clone https://github.com/AMij0101982872/DETECTION-ANOMALIE-BATTERIE.git
cd DETECTION-ANOMALIE-BATTERIE
git checkout <ma-branche>             # kevin, MOHAMED, IVANJR ou STEVY
git pull origin main                  # dernier état commun (docs, dataset Zhang, sessions après merge)
pip install -r requirements.txt
python main.py                        # fusion → nettoyage → sessions (data/processed/)
```

Travail au quotidien :

```bash
git add .
git commit -m "ce que j'ai fait"
git push
git pull origin main                  # récupérer ce que les autres ont déjà fusionné
```

## Règles communes

- Chacun travaille sur **sa branche** et ne modifie pas les fichiers des autres.
- Seuils, chemins et paramètres sont dans `src/config.py` : **on ne les change pas sans prévenir le groupe.**
- Le **format des fichiers échangés** (voir chaque section) est un contrat : si on le change, on prévient.
- Avant chaque Pull Request vers `main` : `python -m pytest` doit passer, et un autre membre relit.
- Train/test **par véhicule** pour tous les modèles : `config.TEST_VEHICLES` = 17, 18, 19, 20 en test.
- Classes déséquilibrées (~1 %) : **pas d'accuracy** ; rappel, F1, PR-AUC, `class_weight="balanced"`.

## Les deux datasets

| | BAIC (`data/raw/`) | Zhang et al. (`data/external/zhang_extraits.parquet`) |
|---|---|---|
| Rôle | **Tout le projet** (surchauffe + cellule) | **Validation** de l'indicateur cellule sur de vraies pannes |
| Une ligne | une session de charge (après étape 5) | un extrait de 21 min |
| Étiquettes | aucune (fabriquées par les seuils) | `label` = 1 si véhicule en panne réelle |

- On **ne fusionne pas** les deux datasets (unités, marques et capteurs différents).
- Zhang : **cellule uniquement** (la température n'y sépare pas les pannes). Indicateur validé : la **part des sessions au-delà de 60 mV** par véhicule (voir `notebooks/06_validation_cellule_zhang.ipynb`). L'écart moyen sépare bien les marques 1-2 mais ne se transpose pas (niveau normal propre à chaque constructeur) ; un dépassement **isolé** n'est pas un diagnostic (la moitié des véhicules sains en ont).
- Licence CC BY 4.0 : **citer Zhang et al. 2023** (voir `data/external/LISEZMOI.md`). Les 7 Go de `.pkl` bruts ne vont **jamais** sur GitHub, et ne s'ouvrent **jamais** avec `pickle.load` / `torch.load`.

---

## 🟦 Kevin — Données (branche `kevin`)

### Étapes 3 et 5 — ✅ faites sur ta branche
- [x] Nettoyage : comptage par type d'erreur + tests (`src/cleaning.py`, `tests/test_cleaning.py`)
- [x] Sessions et features : 22 colonnes, `sessions_features.parquet` (`src/sessions.py`, `tests/test_sessions.py`)
- [x] Pull Request `kevin` → `main` fusionnée
- [x] `src/external_zhang.py` (voir plus bas), fusionné sur `main`
- [ ] Vérifier les 16 sessions de plus de 12 h (jusqu'à 65 h) : vraie charge ou deux sessions collées ?
- [ ] Compléter le Table 4 du rapport (lignes retirées par type d'erreur)

**Contrat de `sessions_features.parquet`** (une ligne par session) :

| Groupe | Colonnes |
|---|---|
| Identité | `vehicle_id`, `session_id`, `debut`, `fin`, `mois`, `nb_mesures` |
| Session complète | `duree_min`, `soc_debut`, `soc_fin`, `courant_moyen`, `courant_max` (valeur absolue), `temp_debut`, `temp_max`, `vitesse_temp` (°C/min), `ecart_v_moyen`, `ecart_v_max` |
| 15 premières minutes (modèle 2) | `temp_15min`, `vitesse_temp_15min`, `courant_moyen_15min`, `ecart_v_max_15min`, `soc_15min`, `session_longue` |

### 🅳 Dataset Zhang (`src/external_zhang.py`)
- [x] `data/external/zhang_extraits.parquet` produit (700 582 extraits, 347 véhicules, 55 en panne) et dans le dépôt
- [x] Intégrer le script d'export dans `src/external_zhang.py` (lecteur **sécurisé** : `numpy` et `OrderedDict` uniquement), pour que le fichier soit reproductible
- [x] Un test : le lecteur refuse un pickle qui appelle une fonction interdite (`tests/test_external_zhang.py`)

### Ensuite
- [ ] Aider Ivan Jr sur le tuning des modèles et l'analyse des erreurs
- [ ] Rédiger la partie « Données, nettoyage et sessions » du rapport

---

## 🟩 Mohamed — Analyse, seuils, vote, dashboard (branche `MOHAMED`)

### ✅ Étape 4 — Analyse exploratoire (`notebooks/02_exploration.ipynb`)
- [x] ⭐ Distribution de `temp_max`, `ecart_v_moyen` et `ecart_v_max` par session : histogrammes, percentiles 99 % et 99,9 % (justifie 45/48 °C et 60/100 mV)
- [x] Température selon le mois (effet été/hiver) et selon le courant
- [x] Comparaison des 20 véhicules (boxplots) — montrer que le **véhicule 9** se détache sur l'écart de tension
- [x] Graphiques enregistrés dans `reports/figures/` pour le rapport (`01_` à `06_*.png`)

### ✅ Seuils et vote (`src/models/seuils.py`, `src/models/fusion.py`)
- [x] Coder `vote_sessions(sessions)` **par anomalie** :
  - surchauffe : alerte si `temp_max` > 45, critique si ≥ 48
  - 🅳 cellule : alerte si `ecart_v_max` > 60 mV, critique si > 100 mV
- [x] Produire l'**étiquette** pour Ivan Jr : colonne `label_surchauffe`
- [x] ⭐ 🅳 `fusion.py` : vote par anomalie, **4 votes pour la surchauffe, 3 pour la cellule**, garde-fou critique, score par véhicule → `data/processed/resultats_sessions.parquet`. Résultat : 30 345 sessions normales, 288 à surveiller, 222 critiques ; **véhicule 9 en tête** (8,8 % de sessions critiques)
- [x] `config.py` : `ECART_TENSION_ALERTE = 0.060`

### ✅ Étape 8 — Dashboard (`dashboard/app.py`, lancer avec `streamlit run dashboard/app.py`)
- [x] Couche données séparée (`dashboard/donnees.py`) et tests (`tests/test_dashboard.py`, `tests/test_app.py`)
- [x] Page « Flotte » : classement des 20 véhicules
- [x] Page « Véhicule » : historique des sessions avec le niveau 🟢 / 🟠 / 🔴, filtres par période (véhicule 9 par défaut, évolution dans le temps)
- [x] Page « Session » : quelles approches ont voté anomalie, et pourquoi
- [x] 🅳 Page « Validation » : figures `reports/figures/zhang_*.png` d'Ivan Jr
- [x] 🅳 Part des sessions en alerte cellule (> 60 mV) avec la ligne repère de **8,4 %** validée sur Zhang

### Ensuite
- [ ] Rédiger la partie « Exploration, seuils, fusion et dashboard » du rapport (étapes 4 et 8)

**Livrables :** ✅ graphiques · ✅ étiquette `label_surchauffe` · ✅ fusion par vote · ✅ dashboard · ⬜ partie du rapport.

---

## 🟨 Ivan Jr — ML supervisé (branche `IVANJR`)

### Pour tous les modèles
- [x] Séparation train/test **par véhicule** (`config.TEST_VEHICLES` ; sur Zhang : colonne `split`) — appliquée au modèle 1
- [x] Chaque entraînement enregistré dans **MLflow** (avec la fonction `log_run` de Stevy) : expériences `regression` (6 runs) et `alerte_precoce` (3 runs)

### ✅ Modèle 1 — Régression (`src/models/regression.py`, `notebooks/03_modele1_regression.ipynb`) — 6 entraînements
- [x] Entrées : `courant_moyen`, `soc_debut`, `temp_debut`, `mois`, `duree_min`
- [x] Cible A : `temp_max` — Cible B : `ecart_v_max`
- [x] Algorithmes : régression linéaire (référence), Random Forest, XGBoost — pour chaque cible ; choix du meilleur par validation croisée par véhicule → **XGBoost** pour les deux
- [x] Métriques : MAE, RMSE, R² → `temp_max` : MAE 0,52 °C, R² 0,98 · `ecart_v_max` : MAE 4,9 mV, R² 0,30
- [x] `vote_sessions` : 1 si (réel − prévu) > 99e percentile des résidus hors-échantillon (1,63 °C / 16,1 mV) → `data/processed/votes_regression.parquet`
- [x] 3 tests (`tests/test_regression.py`), 9 graphiques (`reports/figures/regression_*.png`)
- [x] Runs enregistrés dans MLflow (`log_run` de Stevy, appelé automatiquement)

### ✅ Modèle 2 — Alerte précoce (`src/models/alerte_precoce.py`, `notebooks/05_modele2_alerte_precoce.ipynb`) — surchauffe uniquement 🅳
- [x] Population : sessions > 15 min pas encore > 45 °C à 15 min (30 216 sessions, 295 surchauffes, 1 %) ; déjà > 45 °C à 15 min → vote 1 ; < 15 min → vote 0
- [x] Entrées : uniquement ce qui est connu à 15 min (`*_15min` + `temp_debut`, `soc_debut`, `mois`)
- [x] Règle de référence (`temp_15min` ≥ 42 °C), régression logistique, Random Forest, XGBoost ; classes pondérées ; hyperparamètres par GridSearch (GroupKFold) → **régression logistique** retenue (meilleure PR-AUC en validation croisée : 0,83, la plus simple)
- [x] Seuil de probabilité choisi par F2 (rappel prioritaire) en validation croisée par véhicule
- [x] Test : **46 surchauffes sur 53 détectées (rappel 87 %)**, précision 61 %, 29 fausses alertes (règle : rappel 72 %, précision 22 %, 138 fausses alertes)
- [x] Avance : l'alerte tombe **≈ 32 min (médiane) avant** le passage à 45 °C
- [x] Notebook académique : EDA, fuite de données, déséquilibre, baselines, validation croisée, GridSearch, analyse des erreurs, coefficients et importance par permutation
- [x] Votes dans `data/processed/votes_alerte_precoce.parquet`, 3 tests (`tests/test_alerte_precoce.py`)

### ✅ 🅳 Validation cellule sur vraies pannes (`src/models/cellule_zhang.py`, `notebooks/06_validation_cellule_zhang.ipynb`)
- [x] Agrégation **par véhicule** (347 véhicules, 55 défaillants) : écart moyen, 95e centile, max, part des extraits > 60 mV et > 100 mV
- [x] AUROC **par marque** : un extrait isolé sépare mal (0,60-0,84) ; au niveau véhicule, `part_sup_60` fonctionne sur les 3 marques (0,69 / 0,86 / 0,78), l'écart moyen échoue sur la marque 3 (0,57)
- [x] Indicateur fixé à l'avance = règle de l'option D ramenée au véhicule (`part_sup_60`) ; seuil par F2 sur `split == "train"` → **8,4 %** des sessions
- [x] Test (marques 1-2) : **15 défaillants sur 22**, 3 fausses alertes (précision 83 %), AUROC 0,76 [IC 95 % : 0,60-0,90]
- [x] Marque 3 (jamais vue) : le classement tient (AUROC 0,78) mais pas le seuil (1/9) → seuil à recaler par flotte
- [x] « > 60 mV une fois » signale **≈ 50 % des véhicules sains** : une alerte isolée n'est pas un diagnostic
- [x] BAIC : **véhicule 9 = 11,5 %** des sessions > 60 mV (profil défaillant ; 6,5 % des sains Zhang contre 56,5 % des défaillants font autant), tous les autres < 1 %
- [x] Pas de classifieur RF/XGBoost : il apprendrait les particularités des marques Zhang et ne se transposerait pas à BAIC ; le but est de **valider l'indicateur** du projet
- [x] 5 tests (`tests/test_cellule_zhang.py`), 10 graphiques (`reports/figures/zhang_*.png`)
- [x] Suivi **MLflow** : expérience `cellule_zhang`, 4 runs (règle validée + 3 règles de comparaison), métriques par groupe, figures jointes au run `regle_validee`

### ✅ Synthèse (`notebooks/07_synthese_ivan.ipynb`)
- [x] Tableau des 9 modèles entraînés + règle de référence, meilleur par cible (`reports/synthese_modeles_ivan.csv`)
- [x] Importance des variables des 3 modèles retenus (`reports/figures/synthese_importance.png`)
- [x] Votes par véhicule et accord avec les seuils (`reports/figures/synthese_votes_vehicules.png`), résultats Zhang, choix méthodologiques, limites
- [x] Rédiger la partie « Machine learning supervisé » du rapport : [reports/rapport/partie_ml_supervise_ivan.docx](reports/rapport/partie_ml_supervise_ivan.docx) (chapitre 6, Tables 10-13, Figures 5-9, référence [10] Zhang ; régénérer : `python reports/rapport/creer_partie_ml.py .`)

**Livrables :** ✅ modèle 1 · ✅ modèle 2 · ✅ validation Zhang · ✅ synthèse · ✅ partie du rapport (à relire par l'équipe).

---

## 🟥 Stevy — Isolation Forest et MLOps (branche `STEVY`)

> **À commencer tout de suite :** MLflow, Docker et la CI ne dépendent pas des sessions.

### Étape 7 — MLflow et Docker
- [x] MLflow + `log_run(...)` dans `src/mlops.py` (branche `STEVY`)
- [x] Pull Request `STEVY` → `main` fusionnée
- [x] `Dockerfile` : installe `requirements.txt` et lance le dashboard (branche `STEVY`)
- [x] Modèle 3 inscrit dans le **Model Registry** (`isolation_forest`, rechargé à l'identique ; v2 sur les sessions filtrées par Kevin)
- [x] Modèles finaux d'Ivan Jr inscrits : `xgboost_temp_max`, `xgboost_ecart_v_max` (modèle 1), `regression_logistique_surchauffe` (modèle 2), avec leur **seuil de vote** en tag — `python -m src.registry` (après ses scripts), démarche dans [notebooks/05_mlops_registry.ipynb](notebooks/05_mlops_registry.ipynb). Recharger : `src.mlops.charger_modele(nom)` et `src.registry.seuil_vote(nom)`

### Étape 9 — CI/CD et monitoring
- [x] `.github/workflows/ci.yml` : à chaque push → installation → `pytest` → build Docker (branche `STEVY`)
- [ ] Bonus **Evidently** : rapport de dérive entre 2019-2020 et 2021 sur `temp_max` et `ecart_v_max` (exemples tout trouvés : vieillissement de la flotte +9 mV, véhicule 9)

### Modèle 3 — Isolation Forest unilatéral (`src/models/isolation_forest.py`) — ✅ terminé
Démarche, hypothèses et résultats : [notebooks/04_modele3_isolation_forest.ipynb](notebooks/04_modele3_isolation_forest.ipynb)
- [x] Entrées : `temp_max`, `vitesse_temp`, `ecart_v_max` — **pas** toutes les features : 10 colonnes diluent le signal (rappel 7 % contre 88 %), `ecart_v_moyen` est redondant
- [x] Écrêtage unilatéral à la médiane : seules les valeurs **hautes** votent (38 % des votes venaient de valeurs basses sans danger)
- [x] `contamination` = 2 % (justifiée : +30 points de rappel de 1 à 2 %, +1,7 de 2 à 3 %)
- [x] Sessions < 5 min non évaluables (artefacts) : vote 0 et `if_evaluable` = faux
- [x] Votes dans `data/processed/votes_isolation_forest.parquet` (voir « Contrat des votes »)
- [x] **Évaluation** par anomalies injectées : surchauffe +6 °C → 75 % (seuils 23 %), cellule +30 mV → 93 %, combinée +4 °C et +20 mV → 83 % (seuils 63 %), fausses alarmes 1,5 %
- [x] **Véhicule 9** : 1ᵉʳ / 20 (14 % de ses sessions), suit sa dégradation de 2021
- [ ] 🅳 Suivre dans MLflow l'expérience « cellule_zhang » d'Ivan Jr (✅ disponible : `python -m src.models.cellule_zhang` crée 4 runs)
- [ ] Rédiger la partie « Isolation Forest et MLOps » du rapport (étapes 7 et 9)
- [x] Signaler à Kevin : `main.py` n'applique pas `filtrer_sessions_courtes` → corrigé par Kevin (`construire_sessions`)

**Livrables :** modèle 3 évalué, MLflow, Docker, CI GitHub Actions.

---

## Contrat des votes (pour la fusion de Mohamed)

Chaque approche écrit **un fichier de votes**, une ligne par session, avec `vehicle_id`, `session_id` et ses colonnes de vote (0/1). Mohamed les joint sur `session_id`.

| Approche | Fichier | Colonnes de vote | Anomalies | Statut |
|---|---|---|---|---|
| Seuils (Mohamed) | `data/processed/votes_seuils.parquet` | `vote_seuils_surchauffe`, `vote_seuils_cellule` | les deux | ✅ sur `main` |
| Modèle 1 (Ivan Jr) | `data/processed/votes_regression.parquet` | `vote_regression_surchauffe`, `vote_regression_cellule` | les deux | ✅ sur `main` |
| Modèle 2 (Ivan Jr) | `data/processed/votes_alerte_precoce.parquet` | `vote_alerte_precoce_surchauffe` (+ `proba_alerte_precoce`, `ap_evaluable`, `raison_alerte_precoce`) | surchauffe | ✅ sur `main` |
| Modèle 3 (Stevy) | `data/processed/votes_isolation_forest.parquet` | `vote_isolation_forest` (+ `if_evaluable`, `score_isolation_forest`, `raison_isolation_forest` pour le dashboard) | les deux (un seul vote) | ✅ sur `main` |

Fusion (option D) : **surchauffe = 4 votes** (seuils, modèle 1, modèle 2, modèle 3) · **cellule = 3 votes** (seuils, modèle 1, modèle 3).

## Qui attend quoi

```
Kevin ───── sessions_features.parquet ✅ ───────────────► Ivan Jr, Stevy, Mohamed
Stevy ───── PR STEVY → main (log_run, votes modèle 3) ✅ ► Ivan Jr, Mohamed
Ivan Jr ─── votes modèles 1 et 2 ✅ ─────────────────────► Mohamed (fusion + dashboard)
Stevy ───── votes modèle 3 ✅ ───────────────────────────► Mohamed (fusion + dashboard)
Mohamed ─── votes seuils ✅ ─────────────────────────────► Mohamed (fusion + dashboard)
Ivan Jr ─── résultats cellule_zhang ✅ ──────────────────► Mohamed (page validation) ✅
Ivan Jr ─── modèles finaux ✅ ───────────────────────────► Stevy (Model Registry) ✅
Tous ────── parties du rapport ⬜ ───────────────────────► rapport final
```

## Ordre de travail

| Phase | Kevin | Mohamed | Ivan Jr | Stevy |
|---|---|---|---|---|
| **1. Code** ✅ | Nettoyage, sessions, `external_zhang.py` | Exploration, seuils, fusion, dashboard | Modèles 1 et 2, validation Zhang, synthèse | Modèle 3, MLflow, Registry, Docker, CI |
| **2. Maintenant : rapport** | Sessions > 12 h, Table 4, partie « Données » | Partie « Exploration, seuils, fusion, dashboard » | Partie « ML supervisé » | Partie « Isolation Forest et MLOps », Evidently |
| **3. Final** | Relecture croisée, introduction, conclusion, assemblage du rapport | | | |

Point d'équipe **une fois par semaine** : où en est chacun, qui est bloqué.
