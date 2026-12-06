# Capteur logiciel (Soft Sensor) — NOx

Projet du module **Smart Sensors** — Master 1 Technologies Immersives, ENSAM Casablanca.
Réalisé par **Imane ELMHARI**, encadré par **Pr. Youness GHAZI**.

Chaîne complète : données → nettoyage → régresseurs → linéaire → MLP → validation → supervision (CUSUM)
→ **innovations** (comité de réseaux, intervalle conforme, domaine de validité, indice de confiance,
explicabilité, flux pour jumeau numérique immersif).

## Installation (Windows PowerShell)
```
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Utilisation
1. Copier `simulateurs.py` (fourni par l'enseignant) dans ce dossier, sans le modifier.
2. Mettre son numéro d'étudiant dans `config.py` (`GRAINE`).
3. Vérifier chaque étape : `python verifier.py`  (doit afficher « Étape 1 : OK » … « Étape 8 : OK »).
4. Lancer la chaîne : `python main.py`  (ou `python main.py --graine 2024101`).

Les résultats sont écrits dans `resultats/nox_graine_<graine>/` : `rapport.md`, `metriques.json`,
`flux_jumeau.json` (pour Unity) et `figures/`.

## Fichiers
| Fichier | Rôle |
|---|---|
| config.py | procédé, graine, retards, critères (fixés avant les résultats) |
| simulateurs.py | l'usine simulée (fourni, non modifié) |
| pretraitement.py | étape 2 : nettoyage |
| regresseurs.py | étape 3 : régresseurs et découpage chronologique |
| modeles.py | étapes 4-5 : linéaire et MLP à arrêt anticipé |
| validation.py | étape 6 : métriques, critères, essai en échelon |
| supervision.py | étape 7 : CUSUM, gel, publication |
| innovations.py | étape 9 : mes innovations |
| figures.py | figures du rapport |
| verifier.py | points de contrôle |
| main.py | la chaîne complète |
