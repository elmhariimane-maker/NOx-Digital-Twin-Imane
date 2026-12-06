"""Configuration de VOTRE projet : c'est le seul fichier à modifier pour changer de procédé.

Remplacez GRAINE par votre numéro d'étudiant : vous aurez votre propre jeu de données.
Les critères sont fixés AVANT de regarder les résultats et ne sont jamais modifiés ensuite.
"""
GRAINE = 0          # <-- votre numéro d'étudiant (0 à 4 = réservé aux exemples du tutoriel)
PROCEDE = "nox"     # "nox", "ron", "sru" ou "c4" : le procédé attribué à votre groupe

REGLAGES = {
    "nox": {
        "sortie": "NOx",
        "retards": None,              # None = toutes les entrées au retard 0 (modèle statique)
        "retards_communs": [0],
        "fractions": (0.45, 0.20),     # apprentissage, validation ; le reste = contrôle
        "cachees": 11,
        "decalage_cible": 0,          # échantillons dont l'analyseur est en retard
        "retards_y": [],              # sorties publiées utilisées en entrée (NARX)
        "fusion_pied": False,
        "selection_corr": None,       # None = garder tous les régresseurs
        "reference": "lineaire",      # le modèle retenu doit battre cette référence
        "criteres": {"R_min": 0.90, "RMSE_max": 15.0, "gain_min": 1.05, "biais_max": 0.20},
    },
    "ron": {
        "sortie": "RON",
        "retards": {"RX1": [1, 2, 3], "RX2": [1, 2], "RX3": [1, 2, 3], "RX4": [1, 2],
                    "debit": [1, 2], "P_debut": [1, 2]},
        "retards_communs": None,
        "fractions": (0.50, 0.15),
        "cachees": 13,
        "decalage_cible": 0,
        "retards_y": [],
        "fusion_pied": False,
        "selection_corr": None,
        "reference": "lineaire",
        "criteres": {"R_min": 0.90, "RMSE_max": 0.45, "gain_min": 1.05, "biais_max": 0.20},
    },
    "sru": {
        "sortie": "H2S",
        "retards": None,
        "retards_communs": [0, 5, 7, 9],
        "fractions": (0.40, 0.13),
        "cachees": 8,
        "decalage_cible": 0,
        "retards_y": [],
        "fusion_pied": False,
        "selection_corr": None,
        "reference": "lineaire",
        "criteres": {"R_min": 0.90, "RMSE_max": 0.08, "gain_min": 1.05, "biais_max": 0.20},
    },
    "c4": {
        "sortie": "C4",
        "retards": None,
        "retards_communs": [0, 4, 8],
        "fractions": (0.50, 0.20),
        "cachees": 8,
        "decalage_cible": 6,          # (30 min de transport + 15/2 min de cycle) / 6 min
        "retards_y": [0, 3, 6],       # NARX : dernières valeurs publiées par l'analyseur
        "fusion_pied": True,          # u6 et u7 quasi identiques : on les remplace par leur moyenne
        "selection_corr": 0.2,        # garder les régresseurs avec |corr| > 0,2 (apprentissage)
        "reference": "analyseur",     # le capteur doit battre la valeur retardée de l'analyseur
        "criteres": {"R_min": 0.90, "RMSE_max": 0.12, "gain_min": 1.20, "biais_max": 0.20},
    },
}
