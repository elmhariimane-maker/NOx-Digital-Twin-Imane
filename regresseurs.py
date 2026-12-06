"""Étape 3 : régresseurs retardés, alignement et découpage chronologique."""
import numpy as np
import pandas as pd


def construire_regresseurs(X: pd.DataFrame, retards: dict, y: pd.Series = None, retards_y=()) -> pd.DataFrame:
    """Colonne « col(k-d) » = X[col] décalé de d échantillons. Refuse tout retard négatif."""
    colonnes = {}
    for col, liste in retards.items():
        for d in liste:
            if d < 0:
                raise ValueError(f"retard négatif sur {col} : le modèle lirait le futur")
            colonnes[f"{col}(k-{d})"] = X[col].shift(d)
    for d in retards_y:
        if d < 0:
            raise ValueError("retard négatif sur la sortie")
        colonnes[f"{y.name}(k-{d})"] = y.shift(d)
    return pd.DataFrame(colonnes, index=X.index)


def aligner(R: pd.DataFrame, cible: pd.Series):
    """Garde seulement les instants où tous les régresseurs ET la cible sont valides."""
    ok = R.notna().all(axis=1) & cible.notna()
    return R[ok], cible[ok]


def decouper_chrono(index, f_appr: float, f_val: float):
    """Apprentissage / validation / contrôle, dans l'ordre du temps. Jamais de mélange."""
    index = np.asarray(index)
    n = len(index)
    a, b = int(f_appr * n), int((f_appr + f_val) * n)
    return index[:a], index[a:b], index[b:]


def correlations(R: pd.DataFrame, y) -> pd.Series:
    """|corrélation| de chaque régresseur avec la sortie, triée (lien linéaire seulement)."""
    y = np.asarray(y, float)
    return R.apply(lambda c: abs(np.corrcoef(c.to_numpy(float), y)[0, 1])).sort_values(ascending=False)


def correlation_croisee(u: pd.Series, y: pd.Series, d_max: int = 15) -> pd.Series:
    """Corrélation entre u(k-d) et y(k) pour d = 0..d_max : aide à choisir les retards."""
    return pd.Series({d: u.shift(d).corr(y) for d in range(d_max + 1)})
