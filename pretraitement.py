"""Étape 2 : nettoyer l'historique (valeurs invalides, valeurs aberrantes, trous)."""
import numpy as np
import pandas as pd

TAG_INVALIDE = -9999.0
K_MAD = 1.4826  # rend la MAD comparable à un écart-type pour une loi normale


def marquer_invalides(df: pd.DataFrame, tag: float = TAG_INVALIDE) -> pd.DataFrame:
    """Remplace le code d'erreur du système d'acquisition par NaN (copie, df intact)."""
    return df.astype(float).replace(tag, np.nan)


def regle_3sigma(x, k: float = 3.0) -> np.ndarray:
    """True si |x - moyenne| > k * écart-type. Sensible au masquage."""
    x = np.asarray(x, float)
    return np.abs(x - np.nanmean(x)) > k * np.nanstd(x)


def hampel(x, k: float = 3.0) -> np.ndarray:
    """Version robuste : médiane et MAD à la place de la moyenne et de l'écart-type."""
    x = np.asarray(x, float)
    med = np.nanmedian(x)
    mad = K_MAD * np.nanmedian(np.abs(x - med))
    return np.abs(x - med) > k * max(mad, 1e-12)


def hampel_glissant(x, fenetre: int = 41, k: float = 6.0) -> np.ndarray:
    """Hampel sur une fenêtre centrée : suit les changements de régime (traitement hors ligne)."""
    s = pd.Series(np.asarray(x, float))
    med = s.rolling(fenetre, center=True, min_periods=5).median()
    ecart = (s - med).abs()
    mad = K_MAD * ecart.rolling(fenetre, center=True, min_periods=5).median()
    plancher = 0.5 * K_MAD * np.nanmedian(np.abs(s - s.median()))
    return (ecart > k * np.maximum(mad, max(plancher, 1e-12))).to_numpy()


def reparer(df: pd.DataFrame, longueur_max: int = 3) -> pd.DataFrame:
    """Interpole les trous courts (<= longueur_max) ; les trous longs restent NaN."""
    sortie = df.copy()
    for col in sortie.columns:
        manque = sortie[col].isna()
        # numéro de « bloc » de NaN consécutifs, puis taille de chaque bloc
        bloc = (manque != manque.shift()).cumsum()
        taille = manque.groupby(bloc).transform("sum")
        interp = sortie[col].interpolate(limit_area="inside")
        court = manque & (taille <= longueur_max)
        sortie.loc[court, col] = interp[court]
    return sortie


def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    """Chaîne complète : tags invalides -> Hampel glissant -> réparation des trous courts."""
    propre = marquer_invalides(df)
    for col in propre.columns:
        propre.loc[hampel_glissant(propre[col]), col] = np.nan
    return reparer(propre)


def score_detection(detecte, vrai) -> dict:
    """Précision / rappel d'un détecteur (possible uniquement en simulation)."""
    detecte, vrai = np.asarray(detecte, bool), np.asarray(vrai, bool)
    vp = int((detecte & vrai).sum())
    return {"precision": vp / max(detecte.sum(), 1), "rappel": vp / max(vrai.sum(), 1),
            "signales": int(detecte.sum())}
