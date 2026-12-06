"""Étape 7 : le capteur logiciel en service, en parallèle de l'analyseur."""
import numpy as np


def cusum(z, k: float = 1.0, h: float = 30.0):
    """CUSUM bilatéral sur le résidu réduit z. Renvoie (indice de 1re alarme ou None, g+, g-)."""
    gp = gm = 0.0
    G = np.zeros((len(z), 2))
    alarme = None
    for i, v in enumerate(np.asarray(z, float)):
        if not np.isnan(v):
            gp = max(0.0, gp + v - k)
            gm = max(0.0, gm - v - k)
        G[i] = gp, gm
        if alarme is None and max(gp, gm) > h:
            alarme = i
    return alarme, G[:, 0], G[:, 1]


def calibrer(residu_val, k: float = 1.0, marge: float = 2.5, z_max: float = 3.0) -> dict:
    """Seuil h choisi pour que le CUSUM reste muet sur la validation, avec une marge.

    Médiane et MAD plutôt que moyenne et écart-type : les pics de l'analyseur ne doivent pas
    gonfler sigma, sinon les vrais défauts passeraient inaperçus.
    """
    e = np.asarray(residu_val, float)
    e = e[~np.isnan(e)]
    mu = float(np.median(e))
    sigma = float(1.4826 * np.median(np.abs(e - mu)))
    z = np.clip((e - mu) / sigma, -z_max, z_max)
    _, gp, gm = cusum(z, k, h=np.inf)
    h = max(marge * float(max(gp.max(), gm.max())), 20.0)
    return {"mu": mu, "sigma": sigma, "k": k, "h": h, "z_max": z_max}


def residu_reduit(y_analyseur, y_soft, p: dict):
    return np.clip((np.asarray(y_analyseur, float) - y_soft - p["mu"]) / p["sigma"], -p["z_max"], p["z_max"])


def detecter_gel(y, n_gel: int = 15):
    """Analyseur « gelé » : la même valeur répétée n_gel fois de suite."""
    y = np.asarray(y, float)
    compte = 0
    for i in range(1, len(y)):
        compte = compte + 1 if y[i] == y[i - 1] else 0
        if compte >= n_gel:
            return i
    return None


def injecter_defaut(y, type_defaut: str, debut: int, duree: int, amplitude: float = 0.0):
    sortie = np.asarray(y, float).copy()
    fin = min(debut + duree, len(sortie))
    if type_defaut == "maintenance":
        sortie[debut:fin] = np.nan
    elif type_defaut == "biais":
        sortie[debut:fin] += amplitude
    elif type_defaut == "derive":
        sortie[debut:fin] += amplitude * np.linspace(0, 1, fin - debut)
    elif type_defaut == "gel":
        sortie[debut:fin] = sortie[debut]
    return sortie


def superviser(y_analyseur, y_soft, p: dict) -> dict:
    """Décide, à chaque instant, quelle valeur publier et pourquoi."""
    y_analyseur = np.asarray(y_analyseur, float)
    i_cusum, _, _ = cusum(residu_reduit(y_analyseur, y_soft, p), p["k"], p["h"])
    i_gel = detecter_gel(y_analyseur)
    candidats = [i for i in (i_cusum, i_gel) if i is not None]
    alarme = min(candidats) if candidats else None
    valeur, source = y_analyseur.copy(), np.full(len(y_analyseur), "analyseur", dtype=object)
    absent = np.isnan(y_analyseur)
    defaut = np.zeros(len(y_analyseur), bool)
    if alarme is not None:
        defaut[alarme:] = True
    # Pic isolé de l'analyseur (écart > z_pic sigma) : on ne le publie pas, sans déclarer de panne.
    with np.errstate(invalid="ignore"):
        pic = np.abs(y_analyseur - y_soft - p["mu"]) > p.get("z_pic", 8.0) * p["sigma"]
    bascule = absent | defaut | pic
    valeur[bascule] = y_soft[bascule]
    source[bascule] = "logiciel"
    cause = None if alarme is None else ("gel" if alarme == i_gel else "cusum")
    return {"valeur": valeur, "source": source, "alarme": alarme, "cause": cause}
