"""Innovations : confiance, incertitude, explicabilité, flux pour le jumeau immersif."""
import json
from pathlib import Path
import numpy as np
from modeles import MLP


# ---------- Innovation 1 : intervalles de prédiction conformes ----------
def conforme_calibrer(residu_val, alpha=0.05):
    """Demi-largeur q telle qu'environ (1-alpha) des résidus de validation soient dans [-q, +q]."""
    e = np.abs(np.asarray(residu_val, float))
    e = e[~np.isnan(e)]
    n = len(e)
    rang = min(int(np.ceil((n + 1) * (1 - alpha))), n)
    return float(np.sort(e)[rang - 1])


def couverture(y, y_est, q):
    """Part des mesures qui tombent réellement dans [y_est - q, y_est + q]."""
    y, y_est = np.asarray(y, float), np.asarray(y_est, float)
    ok = ~(np.isnan(y) | np.isnan(y_est))
    return float(np.mean(np.abs(y[ok] - y_est[ok]) <= q))


def alarme_k_sur_n(hors, k=3, n=5):
    """Indice de la 1re alarme : au moins k mesures hors intervalle parmi les n dernières."""
    h = np.nan_to_num(np.asarray(hors, float))
    cumul = np.convolve(h, np.ones(n), mode="full")[:len(h)]
    idx = np.where(cumul >= k)[0]
    return int(idx[0]) if len(idx) else None


# ---------- Innovation 2 : comité de réseaux ----------
class Comite:
    """K MLP identiques sauf la graine. La moyenne estime ; la dispersion mesure le doute."""

    def __init__(self, k=5, cachees=11, graine=0):
        self.k, self.cachees, self.graine = k, cachees, graine

    def fit(self, R_a, y_a, R_v, y_v):
        self.membres = [MLP(self.cachees, graine=self.graine + i).fit(R_a, y_a, R_v, y_v)
                        for i in range(self.k)]
        return self

    def predict_avec_dispersion(self, X):
        P = np.column_stack([m.predict(X) for m in self.membres])
        return P.mean(axis=1), P.std(axis=1)

    def predict(self, X):
        return self.predict_avec_dispersion(X)[0]


# ---------- Innovation 3 : le point de fonctionnement est-il connu du modèle ? ----------
class DomaineMahalanobis:
    """Distance de Mahalanobis au nuage d'apprentissage ; seuil = quantile sur la validation."""

    def fit(self, R_a, R_v, quantile=0.995):
        A = np.asarray(R_a, float)
        self.m = A.mean(axis=0)
        self.P = np.linalg.pinv(np.cov(A, rowvar=False))   # pinv : entrées presque colinéaires
        self.seuil = float(np.quantile(self.d2(R_v), quantile))
        return self

    def d2(self, X):
        D = np.asarray(X, float) - self.m
        return np.einsum("ij,jk,ik->i", D, self.P, D)

    def score(self, X):
        """1 = bien connu ; tend vers 0 quand on s'éloigne de l'apprentissage."""
        return np.minimum(1.0, self.seuil / np.maximum(self.d2(X), 1e-12))


# ---------- Innovation 4 : indice de confiance 0-100 ----------
def indice_confiance(dispersion, score_domaine, disp_ref):
    """Le maillon le plus faible décide : aucun poids à régler, donc aucun réglage sur le contrôle."""
    s_disp = np.minimum(1.0, disp_ref / np.maximum(dispersion, 1e-12))
    return 100.0 * np.minimum(s_disp, score_domaine)


def niveau(icc, haut=70.0, bas=40.0):
    return np.where(icc >= haut, "haute", np.where(icc >= bas, "moyenne", "faible"))


# ---------- Innovation 5 : explicabilité ----------
def importance_permutation(modele, R_v, y_v, graine=0, repetitions=5):
    """Hausse de RMSE quand on casse le lien entre une entrée et la sortie (bloc de validation)."""
    rng = np.random.default_rng(graine)
    R = np.asarray(R_v, float)
    y = np.asarray(y_v, float)
    base = np.sqrt(np.mean((y - modele.predict(R)) ** 2))
    imp = {}
    for j, nom in enumerate(R_v.columns):
        hausses = []
        for _ in range(repetitions):
            Rp = R.copy()
            Rp[:, j] = rng.permutation(Rp[:, j])
            hausses.append(np.sqrt(np.mean((y - modele.predict(Rp)) ** 2)) - base)
        imp[nom] = float(np.mean(hausses))
    return dict(sorted(imp.items(), key=lambda kv: -kv[1]))


def sensibilite_locale(modele, R_ref, colonne, delta_rel=0.02):
    """Pente du modèle autour du point médian : signe et ordre de grandeur à comparer à la physique."""
    u0 = R_ref.median()
    pas = delta_rel * float(R_ref[colonne].std())
    haut, bas = u0.copy(), u0.copy()
    haut[colonne] += pas
    bas[colonne] -= pas
    import pandas as pd
    P = pd.DataFrame([bas, haut], columns=R_ref.columns)
    y = modele.predict(P)
    return float((y[1] - y[0]) / (2 * pas))


# ---------- Innovation 6 : flux pour le jumeau numérique immersif ----------
def exporter_flux(chemin, Ts_min, y_ana, y_soft, q_affiche, icc, source, alarme):
    """Écrit un JSON lisible par Unity ou par WebXR. JSON n'accepte pas NaN : -1 = absent."""
    def propre(v):
        return -1.0 if (v is None or np.isnan(v)) else round(float(v), 3)
    frames = []
    for i in range(len(y_soft)):
        frames.append({"t_h": round(i * Ts_min / 60, 3), "y_ana": propre(y_ana[i]),
                       "y_soft": propre(y_soft[i]), "bas": propre(y_soft[i] - q_affiche),
                       "haut": propre(y_soft[i] + q_affiche), "icc": propre(icc[i]),
                       "source": str(source[i]), "alarme": bool(alarme is not None and i >= alarme)})
    Path(chemin).write_text(json.dumps({"Ts_min": Ts_min, "frames": frames}), encoding="utf-8")
