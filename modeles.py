"""Étapes 4 et 5 : modèle linéaire de référence, puis MLP avec arrêt anticipé."""
import copy
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


class Lineaire:
    """Moindres carrés avec constante : y = b0 + b1 x1 + ... + bp xp."""

    def fit(self, X, y):
        A = np.c_[np.ones(len(X)), np.asarray(X, float)]
        self.coef, *_ = np.linalg.lstsq(A, np.asarray(y, float), rcond=None)
        return self

    def predict(self, X):
        return np.c_[np.ones(len(X)), np.asarray(X, float)] @ self.coef

    @property
    def n_parametres(self):
        return self.coef.size


class MLP:
    """MLP à une couche cachée. L'arrêt anticipé utilise le bloc de VALIDATION chronologique."""

    def __init__(self, cachees=10, graine=0, epoques_max=400, patience=40):
        self.cachees, self.graine = cachees, graine
        self.epoques_max, self.patience = epoques_max, patience

    def fit(self, X_a, y_a, X_v, y_v):
        # 1) normalisation calculée sur l'APPRENTISSAGE seulement (sinon : fuite d'information)
        self.sx = StandardScaler().fit(np.asarray(X_a, float))
        self.sy = StandardScaler().fit(np.asarray(y_a, float).reshape(-1, 1))
        A, V = self.sx.transform(np.asarray(X_a, float)), self.sx.transform(np.asarray(X_v, float))
        ya = self.sy.transform(np.asarray(y_a, float).reshape(-1, 1)).ravel()
        yv = self.sy.transform(np.asarray(y_v, float).reshape(-1, 1)).ravel()
        reseau = MLPRegressor(hidden_layer_sizes=(self.cachees,), activation="tanh",
                              learning_rate_init=0.004, batch_size=64, alpha=1e-4,
                              random_state=self.graine)
        # 2) une époque à la fois ; on garde les poids de la meilleure époque
        self.courbe, meilleur, attente = [], np.inf, 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for _ in range(self.epoques_max):
                reseau.partial_fit(A, ya)
                err = float(np.mean((reseau.predict(V) - yv) ** 2))
                self.courbe.append(err)
                if err < meilleur - 1e-5:
                    meilleur, attente = err, 0
                    poids = (copy.deepcopy(reseau.coefs_), copy.deepcopy(reseau.intercepts_))
                else:
                    attente += 1
                    if attente >= self.patience:
                        break
        reseau.coefs_, reseau.intercepts_ = poids      # 3) restauration
        self.reseau = reseau
        self.meilleure_epoque = int(np.argmin(self.courbe)) + 1
        return self

    def predict(self, X):
        brut = self.reseau.predict(self.sx.transform(np.asarray(X, float)))
        return self.sy.inverse_transform(brut.reshape(-1, 1)).ravel()

    @property
    def n_parametres(self):
        return int(sum(c.size for c in self.reseau.coefs_) + sum(b.size for b in self.reseau.intercepts_))
