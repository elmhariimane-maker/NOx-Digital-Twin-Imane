"""Points de contrôle du tutoriel : python verifier.py 3        (vérifie les étapes 1 à 3)

Chaque étape doit afficher « OK » avant de passer à la suivante.
"""
import sys

import numpy as np
import pandas as pd


def etape1():
    from simulateurs import PROCEDES
    d = PROCEDES["nox"].generer(graine=0)
    assert d.X.shape == (4300, 18) and list(d.y_mesure.columns) == ["NOx"]
    assert d.Ts_min == 60.0


def etape2():
    import pretraitement as pt
    df = pd.DataFrame({"a": [1.0, -9999.0, 3.0]})
    copie = df.copy()
    assert pt.marquer_invalides(df)["a"].isna().tolist() == [False, True, False]
    pd.testing.assert_frame_equal(df, copie)                      # df intact
    x = np.random.default_rng(1).normal(0, 1, 1000)
    x[:200] = 6.0                                                 # 20 % de valeurs aberrantes
    assert pt.regle_3sigma(x)[:200].mean() < 0.5, "3 sigma doit être masquée ici"
    assert pt.hampel(x)[:200].mean() > 0.95, "Hampel doit résister au masquage"
    v = np.arange(30.0)
    v[5], v[10:20] = np.nan, np.nan
    r = pt.reparer(pd.DataFrame({"a": v}))["a"]
    assert r[5] == 5.0 and r[10:20].isna().all()                  # trou court comblé, trou long laissé


def etape3():
    import regresseurs as rg
    X = pd.DataFrame({"a": np.arange(10.0), "b": 100 + np.arange(10.0)})
    R = rg.construire_regresseurs(X, {"a": [0, 2], "b": [1]})
    assert list(R.columns) == ["a(k-0)", "a(k-2)", "b(k-1)"]
    assert R.loc[5].to_dict() == {"a(k-0)": 5.0, "a(k-2)": 3.0, "b(k-1)": 104.0}
    try:
        rg.construire_regresseurs(X, {"a": [-1]})
        raise AssertionError("un retard négatif doit être refusé")
    except ValueError:
        pass
    a, v, c = rg.decouper_chrono(np.arange(100), 0.5, 0.2)
    assert list(a) == list(range(50)) and list(c) == list(range(70, 100))


def etape4():
    from modeles import Lineaire
    x = np.random.default_rng(2).normal(0, 1, (200, 2))
    y = 2.0 + 3.0 * x[:, 0] - 1.0 * x[:, 1]
    m = Lineaire().fit(x, y)
    assert np.allclose(m.coef, [2.0, 3.0, -1.0]), m.coef


def etape5():
    from modeles import MLP, Lineaire
    rng = np.random.default_rng(3)
    x = rng.uniform(-2, 2, (1500, 1))
    y = np.sin(2 * x[:, 0]) + rng.normal(0, 0.05, 1500)        # relation non linéaire
    a, v, c = slice(0, 900), slice(900, 1200), slice(1200, 1500)
    mlp = MLP(10).fit(x[a], y[a], x[v], y[v])
    err_mlp = np.sqrt(np.mean((mlp.predict(x[c]) - y[c]) ** 2))
    err_lin = np.sqrt(np.mean((Lineaire().fit(x[a], y[a]).predict(x[c]) - y[c]) ** 2))
    assert err_mlp < 0.5 * err_lin, (err_mlp, err_lin)


def etape6():
    import validation as va
    m = va.metriques([30, 35, 40], [31, 33, 41])                # l'exercice du cours
    assert round(m["MAE"], 2) == 1.33 and round(m["RMSE"], 2) == 1.41


def etape7():
    import supervision as sv
    z = np.r_[np.zeros(100), np.full(100, 2.0)]                  # écart persistant à partir de 100
    alarme, _, _ = sv.cusum(z, k=1.0, h=20.0)
    assert alarme is not None and 100 <= alarme <= 125, alarme
    assert sv.cusum(np.zeros(300), 1.0, 20.0)[0] is None         # pas de fausse alarme


def etape8():
    """Contrôles de mes innovations (étape 9 du projet)."""
    import innovations as iv
    rng = np.random.default_rng(4)
    e = rng.normal(0, 1, 5000)
    q = iv.conforme_calibrer(e[:2500], 0.10)
    assert 0.85 <= iv.couverture(e[2500:], np.zeros(2500), q) <= 0.95       # couverture proche de 90 %
    h = np.zeros(100, bool)
    h[50:] = True
    assert iv.alarme_k_sur_n(h, 3, 5) == 52                                  # 3e point hors intervalle
    assert iv.alarme_k_sur_n(np.zeros(100, bool)) is None                    # pas de fausse alarme
    icc = iv.indice_confiance(np.array([1.0, 10.0]), np.array([1.0, 1.0]), 1.0)
    assert icc[0] == 100.0 and icc[1] < icc[0]                               # plus de doute = moins de confiance


ETAPES = [etape1, etape2, etape3, etape4, etape5, etape6, etape7, etape8]
if __name__ == "__main__":
    jusqua = int(sys.argv[1]) if len(sys.argv) > 1 else len(ETAPES)
    for i, f in enumerate(ETAPES[:jusqua], 1):
        f()
        print(f"Étape {i} : OK")
