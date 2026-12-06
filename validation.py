"""Étape 6 : valider sur le bloc de contrôle, jamais vu pendant la conception."""
import numpy as np
import pandas as pd


def metriques(y, y_est) -> dict:
    y, y_est = np.asarray(y, float).ravel(), np.asarray(y_est, float).ravel()
    ok = ~(np.isnan(y) | np.isnan(y_est))
    y, y_est = y[ok], y_est[ok]
    e = y - y_est
    return {"R": float(np.corrcoef(y, y_est)[0, 1]),
            "RMSE": float(np.sqrt(np.mean(e ** 2))),
            "MAE": float(np.mean(np.abs(e))),
            "biais": float(e.mean())}


def autocorrelation(e, retard: int) -> float:
    e = np.asarray(e, float) - np.mean(e)
    return float(np.sum(e[:-retard] * e[retard:]) / np.sum(e ** 2)) if retard else 1.0


def rappel_pics(y, y_est, quantile=0.95, tolerance=3) -> float:
    """Part des pics réels (top 5 %) que l'estimation signale aussi, à ± tolerance près."""
    y, y_est = np.asarray(y, float), np.asarray(y_est, float)
    seuil = np.quantile(y, quantile)
    signale = np.convolve(y_est > seuil, np.ones(2 * tolerance + 1), mode="same") > 0
    return float(np.mean(signale[y > seuil]))


def verdict(m: dict, m_ref: dict, sigma_y: float, crit: dict, nom_ref: str = "linéaire") -> pd.DataFrame:
    """Tableau critère / valeur / exigence / verdict, à recopier dans le rapport."""
    lignes = [
        ("R sur le bloc de contrôle", m["R"], f">= {crit['R_min']}", m["R"] >= crit["R_min"]),
        ("RMSE", m["RMSE"], f"<= {crit['RMSE_max']}", m["RMSE"] <= crit["RMSE_max"]),
        (f"Gain RMSE vs {nom_ref}", m_ref["RMSE"] / m["RMSE"], f">= {crit['gain_min']}",
         m_ref["RMSE"] / m["RMSE"] >= crit["gain_min"]),
        ("|biais| / écart-type de y", abs(m["biais"]) / sigma_y, f"<= {crit['biais_max']}",
         abs(m["biais"]) / sigma_y <= crit["biais_max"]),
    ]
    return pd.DataFrame(lignes, columns=["critere", "valeur", "exigence", "ok"])


def essai_echelon(procede, modele, X_ref: pd.DataFrame, colonnes_R, variations: dict, **kw) -> dict:
    """Même échelon appliqué au simulateur et au modèle : les gains ont-ils même signe et même ordre ?

    Valable pour un modèle statique (retards 0).
    """
    u0 = X_ref.median()
    u1 = u0.copy()
    for col, delta in variations.items():
        u1[col] += delta
    U = np.vstack([u0.to_numpy(), u1.to_numpy()])
    reel = procede.reponse(U, **kw)[:, 0]
    R = pd.DataFrame(U, columns=X_ref.columns)
    R.columns = [f"{c}(k-0)" for c in R.columns]
    estime = modele.predict(R[colonnes_R])
    ratio = (estime[1] - estime[0]) / (reel[1] - reel[0])
    return {"gain_reel": float(reel[1] - reel[0]), "gain_modele": float(estime[1] - estime[0]),
            "ratio": float(ratio), "ok": bool(0.5 <= ratio <= 2.0)}
