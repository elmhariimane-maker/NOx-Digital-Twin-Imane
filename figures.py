"""Figures du rapport. Une fonction = une figure = un message."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

BLEU, ORANGE, VERT, ROUGE, ENCRE, GRIS = "#2C6E9B", "#D98A2B", "#2E7D64", "#C0533B", "#102A43", "#8A96A3"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#E3E7EC", "font.size": 9, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False})


def _sauver(fig, chemin):
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    plt.close(fig)
    return chemin


def exploration(X_brut, y_brut, colonnes, sortie, Ts_min, chemin):
    """Les données brutes telles que l'usine les livre : bruit, pics, trous, -9999."""
    n = min(1500, len(X_brut))
    t = np.arange(n) * Ts_min / 60
    fig, axes = plt.subplots(len(colonnes) + 1, 1, figsize=(9, 1.5 * (len(colonnes) + 1)), sharex=True)
    for ax, c in zip(axes, colonnes):
        ax.plot(t, X_brut[c].iloc[:n], color=BLEU, lw=0.7)
        ax.set_ylabel(c)
    axes[-1].plot(t, y_brut[sortie].iloc[:n], color=ORANGE, lw=0.7)
    axes[-1].set_ylabel(sortie)
    axes[-1].set_xlabel("Temps (h)")
    axes[0].set_title("Historique brut : remarquez les pics et les valeurs -9999")
    return _sauver(fig, chemin)


def comparaison_detecteurs(x, m3, mh, chemin):
    fig, ax = plt.subplots(figsize=(9, 2.8))
    k = np.arange(len(x))
    ax.plot(k, x, color=GRIS, lw=0.6, label="signal")
    ax.scatter(k[m3], x[m3], s=18, facecolors="none", edgecolors=ORANGE, label="règle 3σ")
    ax.scatter(k[mh], x[mh], s=6, color=ROUGE, label="Hampel glissant")
    ax.set(title="Valeurs aberrantes détectées", xlabel="Échantillon")
    ax.legend(ncol=3, loc="upper right")
    return _sauver(fig, chemin)


def barres_correlation(serie, chemin, titre):
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.bar(range(len(serie)), serie.values, color=BLEU)
    ax.set_xticks(range(len(serie)), serie.index, rotation=60, ha="right", fontsize=7)
    ax.set(title=titre, ylabel="|corrélation|")
    return _sauver(fig, chemin)


def courbe_apprentissage(courbe, meilleure, chemin):
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.plot(np.arange(1, len(courbe) + 1), courbe, color=BLEU)
    ax.axvline(meilleure, color=ROUGE, ls="--", lw=1, label=f"meilleure époque : {meilleure}")
    ax.set(title="Erreur de validation au fil des époques", xlabel="Époque", ylabel="MSE (normalisée)",
           yscale="log")
    ax.legend()
    return _sauver(fig, chemin)


def suivi(y_vrai, preds: dict, Ts_min, unite, sortie, chemin, n=500):
    n = min(n, len(y_vrai))
    t = np.arange(n) * Ts_min / 60
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(t, y_vrai[:n], color=ENCRE, lw=1.5, label="Valeur vraie (simulateur)")
    for (nom, p), c in zip(preds.items(), (ORANGE, BLEU, VERT)):
        ax.plot(t, p[:n], color=c, lw=1.1, label=nom)
    ax.set(title="Suivi sur le bloc de contrôle (données jamais vues)", xlabel="Temps (h)",
           ylabel=f"{sortie} ({unite})")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    return _sauver(fig, chemin)


def quatre_plot(e, Ts_min, unite, chemin):
    fig, ax = plt.subplots(2, 2, figsize=(9, 5.5))
    ax[0, 0].plot(np.arange(len(e)) * Ts_min / 60, e, color=BLEU, lw=0.6)
    ax[0, 0].axhline(0, color=GRIS)
    ax[0, 0].set(title="Séquence : dérive ?", xlabel="Temps (h)", ylabel=f"résidu ({unite})")
    ax[0, 1].scatter(e[:-1], e[1:], s=3, color=BLEU, alpha=0.5)
    ax[0, 1].set(title="Retard 1 : mémoire ?", xlabel="e(k)", ylabel="e(k+1)")
    ax[1, 0].hist(e, bins=50, color=BLEU)
    ax[1, 0].set(title="Histogramme : centré, en cloche ?", xlabel="résidu")
    (qt, qe), (a, b, _) = stats.probplot(e)
    ax[1, 1].scatter(qt, qe, s=3, color=BLEU)
    ax[1, 1].plot(qt, a * qt + b, color=ENCRE, lw=1)
    ax[1, 1].set(title="Droite de Henry : normal ?", xlabel="quantiles théoriques")
    return _sauver(fig, chemin)


def supervision(t_h, y_vrai, y_ana, publie, alarme, chemin, unite, sortie):
    fig, ax = plt.subplots(figsize=(9, 3.3))
    ax.plot(t_h, y_vrai, color=ENCRE, lw=1.2, label="Valeur vraie")
    ax.plot(t_h, y_ana, color=ORANGE, lw=0.9, label="Analyseur (pannes injectées)")
    ax.plot(t_h, publie, color=BLEU, lw=1.1, label="Valeur publiée")
    if alarme is not None:
        ax.axvline(t_h[alarme], color=ROUGE, ls="--", lw=1.2)
        ax.annotate("défaut déclaré", (t_h[alarme], ax.get_ylim()[1]), xytext=(4, -12),
                    textcoords="offset points", color=ROUGE, fontsize=8)
    ax.set(title="Maintenance puis biais de l'analyseur : bascule sur le capteur logiciel",
           xlabel="Temps (h)", ylabel=f"{sortie} ({unite})")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    return _sauver(fig, chemin)


def confiance(t_h, y_vrai, y_soft, bas, haut, icc, chemin, unite, sortie):
    """Innovation : estimation, intervalle conforme et indice de confiance sur le même graphique."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    a1.fill_between(t_h, bas, haut, color=GRIS, alpha=0.35, label="intervalle conforme 90 %")
    a1.plot(t_h, y_vrai, color=ENCRE, lw=1.2, label="Valeur vraie")
    a1.plot(t_h, y_soft, color=BLEU, lw=1.0, label="Capteur logiciel (comité)")
    a1.set(title="Estimation avec incertitude", ylabel=f"{sortie} ({unite})")
    a1.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=8)
    a2.plot(t_h, icc, color=ROUGE, lw=0.9)
    a2.axhline(70, color=GRIS, ls="--", lw=0.8)
    a2.axhline(40, color=GRIS, ls="--", lw=0.8)
    a2.set(title="Indice de confiance (seuils 70 et 40)", xlabel="Temps (h)", ylabel="ICC", ylim=(0, 105))
    return _sauver(fig, chemin)
