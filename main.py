"""Chaîne complète de VOTRE capteur logiciel : python main.py

Données -> nettoyage -> régresseurs -> linéaire -> MLP -> validation -> supervision -> rapport
-> innovations (comité, intervalle conforme, domaine, indice de confiance, explicabilité, jumeau).
Tout est piloté par config.py (procédé, graine, retards, critères).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import figures as fg
import pretraitement as pt
import regresseurs as rg
import supervision as sv
import validation as va
from config import GRAINE, PROCEDE, REGLAGES
from modeles import MLP, Lineaire
from simulateurs import PROCEDES

parser = argparse.ArgumentParser()
parser.add_argument("--procede", default=PROCEDE, choices=list(REGLAGES))
parser.add_argument("--graine", type=int, default=GRAINE)
args = parser.parse_args()
PROCEDE, GRAINE = args.procede, args.graine          # la ligne de commande l'emporte sur config.py

cfg = REGLAGES[PROCEDE]
SORTIE = cfg["sortie"]
DOSSIER = Path("resultats") / f"{PROCEDE}_graine_{GRAINE}"
(DOSSIER / "figures").mkdir(parents=True, exist_ok=True)
F = DOSSIER / "figures"


def titre(texte):
    print(f"\n=== {texte} ===")


# ---------------------------------------------------------------- 1. Données
titre("ÉTAPE 1 - Données")
procede = PROCEDES[PROCEDE]
d = procede.generer(graine=GRAINE)
print(f"Procédé : {procede.titre}   Ts = {d.Ts_min} min   {len(d.X)} échantillons")
print(f"Entrées ({d.X.shape[1]}) : {list(d.X.columns)}")
print(f"Sorties : {list(d.y_mesure.columns)}   unité : {d.meta['unite']}")
brut = pd.concat([d.X, d.y_mesure], axis=1)
print(f"Valeurs -9999 : {int((brut == pt.TAG_INVALIDE).sum().sum())}   NaN : {int(brut.isna().sum().sum())}")
fg.exploration(d.X, d.y_mesure, list(d.X.columns[:3]), SORTIE, d.Ts_min, F / "01_exploration.png")

# ---------------------------------------------------------------- 2. Nettoyage
titre("ÉTAPE 2 - Nettoyage")
col = d.X.columns[0]
x = pt.marquer_invalides(d.X[[col]])[col].to_numpy()
vrai = d.masques[col].to_numpy() & ~np.isnan(x)             # pics seulement (tags déjà retirés)
m3, mh, mhg = pt.regle_3sigma(x), pt.hampel(x), pt.hampel_glissant(x)
for nom, m in (("Règle 3 sigma", m3), ("Hampel global", mh), ("Hampel glissant", mhg)):
    s = pt.score_detection(m, vrai)
    print(f"{nom:16s} précision {s['precision']:.2f} rappel {s['rappel']:.2f} signalés {s['signales']}")
fg.comparaison_detecteurs(x[:1500], m3[:1500], mhg[:1500], F / "02_detecteurs.png")
X_brut = pt.marquer_invalides(d.X)
if cfg["fusion_pied"]:                                        # C4 : deux capteurs redondants -> une variable
    X_brut = X_brut.drop(columns=["u6_T_pied", "u7_T_pied"]).assign(
        u67_T_pied=X_brut[["u6_T_pied", "u7_T_pied"]].mean(axis=1))
X_net, Y_net = pt.nettoyer(X_brut), pt.nettoyer(d.y_mesure)
print(f"NaN restants après nettoyage : X = {int(X_net.isna().sum().sum())}, y = {int(Y_net.isna().sum().sum())}")

# ---------------------------------------------------------------- 3. Régresseurs
titre("ÉTAPE 3 - Régresseurs et découpage")
retards = cfg["retards"] or {c: cfg["retards_communs"] for c in X_net.columns}
y_pub = Y_net[SORTIE].rename(f"{SORTIE}_pub")
cible = Y_net[SORTIE].shift(-cfg["decalage_cible"])          # réalignement si l'analyseur est en retard
R_entrees, y = rg.aligner(rg.construire_regresseurs(X_net, retards), cible)
idx_a, idx_v, idx_c = rg.decouper_chrono(R_entrees.index, *cfg["fractions"])
corr = rg.correlations(R_entrees.loc[idx_a], y.loc[idx_a])    # calculée sur l'APPRENTISSAGE seulement
print("Régresseurs les plus corrélés :", ", ".join(f"{k} ({v:.2f})" for k, v in corr.head(5).items()))
fg.barres_correlation(corr.head(20), F / "03_correlations.png", "Corrélation régresseur / sortie (apprentissage)")
garde = list(corr[corr > cfg["selection_corr"]].index) if cfg["selection_corr"] else list(R_entrees.columns)
R_tout = rg.construire_regresseurs(X_net, retards, y_pub, cfg["retards_y"])
garde += [c for c in R_tout.columns if c.startswith(f"{SORTIE}_pub")]   # NARX : y publié en entrée
R, y = rg.aligner(R_tout[garde], cible)
idx_a, idx_v, idx_c = (np.intersect1d(R.index, i) for i in (idx_a, idx_v, idx_c))
print(f"{R.shape[1]} régresseurs retenus, {len(R)} lignes valides")
print(f"Blocs : apprentissage {len(idx_a)}, validation {len(idx_v)}, contrôle {len(idx_c)}")

R_a, R_v, R_c = R.loc[idx_a], R.loc[idx_v], R.loc[idx_c]
y_a, y_v = y.loc[idx_a], y.loc[idx_v]
verite = d.y_vrai[SORTIE].loc[idx_c].to_numpy()                # ÉVALUATION UNIQUEMENT

# ---------------------------------------------------------------- 4. Linéaire
titre("ÉTAPE 4 - Modèle linéaire de référence")
lin = Lineaire().fit(R_a, y_a)
p_lin = lin.predict(R_c)
m_lin = va.metriques(verite, p_lin)
print(f"Linéaire ({lin.n_parametres} paramètres) : " + " ".join(f"{k} {v:.4g}" for k, v in m_lin.items()))

# ---------------------------------------------------------------- 5. MLP
titre("ÉTAPE 5 - Réseau MLP avec arrêt anticipé")
mlp = MLP(cfg["cachees"], graine=GRAINE).fit(R_a, y_a, R_v, y_v)
p_mlp = mlp.predict(R_c)
m_mlp = va.metriques(verite, p_mlp)
print(f"MLP {R.shape[1]}-{cfg['cachees']}-1 ({mlp.n_parametres} paramètres), meilleure époque "
      f"{mlp.meilleure_epoque}/{len(mlp.courbe)} : " + " ".join(f"{k} {v:.4g}" for k, v in m_mlp.items()))
fg.courbe_apprentissage(mlp.courbe, mlp.meilleure_epoque, F / "05_apprentissage.png")

# Choix du nombre de neurones, sur la VALIDATION (jamais sur le contrôle)
print("Choix du nombre de neurones (RMSE de validation) :")
tab_neurones = {}
for h in (2, 4, 8, 11, 16, 24):
    mh_ = MLP(h, graine=GRAINE).fit(R_a, y_a, R_v, y_v)
    tab_neurones[h] = va.metriques(y_v, mh_.predict(R_v))["RMSE"]
    print(f"{h:3d} neurones {mh_.n_parametres:4d} paramètres   RMSE validation {tab_neurones[h]:.4g}")

# ---------------------------------------------------------------- 6. Validation
titre("ÉTAPE 6 - Validation")
rmse_val = {"Linéaire": va.metriques(y_v, lin.predict(R_v))["RMSE"], "MLP": va.metriques(y_v, mlp.predict(R_v))["RMSE"]}
retenu = min(rmse_val, key=rmse_val.get)
modele = {"Linéaire": lin, "MLP": mlp}[retenu]
p_ret = modele.predict(R_c)
m_ret = va.metriques(verite, p_ret)
print(f"RMSE sur la validation : linéaire {rmse_val['Linéaire']:.4g}, MLP {rmse_val['MLP']:.4g} -> retenu : {retenu}")
if cfg["reference"] == "analyseur":                           # C4 : se contenter de la dernière valeur publiée
    m_ref = va.metriques(verite, Y_net[SORTIE].loc[idx_c].to_numpy())
    print("Référence = analyseur seul (valeur retardée) : " + " ".join(f"{k} {v:.4g}" for k, v in m_ref.items()))
else:
    m_ref = m_lin
tab = va.verdict(m_ret, m_ref, float(np.std(verite)), cfg["criteres"],
                 "analyseur retardé" if cfg["reference"] == "analyseur" else "linéaire")
print(tab.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
e = verite - p_ret
print(f"Autocorrélation du résidu au retard 1 : {va.autocorrelation(e, 1):.3f}")
print(f"Rappel des pics (top 5 %) : linéaire {va.rappel_pics(verite, p_lin):.2f}, MLP {va.rappel_pics(verite, p_mlp):.2f}")
fg.suivi(verite, {"Linéaire": p_lin, "MLP": p_mlp}, d.Ts_min, d.meta["unite"], SORTIE, F / "06_suivi.png")
fg.quatre_plot(e, d.Ts_min, d.meta["unite"], F / "06_4plot.png")
echelons = []
if cfg["retards_communs"] == [0] and not cfg["retards_y"]:         # essai valable pour un modèle statique
    for libelle, var in (("+1 t/h sur FO1 à FO3", {"FO1": 1, "FO2": 1, "FO3": 1}),
                         ("+2 kNm3/h sur FG1 à FG4", {"FG1": 2, "FG2": 2, "FG3": 2, "FG4": 2})):
        r = va.essai_echelon(procede, modele, X_net.loc[idx_a], list(R.columns), var)
        echelons.append({"essai": libelle, **r})
        print(f"Échelon {libelle} : gain réel {r['gain_reel']:.2f}, modèle {r['gain_modele']:.2f}, "
              f"ratio {r['ratio']:.2f} -> {'OK' if r['ok'] else 'ÉCHEC'}")


# ---------------------------------------------------------------- 6b. Extension NOx : moyenne réglementaire
def moyenne_reglementaire(y_analyseur, y_soft=None, taux_min=0.80):
    """Moyenne mensuelle sur données horaires : valide si au moins 80 % des heures sont acquises."""
    y_analyseur = np.asarray(y_analyseur, float)
    presentes = ~np.isnan(y_analyseur)
    taux = float(presentes.mean())
    if y_soft is None:
        return {"taux": taux, "valide": taux >= taux_min, "moyenne": float(np.nanmean(y_analyseur))}
    complet = np.where(presentes, y_analyseur, y_soft)       # heures manquantes comblées
    return {"taux": taux, "valide": True, "moyenne": float(complet.mean())}


if PROCEDE == "nox":
    titre("EXTENSION NOx - Moyenne réglementaire mensuelle")
    mois = idx_c[-720:]                                          # les 720 dernières heures du contrôle
    y_mois = Y_net.loc[mois, SORTIE].to_numpy(copy=True)
    rng = np.random.default_rng(GRAINE + 1000)
    perdu = np.zeros(len(mois), bool)
    while perdu.mean() < 0.30:                                   # 30 % d'heures perdues, par paquets
        debut = int(rng.integers(0, max(len(mois) - 60, 1)))
        perdu[debut:debut + int(rng.integers(24, 60))] = True
    y_mois[perdu] = np.nan
    vraie = float(d.y_vrai.loc[mois, SORTIE].mean())
    brute = moyenne_reglementaire(y_mois)
    comblee = moyenne_reglementaire(y_mois, modele.predict(R.loc[mois]))
    print(f"Heures acquises : {brute['taux']:.0%} -> rapport valide sans capteur : {brute['valide']}")
    print(f"Erreur sur la moyenne : sans capteur {100*abs(brute['moyenne']-vraie)/vraie:.2f} %, "
          f"avec capteur {100*abs(comblee['moyenne']-vraie)/vraie:.2f} %")

# ---------------------------------------------------------------- 7. Supervision
titre("ÉTAPE 7 - Supervision en service")
# Le modèle de supervision ne doit PAS recevoir l'analyseur qu'il surveille (cas NARX).
if cfg["retards_y"]:
    cols_s = [c for c in garde if not c.startswith(f"{SORTIE}_pub")]   # entrées seules (NMA)
    R_s_tout = R_tout[cols_s]
    R_s, y_s = rg.aligner(R_s_tout, cible)
    a_s, v_s = np.intersect1d(R_s.index, idx_a), np.intersect1d(R_s.index, idx_v)
    mod_sup = MLP(cfg["cachees"], graine=GRAINE).fit(R_s.loc[a_s], y_s.loc[a_s], R_s.loc[v_s], y_s.loc[v_s])
    print("Supervision : modèle NMA séparé (il ne doit pas recevoir l'analyseur qu'il surveille)")
else:
    R_s_tout, mod_sup = R_tout[garde], modele
soft = np.full(len(R_s_tout), np.nan)
ok = R_s_tout.notna().all(axis=1).to_numpy()
soft[ok] = mod_sup.predict(R_s_tout[ok])
soft = pd.Series(soft).shift(cfg["decalage_cible"]).to_numpy()   # ce que l'analyseur publiera
y_ana = pt.marquer_invalides(d.y_mesure)[SORTIE].to_numpy()
y_ref = d.y_vrai[SORTIE].shift(cfg["decalage_cible"]).to_numpy()

v0, v1 = int(idx_v[0]), int(idx_v[-1]) + 1
p = sv.calibrer(y_ana[v0:v1] - soft[v0:v1])
print(f"Calibration sur la validation : mu = {p['mu']:.3g}, sigma = {p['sigma']:.3g}, h = {p['h']:.1f}")
c0 = int(idx_c[0])
L = min(1000, len(y_ana) - c0)
sl = slice(c0, c0 + L)
nominal = sv.superviser(y_ana[sl], soft[sl], p)
print(f"Rejeu sans panne : alarme = {nominal['alarme']} (None = aucune fausse alarme)")
t0, duree = int(0.4 * L), int(0.4 * L)
PANNES = (("maintenance", 0), ("biais", 5 * p["sigma"]), ("derive", 12 * p["sigma"]), ("gel", 0))
bilan_pannes = {}
for type_d, amp in PANNES:
    y_deg = sv.injecter_defaut(y_ana[sl], type_d, t0, duree, amp)
    r = sv.superviser(y_deg, soft[sl], p)
    fen = slice(t0, t0 + duree)
    if type_d == "maintenance":
        detectee, delai = bool(np.all(r["source"][fen] == "logiciel")), 0
    else:
        detectee = r["alarme"] is not None and r["alarme"] >= t0
        delai = (r["alarme"] - t0) if detectee else None
    rmse_pub = float(np.sqrt(np.nanmean((r["valeur"][fen] - y_ref[sl][fen]) ** 2)))
    rmse_seul = (float(np.sqrt(np.nanmean((y_deg[fen] - y_ref[sl][fen]) ** 2))) if type_d != "maintenance" else None)
    bilan_pannes[type_d] = {"detectee": detectee, "delai_ech": delai, "rmse_publie": rmse_pub,
                            "rmse_analyseur_seul": rmse_seul}
    print(f"{type_d:12s} détectée {'oui' if detectee else 'NON'} délai {delai} éch. "
          f"RMSE publié {rmse_pub:.3g} RMSE analyseur seul {rmse_seul if rmse_seul is None else round(rmse_seul, 3)}")
y_demo = sv.injecter_defaut(y_ana[sl], "maintenance", int(0.2 * L), int(0.15 * L))
y_demo = sv.injecter_defaut(y_demo, "biais", int(0.6 * L), L, 5 * p["sigma"])
demo = sv.superviser(y_demo, soft[sl], p)
fg.supervision(np.arange(L) * d.Ts_min / 60, y_ref[sl], y_demo, demo["valeur"], demo["alarme"],
               F / "07_supervision.png", d.meta["unite"], SORTIE)

# ---------------------------------------------------------------- 8. Rapport
titre("ÉTAPE 8 - Rapport")
valide = bool(tab["ok"].all()) and nominal["alarme"] is None and all(b["detectee"] for b in bilan_pannes.values())
bilan = {"procede": PROCEDE, "graine": GRAINE, "blocs": [len(idx_a), len(idx_v), len(idx_c)],
         "regresseurs": garde, "retenu": retenu, "rmse_validation": rmse_val,
         "neurones_rmse_validation": tab_neurones,
         "lineaire": m_lin, "mlp": m_mlp, "criteres": tab.to_dict("records"), "echelons": echelons,
         "supervision": {"calibration": p, "fausse_alarme_nominal": nominal["alarme"], "pannes": bilan_pannes},
         "valide": valide}
(DOSSIER / "metriques.json").write_text(json.dumps(bilan, indent=1, default=float), encoding="utf-8")
lignes = [f"# Rapport - {procede.titre} - graine {GRAINE}", "",
          "| Modèle | R | RMSE | MAE | biais |", "|---|---:|---:|---:|---:|"]
for nom, m in (("Linéaire", m_lin), ("MLP", m_mlp)):
    nom = nom + (" (retenu)" if nom == retenu else "")
    lignes.append(f"| {nom} | {m['R']:.3f} | {m['RMSE']:.4g} | {m['MAE']:.4g} | {m['biais']:.3g} |")
lignes += ["", "| Critère | Valeur | Exigence | Verdict |", "|---|---:|---|---|"]
lignes += [f"| {r.critere} | {r.valeur:.4g} | {r.exigence} | {'OK' if r.ok else 'ÉCHEC'} |" for r in tab.itertuples()]
lignes += ["", f"**Verdict global : {'VALIDÉ' if valide else 'NON VALIDÉ'}**", ""]
(DOSSIER / "rapport.md").write_text("\n".join(lignes), encoding="utf-8")
print(f"Rapport écrit dans {DOSSIER}   VERDICT : {'VALIDÉ' if valide else 'NON VALIDÉ'}")

# ---------------------------------------------------------------- 9. Innovations
import innovations as iv  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

titre("ÉTAPE 9 - Innovations")
com = iv.Comite(5, cfg["cachees"], graine=GRAINE).fit(R_a, y_a, R_v, y_v)
p_v, d_v = com.predict_avec_dispersion(R_v)             # validation : calibrage uniquement
p_c, d_c = com.predict_avec_dispersion(R_c)             # contrôle : verdict uniquement
m_com = va.metriques(verite, p_c)
print("Comité :", " ".join(f"{k} {v:.4g}" for k, v in m_com.items()), f"(MLP seul : RMSE {m_mlp['RMSE']:.4g})")

q90 = iv.conforme_calibrer(y_v - p_v, 0.10)             # intervalle affiché à l'opérateur
q99 = iv.conforme_calibrer(y_v - p_v, 0.01)             # intervalle utilisé pour l'alarme
y_c = y.loc[idx_c]
cov90, cov99 = iv.couverture(y_c, p_c, q90), iv.couverture(y_c, p_c, q99)
print(f"Intervalles : q90 = {q90:.4g}, q99 = {q99:.4g}")
print(f"Couverture sur le contrôle : 90 % -> {cov90:.3f}   99 % -> {cov99:.3f}")

dom = iv.DomaineMahalanobis().fit(R_a, R_v)
disp_ref = float(np.quantile(d_v, 0.90))
icc = iv.indice_confiance(d_c, dom.score(R_c), disp_ref)
err_abs = np.abs(y_c.to_numpy() - p_c)
rho = float(spearmanr(icc, err_abs).statistic)
print(f"Spearman(ICC, |erreur|) = {rho:.3f}   (négatif attendu)")
niv = iv.niveau(icc)
par_niveau = {}
for nom in ("haute", "moyenne", "faible"):
    m = niv == nom
    par_niveau[nom] = {"points": int(m.sum()), "erreur_moyenne": float(err_abs[m].mean()) if m.any() else None}
    print(f"confiance {nom:8s} : {m.sum():5d} points, erreur moyenne "
          f"{par_niveau[nom]['erreur_moyenne'] if m.any() else float('nan'):.3g}")

imp = iv.importance_permutation(com, R_v, y_v, graine=GRAINE)
print("Importance par permutation (top 5) :", {k: round(v, 3) for k, v in list(imp.items())[:5]})
sens = {c: iv.sensibilite_locale(com, R_a, c) for c in list(imp)[:5]}
print("Sensibilité locale (top 5) :", {k: round(v, 3) for k, v in sens.items()})

# Supervision avec le comité : alarme CUSUM et alarme k sur n, sur le même banc d'essai
Rt = R_tout[garde]
ok_t = Rt.notna().all(axis=1).to_numpy()
p_t, disp_t, dom_t = (np.full(len(Rt), np.nan) for _ in range(3))
p_t[ok_t], disp_t[ok_t] = com.predict_avec_dispersion(Rt[ok_t])
dom_t[ok_t] = dom.score(Rt[ok_t])
icc_t = iv.indice_confiance(disp_t, dom_t, disp_ref)
p_sup = sv.calibrer(y_ana[v0:v1] - p_t[v0:v1])
with np.errstate(invalid="ignore"):
    fa_kn = iv.alarme_k_sur_n(np.abs(y_ana[sl] - p_t[sl]) > q99)
print(f"Rejeu sans panne : fausse alarme k sur n = {fa_kn} (None = aucune)")
bilan_kn = {}
for type_d, amp in PANNES:
    y_deg = sv.injecter_defaut(y_ana[sl], type_d, t0, duree, amp)
    with np.errstate(invalid="ignore"):
        a_kn = iv.alarme_k_sur_n(np.abs(y_deg - p_t[sl]) > q99)
    a_cu = sv.superviser(y_deg, p_t[sl], p_sup)["alarme"]
    bilan_kn[type_d] = {"cusum": a_cu, "k_sur_n": a_kn}
    print(f"{type_d:12s} alarme CUSUM {a_cu}   alarme k sur n {a_kn}   (début de panne : {t0})")

demo_c = sv.superviser(y_demo, p_t[sl], p_sup)
iv.exporter_flux(DOSSIER / "flux_jumeau.json", d.Ts_min, y_demo, p_t[sl], q90, icc_t[sl],
                 demo_c["source"], demo_c["alarme"])
fg.confiance(np.arange(L) * d.Ts_min / 60, y_ref[sl], p_t[sl], p_t[sl] - q90, p_t[sl] + q90, icc_t[sl],
             F / "09_confiance.png", d.meta["unite"], SORTIE)
bilan["innovations"] = {"comite": m_com, "q90": q90, "q99": q99, "couverture_90": cov90, "couverture_99": cov99,
                        "spearman_icc_erreur": rho, "par_niveau": par_niveau, "fausse_alarme_k_sur_n": fa_kn,
                        "pannes_cusum_vs_k_sur_n": bilan_kn,
                        "importance_permutation": imp, "sensibilite_locale": sens}
(DOSSIER / "metriques.json").write_text(json.dumps(bilan, indent=1, default=float), encoding="utf-8")
print(f"Flux du jumeau numérique écrit : {DOSSIER / 'flux_jumeau.json'}")
