import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

import pretraitement as pt
import regresseurs as rg
import supervision as sv
import validation as va
import innovations as iv
from config import GRAINE, PROCEDE, REGLAGES
from modeles import MLP, Lineaire
from simulateurs import PROCEDES

st.set_page_config(page_title="Soft Sensor Digital Twin | Smart Plant", page_icon="🏭", layout="wide")
st.markdown("""
<style>
.main {background: linear-gradient(180deg,#0b1220 0%,#101b2e 100%);}
[data-testid="stSidebar"] {background:#111d30;}
h1,h2,h3,p,label {color:#edf4ff;}
div[data-testid="stMetric"] {background:#172840;padding:12px;border-radius:12px;border:1px solid #29415e;}
</style>
""", unsafe_allow_html=True)

st.title("🏭 SOFT SENSOR DIGITAL TWIN — ENSAM")
st.caption("Surveillance industrielle • Capteur logiciel validé • Comité de réseaux & Supervision CUSUM")

@st.cache_resource
def executer_chaine(proc_nom: str, seed: int):
    cfg = REGLAGES[proc_nom]
    sortie = cfg["sortie"]
    procede = PROCEDES[proc_nom]
    d = procede.generer(graine=seed)

    X_brut = pt.marquer_invalides(d.X)
    if cfg["fusion_pied"]:
        X_brut = X_brut.drop(columns=["u6_T_pied", "u7_T_pied"]).assign(
            u67_T_pied=X_brut[["u6_T_pied", "u7_T_pied"]].mean(axis=1))
    X_net, Y_net = pt.nettoyer(X_brut), pt.nettoyer(d.y_mesure)

    retards = cfg["retards"] or {c: cfg["retards_communs"] for c in X_net.columns}
    y_pub = Y_net[sortie].rename(f"{sortie}_pub")
    cible = Y_net[sortie].shift(-cfg["decalage_cible"])
    R_entrees, y = rg.aligner(rg.construire_regresseurs(X_net, retards), cible)
    idx_a, idx_v, idx_c = rg.decouper_chrono(R_entrees.index, *cfg["fractions"])
    corr = rg.correlations(R_entrees.loc[idx_a], y.loc[idx_a])
    garde = list(corr[corr > cfg["selection_corr"]].index) if cfg["selection_corr"] else list(R_entrees.columns)
    R_tout = rg.construire_regresseurs(X_net, retards, y_pub, cfg["retards_y"])
    garde += [c for c in R_tout.columns if c.startswith(f"{sortie}_pub")]
    R, y = rg.aligner(R_tout[garde], cible)
    idx_a, idx_v, idx_c = (np.intersect1d(R.index, i) for i in (idx_a, idx_v, idx_c))

    R_a, R_v, R_c = R.loc[idx_a], R.loc[idx_v], R.loc[idx_c]
    y_a, y_v = y.loc[idx_a], y.loc[idx_v]
    verite = d.y_vrai[sortie].loc[idx_c].to_numpy()

    lin = Lineaire().fit(R_a, y_a)
    mlp = MLP(cfg["cachees"], graine=seed).fit(R_a, y_a, R_v, y_v)
    com = iv.Comite(5, cfg["cachees"], graine=seed).fit(R_a, y_a, R_v, y_v)

    rmse_val = {
        "Linéaire": va.metriques(y_v, lin.predict(R_v))["RMSE"],
        "MLP": va.metriques(y_v, mlp.predict(R_v))["RMSE"],
        "Comité (5 MLP)": va.metriques(y_v, com.predict(R_v))["RMSE"],
    }
    chosen = min(rmse_val, key=rmse_val.get)

    p_v, d_v = com.predict_avec_dispersion(R_v)
    p_c, d_c = com.predict_avec_dispersion(R_c)
    metrics = va.metriques(verite, p_c)

    q90 = iv.conforme_calibrer(y_v - p_v, 0.10)
    dom = iv.DomaineMahalanobis().fit(R_a, R_v)
    disp_ref = float(np.quantile(d_v, 0.90))
    icc_c = iv.indice_confiance(d_c, dom.score(R_c), disp_ref)
    imp = iv.importance_permutation(com, R_v, y_v, graine=seed)

    v0, v1 = int(idx_v[0]), int(idx_v[-1]) + 1
    Rt = R_tout[garde]
    ok_t = Rt.notna().all(axis=1).to_numpy()
    p_t = np.full(len(Rt), np.nan)
    p_t[ok_t] = com.predict(Rt[ok_t])
    p_t = pd.Series(p_t).shift(cfg["decalage_cible"]).to_numpy()
    y_ana = pt.marquer_invalides(d.y_mesure)[sortie].to_numpy()
    y_ref = d.y_vrai[sortie].shift(cfg["decalage_cible"]).to_numpy()
    p_sup = sv.calibrer(y_ana[v0:v1] - p_t[v0:v1])

    c0 = int(idx_c[0])
    L = min(500, len(y_ana) - c0)
    sl = slice(c0, c0 + L)

    return {
        "titre": procede.titre, "sortie": sortie, "unite": d.meta["unite"], "Ts_min": d.Ts_min,
        "chosen": chosen, "scores": rmse_val, "metrics": metrics, "q90": q90, "icc_c": icc_c[:L],
        "imp": imp, "p_sup": p_sup, "y_ana_c": y_ana[sl], "y_ref_c": y_ref[sl], "y_soft_c": p_t[sl],
        "p_lin_c": lin.predict(R_c)[:L], "p_mlp_c": mlp.predict(R_c)[:L]
    }

with st.sidebar:
    st.header("Centre de contrôle")
    proc_sel = st.selectbox("Procédé industriel", list(REGLAGES.keys()), index=list(REGLAGES.keys()).index(PROCEDE))
    seed = st.number_input("Graine (Numéro étudiant)", min_value=0, max_value=99999999, value=int(GRAINE), step=1)
    scenario = st.selectbox("Scénario de panne (bloc contrôle)", [
        "Fonctionnement normal",
        "Panne analyseur — maintenance",
        "Dérive de l'analyseur",
        "Biais positif",
        "Analyseur bloqué (gel)"
    ])
    start_pct = st.slider("Début de la panne (%)", 10, 85, 40)
    duration_pct = st.slider("Durée de la panne (%)", 5, 50, 35)
    bias_sigma = st.slider("Amplitude défaut (× σ)", 1.0, 15.0, 5.0)
    show_uncertainty = st.checkbox("Afficher l'intervalle conforme 90 %", True)
    st.divider()

with st.spinner("Exécution du simulateur officiel et entraînement des modèles…"):
    res = executer_chaine(proc_sel, int(seed))

with st.sidebar:
    st.markdown("**RMSE Validation (chronologique)**")
    for nm, sc in res["scores"].items():
        st.write(f"{nm} : **{sc:.4g} {res['unite']}**")

y_ana = res["y_ana_c"].copy()
y_soft = res["y_soft_c"]
y_ref = res["y_ref_c"]
n_pts = len(y_ref)
t_h = np.arange(n_pts) * res["Ts_min"] / 60.0

start = int(n_pts * start_pct / 100)
duration = max(1, int(n_pts * duration_pct / 100))
amp = bias_sigma * res["p_sup"]["sigma"]

if scenario == "Panne analyseur — maintenance":
    y_ana = sv.injecter_defaut(y_ana, "maintenance", start, duration)
elif scenario == "Dérive de l'analyseur":
    y_ana = sv.injecter_defaut(y_ana, "derive", start, duration, amp * 2)
elif scenario == "Biais positif":
    y_ana = sv.injecter_defaut(y_ana, "biais", start, duration, amp)
elif scenario == "Analyseur bloqué (gel)":
    y_ana = sv.injecter_defaut(y_ana, "gel", start, duration)

sup = sv.superviser(y_ana, y_soft, res["p_sup"])
published = sup["valeur"]
alarme_idx = sup["alarme"]
bascule_count = int((sup["source"] == "logiciel").sum())
icc = res["icc_c"]

current = float(published[-1])
status = f"ALERTE ({sup['cause'].upper()})" if alarme_idx is not None else "NORMAL"

c1, c2, c3, c4 = st.columns(4)
c1.metric(f"{res['sortie']} publié", f"{current:.2f} {res['unite']}", status)
c2.metric("Indice de Confiance (ICC)", f"{icc[-1]:.0f}/100")
c3.metric("Points basculés sur logiciel", f"{bascule_count} / {n_pts}")
c4.metric("Meilleur modèle (val)", res["chosen"])

tabs = st.tabs(["📈 Surveillance CUSUM", "🧠 Validation IA", "🌐 Vue 3D Procédé", "🚨 Diagnostic & Export"])

with tabs[0]:
    st.subheader(f"{res['titre']} — Analyseur vs Capteur Logiciel")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t_h, y=y_ref, mode="lines", name="Vérité terrain (simulateur)", line=dict(color="#e7edf5", width=1.2)))
    fig.add_trace(go.Scatter(x=t_h, y=y_ana, mode="lines", name="Analyseur physique", line=dict(color="#f2a65a", width=1)))
    fig.add_trace(go.Scatter(x=t_h, y=published, mode="lines", name="Valeur publiée (superviseur)", line=dict(color="#43c6ac", width=1.8)))
    if show_uncertainty:
        q = res["q90"]
        fig.add_trace(go.Scatter(x=t_h, y=y_soft + q, mode="lines", line=dict(width=0), showlegend=False))
        fig.add_trace(go.Scatter(x=t_h, y=y_soft - q, mode="lines", fill="tonexty", fillcolor="rgba(91,145,210,.15)", line=dict(width=0), name="Intervalle conforme 90 %"))
    if alarme_idx is not None:
        fig.add_vline(x=t_h[alarme_idx], line_dash="dash", line_color="#ff5263", annotation_text=f"Alarme CUSUM/Gel ({t_h[alarme_idx]:.1f} h)")
    fig.update_layout(height=430, paper_bgcolor="#0b1220", plot_bgcolor="#101b2e", font_color="#edf4ff", xaxis_title="Temps (h)", yaxis_title=f"{res['sortie']} ({res['unite']})", legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)

with tabs[1]:
    st.subheader("Performances sur le bloc de contrôle (données jamais vues)")
    m = res["metrics"]
    a, b, c, d_col = st.columns(4)
    a.metric("R (Corrélation)", f"{m['R']:.4f}")
    b.metric("RMSE", f"{m['RMSE']:.3f} {res['unite']}")
    c.metric("MAE", f"{m['MAE']:.3f} {res['unite']}")
    d_col.metric("Biais", f"{m['biais']:.3f} {res['unite']}")
    imp_s = pd.Series(res["imp"]).sort_values().tail(10)
    fig_imp = go.Figure(go.Bar(x=imp_s.values, y=imp_s.index, orientation="h", marker_color="#43b8c8"))
    fig_imp.update_layout(height=360, paper_bgcolor="#0b1220", plot_bgcolor="#101b2e", font_color="#edf4ff", title="Importance par permutation (Top 10 régresseurs)", xaxis_title="Hausse de RMSE")
    st.plotly_chart(fig_imp, use_container_width=True)

with tabs[2]:
    st.subheader("Jumeau numérique — Représentation de l'unité")
    fig3d = go.Figure()
    fig3d.add_trace(go.Scatter3d(x=[0, 2, 2, 5, 5, 8], y=[0, 0, 0, 0, 0, 0], z=[0, 0, 2.8, 2.8, 0, 0], mode="lines", line=dict(color="#43b8c8", width=12), name="Ligne procédé"))
    fig3d.add_trace(go.Mesh3d(x=[1, 3, 3, 1, 1, 3, 3, 1], y=[-1, -1, 1, 1, -1, -1, 1, 1], z=[0, 0, 0, 0, 2.4, 2.4, 2.4, 2.4], i=[0, 0, 4, 4, 0, 0, 2, 2], j=[1, 2, 5, 6, 1, 5, 3, 7], k=[2, 3, 6, 7, 5, 4, 7, 6], opacity=.45, color="#d98b3a", name="Réacteur / Four"))
    fig3d.add_trace(go.Mesh3d(x=[6.5, 7.3, 7.3, 6.5, 6.5, 7.3, 7.3, 6.5], y=[-.5, -.5, .5, .5, -.5, -.5, .5, .5], z=[0, 0, 0, 0, 4, 4, 4, 4], i=[0, 0, 4, 4], j=[1, 2, 5, 6], k=[2, 3, 6, 7], opacity=.5, color="#8ba6c8", name="Colonne / Cheminée"))
    fig3d.add_trace(go.Scatter3d(x=[6.9], y=[0], z=[4.4], mode="markers+text", text=[f"Capteur {res['sortie']}"], textposition="top center", marker=dict(size=8, color="#ff5263"), name="Point de mesure"))
    fig3d.update_layout(height=450, scene=dict(bgcolor="#0b1220", xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)), paper_bgcolor="#0b1220", font_color="#edf4ff", margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig3d, use_container_width=True)

with tabs[3]:
    st.subheader("Paramètres de calibration CUSUM & Export")
    st.json(res["p_sup"])
    df_export = pd.DataFrame({"temps_h": t_h, "verite_terrain": y_ref, "analyseur": y_ana, "soft_sensor": y_soft, "valeur_publiee": published, "source": sup["source"], "icc": icc})
    st.download_button("Télécharger les résultats complets (CSV)", df_export.to_csv(index=False).encode("utf-8"), f"resultats_{proc_sel}_graine_{seed}.csv", "text/csv")
