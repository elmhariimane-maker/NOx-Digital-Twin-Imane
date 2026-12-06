import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="NOx Digital Twin | Smart Plant", page_icon="🏭", layout="wide")
st.markdown("""
<style>
.main {background: linear-gradient(180deg,#0b1220 0%,#101b2e 100%);}
[data-testid="stSidebar"] {background:#111d30;}
h1,h2,h3,p,label {color:#edf4ff;}
.metric-card {background:#172840;border:1px solid #29415e;padding:16px;border-radius:14px;}
.small-muted {color:#a9bad0;font-size:0.88rem;}
div[data-testid="stMetric"] {background:#172840;padding:12px;border-radius:12px;border:1px solid #29415e;}
</style>
""", unsafe_allow_html=True)

st.title("🏭 NOx DIGITAL TWIN")
st.caption("Smart Industrial Monitoring • Soft Sensor • Démonstrateur pédagogique interactif")
st.warning("MODE DÉMONSTRATION : les données affichées sont synthétiques. Pour l'évaluation académique, le simulateur officiel fourni par l'enseignant doit être intégré sans modification. Ce tableau de bord n'est pas un système de sécurité industrielle certifié.")

@st.cache_data
def make_data(n=1800, seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    # 18 variables d'exploitation simulées, corrélées et évoluant dans le temps.
    base = rng.normal(0, 1, (n, 18))
    for j in range(18):
        base[:, j] += 0.35*np.sin(t/(55+3*j) + j/3) + 0.00025*t*(1 if j%2 else -1)
    X = pd.DataFrame(base, columns=[f"Entrée_{i:02d}" for i in range(1,19)])
    y = (82 + 8*X.iloc[:,0] - 5*X.iloc[:,1] + 4*X.iloc[:,2] +
         3.5*np.tanh(X.iloc[:,3]*1.4) + 2.5*X.iloc[:,4]*X.iloc[:,5] +
         1.8*np.sin(X.iloc[:,6]) + 0.004*t + rng.normal(0, 3.0, n))
    return X, pd.Series(y, name="NOx")

@st.cache_resource
def train(seed=42):
    X, y = make_data(seed=seed)
    a, v = int(.65*len(X)), int(.82*len(X))
    # chronologie respectée : apprentissage, validation, test
    models = {
        "Random Forest": RandomForestRegressor(n_estimators=160, max_depth=10, min_samples_leaf=3, random_state=seed, n_jobs=-1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=160, max_depth=10, min_samples_leaf=3, random_state=seed, n_jobs=-1)
    }
    scores = {}
    for name, model in models.items():
        model.fit(X.iloc[:a], y.iloc[:a])
        pv = model.predict(X.iloc[a:v])
        scores[name] = mean_squared_error(y.iloc[a:v], pv)**0.5
    chosen = min(scores, key=scores.get)
    model = models[chosen]
    # final test block remains chronologically separate
    pt = model.predict(X.iloc[v:])
    yt = y.iloc[v:].to_numpy()
    metrics = {"RMSE": float(mean_squared_error(yt,pt)**0.5),
               "MAE": float(mean_absolute_error(yt,pt)),
               "R²": float(r2_score(yt,pt))}
    return X, y, model, chosen, scores, v, metrics

with st.spinner("Initialisation du jumeau numérique et entraînement des modèles…"):
    X, y, model, chosen, scores, split, metrics = train()

with st.sidebar:
    st.header("Centre de contrôle")
    seed = st.number_input("Graine de démonstration", min_value=1, max_value=9999, value=42, step=1)
    scenario = st.selectbox("Scénario industriel", ["Fonctionnement normal", "Panne analyseur — maintenance", "Dérive de l'analyseur", "Biais positif", "Analyseur bloqué"])
    start_pct = st.slider("Début du scénario (%)", 10, 90, 62)
    duration_pct = st.slider("Durée du scénario (%)", 5, 35, 15)
    bias = st.slider("Amplitude du biais (mg/Nm³)", 5, 80, 35)
    show_uncertainty = st.checkbox("Afficher l'intervalle d'incertitude", True)
    st.divider()
    st.markdown("**Modèles comparés**")
    for nm, sc in scores.items():
        st.write(f"{nm} — RMSE validation : **{sc:.2f}**")

# Optional seed refresh
if int(seed) != 42:
    X, y = make_data(seed=int(seed))
    a, v = int(.65*len(X)), int(.82*len(X))
    m1 = RandomForestRegressor(n_estimators=140,max_depth=10,min_samples_leaf=3,random_state=int(seed),n_jobs=-1).fit(X.iloc[:a],y.iloc[:a])
    m2 = ExtraTreesRegressor(n_estimators=140,max_depth=10,min_samples_leaf=3,random_state=int(seed),n_jobs=-1).fit(X.iloc[:a],y.iloc[:a])
    s1 = mean_squared_error(y.iloc[a:v],m1.predict(X.iloc[a:v]))**.5
    s2 = mean_squared_error(y.iloc[a:v],m2.predict(X.iloc[a:v]))**.5
    model = m1 if s1 <= s2 else m2
    chosen = "Random Forest" if s1 <= s2 else "Extra Trees"
    split = v
    test_pred = model.predict(X.iloc[v:])
    metrics = {"RMSE":float(mean_squared_error(y.iloc[v:],test_pred)**.5),"MAE":float(mean_absolute_error(y.iloc[v:],test_pred)),"R²":float(r2_score(y.iloc[v:],test_pred))}

pred = model.predict(X)
rng = np.random.default_rng(int(seed)+10)
analyzer = y.to_numpy() + rng.normal(0, 3.5, len(y))
start = int(len(y)*start_pct/100)
duration = max(1,int(len(y)*duration_pct/100))
end = min(len(y),start+duration)
if scenario == "Panne analyseur — maintenance":
    analyzer[start:end] = np.nan
elif scenario == "Dérive de l'analyseur":
    analyzer[start:end] += np.linspace(0,bias,end-start)
elif scenario == "Biais positif":
    analyzer[start:end] += bias
elif scenario == "Analyseur bloqué":
    analyzer[start:end] = analyzer[start]

# Calibration illustrative on validation residuals
val_res = y.iloc[int(.65*len(y)):split].to_numpy() - pred[int(.65*len(y)):split]
q = float(np.quantile(np.abs(val_res), .90))
low, high = pred-q, pred+q
resid = analyzer-pred
bad = np.isnan(analyzer) | (np.abs(resid)>max(3*q, 12))
published = np.where(bad,pred,analyzer)
confidence = np.clip(100*(1-np.abs(resid)/(4*q+1e-9)),0,100)
confidence[np.isnan(analyzer)] = 72
alarm_idx = np.where(bad)[0]
alarm_count = int(bad.sum())
current = float(published[-1])
status = "ALERTE" if bad[-1] else ("SURVEILLANCE" if confidence[-1] < 65 else "NORMAL")

c1,c2,c3,c4 = st.columns(4)
c1.metric("NOx publié", f"{current:.1f} mg/Nm³", status)
c2.metric("Confiance", f"{confidence[-1]:.0f}/100")
c3.metric("Événements détectés", f"{alarm_count}")
c4.metric("Modèle sélectionné", chosen)

tabs = st.tabs(["🌐 Jumeau numérique", "📈 Surveillance", "🧠 Intelligence artificielle", "🚨 Incidents", "📄 À propos"])

with tabs[0]:
    st.subheader("Vue 3D de l'installation")
    st.write("Représentation conceptuelle : alimentation → unité de combustion → cheminée instrumentée.")
    fig = go.Figure()
    # stylized plant components
    fig.add_trace(go.Scatter3d(x=[0,2,2,5,5,8],y=[0,0,0,0,0,0],z=[0,0,2.8,2.8,0,0],mode="lines",line=dict(color="#43b8c8",width=12),name="Ligne procédé"))
    fig.add_trace(go.Mesh3d(x=[1,3,3,1,1,3,3,1],y=[-1,-1,1,1,-1,-1,1,1],z=[0,0,0,0,2.4,2.4,2.4,2.4],i=[0,0,4,4,0,0,2,2],j=[1,2,5,6,1,5,3,7],k=[2,3,6,7,5,4,7,6],opacity=.45,color="#d98b3a",name="Four"))
    fig.add_trace(go.Mesh3d(x=[6.5,7.3,7.3,6.5,6.5,7.3,7.3,6.5],y=[-.5,-.5,.5,.5,-.5,-.5,.5,.5],z=[0,0,0,0,4,4,4,4],i=[0,0,4,4],j=[1,2,5,6],k=[2,3,6,7],opacity=.5,color="#8ba6c8",name="Cheminée"))
    fig.add_trace(go.Scatter3d(x=[6.9],y=[0],z=[4.4],mode="markers+text",text=["NOx sensor"],textposition="top center",marker=dict(size=8,color="#ff5263"),name="Capteur NOx"))
    fig.update_layout(height=480,scene=dict(xaxis_title="Longueur",yaxis_title="Largeur",zaxis_title="Hauteur",bgcolor="#0b1220",xaxis=dict(visible=False),yaxis=dict(visible=False),zaxis=dict(visible=False)),paper_bgcolor="#0b1220",font_color="#edf4ff",margin=dict(l=0,r=0,t=10,b=0),legend=dict(orientation="h"))
    st.plotly_chart(fig,use_container_width=True)
    st.info("Innovation : la vue du procédé est reliée à la surveillance logicielle et aux scénarios de panne. La scène 3D est une maquette conceptuelle, pas un jumeau physique calibré.")

with tabs[1]:
    st.subheader("Analyseur physique vs capteur logiciel")
    fig=go.Figure()
    t=np.arange(len(y))
    fig.add_trace(go.Scatter(x=t,y=y,mode="lines",name="Référence synthétique",line=dict(color="#e7edf5",width=1)))
    fig.add_trace(go.Scatter(x=t,y=analyzer,mode="lines",name="Analyseur physique simulé",line=dict(color="#f2a65a",width=1)))
    fig.add_trace(go.Scatter(x=t,y=published,mode="lines",name="Valeur publiée (bascule)",line=dict(color="#43c6ac",width=1.5)))
    if show_uncertainty:
        fig.add_trace(go.Scatter(x=t,y=high,mode="lines",line=dict(width=0),showlegend=False))
        fig.add_trace(go.Scatter(x=t,y=low,mode="lines",fill="tonexty",fillcolor="rgba(91,145,210,.15)",line=dict(width=0),name="Zone d'incertitude 90 %"))
    fig.add_vrect(x0=start,x1=end,fillcolor="red",opacity=.12,line_width=0,annotation_text="Scénario actif")
    fig.update_layout(height=420,paper_bgcolor="#0b1220",plot_bgcolor="#101b2e",font_color="#edf4ff",xaxis_title="Échantillon (temps)",yaxis_title="NOx (mg/Nm³)",legend=dict(orientation="h"),margin=dict(l=10,r=10,t=20,b=10))
    st.plotly_chart(fig,use_container_width=True)
    st.caption("L'intervalle est calibré sur le bloc de validation synthétique ; il ne constitue pas une garantie métrologique.")

with tabs[2]:
    st.subheader("Performance IA — test chronologique")
    a,b,c=st.columns(3)
    a.metric("RMSE",f"{metrics['RMSE']:.2f} mg/Nm³")
    b.metric("MAE",f"{metrics['MAE']:.2f} mg/Nm³")
    c.metric("R²",f"{metrics['R²']:.3f}")
    st.write(f"Modèle retenu : **{chosen}** (choix selon RMSE sur validation). Le bloc de test final n'est pas utilisé pour choisir le modèle.")
    imp=pd.Series(model.feature_importances_,index=X.columns).sort_values().tail(10)
    fig=go.Figure(go.Bar(x=imp.values,y=imp.index,orientation="h",marker_color="#43b8c8"))
    fig.update_layout(height=400,paper_bgcolor="#0b1220",plot_bgcolor="#101b2e",font_color="#edf4ff",xaxis_title="Importance",margin=dict(l=10,r=10,t=15,b=10))
    st.plotly_chart(fig,use_container_width=True)
    st.caption("Ces scores sont des résultats de démonstration générés localement. Ils ne doivent pas être présentés comme des résultats du simulateur officiel.")

with tabs[3]:
    st.subheader("Centre de gestion des incidents")
    if alarm_count:
        st.error(f"{alarm_count} points basculent vers le capteur logiciel dans le scénario actuel.")
    else:
        st.success("Aucune anomalie détectée dans le scénario actuel.")
    st.dataframe(pd.DataFrame([
        {"Événement":"Maintenance","Détection":"Perte de mesure","Réponse":"Bascule vers Soft Sensor"},
        {"Événement":"Dérive / biais","Détection":"Écart persistant au modèle","Réponse":"Alerte opérateur + valeur estimée"},
        {"Événement":"Gel","Détection":"Valeur répétée","Réponse":"Contrôle de cohérence"},
    ]),use_container_width=True,hide_index=True)
    st.download_button("Télécharger les données de démonstration (CSV)",pd.DataFrame({"temps":t,"NOx_reference_demo":y,"analyseur_demo":analyzer,"soft_sensor_demo":pred,"valeur_publiee":published,"confiance":confidence}).to_csv(index=False).encode("utf-8"),"nox_demo.csv","text/csv")

with tabs[4]:
    st.subheader("Périmètre et conformité académique")
    st.markdown("""
- **Sujet :** capteur logiciel pour estimer les NOx à partir de variables de fonctionnement.
- **Briques présentes dans le dossier :** nettoyage, régresseurs, modèles linéaire/MLP, validation chronologique, supervision, innovations et export JSON.
- **Interface :** tableau de bord Streamlit avec vue 3D conceptuelle, surveillance, IA, confiance et incidents.
- **Limite importante :** le fichier `simulateurs.py` officiel n'était pas dans l'archive reçue. Il ne peut pas être remplacé par un simulateur inventé pour prétendre à une conformité totale.
- **Pour l'évaluation :** copier le fichier `simulateurs.py` officiel dans le même dossier que `main.py`, puis exécuter `python verifier.py` et `python main.py`.
""")
    st.download_button("Exporter un extrait du flux du jumeau (JSON)",pd.DataFrame({"t":t,"nox_soft":pred,"confidence":confidence}).to_json(orient="records",force_ascii=False).encode("utf-8"),"flux_jumeau_demo.json","application/json")

st.divider()
st.caption("NOx Digital Twin • Démonstrateur pédagogique • Ne pas utiliser pour piloter une installation réelle.")
