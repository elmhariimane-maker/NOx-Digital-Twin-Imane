# Rapport - Cheminées de raffinerie (NOx) - graine 5

| Modèle | R | RMSE | MAE | biais |
|---|---:|---:|---:|---:|
| Linéaire | 0.973 | 12.71 | 9.75 | 0.15 |
| MLP (retenu) | 0.996 | 5.517 | 3.573 | 0.134 |

| Critère | Valeur | Exigence | Verdict |
|---|---:|---|---|
| R sur le bloc de contrôle | 0.9963 | >= 0.9 | OK |
| RMSE | 5.517 | <= 15.0 | OK |
| Gain RMSE vs linéaire | 2.303 | >= 1.05 | OK |
| |biais| / écart-type de y | 0.002447 | <= 0.2 | OK |

**Verdict global : NON VALIDÉ**
