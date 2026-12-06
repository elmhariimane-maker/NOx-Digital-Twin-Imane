# Rapport - Cheminées de raffinerie (NOx) - graine 102

| Modèle | R | RMSE | MAE | biais |
|---|---:|---:|---:|---:|
| Linéaire | 0.946 | 17.2 | 13.35 | 0.87 |
| MLP (retenu) | 0.997 | 4.202 | 2.977 | 0.313 |

| Critère | Valeur | Exigence | Verdict |
|---|---:|---|---|
| R sur le bloc de contrôle | 0.9969 | >= 0.9 | OK |
| RMSE | 4.202 | <= 15.0 | OK |
| Gain RMSE vs linéaire | 4.094 | >= 1.05 | OK |
| |biais| / écart-type de y | 0.005931 | <= 0.2 | OK |

**Verdict global : VALIDÉ**
