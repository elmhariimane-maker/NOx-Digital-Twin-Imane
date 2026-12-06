# Rapport - Cheminées de raffinerie (NOx) - graine 0

| Modèle | R | RMSE | MAE | biais |
|---|---:|---:|---:|---:|
| Linéaire | 0.960 | 15.07 | 11.92 | -4.27 |
| MLP (retenu) | 0.997 | 4.107 | 3.26 | -0.722 |

| Critère | Valeur | Exigence | Verdict |
|---|---:|---|---|
| R sur le bloc de contrôle | 0.9972 | >= 0.9 | OK |
| RMSE | 4.107 | <= 15.0 | OK |
| Gain RMSE vs linéaire | 3.668 | >= 1.05 | OK |
| |biais| / écart-type de y | 0.01409 | <= 0.2 | OK |

**Verdict global : VALIDÉ**
