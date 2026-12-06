# Rapport - Cheminées de raffinerie (NOx) - graine 101

| Modèle | R | RMSE | MAE | biais |
|---|---:|---:|---:|---:|
| Linéaire | 0.973 | 16.03 | 12.57 | 1.26 |
| MLP (retenu) | 0.999 | 3.61 | 2.697 | 0.85 |

| Critère | Valeur | Exigence | Verdict |
|---|---:|---|---|
| R sur le bloc de contrôle | 0.9986 | >= 0.9 | OK |
| RMSE | 3.61 | <= 15.0 | OK |
| Gain RMSE vs linéaire | 4.441 | >= 1.05 | OK |
| |biais| / écart-type de y | 0.01274 | <= 0.2 | OK |

**Verdict global : VALIDÉ**
