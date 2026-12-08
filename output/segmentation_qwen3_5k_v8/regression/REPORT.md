# VP pollution Elastic Net results

- Target: `visual_pollution_score_0_10`; sample: 5000 images across 20 cities (250–250 images per city).
- Primary raw-share model: repeated nested CV (10 × 5 outer folds); city-adjusted within folds.
- Raw model outer-CV: MAE 1.610, RMSE 1.968, R² 0.300, Spearman 0.571.
- City-only baseline: MAE 1.955, RMSE 2.323, R² 0.025.
- CLR sensitivity outer-CV: MAE 1.574, RMSE 1.929, R² 0.328, Spearman 0.567.
- Final raw model inner-CV choice: l1_ratio=0.10, lambda=0.215443.
- Stable elements under the pre-registered rule: 48.

Coefficients are conditional within-city associations, not causal effects. See the logbook for the interpretation rule.
