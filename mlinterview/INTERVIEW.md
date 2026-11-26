# Guía de entrevista — ML clásico (preguntas 1, 2 y 5)

Cómo usar este archivo: lee la respuesta corta, luego abre el test que la respalda.
Todos los números salen de `python -m mlinterview all`.

## 1. "La señal es el 5 % de la muestra y el resto fondo, ¿qué haces?"

**Respuesta corta (30 s):** primero cambio la métrica (PR-AUC, recall/precisión, coste), porque la
accuracy da 95 % sin detectar nada. Estratifico la partición y la validación cruzada. Pruebo pesos de
clase antes que remuestrear, y si remuestreo es solo en train. Elijo el umbral con el coste de cada
error y recalibro las probabilidades. Si es rarísimo, detección de anomalías.

| Afirmación | Test |
|---|---|
| La accuracy engaña; el azar en PR-AUC ≈ prevalencia | `test_accuracy_paradox_and_pr_auc_baseline` |
| Estratificar conserva el 5 % | `test_stratified_split_keeps_the_rare_class_proportion` |
| Remuestrear antes de partir infla la métrica | `test_resampling_before_splitting_inflates_the_score_through_leakage` |
| Pesos/remuestreo no mejoran el ranking | `test_weights_and_resampling_do_not_improve_the_ranking` |
| …mueven el punto de operación y descalibran | `test_weights_and_resampling_move_the_operating_point`, `..._distort_the_probabilities` |
| Umbral por coste (Bayes) | `test_cost_aware_threshold_beats_the_default_half` |
| Corrección de prior | `test_prior_correction_restores_calibration_after_class_weights` |
| Anomalías sin etiquetas | `test_isolation_forest_finds_heavy_tailed_events_a_linear_model_cannot` |

**Si te repreguntan:** "¿por qué no SMOTE?" — Genera puntos sintéticos que también descalibran y
no mejoran el ranking; con un buen umbral y pesos suele bastar. Se puede añadir como prueba, siempre dentro del fold.

## 2. "El cliente exige interpretabilidad (por qué este precio es X y el otro Y)"

**Respuesta corta:** empiezo con un modelo interpretable por diseño (GAM/EBM o lineal): el precio es
`base + efecto(superficie) + efecto(zona) + …`, exacto. Si necesito más precisión, boosting con
restricciones monótonas y Shapley para explicar cada predicción. Decido con datos: si la mejora no
justifica perder explicabilidad, me quedo con el simple.

| Afirmación | Test |
|---|---|
| Descomposición exacta | `test_gam_decomposition_is_exact` |
| Captura curvatura que la recta no | `test_gam_captures_the_curvature_a_linear_model_misses` |
| Diferencia entre dos precios = diferencia de efectos | `test_gam_explains_two_prices_by_the_difference_of_effects` |
| Monotonía respetada (y sin ella se rompe) | `test_monotone_boosting_respects_constraints_and_free_boosting_does_not` |
| Shapley: eficiencia, interacciones, variable ignorada | `test_shapley_*` |
| SHAP de un aditivo = sus contribuciones | `test_shap_of_an_additive_model_equals_its_own_exact_contributions` |
| Regla del modelo simple | `test_choose_simplest_within_tolerance_picks_the_interpretable_model` |

**Matiz que impresiona:** SHAP es una explicación *a posteriori*; con variables correlacionadas puede
repartir mérito de forma engañosa. Un modelo aditivo no necesita explicador.

## 5. "Tengo un conjunto de variables, ¿cómo hago una criba rápida?"

**Respuesta corta:** de lo barato a lo informativo: constantes y nulos → pares muy correlacionados
(me quedo con la más ligada al objetivo) → información mutua → importancia por permutación en
validación. Confirmo con CV que el modelo reducido no empeora, y la selección va *dentro* de cada fold.
Añado criterio de dominio (disponibilidad en producción, causalidad inversa).

| Afirmación | Test |
|---|---|
| Quita nulos y constantes | `test_drop_uninformative_removes_exactly_the_null_and_constant_columns` |
| Una de cada par redundante | `test_drop_correlated_keeps_exactly_one_of_each_redundant_pair` |
| Se queda la más relevante | `test_drop_correlated_keeps_the_column_more_related_to_the_target` |
| El modelo reducido rinde igual | `test_the_reduced_model_is_as_good_as_the_full_one` |
| Estabilidad entre folds | `test_stable_features_are_signal_and_unstable_ones_are_noise` |
| Selección fuera del CV engaña | `test_selecting_outside_the_cv_inflates_the_score_on_pure_noise` |

**Limitación honesta (visible en los tests):** el filtro por permutación deja pasar algún falso
positivo (2 variables de ruido en el demo). Es una criba rápida, no un oráculo; por eso se mide la estabilidad.
