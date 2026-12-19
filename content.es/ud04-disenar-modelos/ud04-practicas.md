---
title: "UD04 · Prácticas"
weight: 2
bookToc: true
---

# UD04 · Prácticas

{{< ra "RA4:a,b,c,d,e,f,g,h" >}}

| Práctica | Tipo | Nivel | Horas | CE principales |
|---|---|---|--:|---|
| [4.1 Líneas base y un primer árbol](#práctica-41--líneas-base-y-un-primer-árbol) | Guiada | ●○○ | 1,5 | RA4: a, d |
| [4.2 Bosques y potenciado](#práctica-42--bosques-y-potenciado) | Guiada | ●●○ | 2 | RA4: b, c |
| [4.3 SVM para el vaciado](#práctica-43--svm-para-el-vaciado) | Guiada | ●●○ | 1,5 | RA4: a, b, c |
| [4.4 Redes neuronales](#práctica-44--redes-neuronales) | Guiada | ●●○ | 2 | RA4: b, c |
| [4.5 Agrupar personas: k-medias y mezclas de gaussianas](#práctica-45--agrupar-personas-k-medias-y-mezclas-de-gaussianas) | Autónoma | ●●○ | 2 | RA4: a, c, d |
| [4.6 Métricas y decisión](#práctica-46--métricas-y-decisión) | Guiada | ●●○ | 2 | RA4: d, e, f |
| [Tarea del proyecto · El catálogo de modelos](#tarea-del-proyecto--el-catálogo-de-modelos) | Proyecto | ●●● | 2 | RA4: a, b, c, d, e, f, g, h |
| **Total** | | | **13 h** | |

---

## Práctica 4.1 · Líneas base y un primer árbol

{{< practica num="4.1" tipo="Guiada" duracion="1,5 h" nivel="1" ra="RA4: a, d" teo="4.1 4.2" entorno="Python 3.12 · scikit-learn" entrega="src/bicituria/modelos/base.py + cuadernos/p4_1-base.ipynb" >}}

{{< teoria "4.1" >}}

#### Objetivo

Plantear los problemas de BiciTuria según su tipo, construir líneas base y entrenar un primer modelo.

#### Desarrollo

{{% steps %}}

1. **Tipos.** Para los tres problemas del proyecto, escribe tipo, variable objetivo, variables de entrada (de tu documento de la UD01) y la métrica principal que usarás, con su motivo.
2. **Líneas base de la demanda.** Calcula en validación el MAE y el WAPE de: la media, la media por estación y hora del día, y el valor de la semana anterior (`lag_168`).
3. **Línea base del vaciado.** Calcula la exactitud, la precisión y la exhaustividad de predecir siempre «no se vacía» y de predecir «se vacía» cuando `bicis_ahora` ≤ 1.
4. **Un árbol.** Entrena un `DecisionTreeRegressor(max_depth=4)` para la demanda y dibújalo con `plot_tree`. Lee las tres primeras preguntas: ¿tienen sentido?
5. **Profundidad.** Entrena árboles de profundidad 2, 4, 8, 16 y sin límite y dibuja el MAE en entrenamiento y validación. Señala dónde empieza el sobreajuste.

{{% /steps %}}

#### Lista de comprobación

- [ ] Tipo, objetivo, entradas y métrica de cada problema.
- [ ] Tres líneas base de demanda y dos de vaciado.
- [ ] Árbol dibujado e interpretado.
- [ ] Curva de profundidad con el sobreajuste señalado.

---

## Práctica 4.2 · Bosques y potenciado

{{< practica num="4.2" tipo="Guiada" duracion="2 h" nivel="2" ra="RA4: b, c" teo="4.2 4.7" entorno="Python 3.12 · scikit-learn" entrega="cuadernos/p4_2-bosques.ipynb + informes/experimentos/" >}}

{{< teoria "4.2" >}}

#### Objetivo

Ensayar modelos programando experimentos que identifiquen las combinaciones de parámetros que dan mejores resultados.

#### Desarrollo

{{% steps %}}

1. **Número de árboles.** Entrena `RandomForestRegressor` con 10, 50, 100, 200 y 400 árboles (profundidad 12) y dibuja MAE de validación y tiempo frente al número de árboles.
2. **Búsqueda aleatoria.** Con `RandomizedSearchCV` (20 combinaciones, `cv=3`, una muestra de 100 000 filas), busca `n_estimators`, `max_depth`, `min_samples_leaf` y `max_features`. Guarda `cv_results_` en `informes/experimentos/bosque.csv`.
3. **Potenciado.** Repite con `HistGradientBoostingRegressor` buscando `learning_rate`, `max_iter`, `max_leaf_nodes` y `l2_regularization`.
4. **Análisis.** Con los CSV de resultados, dibuja el MAE según cada hiperparámetro. ¿Cuáles importan más?
5. **Comparación** en validación con las líneas base.

{{% /steps %}}

#### Lista de comprobación

- [ ] Efecto del número de árboles medido.
- [ ] Búsqueda de hiperparámetros del bosque registrada.
- [ ] Búsqueda del potenciado registrada.
- [ ] Hiperparámetros influyentes y comparación con las líneas base.

---

## Práctica 4.3 · SVM para el vaciado

{{< practica num="4.3" tipo="Guiada" duracion="1,5 h" nivel="2" ra="RA4: a, b, c" teo="4.3 4.6" entorno="Python 3.12 · scikit-learn" entrega="cuadernos/p4_3-svm.ipynb" >}}

{{< teoria "4.3" >}}

#### Objetivo

Elegir y ensayar una máquina de soporte vectorial para un problema de clasificación desequilibrado.

#### Desarrollo

{{% steps %}}

1. **Justifica** por qué una SVM puede encajar en el problema del vaciado a partir de tus gráficas (relación de `bicis_ahora` y la hora con el vaciado).
2. **Prepara** una canalización `StandardScaler → SVC` con una muestra estratificada de 20 000 horas de las estaciones con sensor.
3. **Rejilla.** Busca `kernel` (`linear`, `rbf`), `C` (0,1, 1, 10) y `gamma` (`scale`, 0,1, 1) con y sin `class_weight="balanced"`, puntuando por exhaustividad y por AUC.
4. **Fronteras.** Con solo dos variables (`bicis_ahora` y `hora_dia`), dibuja la frontera de decisión de una SVM lineal y otra radial.
5. **Tiempo.** Mide cuánto tarda entrenar con 5 000, 10 000 y 20 000 filas. ¿Qué harías con el conjunto completo?

{{% /steps %}}

#### Lista de comprobación

- [ ] Elección justificada con el análisis previo.
- [ ] Rejilla con dos métricas y pesos de clase.
- [ ] Fronteras dibujadas.
- [ ] Escalado del tiempo medido.

---

## Práctica 4.4 · Redes neuronales

{{< practica num="4.4" tipo="Guiada" duracion="2 h" nivel="2" ra="RA4: b, c" teo="4.5 4.7" entorno="Python 3.12 · scikit-learn" entrega="cuadernos/p4_4-redes.ipynb + informes/experimentos/red.csv" >}}

{{< teoria "4.4" >}}

#### Objetivo

Identificar combinaciones de parámetros de una red neuronal (tasa de aprendizaje, capas, neuronas y activación) mediante experimentos.

#### Desarrollo

{{% steps %}}

1. **Primera red.** Entrena un `MLPRegressor(hidden_layer_sizes=(32,))` para la demanda con las entradas escaladas y dibuja la curva de pérdida (`loss_curve_`).
2. **Tasa de aprendizaje.** Prueba 0,0001, 0,001, 0,01 y 0,1 y dibuja las cuatro curvas de pérdida juntas. Describe qué pasa con cada una.
3. **Capas y neuronas.** Prueba `(16,)`, `(64,)`, `(64, 32)`, `(128, 64, 32)` con la mejor tasa. Anota MAE de entrenamiento y validación y número de pesos de cada red.
4. **Activación.** Compara `relu`, `tanh` y `logistic` con la mejor arquitectura.
5. **Registro.** Guarda todas las combinaciones probadas en `informes/experimentos/red.csv` (capas, neuronas, activación, tasa, épocas, MAE, tiempo).
6. **Clasificación.** Aplica la mejor configuración, con `MLPClassifier`, al problema del vaciado.

{{% /steps %}}

#### Lista de comprobación

- [ ] Curvas de pérdida con cuatro tasas de aprendizaje.
- [ ] Arquitecturas comparadas.
- [ ] Activaciones comparadas.
- [ ] Registro de experimentos y aplicación a clasificación.

---

## Práctica 4.5 · Agrupar personas: k-medias y mezclas de gaussianas

{{< practica num="4.5" tipo="Autónoma" duracion="2 h" nivel="2" ra="RA4: a, c, d" teo="4.4 4.8" entorno="Python 3.12 · scikit-learn · seaborn" entrega="cuadernos/p4_5-grupos.ipynb" >}}

{{< teoria "4.5" >}}

#### Objetivo

Diseñar modelos de agrupamiento eligiendo el número de grupos y las métricas adecuadas.

#### Desarrollo

{{% steps %}}

1. **Representación.** Parte de la representación de personas recomendada en tu informe de reducción (UD02).
2. **K-medias.** Para *k* de 2 a 10, calcula inercia y silueta y dibuja las dos curvas. Propón un *k*.
3. **Mezclas de gaussianas.** Para 2 a 10 componentes y `covariance_type` `full` y `diag`, calcula el BIC. Propón un número de grupos.
4. **Comparar.** Con el número elegido, compara los grupos de los dos modelos (`adjusted_rand_score`) y dibújalos sobre la proyección de PCA.
5. **Interpretar.** Describe cada grupo con las variables originales (medianas) y ponle un nombre. ¿Qué haría BiciTuria con cada uno?
6. **Incertidumbre.** Con `predict_proba` de la mezcla, ¿cuántas personas tienen una pertenencia dudosa (ningún grupo por encima de 0,6)?

{{% /steps %}}

#### Lista de comprobación

- [ ] Elección de *k* con inercia y silueta.
- [ ] Elección con BIC en mezclas de gaussianas.
- [ ] Comparación de los dos agrupamientos.
- [ ] Grupos interpretados y pertenencias dudosas.

---

## Práctica 4.6 · Métricas y decisión

{{< practica num="4.6" tipo="Guiada" duracion="2 h" nivel="2" ra="RA4: d, e, f" teo="4.8 4.9" entorno="Python 3.12 · scikit-learn · matplotlib" entrega="cuadernos/p4_6-metricas.ipynb" >}}

{{< teoria "4.6" >}}

#### Objetivo

Identificar y calcular las métricas de regresión y clasificación y evaluar los modelos para decidir si se rediseñan o se crean otros.

#### Desarrollo

{{% steps %}}

1. **Regresión.** Para los mejores modelos de demanda, calcula MAE, RMSE, WAPE y R² en validación. Intenta calcular el MAPE: ¿qué ocurre? Calcula el MAPE solo en las horas con viajes y explica por qué es engañoso.
2. **Por grupos.** Calcula el MAE por barrio y por franja horaria. ¿Dónde falla más el modelo?
3. **Clasificación.** Para los mejores modelos de vaciado, matriz de confusión, tasas de falsos positivos y negativos, exactitud, precisión, exhaustividad, especificidad, F1 y AUC. Dibuja las curvas ROC juntas.
4. **Umbral.** Supón que un vaciado no detectado cuesta 5 veces más que una falsa alarma. Busca el umbral que minimiza el coste total en validación.
5. **Diagnóstico.** Para cada modelo, indica si hay subajuste o sobreajuste y decide: rediseñarlo (cómo) o crear otro desde cero (cuál y por qué).

{{% /steps %}}

#### Lista de comprobación

- [ ] Métricas de regresión, con el problema del MAPE explicado.
- [ ] Errores por grupo.
- [ ] Métricas de clasificación completas y curvas ROC.
- [ ] Umbral por coste y decisión razonada para cada modelo.

---

## Tarea del proyecto · El catálogo de modelos

{{< practica etiqueta="Proyecto" num="UD04" tipo="Proyecto" duracion="2 h" nivel="3" ra="RA4: a, b, c, d, e, f, g, h" teo="4.10" entorno="Python 3.12 · scikit-learn · Markdown" entrega="src/bicituria/modelos/ comentado e informes/modelos.md" >}}

{{< teoria "4.P" >}}

Reúne en `src/bicituria/modelos/` una función de entrenamiento por modelo finalista (al menos dos de demanda, dos de vaciado y uno de agrupamiento), **comentadas** con lo que hace cada parámetro y variable y cómo reutilizarlas en un problema parecido. Redacta `informes/modelos.md` con una **ficha de cada modelo** según la teoría, incluyendo una tabla con **todas las variantes probadas** (técnica, hiperparámetros, métrica en entrenamiento y validación) a partir de tus registros de experimentos, y la decisión tomada con cada una.
