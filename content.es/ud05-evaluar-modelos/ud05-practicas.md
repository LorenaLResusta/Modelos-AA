---
title: "UD05 · Prácticas"
weight: 2
bookToc: true
---

# UD05 · Prácticas

{{< ra "RA5:a,b,c,d,e,f" >}}

| Práctica | Tipo | Nivel | Horas | CE principales |
|---|---|---|--:|---|
| [5.1 Test, entrenamiento y validación](#práctica-51--test-entrenamiento-y-validación) | Guiada | ●○○ | 1,5 | RA5: a, b |
| [5.2 Validación cruzada](#práctica-52--validación-cruzada) | Guiada | ●●○ | 1,5 | RA5: c |
| [5.3 Parada temprana y versión guardada](#práctica-53--parada-temprana-y-versión-guardada) | Guiada | ●●○ | 1,5 | RA5: d |
| [5.4 Evaluación final con el test](#práctica-54--evaluación-final-con-el-test) | Autónoma | ●●○ | 1,5 | RA5: e |
| [Tarea del proyecto · El informe de evaluación](#tarea-del-proyecto--el-informe-de-evaluación) | Proyecto | ●●● | 2 | RA5: a, b, c, d, e, f |
| **Total** | | | **8 h** | |

---

## Práctica 5.1 · Test, entrenamiento y validación

{{< practica num="5.1" tipo="Guiada" duracion="1,5 h" nivel="1" ra="RA5: a, b" teo="5.1 5.2" entorno="Python 3.12 · scikit-learn" entrega="src/bicituria/modelos/particiones.py" >}}

{{< teoria "5.1" >}}

#### Objetivo

Definir un subconjunto de test y nuevas particiones de entrenamiento y validación que conserven la distribución de clases.

#### Desarrollo

{{% steps %}}

1. **Vaciado.** Une todas las horas de las estaciones con sensor en un solo conjunto (como si no trajera test) y separa un test del 20 % estratificado. Guárdalo en `datos/modelo/vaciado_test.parquet`.
2. **Comprueba** que la proporción de horas vacías es la misma en el conjunto completo y en el test. Repite sin `stratify` con cinco semillas y anota cómo varía.
3. **Entrenamiento y validación.** Divide el resto en entrenamiento (75 %) y validación (25 %) estratificados. Comprueba las proporciones de las tres partes.
4. **Demanda.** Explica por qué en la demanda el test son noviembre y diciembre y no un 20 % al azar. ¿Qué porcentaje del total supone? ¿Está entre el 10 y el 30 %?
5. **Función.** Deja en `particiones.py` una función `separar(df, objetivo, test=0.2, validacion=0.25, estratificar=True, semilla=2026)` con una prueba que compruebe tamaños y proporciones.

{{% /steps %}}

#### Lista de comprobación

- [ ] Test estratificado del 20 % guardado aparte.
- [ ] Efecto de no estratificar medido.
- [ ] Entrenamiento y validación con proporciones comprobadas.
- [ ] Justificación del test temporal y función probada.

---

## Práctica 5.2 · Validación cruzada

{{< practica num="5.2" tipo="Guiada" duracion="1,5 h" nivel="2" ra="RA5: c" teo="5.3" entorno="Python 3.12 · scikit-learn" entrega="cuadernos/p5_2-validacion-cruzada.ipynb" >}}

{{< teoria "5.2" >}}

#### Objetivo

Llevar a cabo la validación cruzada de los modelos, repitiendo el entrenamiento y la evaluación en cada partición.

#### Desarrollo

{{% steps %}}

1. **A mano.** Programa un bucle con `StratifiedKFold(5)` que, en cada pliegue, entrene tu mejor modelo de vaciado (canalización completa) y calcule AUC, exhaustividad y precisión. Muestra los cinco valores, la media y la desviación.
2. **Con `cross_validate`.** Repite con una línea y comprueba que da lo mismo.
3. **Fuga en la validación cruzada.** Escala las variables con todo el conjunto **antes** del bucle y compara los resultados. ¿Hay diferencia? ¿Por qué con PCA o con la codificación por objetivo sería peor?
4. **Temporal.** Para la demanda, aplica `TimeSeriesSplit(5)` a la serie de entrenamiento y dibuja qué fechas usa cada pliegue. Compara el MAE medio con un `KFold` desordenado.
5. **Repetida.** Con `RepeatedStratifiedKFold(5, 3)`, ¿cambian la media y la desviación?

{{% /steps %}}

#### Lista de comprobación

- [ ] Validación cruzada programada a mano y con cross_validate.
- [ ] Fuga por preparar fuera de la canalización analizada.
- [ ] Validación temporal dibujada y comparada.
- [ ] Validación cruzada repetida.

---

## Práctica 5.3 · Parada temprana y versión guardada

{{< practica num="5.3" tipo="Guiada" duracion="1,5 h" nivel="2" ra="RA5: d" teo="5.4" entorno="Python 3.12 · scikit-learn · joblib" entrega="cuadernos/p5_3-parada.ipynb + modelos/" >}}

{{< teoria "5.3" >}}

#### Objetivo

Decidir en qué iteración del entrenamiento se guarda la versión del modelo que se evaluará con el test.

#### Desarrollo

{{% steps %}}

1. **Red época a época.** Entrena tu mejor red de vaciado con `partial_fit` durante 100 épocas, guardando la AUC de entrenamiento y validación en cada una. Dibuja las dos curvas.
2. **Decide** la época que guardarías y por qué. Guarda esa versión con `joblib` junto a un JSON con variables de entrada, época, métrica de validación y versión de scikit-learn.
3. **Paciencia.** Implementa la parada con paciencia de 5, 10 y 20 épocas. ¿En qué época para cada una? ¿Coincide con tu elección?
4. **Potenciado.** Entrena un `HistGradientBoostingClassifier` con `early_stopping=True` y anota `n_iter_`. Dibuja la evolución con `validation_score_`.
5. **Cargar.** En un cuaderno nuevo, carga el modelo guardado y comprueba que da las mismas predicciones.

{{% /steps %}}

#### Lista de comprobación

- [ ] Curvas de aprendizaje por época.
- [ ] Versión elegida guardada con sus metadatos.
- [ ] Parada temprana con distintas paciencias.
- [ ] Potenciado con parada temprana y modelo recargado.

---

## Práctica 5.4 · Evaluación final con el test

{{< practica num="5.4" tipo="Autónoma" duracion="1,5 h" nivel="2" ra="RA5: e" teo="5.5 5.6" entorno="Python 3.12 · scikit-learn · seaborn" entrega="cuadernos/p5_4-test.ipynb" >}}

{{< teoria "5.4" >}}

#### Objetivo

Evaluar con el subconjunto de test cada modelo entrenado y validado en cada partición, con la media y la varianza de las métricas.

#### Desarrollo

{{% steps %}}

1. **Candidatos.** Elige tres modelos finalistas de vaciado y dos de demanda (de tu catálogo de la UD04), más sus líneas base.
2. **Validación cruzada común.** Pásalos todos por la misma validación cruzada con `return_estimator=True` y dibuja sus métricas por pliegue con diagramas de caja.
3. **Test.** Evalúa con el test los cinco modelos de cada pliegue de cada candidato y muestra en una tabla la media y la varianza de cada métrica.
4. **Validación frente a test.** Compara las medias de validación y test. ¿Alguna diferencia preocupante?
5. **Por grupos.** Calcula las métricas en test por barrio (demanda) y por estación (vaciado).
6. **Elige** un modelo para cada problema razonando con rendimiento, robustez, sencillez y coste.

{{% /steps %}}

#### Lista de comprobación

- [ ] Misma validación cruzada para todos los candidatos.
- [ ] Media y varianza en test de los modelos de cada pliegue.
- [ ] Validación y test comparados.
- [ ] Métricas por grupo y elección razonada.

---

## Tarea del proyecto · El informe de evaluación

{{< practica etiqueta="Proyecto" num="UD05" tipo="Proyecto" duracion="2 h" nivel="3" ra="RA5: a, b, c, d, e, f" teo="5.7" entorno="Markdown · Python 3.12" entrega="informes/evaluacion.md y los modelos guardados en modelos/" >}}

{{< teoria "5.P" >}}

Redacta `informes/evaluacion.md` con la estructura de la teoría: objetivo y métricas, datos y particiones (con el porcentaje de test), modelos evaluados con referencia a sus fichas de la UD04, resultados de la validación cruzada (tabla de medias y desviaciones y diagramas de caja), resultados en test (media y varianza, matriz de confusión, curva ROC, errores por grupo), análisis de robustez y conclusión con el modelo recomendado para cada problema, su umbral y sus limitaciones. Deja en `modelos/` los modelos elegidos con sus metadatos, listos para el módulo de Desarrollo de componentes software.
