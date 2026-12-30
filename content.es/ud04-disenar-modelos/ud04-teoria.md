---
title: "UD04 · Teoría"
weight: 1
bookToc: true
---

# UD04 · Diseñar y ensayar modelos

## Resumen del tema

Con las variables elegidas y comprobadas, llega el momento de **diseñar modelos**. En esta unidad conoces las técnicas que cita el BOE (árboles de decisión y bosques, máquinas de soporte vectorial, mezclas de gaussianas, k-medias y redes neuronales), aprendes a elegirlas según el análisis previo, a ensayarlas con experimentos que prueben combinaciones de hiperparámetros, a escoger las métricas adecuadas a cada problema, a decidir si un modelo merece rediseñarse o hay que empezar de cero y a dejar código comentado y documentación de cada variante.

{{< ra "RA4:a,b,c,d,e,f,g,h" >}}

> [!TIP]
> **Desde cero.** Diseñar un modelo se parece a cocinar con una receta nueva: eliges los ingredientes (variables), el método (técnica), ajustas temperatura y tiempo (hiperparámetros), pruebas el resultado con una forma clara de juzgarlo (métrica), y apuntas cada intento en un cuaderno para saber qué funcionó y repetirlo.

### Objetivos de aprendizaje

- Identificar el tipo de problema y construir una línea base.
- Conocer el funcionamiento y los hiperparámetros principales de árboles, bosques, SVM, mezclas de gaussianas, k-medias y redes neuronales.
- Elegir técnicas según el análisis exploratorio y visual.
- Programar experimentos que busquen las mejores combinaciones de hiperparámetros.
- Seleccionar e interpretar métricas de regresión, clasificación y agrupamiento.
- Evaluar los modelos y decidir entre rediseñarlos o crear otros nuevos.
- Comentar el código y documentar los modelos y sus variantes.

---

## 1. Del problema al diseño

Lo primero es saber **qué tipo de problema** es, porque decide las técnicas y las métricas:

| Tipo | Qué se predice | En BiciTuria | Familia de técnicas |
|---|---|---|---|
| **{{< g "regresion" "Regresión" >}}** | un número | viajes de la próxima hora | árboles, bosques, potenciado, SVM (SVR), redes, modelos lineales |
| **{{< g "clasificacion" "Clasificación" >}}** | una categoría | ¿se vaciará la estación? | árboles, bosques, SVM, redes, regresión logística |
| **{{< g "agrupamiento" "Agrupamiento" >}}** | grupos sin etiqueta | tipos de personas abonadas | k-medias, mezclas de gaussianas, clustering jerárquico |

Antes de entrenar nada complejo se construye una **{{< g "linea_base" "línea base" >}}**: un modelo trivial que cualquier modelo serio debe superar. En regresión, predecir siempre la media o el valor de la misma hora de la semana anterior; en clasificación, predecir siempre la clase mayoritaria. Si un bosque aleatorio no mejora a «lo mismo que la semana pasada», algo falla.

```python
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.metrics import mean_absolute_error

base = DummyRegressor(strategy="mean").fit(X_tr, y_tr)
print("MAE media:", mean_absolute_error(y_va, base.predict(X_va)))
print("MAE semana pasada:", mean_absolute_error(y_va, va["lag_168"]))
```

En scikit-learn todos los modelos funcionan igual: se crean con sus **{{< g "hiperparametro" "hiperparámetros" >}}**, se entrenan con `fit(X, y)` y predicen con `predict(X)` (y `predict_proba(X)` para probabilidades en clasificación). Eso permite cambiar de técnica cambiando una línea.

{{< practicas "4.1" >}}

## 2. Árboles de decisión y bosques aleatorios

Un **{{< g "arbol" "árbol de decisión" >}}** aprende una secuencia de preguntas sobre las variables («¿bicis ahora ≤ 2?», «¿hora entre 7 y 9?») que dividen los datos en grupos cada vez más homogéneos. Cada hoja da una predicción: la media (regresión) o la clase más frecuente (clasificación). Son fáciles de entender y dibujar, no necesitan escalar las variables y captan relaciones no lineales e interacciones, pero un árbol profundo **se sobreajusta** con facilidad.

Un **{{< g "bosque" "bosque aleatorio" >}}** entrena muchos árboles, cada uno con una muestra distinta de filas y de variables, y promedia sus predicciones. Pierde la facilidad de lectura de un árbol, pero es mucho más preciso y estable. El **potenciado de gradiente** (*gradient boosting*, como `HistGradientBoostingRegressor`, XGBoost o LightGBM) entrena los árboles uno detrás de otro, cada uno corrigiendo los errores de los anteriores; con datos tabulares suele dar los mejores resultados.

| Hiperparámetro | Qué controla | Efecto |
|---|---|---|
| `max_depth` | profundidad máxima de cada árbol | más profundo: más detalle y más riesgo de sobreajuste |
| `min_samples_leaf` | ejemplos mínimos por hoja | más alto: árbol más simple y estable |
| `n_estimators` | **número de árboles** del bosque | más árboles: más estable pero más lento (mejora hasta estabilizarse) |
| `max_features` | variables consideradas en cada división | menos: árboles más distintos entre sí |
| `learning_rate`, `max_iter` (potenciado) | tamaño de cada corrección y número de árboles | compensación entre los dos |

{{< ilustra id="ud02-arbol" alt="Árbol de decisión para saber si habrá bicis libres. Primero pregunta si llueve: si sí, habrá bicis. Si no, pregunta si es hora punta: si sí, no habrá; si no, habrá." pie="Se empieza arriba y cada respuesta lleva a una rama." >}}

{{< practicas "4.2" >}}

## 3. Máquinas de soporte vectorial

Una **{{< g "svm" "máquina de soporte vectorial" >}}** busca la frontera que separa las clases dejando el **mayor margen** posible hasta los puntos más cercanos (los vectores de soporte). Con una **función núcleo** (*kernel*) como la radial (`rbf`), proyecta implícitamente los datos a un espacio donde una frontera recta equivale a una curva en el original. Existe también para regresión (SVR).

| Hiperparámetro | Qué controla |
|---|---|
| `kernel` | forma de la frontera: `linear`, `rbf`, `poly` |
| `C` | cuánto se castigan los errores: alto, frontera ajustada (riesgo de sobreajuste); bajo, margen amplio |
| `gamma` (rbf) | alcance de la influencia de cada punto: alto, fronteras muy retorcidas |
| `class_weight="balanced"` | da más peso a la clase minoritaria |

Las SVM **necesitan variables escaladas** y son lentas con muchos ejemplos (su coste crece más que proporcionalmente): con cientos de miles de filas se usa una muestra, `LinearSVC` o se reserva para conjuntos medianos.

{{< ilustra id="ud04-svm" alt="Máquina de soporte vectorial: entre las dos clases caben muchas rectas. Se elige la que deja el pasillo más ancho. Los puntos que tocan el borde son los vectores soporte." pie="Gana la recta con el pasillo más ancho. Los que tocan el borde la sujetan." >}}

{{< practicas "4.3" >}}

## 4. K-medias y mezclas de gaussianas

Para agrupar sin etiquetas:

- **{{< g "kmeans" "K-medias" >}}** reparte los ejemplos en *k* grupos: coloca *k* centros, asigna cada punto al más cercano, recalcula los centros como la media de sus puntos y repite hasta que no cambian. Es rápido y sencillo, pero supone grupos redondos y de tamaño parecido, es sensible a la escala (hay que estandarizar) y **hay que elegir *k*** (`n_clusters`).
- Un **{{< g "gmm" "modelo de mezcla de gaussianas" >}}** (GMM) supone que los datos vienen de *k* distribuciones normales, cada una con su centro y su forma (elipses de cualquier orientación), y da para cada ejemplo la **probabilidad** de pertenecer a cada grupo. Es más flexible que k-medias. Sus hiperparámetros son `n_components` (el número de grupos) y `covariance_type` (la forma permitida).

Para elegir el número de grupos se prueban varios valores y se miran el **coeficiente de {{< g "silueta" "silueta" >}}** (cuánto más cerca está cada punto de su grupo que del vecino; cuanto más alto, mejor), la inercia de k-medias (método del codo) o el **BIC** de las mezclas de gaussianas (más bajo es mejor). Pero la decisión final depende también de si los grupos **tienen sentido** para el negocio.

```python
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=2026).fit(Z)
    gm = GaussianMixture(n_components=k, covariance_type="full", random_state=2026).fit(Z)
    print(k, round(silhouette_score(Z, km.labels_), 3), round(gm.bic(Z)))
```

{{< ilustra id="ud04-kmedias" alt="k-medias en tres pasos. Uno, se ponen centros al azar. Dos, cada punto se va con el centro más cercano. Tres, el centro se mueve a la media de sus puntos. Se repite hasta que no cambia nada." pie="Asignar y mover, asignar y mover, hasta que nada cambia." >}}

{{< practicas "4.4" >}}

## 5. Redes neuronales

Una **{{< g "red_neuronal" "red neuronal" >}}** está formada por **capas** de neuronas. Cada neurona calcula una suma ponderada de sus entradas, le aplica una **{{< g "activacion" "función de activación" >}}** no lineal y pasa el resultado a la capa siguiente. Entrenar es ajustar los pesos para reducir el error, paso a paso, con un algoritmo de descenso por el gradiente; cada pasada completa por los datos es una **{{< g "epoca" "época" >}}**.

Para datos tabulares pequeños, scikit-learn ofrece `MLPRegressor` y `MLPClassifier` (perceptrón multicapa). Sus hiperparámetros son justo los que menciona el BOE:

| Hiperparámetro | En scikit-learn | Valores habituales |
|---|---|---|
| **Número de capas y de neuronas por capa** | `hidden_layer_sizes=(64, 32)` → dos capas ocultas de 64 y 32 | de 1 a 3 capas; de 16 a 256 neuronas |
| **Activación de las capas ocultas** | `activation` | `relu` (por defecto), `tanh`, `logistic` |
| **{{< g "tasa_aprendizaje" "Tasa de aprendizaje" >}}** | `learning_rate_init` | 0,0001-0,01 |
| Regularización | `alpha` | 0,0001-0,01 |
| Épocas y parada temprana | `max_iter`, `early_stopping=True` | hasta que deje de mejorar en validación |

```python
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

red = make_pipeline(
    StandardScaler(),                         # las redes necesitan entradas escaladas
    MLPClassifier(hidden_layer_sizes=(32, 16), activation="relu",
                  learning_rate_init=0.001, alpha=1e-4,
                  early_stopping=True, max_iter=300, random_state=2026))
red.fit(X_tr, y_tr)
```

Una tasa de aprendizaje demasiado alta hace que el error oscile o explote; demasiado baja, que el entrenamiento no termine nunca. Por eso es casi siempre el primer hiperparámetro que se ajusta. Las redes grandes, para imágenes o texto, se programan con PyTorch o Keras en [Desarrollo de componentes software](https://lorenalresusta.github.io/Componentes-AA/).

{{< practicas "4.5" >}}

## 6. Elegir la técnica a partir del análisis

No hay un modelo que sea siempre el mejor. La elección parte de lo que mostraron el análisis exploratorio y las gráficas de las unidades anteriores:

| Lo que muestra el análisis | Técnicas que encajan |
|---|---|
| Relaciones casi lineales, pocas variables | modelo lineal o logístico como referencia |
| Relaciones no lineales, interacciones, variables de tipos mezclados | árboles, bosques, potenciado |
| Fronteras complejas, conjunto mediano, variables escaladas | SVM con núcleo radial |
| Muchas variables numéricas, mucho volumen, relaciones complejas | redes neuronales |
| Grupos redondos y parecidos en la proyección | k-medias |
| Grupos alargados o solapados, o interesa la probabilidad de pertenencia | mezclas de gaussianas |
| Clase muy desequilibrada | modelos con `class_weight`, y métricas adecuadas (sección 8) |
| Hay que explicar cada decisión | árbol poco profundo, modelos lineales |

En la práctica se eligen **dos o tres candidatas** razonadas y se comparan con experimentos.

{{< practicas "4.6" >}}

## 7. Ensayar: experimentos con hiperparámetros

Ensayar un modelo es entrenarlo con distintas combinaciones de hiperparámetros y comparar los resultados en **validación** (nunca en test). Las estrategias:

- **{{< g "rejilla" "Búsqueda en rejilla" >}}** (`GridSearchCV`): prueba todas las combinaciones de una lista. Exhaustiva, pero el número de pruebas crece muy rápido.
- **Búsqueda aleatoria** (`RandomizedSearchCV`): prueba un número fijo de combinaciones al azar. Con el mismo tiempo suele encontrar resultados tan buenos como la rejilla.
- **Búsqueda por fases** (`HalvingGridSearchCV`) o bayesiana (biblioteca Optuna): dedican más tiempo a las combinaciones prometedoras.

```python
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import randint

busqueda = RandomizedSearchCV(
    RandomForestRegressor(random_state=2026, n_jobs=-1),
    {"n_estimators": randint(50, 400), "max_depth": [6, 10, 16, None],
     "min_samples_leaf": randint(1, 50)},
    n_iter=20, cv=3, scoring="neg_mean_absolute_error", random_state=2026)
busqueda.fit(X_tr, y_tr)
resultados = pd.DataFrame(busqueda.cv_results_).sort_values("rank_test_score")
resultados.to_csv("informes/experimentos/bosque.csv", index=False)
```

Todo experimento se **registra**: modelo, hiperparámetros, variables, datos usados, métrica en entrenamiento y validación, tiempo y fecha. Basta con un CSV o con `cv_results_`; en proyectos grandes se usan herramientas como MLflow, que verás en [Explotación de servicios de procesamiento y analítica](https://lorenalresusta.github.io/Analitica-Datos/). Sin registro no se puede saber qué combinación dio aquel buen resultado de hace una semana.

> [!TIP]
> **Cambia una cosa cada vez.** Si cambias tres hiperparámetros y mejora, no sabrás cuál ha sido.

{{< practicas "4.7" >}}

## 8. Elegir las métricas

La **{{< g "metrica" "métrica" >}}** se elige según el problema y las consecuencias de cada error, **antes** de ver los resultados.

**Regresión**:

| Métrica | Qué mide | Cuándo |
|---|---|---|
| **{{< g "mae" "MAE" >}}** | error medio en unidades (viajes) | fácil de explicar, robusta a atípicos |
| **RMSE** | raíz del error cuadrático medio | castiga más los errores grandes |
| **{{< g "mape" "MAPE" >}}** (desviación porcentual) | error medio en % del valor real | la que pide el BOE para ventas; **no funciona con valores reales 0** |
| **WAPE** | suma de errores / suma de valores reales, en % | alternativa porcentual cuando hay muchos ceros, como la demanda horaria |
| **R²** | proporción de la variabilidad explicada | comparar con la media (0) y el modelo perfecto (1) |

**Clasificación**, a partir de la **{{< g "confusion" "matriz de confusión" >}}** (VP, FP, FN, VN):

| Métrica | Fórmula | Pregunta que responde |
|---|---|---|
| Exactitud (*accuracy*) | (VP + VN) / total | ¿qué proporción acierta? Engaña con clases desequilibradas |
| **{{< g "precision" "Precisión" >}}** | VP / (VP + FP) | cuando avisa de que se vaciará, ¿cuántas veces es verdad? |
| **{{< g "exhaustividad" "Exhaustividad" >}}** o sensibilidad | VP / (VP + FN) | de las estaciones que se vacían, ¿cuántas detecta? |
| **{{< g "especificidad" "Especificidad" >}}** | VN / (VN + FP) | de las que no se vacían, ¿cuántas reconoce? |
| Tasa de falsos positivos | FP / (FP + VN) = 1 − especificidad | ¿cuántas falsas alarmas da? |
| Tasa de falsos negativos | FN / (FN + VP) = 1 − exhaustividad | ¿cuántos vaciados se le escapan? |
| F1 | media armónica de precisión y exhaustividad | equilibrio entre las dos |
| **{{< g "roc" "AUC de la curva ROC" >}}** | área bajo la curva de exhaustividad frente a falsos positivos | calidad del modelo para todos los umbrales; 0,5 es azar |

En BiciTuria, no detectar una estación que se va a vaciar (falso negativo) deja a gente sin bici; una falsa alarma (falso positivo) manda una furgoneta de reequilibrado sin necesidad. Cuál es peor es una **decisión de negocio** que determina la métrica y el **umbral** de decisión (por defecto 0,5, pero se puede mover).

**Agrupamiento**: silueta, índice de Davies-Bouldin y, sobre todo, la interpretación de los grupos.

{{< animacion titulo="La matriz de confusión depende del umbral" alto="290" >}}
nodos:
  - {id: vp, x: 230, y: 90, t: "VP", sub: "se vacía y avisa", forma: caja, w: 140, h: 60, c: 2}
  - {id: fn, x: 400, y: 90, t: "FN", sub: "se vacía y no avisa", forma: caja, w: 140, h: 60, c: 1}
  - {id: fp, x: 230, y: 170, t: "FP", sub: "falsa alarma", forma: caja, w: 140, h: 60, c: 1}
  - {id: vn, x: 400, y: 170, t: "VN", sub: "ni se vacía ni avisa", forma: caja, w: 140, h: 60, c: 2}
  - {id: u, x: 570, y: 130, t: "Umbral 0,5", sub: "", forma: caja, w: 140, h: 50, c: 3}
  - {id: m, x: 320, y: 255, t: "", forma: texto, w: 600, h: 20}
flechas: []
pasos:
  - texto: "El modelo da una **probabilidad** de que la estación se vacíe. Con un umbral, se convierte en «avisa» o «no avisa». Cruzando con lo que pasó, salen cuatro casillas. (Cifras ilustrativas.)"
    mostrar: [vp, fn, fp, vn, u, m]
    cambiar: {vp: "VP = 60", fn: "FN = 40", fp: "FP = 30", vn: "VN = 870", m: "Exhaustividad 60 % · Precisión 67 %"}
  - texto: "Si **bajamos el umbral** a 0,2, el modelo avisa más: detecta más vaciados (menos FN) pero da más falsas alarmas (más FP)."
    cambiar: {u: "Umbral 0,2", vp: "VP = 85", fn: "FN = 15", fp: "FP = 110", vn: "VN = 790", m: "Exhaustividad 85 % · Precisión 44 %"}
    resaltar: [vp, fp]
  - texto: "Si lo **subimos** a 0,8, avisa poco y casi siempre acierta, pero se le escapan muchos vaciados."
    cambiar: {u: "Umbral 0,8", vp: "VP = 30", fn: "FN = 70", fp: "FP = 5", vn: "VN = 895", m: "Exhaustividad 30 % · Precisión 86 %"}
    resaltar: [fn]
  - texto: "La **curva ROC** recoge todos los umbrales a la vez. El umbral final se elige según qué error cuesta más al servicio: ¿gente sin bici o furgonetas de más?"
    cambiar: {u: "¿Qué cuesta más?", m: "El umbral es una decisión de negocio"}
{{< /animacion >}}

{{< ilustra id="ud06-confusion" alt="Matriz de confusión de 100 avisos. 40 averías reales detectadas, 10 averías que se escaparon, 5 falsas alarmas y 45 sin avería bien descartadas. Precisión, 40 de 45. Exhaustividad, 40 de 50." pie="Lo verde son aciertos. Precisión mira la columna; exhaustividad, la fila." >}}

{{< practicas "4.8" >}}

## 9. Evaluar y decidir: rediseñar o empezar de cero

Con los experimentos hechos, se comparan los modelos en validación con las métricas elegidas y se diagnostica cada uno:

| Síntoma | Diagnóstico | Qué hacer |
|---|---|---|
| Error alto en entrenamiento y en validación | **subajuste**: el modelo es demasiado simple | más capacidad (más profundidad, más neuronas), mejores variables |
| Error bajo en entrenamiento y alto en validación | **{{< g "sobreajuste" "sobreajuste" >}}** | regularizar, simplificar, más datos, parada temprana |
| No mejora a la línea base | el problema o las variables no permiten predecir así | volver al análisis: otras variables, otro planteamiento |
| Bueno en general, malo en un grupo (estaciones de la periferia) | falta de cobertura o sesgo | más datos de ese grupo, modelo específico, advertirlo |
| Resultados que cambian mucho con la semilla | modelo inestable | más datos, modelos más estables (bosques), validación cruzada |

La decisión es **rediseñar** el modelo (cambiar hiperparámetros, variables o el preprocesado) cuando el diagnóstico apunta a un ajuste, o **crear uno nuevo desde cero** (otra técnica, otro planteamiento del problema) cuando ninguna variante supera a la línea base o el tipo de modelo no encaja con lo que mostraron los datos.

{{< practicas "4.9" >}}

## 10. Código comentado y documentación

El código de un modelo se escribe para que **otra persona** (o tú dentro de seis meses) lo pueda entender y **reutilizar en un problema parecido**:

```python
def entrenar_vaciado(X_tr: pd.DataFrame, y_tr: pd.Series, umbral: float = 0.3):
    """Entrena el clasificador de vaciado de estaciones.

    X_tr: variables de entrada (bicis_ahora, hora_sen, hora_cos, finde, media_24h…).
    y_tr: 1 si la estación queda vacía la hora siguiente, 0 si no.
    umbral: probabilidad a partir de la cual se avisa. Se baja de 0,5 porque
            un vaciado no detectado cuesta más que una falsa alarma.
    Devuelve la canalización ajustada; reutilizable para otros servicios de
    préstamo (patinetes, cargadores) cambiando solo las variables de entrada.
    """
    modelo = make_pipeline(
        StandardScaler(),                                   # la SVM necesita escalas iguales
        SVC(kernel="rbf", C=1.0, class_weight="balanced",   # compensa que solo el 8 % sea vacía
            probability=True, random_state=2026))
    return modelo.fit(X_tr, y_tr)
```

Y cada modelo se documenta en una **ficha del modelo** (*model card*, propuesta por Margaret Mitchell y otras investigadoras en 2019), con todas sus variantes:

| Sección | Contenido |
|---|---|
| Descripción | problema, tipo, técnica, versión, fecha, autoría |
| Uso previsto | para qué sirve y para qué **no** debe usarse |
| Datos | conjunto de entrenamiento y validación, variables de entrada, preprocesado |
| Diseño | hiperparámetros finales y **variantes probadas** con sus resultados |
| Métricas | elegidas y por qué; resultados en validación, también por grupos |
| Limitaciones y riesgos | situaciones con pocos datos, posibles sesgos |
| Cómo reproducirlo | orden para entrenarlo, semilla, versiones de bibliotecas |

{{< practicas "4.10" >}}

## Autoevaluación

{{< quiz >}}
- q: "¿Para qué sirve una línea base como predecir los viajes de la misma hora de la semana anterior?"
  options: ["Para entrenar más rápido", "Como referencia mínima: un modelo que no la mejore no sirve", "Para elegir la métrica", "Para escalar las variables"]
  answer: 1
  explain: "Sin línea base no se sabe si el modelo aporta algo."
- q: "¿Qué hiperparámetro fija el número de árboles de un bosque aleatorio?"
  options: ["max_depth", "n_estimators", "n_clusters", "learning_rate_init"]
  answer: 1
  explain: "n_estimators es el número de árboles."
- q: "En MLPClassifier(hidden_layer_sizes=(64, 32)), ¿qué significa (64, 32)?"
  options: ["64 épocas y 32 lotes", "Dos capas ocultas de 64 y 32 neuronas", "64 variables de entrada y 32 de salida", "Una tasa de aprendizaje de 64/32"]
  answer: 1
  explain: "Cada número es el tamaño de una capa oculta."
- q: "La demanda por estación y hora tiene muchos ceros. ¿Qué métrica porcentual conviene en lugar del MAPE?"
  options: ["Exactitud", "WAPE: suma de errores entre suma de valores reales", "AUC", "Silueta"]
  answer: 1
  explain: "El MAPE divide por cada valor real y no se puede calcular cuando es 0."
- q: "Solo el 8 % de las horas una estación se vacía. Un modelo tiene un 92 % de exactitud. ¿Qué compruebas?"
  options: ["Nada, es muy bueno", "La exhaustividad y la precisión de la clase «vacía»: puede que no detecte ninguna", "El tiempo de entrenamiento", "El número de árboles"]
  answer: 1
  explain: "Con clases desequilibradas, la exactitud de predecir siempre «no» ya es del 92 %."
- q: "Un modelo tiene error muy bajo en entrenamiento y alto en validación. ¿Qué le pasa?"
  options: ["Subajuste", "Sobreajuste", "Fuga de datos en la línea base", "Nada"]
  answer: 1
  explain: "Ha memorizado el entrenamiento: hay que simplificarlo o regularizarlo."
{{< /quiz >}}

> [!TIP]
> **Ponte a prueba.** ¿Has terminado la unidad? Intenta ganar la medalla en el [juego](/ud04-disenar-modelos/ud04-juego/): quiz, parejas y caza de errores.
