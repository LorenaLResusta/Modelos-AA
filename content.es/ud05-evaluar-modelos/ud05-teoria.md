---
title: "UD05 · Teoría"
weight: 1
bookToc: true
---

# UD05 · Evaluar modelos

## Resumen del tema

Un modelo solo vale lo que acierta con **datos que no ha visto**. En esta última unidad aprendes a evaluar con rigor: separar un subconjunto de test que no se toca hasta el final, dividir el resto en entrenamiento y validación conservando la distribución de clases, hacer validación cruzada, decidir en qué iteración del entrenamiento se guarda cada modelo, medir la media y la variabilidad de las métricas y escribir un informe que compare el rendimiento **y la robustez** de todos los modelos y sus variantes.

{{< ra "RA5:a,b,c,d,e,f" >}}

> [!TIP]
> **Desde cero.** Si el profesor te da las preguntas del examen para estudiar y luego pone exactamente esas, tu nota no dice cuánto sabes, sino cuánto recuerdas. El **test** es el examen con preguntas nuevas; la **validación** son los simulacros que haces mientras estudias para decidir cómo prepararte.

### Objetivos de aprendizaje

- Separar un subconjunto de test que represente entre el 10 % y el 30 % del conjunto y usarlo solo para la evaluación final.
- Dividir el resto en entrenamiento y validación conservando la distribución de clases.
- Aplicar la validación cruzada repitiendo el entrenamiento y la evaluación en cada partición.
- Decidir en qué iteración se guarda el modelo que se evaluará.
- Evaluar con el test los modelos de cada partición y resumir con media y varianza.
- Redactar un informe de evaluación que compare rendimiento y robustez.

---

## 1. El subconjunto de test

Si el conjunto de datos no trae ya un **{{< g "test" "subconjunto de test" >}}**, lo primero que se hace, antes incluso de explorar a fondo, es **separarlo** y guardarlo aparte. Sus reglas:

- **Tamaño entre el 10 % y el 30 %** del conjunto completo, como fija el BOE: con pocos datos, cerca del 30 % para que la estimación sea fiable; con muchos, el 10 % ya son decenas de miles de ejemplos.
- Debe **representar** los datos con los que se usará el modelo: misma distribución de clases (partición estratificada) o, en problemas temporales, el periodo **más reciente**.
- **Solo se usa una vez**, al final, para evaluar los modelos ya elegidos. Ni para explorar, ni para elegir hiperparámetros, ni para escoger variables. Si se mira el test para decidir, la evaluación deja de ser honesta: el test se convierte en otra validación.

```python
from sklearn.model_selection import train_test_split

X_resto, X_test, y_resto, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=2026)      # 20 %, misma proporción de vaciados
X_test.assign(y=y_test).to_parquet("datos/modelo/vaciado_test.parquet")   # se guarda y no se toca
```

En el problema de la demanda, que es temporal, el test son los dos últimos meses del año (noviembre y diciembre), aproximadamente el 17 % de las horas: así se evalúa como se usará, prediciendo el futuro con el pasado.

> [!WARNING]
> **Error típico:** mirar el test «solo un momento» y ajustar. Desde ese instante ya no es un test. Si te pasa, aparta datos nuevos.

{{< practicas "5.1" >}}

## 2. Entrenamiento y validación

Con el test apartado, el resto se vuelve a dividir en **entrenamiento propiamente dicho** y **validación**. La validación sirve para todo lo que el test no puede hacer: comparar modelos, ajustar hiperparámetros, elegir el umbral, decidir cuándo parar.

Cuando los ejemplos son independientes, la división se hace **al azar pero conservando la distribución de clases** (estratificada). Es esencial con clases desequilibradas: con un 8 % de horas vacías, una división al azar sin estratificar podría dejar una validación con el 5 % y otra con el 11 %, y las métricas no serían comparables.

```python
X_tr, X_va, y_tr, y_va = train_test_split(
    X_resto, y_resto, test_size=0.25, stratify=y_resto, random_state=2026)
print(y_tr.mean().round(4), y_va.mean().round(4), y_test.mean().round(4))   # proporciones casi iguales
```

En datos temporales, la validación va **después** del entrenamiento en el tiempo (en BiciTuria, septiembre y octubre), y en datos con grupos (personas, estaciones), cada grupo va entero a una sola partición.

{{< ilustra id="ud06-ajuste" alt="Los mismos puntos con tres modelos. Una recta se queda corta, subajuste. Una curva suave sigue la tendencia. Una línea que pasa por todos los puntos ha memorizado el ruido, sobreajuste." pie="El del medio falla un poco aquí, pero acierta con datos nuevos." >}}

{{< practicas "5.2" >}}

## 3. Validación cruzada

Una única partición de validación depende de la suerte: con otra semilla, el resultado cambia. La **{{< g "validacion_cruzada" "validación cruzada" >}}** genera **varias particiones** de entrenamiento y validación y **repite el proceso completo** de entrenamiento y evaluación en cada una:

1. El conjunto de entrenamiento (sin el test) se divide en *k* partes (pliegues), normalmente 5 o 10.
2. Se entrena *k* veces: cada vez con *k* − 1 partes, validando con la que queda fuera.
3. Se obtienen *k* valores de la métrica: su **media** estima el rendimiento y su **desviación** (o varianza), la **estabilidad**.

{{< ilustra id="ud05-cruzada" alt="Validación cruzada de cinco partes. Se entrena cinco veces y cada vez una parte distinta hace de validación. La nota es la media de las cinco." pie="Cada parte valida una vez; la nota es la media." >}}

| Variante | Cuándo | En scikit-learn |
|---|---|---|
| *k* pliegues | ejemplos independientes | `KFold(5, shuffle=True)` |
| Estratificada | clasificación, sobre todo desequilibrada | `StratifiedKFold(5, shuffle=True)` |
| Por grupos | personas o estaciones que no deben repartirse | `GroupKFold(5)` |
| Temporal | series temporales | `TimeSeriesSplit(5)`: la validación siempre va después |
| Repetida | conjuntos pequeños, más estabilidad | `RepeatedStratifiedKFold` |

```python
from sklearn.model_selection import StratifiedKFold, cross_validate

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
res = cross_validate(modelo, X_resto, y_resto, cv=cv,
                     scoring=["roc_auc", "recall", "precision"],
                     return_train_score=True, return_estimator=True)
print(res["test_roc_auc"].mean(), res["test_roc_auc"].std())
```

Toda la preparación que aprende de los datos (escalado, imputación, PCA) va **dentro de la canalización**, para que se ajuste de nuevo en cada pliegue. Si no, la validación cruzada tiene fuga.

{{< animacion titulo="Validación cruzada con 5 pliegues" alto="300" >}}
nodos:
  - {id: t, x: 590, y: 150, t: "Test", sub: "20 %, apartado", forma: cilindro, w: 100, h: 70, c: 3}
  - {id: r1, x: 260, y: 50, t: "V · E · E · E · E", sub: "", forma: caja, w: 300, h: 34, c: 1}
  - {id: r2, x: 260, y: 95, t: "E · V · E · E · E", sub: "", forma: caja, w: 300, h: 34, c: 1}
  - {id: r3, x: 260, y: 140, t: "E · E · V · E · E", sub: "", forma: caja, w: 300, h: 34, c: 1}
  - {id: r4, x: 260, y: 185, t: "E · E · E · V · E", sub: "", forma: caja, w: 300, h: 34, c: 1}
  - {id: r5, x: 260, y: 230, t: "E · E · E · E · V", sub: "", forma: caja, w: 300, h: 34, c: 1}
  - {id: m, x: 320, y: 280, t: "", forma: texto, w: 600, h: 20}
flechas: []
pasos:
  - texto: "Primero se aparta el **test** (20 %). No se volverá a mirar hasta el final."
    mostrar: [t, m]
    cambiar: {m: "Test separado"}
  - texto: "El 80 % restante se divide en **5 pliegues**. En la primera vuelta se entrena con cuatro (E) y se valida con el primero (V)."
    mostrar: [r1]
    cambiar: {m: "Vuelta 1: AUC 0,95"}
  - texto: "En cada vuelta cambia el pliegue de validación. Se **repite todo el entrenamiento** cada vez, preparación incluida."
    mostrar: [r2, r3, r4, r5]
    cambiar: {m: "5 vueltas: 0,95 · 0,96 · 0,94 · 0,96 · 0,95"}
  - texto: "Resultado: **media** 0,952 y **desviación** 0,007. La media dice lo bueno que es; la desviación, lo estable. (Valores ilustrativos.)"
    cambiar: {m: "Media 0,952 ± 0,007"}
  - texto: "Solo al final, con el modelo ya elegido, se evalúa con el **test**."
    resaltar: [t]
    cambiar: {m: "Evaluación final con el test"}
{{< /animacion >}}

{{< practicas "5.3" >}}

## 4. Cuándo parar y qué versión guardar

Muchos modelos se entrenan **por iteraciones**: las redes neuronales, época a época; el potenciado de gradiente, árbol a árbol. Al principio el error baja en entrenamiento y en validación; llega un punto en que sigue bajando en entrenamiento pero **sube en validación**: empieza el sobreajuste. La **{{< g "curva_aprendizaje" "curva de aprendizaje" >}}** (métrica frente a iteración) lo muestra.

Hay que decidir **en qué iteración se guarda** la versión del modelo que se evaluará con el test. La técnica es la **{{< g "parada_temprana" "parada temprana" >}}**: se vigila la métrica de validación y, si no mejora durante un número de iteraciones (la *paciencia*), se para y se conserva la mejor versión.

```python
from sklearn.ensemble import HistGradientBoostingClassifier

hgb = HistGradientBoostingClassifier(max_iter=1000, early_stopping=True,
                                     validation_fraction=0.2, n_iter_no_change=20,
                                     scoring="roc_auc", random_state=2026)
hgb.fit(X_tr, y_tr)
print("iteración elegida:", hgb.n_iter_)            # árboles conservados
```

Cuando se quiere controlar a mano (por ejemplo, para guardar la red de la mejor época), se entrena paso a paso y se guarda la mejor:

```python
import copy, joblib
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score

red = MLPClassifier(hidden_layer_sizes=(32, 16), learning_rate_init=0.001, random_state=2026)
mejor, historia = (-1, None), []
for epoca in range(1, 101):
    red.partial_fit(X_tr_esc, y_tr, classes=[0, 1])           # una época más
    auc = roc_auc_score(y_va, red.predict_proba(X_va_esc)[:, 1])
    historia.append(auc)
    if auc > mejor[0]:
        mejor = (auc, copy.deepcopy(red), epoca)
joblib.dump(mejor[1], "modelos/vaciado_red.joblib")       # se guarda la versión de la mejor época
```

El modelo se guarda con `joblib` junto a la información necesaria para usarlo: variables de entrada, versión de scikit-learn, iteración elegida y métrica de validación. Un modelo guardado con una versión de scikit-learn puede no cargarse con otra.

{{< ilustra id="ud05-epocas" alt="Error según las épocas. El de entrenamiento baja siempre. El de validación baja y a partir de un punto vuelve a subir: ahí empieza el sobreajuste y ahí conviene parar." pie="Donde la línea naranja empieza a subir, la red ya está memorizando." >}}

{{< practicas "5.4" >}}

## 5. Evaluar con el test: media y varianza

Al final, con los modelos ya diseñados y validados, se evalúa con el test. El BOE pide evaluar **cada modelo entrenado y validado con cada partición** y mostrar la **media aritmética y la varianza** (u otra medida de dispersión) de las métricas. Con `return_estimator=True`, la validación cruzada devuelve los *k* modelos ajustados, uno por pliegue, que se pueden evaluar con el test:

```python
import numpy as np

aucs = [roc_auc_score(y_test, m.predict_proba(X_test)[:, 1]) for m in res["estimator"]]
print(f"AUC en test: media {np.mean(aucs):.3f}, varianza {np.var(aucs):.6f}")
```

Así se obtienen dos cosas: la estimación del rendimiento con datos nuevos (la media) y una medida de **robustez**: si los cinco modelos, entrenados con datos algo distintos, dan resultados muy parecidos en el test, el diseño es estable; si varían mucho, el modelo depende demasiado de qué ejemplos le toquen.

Si el resultado en test es claramente peor que en validación, algo ha ido mal: una fuga en la validación, un test que no se parece al entrenamiento (deriva) o demasiadas decisiones tomadas mirando la validación. Lo que **no** se hace es volver a ajustar el modelo mirando el test: eso invalidaría la evaluación.

{{< practicas "5.5" >}}

## 6. Comparar rendimiento y robustez

Para comparar modelos no basta con mirar quién tiene la media más alta:

- **Mismas particiones** para todos: la misma semilla y el mismo `cv`, para que las diferencias se deban a los modelos y no a los datos.
- **Dispersión**: un modelo con AUC 0,955 ± 0,002 es preferible a uno con 0,957 ± 0,020. Se dibujan los resultados por pliegue con diagramas de caja, uno por modelo.
- **Diferencias reales**: si los intervalos se solapan mucho, los modelos son prácticamente equivalentes y conviene elegir el **más sencillo**, rápido o explicable.
- **Por grupos**: un modelo puede ganar en total y perder en las estaciones de la periferia o en fin de semana.
- **Coste**: tiempo de entrenamiento y de predicción, tamaño del fichero, facilidad para explicar sus decisiones.

```python
import pandas as pd, seaborn as sns

filas = []
for nombre, m in candidatos.items():
    r = cross_validate(m, X_resto, y_resto, cv=cv, scoring="roc_auc")
    filas += [{"modelo": nombre, "pliegue": i, "AUC": s} for i, s in enumerate(r["test_score"])]
sns.boxplot(data=pd.DataFrame(filas), x="modelo", y="AUC")
```

{{< ilustra id="ud05-robustez" alt="Dos modelos evaluados varias veces. El A tiene media 0,82 pero va de 0,70 a 0,94. El B tiene media 0,80 y va de 0,78 a 0,82. El B es más fiable." pie="A gana en la media, pero B no da sustos." >}}

{{< practicas "5.6" >}}

## 7. El informe de evaluación

La evaluación termina en un **informe** que se apoya en la documentación previa de los modelos (las fichas de la UD04) y permite decidir cuál pasa a producción. Estructura recomendada:

1. **Objetivo y métricas**: qué se evalúa y por qué esas métricas (y umbrales, si los hay).
2. **Datos y particiones**: tamaño y periodo del test (entre el 10 y el 30 %), cómo se hicieron entrenamiento y validación, estratificación, validación cruzada usada.
3. **Modelos evaluados**: referencia a su ficha, con la iteración guardada y la línea base.
4. **Resultados en validación cruzada**: tabla con media y desviación de cada métrica por modelo y variante; diagramas de caja por pliegue.
5. **Resultados en test**: media y varianza de los modelos de cada partición; matriz de confusión y curva ROC (clasificación); error por grupos.
6. **Robustez**: estabilidad entre pliegues y semillas, comportamiento por grupos, diferencia entre validación y test.
7. **Conclusión**: modelo recomendado, con qué umbral, para qué usos y con qué limitaciones; qué habría que mejorar.

{{< practicas "5.7" >}}

## Autoevaluación

{{< quiz >}}
- q: "¿Qué porcentaje del conjunto debe representar el subconjunto de test según el BOE?"
  options: ["Menos del 5 %", "Entre el 10 % y el 30 %", "El 50 %", "Más del 50 %"]
  answer: 1
  explain: "Es el rango que fija el criterio de evaluación del RA5."
- q: "¿Para qué se puede usar el test durante el diseño del modelo?"
  options: ["Para elegir hiperparámetros", "Para elegir variables", "Para nada: solo para la evaluación final", "Para decidir cuándo parar"]
  answer: 2
  explain: "Todo eso se hace con la validación; el test se reserva para el final."
- q: "¿Por qué la división entre entrenamiento y validación del vaciado se hace estratificada?"
  options: ["Porque es más rápida", "Para conservar la misma proporción de horas vacías en cada parte", "Porque es temporal", "Para tener más datos"]
  answer: 1
  explain: "Con clases desequilibradas, sin estratificar las proporciones pueden variar mucho."
- q: "La validación cruzada con 5 pliegues da AUC 0,95, 0,96, 0,94, 0,96 y 0,95. ¿Qué indica la desviación pequeña?"
  options: ["Que el modelo es estable con distintas particiones", "Que hay fuga", "Que el modelo es malo", "Nada"]
  answer: 0
  explain: "La dispersión entre pliegues mide la robustez."
- q: "En el entrenamiento de una red, el error de validación baja hasta la época 40 y luego sube. ¿Qué versión se guarda?"
  options: ["La de la última época", "La de la época 40, la mejor en validación", "La de la primera época", "Cualquiera"]
  answer: 1
  explain: "Es la idea de la parada temprana."
- q: "Dos modelos tienen AUC 0,955 ± 0,003 y 0,956 ± 0,004 en validación cruzada. El primero es mucho más sencillo. ¿Cuál eliges?"
  options: ["El segundo, porque tiene más AUC", "El primero: son prácticamente equivalentes y es más sencillo", "Ninguno", "Los dos a la vez"]
  answer: 1
  explain: "Una diferencia menor que la dispersión no es una ventaja real."
{{< /quiz >}}

> [!TIP]
> **Ponte a prueba.** ¿Has terminado la unidad? Intenta ganar la medalla en el [juego](/ud05-evaluar-modelos/ud05-juego/): quiz, parejas y caza de errores.
