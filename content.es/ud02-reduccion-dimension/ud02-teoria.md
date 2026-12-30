---
title: "UD02 · Teoría"
weight: 1
bookToc: true
---

# UD02 · Reducción de la dimensión

## Resumen del tema

Cuando un conjunto tiene muchas variables, muchas de ellas cuentan casi lo mismo. **Reducir la dimensión** es resumirlas en unas pocas **variables latentes** que conservan lo esencial: sirve para visualizar datos de muchas dimensiones, para quitar ruido y redundancia y para que algunos modelos aprendan mejor y más rápido. En esta unidad aplicas PCA, t-SNE y autocodificadores, programas copias transformadas del conjunto, aplicas las transformaciones dentro del entrenamiento sin fugas y documentas parámetros y resultados.

{{< ra "RA2:a,b,c,d" >}}

> [!TIP]
> **Desde cero.** La sombra de una mano en la pared es una versión en dos dimensiones de algo que tiene tres. Si colocas bien la linterna, la sombra conserva casi todo (se reconoce si es un perro o un pájaro); si la colocas mal, no se distingue nada. Reducir la dimensión es buscar la mejor «linterna» para proyectar los datos.

### Objetivos de aprendizaje

- Explicar la maldición de la dimensión y qué es una variable latente.
- Aplicar PCA e interpretar la varianza explicada y las cargas.
- Aplicar t-SNE para visualizar y conocer sus límites.
- Entrenar un autocodificador y obtener su representación latente.
- Programar una copia del conjunto con las transformaciones aplicadas.
- Aplicar la reducción dentro del entrenamiento, antes de que las muestras lleguen al modelo.
- Documentar las técnicas, sus parámetros y los resultados.

---

## 1. Por qué reducir la dimensión

Cada variable es una **dimensión**. Las personas de BiciTuria se describen con una decena de variables; un aviso convertido a números con TF-IDF puede tener miles; una imagen pequeña de 64 × 64 píxeles en color, más de 12 000. Con muchas dimensiones aparece la **{{< g "maldicion" "maldición de la dimensión" >}}**:

- Los datos se vuelven **escasos**: el espacio crece tan rápido que los ejemplos quedan muy separados unos de otros y hacen falta muchos más para cubrirlo.
- Las **distancias pierden sentido**: en muchas dimensiones, el punto más cercano y el más lejano están casi a la misma distancia, lo que perjudica a vecinos más próximos y k-medias.
- Crece el riesgo de **sobreajuste**: con muchas variables y pocos ejemplos, el modelo encuentra patrones que son casualidad.

Reducir la dimensión crea **{{< g "latente" "variables latentes" >}}**: variables nuevas, que no se midieron directamente, que combinan las originales y resumen su información. Por ejemplo, «intensidad de uso» puede resumir número de viajes, días activos y estaciones distintas, que van muy juntas.

| Para qué | Técnica habitual |
|---|---|
| Visualizar en 2D o 3D | PCA, t-SNE, UMAP |
| Quitar redundancia y ruido antes de un modelo | PCA |
| Comprimir datos complejos (imágenes, texto, sensores) | autocodificadores |
| Detectar anomalías (lo que se reconstruye mal) | PCA, autocodificadores |

Reducir la dimensión **no es lo mismo que seleccionar variables** (UD01): seleccionar se queda con algunas de las originales; reducir crea variables nuevas que mezclan todas.

{{< practicas "2.1" >}}

## 2. Análisis de componentes principales (PCA)

El **{{< g "pca" "PCA" >}}** busca las direcciones en las que los datos varían más. La primera componente es la dirección de máxima variación; la segunda, la de máxima variación perpendicular a la primera, y así sucesivamente. Las componentes son **combinaciones lineales** de las variables originales, **incorreladas** entre sí y ordenadas por importancia.

```python
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

p = pd.read_parquet("datos/modelo/personas.parquet").dropna()
cols = ["viajes", "minutos_medianos", "km_medianos", "prop_punta", "prop_finde",
        "estaciones", "dias_activos", "antiguedad_dias"]
pca = make_pipeline(StandardScaler(), PCA(n_components=0.9, random_state=2026))
Z = pca.fit_transform(p[cols])
print(pca[-1].n_components_, pca[-1].explained_variance_ratio_.round(3))
```

Tres claves para usarlo bien:

- **Estandarizar antes.** PCA busca varianza: sin estandarizar, la variable con números más grandes (la antigüedad en días) acapara la primera componente solo por sus unidades.
- **La {{< g "varianza_explicada" "varianza explicada" >}}** dice cuánta información conserva cada componente. Para decidir cuántas conservar se dibuja la varianza acumulada y se busca el punto en que añadir componentes apenas aporta («codo»), o se fija un objetivo: `n_components=0.9` conserva las necesarias para explicar el 90 %.
- **Las cargas** (`pca[-1].components_`) dicen cuánto pesa cada variable original en cada componente y permiten **interpretarlas**: si la primera componente tiene pesos altos en viajes, días activos y estaciones, se puede llamar «intensidad de uso».

PCA es rápido, determinista, interpretable y sirve para transformar datos nuevos (`transform`), pero solo captura relaciones **lineales**.

{{< animacion titulo="PCA: buscar la dirección de máxima variación" alto="290" >}}
nodos:
  - {id: p1, x: 160, y: 200, t: "●", forma: texto, w: 20, h: 20}
  - {id: p2, x: 210, y: 175, t: "●", forma: texto, w: 20, h: 20}
  - {id: p3, x: 250, y: 165, t: "●", forma: texto, w: 20, h: 20}
  - {id: p4, x: 300, y: 135, t: "●", forma: texto, w: 20, h: 20}
  - {id: p5, x: 340, y: 125, t: "●", forma: texto, w: 20, h: 20}
  - {id: p6, x: 390, y: 95, t: "●", forma: texto, w: 20, h: 20}
  - {id: p7, x: 270, y: 120, t: "●", forma: texto, w: 20, h: 20}
  - {id: p8, x: 320, y: 170, t: "●", forma: texto, w: 20, h: 20}
  - {id: a, x: 140, y: 215, t: "", forma: caja, w: 6, h: 6}
  - {id: b, x: 420, y: 80, t: "", forma: caja, w: 6, h: 6}
  - {id: c1, x: 470, y: 70, t: "PC1", sub: "85 % de la varianza", forma: caja, w: 120, h: 44, c: 2}
  - {id: c2, x: 250, y: 60, t: "PC2", sub: "15 %", forma: caja, w: 80, h: 40, c: 3}
  - {id: m, x: 320, y: 265, t: "", forma: texto, w: 600, h: 20}
flechas:
  - {id: f1, de: a, a: b}
pasos:
  - texto: "Cada punto es una persona descrita con dos variables estandarizadas: **viajes** y **días activos**. Van muy juntas. (Ejemplo ilustrativo.)"
    mostrar: [p1, p2, p3, p4, p5, p6, p7, p8, m]
    cambiar: {m: "Dos variables muy correlacionadas"}
  - texto: "PCA busca la dirección en la que los puntos están **más dispersos**: es la **primera componente principal**."
    mostrar: [a, b, f1, c1]
    cambiar: {m: "PC1: máxima variación"}
  - texto: "La **segunda componente** es perpendicular a la primera y recoge lo que queda: aquí muy poco, la separación de los puntos respecto a la línea."
    mostrar: [c2]
    cambiar: {m: "PC2: lo que queda, perpendicular"}
  - texto: "Si nos quedamos solo con **PC1**, cada persona pasa de dos números a uno, la «intensidad de uso», conservando el 85 % de la información."
    resaltar: [c1]
    cambiar: {m: "De 2 dimensiones a 1"}
{{< /animacion >}}

{{< ilustra id="ud04-pca" alt="Nube de puntos alargada. El primer componente es la dirección en la que los puntos más se separan; el segundo, perpendicular, apenas aporta. Guardando solo el primero se pierde poco." pie="La flecha larga guarda casi toda la información." >}}

{{< practicas "2.2" >}}

## 3. t-SNE: mapas para mirar

**{{< g "tsne" "t-SNE" >}}** (*t-distributed Stochastic Neighbor Embedding*) es una técnica **no lineal** pensada para **visualizar** datos de muchas dimensiones en 2 o 3. Intenta que los puntos que eran vecinos en el espacio original sigan siéndolo en el mapa, por lo que es muy buena mostrando **grupos**.

```python
from sklearn.manifold import TSNE

X = StandardScaler().fit_transform(p[cols])
mapa = TSNE(n_components=2, perplexity=30, init="pca", random_state=2026).fit_transform(X)
```

Sus parámetros importan mucho:

| Parámetro | Qué controla | Valores típicos |
|---|---|---|
| `perplexity` | cuántos vecinos tiene en cuenta cada punto: bajo, estructura local; alto, más global | 5-50 |
| `init` | punto de partida; `"pca"` da mapas más estables | `"pca"` |
| `random_state` | la semilla: cada ejecución puede dar un mapa distinto | fija |

Y sus límites hay que conocerlos para no sacar conclusiones falsas:

- Las **distancias entre grupos** y el **tamaño** de los grupos en el mapa **no significan nada**: solo importa quién está cerca de quién.
- No tiene `transform`: **no sirve para transformar datos nuevos** ni para meterlo en una canalización de entrenamiento.
- Es lento con muchos datos (conviene muestrear o reducir antes con PCA a unas 30-50 componentes).

**UMAP** (biblioteca `umap-learn`) es una alternativa más rápida, que conserva algo mejor la estructura global y sí permite transformar datos nuevos.

{{< practicas "2.3" >}}

## 4. Autocodificadores

Un **{{< g "autocodificador" "autocodificador" >}}** (*autoencoder*) es una red neuronal que aprende a **reconstruir su propia entrada** pasando por una capa central más estrecha, el **cuello de botella**. Tiene dos mitades:

- El **codificador** comprime la entrada (8 variables) en el código latente (2 o 3 números).
- El **decodificador** intenta reconstruir las 8 variables a partir del código.

Como la red solo puede «pasar» la información por el cuello de botella, aprende a guardar allí lo esencial. Con funciones de activación no lineales, captura relaciones que PCA no ve. Con scikit-learn se puede entrenar uno pequeño usando `MLPRegressor` con la entrada como objetivo:

```python
import numpy as np
from sklearn.neural_network import MLPRegressor

esc = StandardScaler().fit(p_tr[cols])
X_tr = esc.transform(p_tr[cols])

ae = MLPRegressor(hidden_layer_sizes=(6, 2, 6),     # codificador 8→6→2, decodificador 2→6→8
                  activation="tanh", learning_rate_init=0.01,
                  max_iter=1000, early_stopping=True, random_state=2026)
ae.fit(X_tr, X_tr)                                   # aprende a reconstruir su entrada

def codificar(ae, X, capas=2):
    """Devuelve la representación latente: aplica solo las capas del codificador."""
    a = X
    for W, b in zip(ae.coefs_[:capas], ae.intercepts_[:capas]):
        a = np.tanh(a @ W + b)
    return a

Z_tr = codificar(ae, X_tr)                           # 2 variables latentes por persona
error = ((ae.predict(X_tr) - X_tr) ** 2).mean(axis=1)   # error de reconstrucción por persona
```

El **error de reconstrucción** es útil en sí mismo: las personas que el autocodificador reconstruye muy mal son las que menos se parecen al resto, candidatas a **anomalías**. Para autocodificadores grandes (imágenes, texto) se usan bibliotecas de redes neuronales como PyTorch o Keras, que verás en [Desarrollo de componentes software](https://lorenalresusta.github.io/Componentes-AA/).

| | PCA | t-SNE | Autocodificador |
|---|---|---|---|
| Relaciones | lineales | no lineales | no lineales |
| Para qué | reducir antes de un modelo, visualizar, comprimir | solo visualizar | reducir datos complejos, anomalías |
| Transforma datos nuevos | sí | no | sí |
| Interpretable | sí (cargas) | no | poco |
| Coste | muy bajo | alto | medio o alto |

{{< ilustra id="ud05-autocodificador" alt="Autocodificador: entran 8 números, se estrechan a 2 en el centro y se reconstruyen los 8. Si la copia sale parecida, esos 2 números resumen bien los datos." pie="Si con 2 números se reconstruyen los 8, esos 2 son un buen resumen." >}}

{{< practicas "2.4" >}}

## 5. Una copia del conjunto transformada

Muchas veces interesa **guardar** el resultado de la reducción: para visualizarlo, para compartirlo con quien diseñará los modelos o para no repetir un cálculo caro. Se programa una función que crea una **copia** del conjunto con las transformaciones aplicadas, sin modificar el original:

```python
import json, joblib
from pathlib import Path

def guardar_reducido(df, cols, modelo, nombre, salida=Path("datos/reducido")):
    """Crea una copia de df con las variables latentes y guarda el modelo y sus parámetros."""
    salida.mkdir(parents=True, exist_ok=True)
    Z = modelo.transform(df[cols])
    copia = df.drop(columns=cols).copy()
    for k in range(Z.shape[1]):
        copia[f"{nombre}_{k + 1}"] = Z[:, k]
    copia.to_parquet(salida / f"personas_{nombre}.parquet", index=False)
    joblib.dump(modelo, salida / f"{nombre}.joblib")
    (salida / f"{nombre}.json").write_text(json.dumps(
        {"tecnica": nombre, "entrada": cols, "parametros": modelo[-1].get_params()},
        indent=2, default=str), encoding="utf-8")
```

La copia conserva el identificador y las variables que no se redujeron (como el abono o el género, útiles para interpretar), y va acompañada del modelo ajustado y de sus parámetros, para que se pueda reproducir.

{{< practicas "2.5" >}}

## 6. Reducir dentro del entrenamiento

La reducción de la dimensión **aprende** de los datos (las direcciones de PCA, los pesos del autocodificador), así que tiene las mismas reglas que la imputación o el escalado: se **ajusta solo con el entrenamiento** y se **aplica** a validación y test. La forma segura es meterla en una **canalización** junto al modelo, para que se aplique durante el entrenamiento, antes de que las muestras lleguen al modelo, y se repita correctamente en cada pliegue de la validación cruzada:

```python
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GridSearchCV

canal = Pipeline([
    ("escalar", StandardScaler()),
    ("reducir", PCA(random_state=2026)),
    ("modelo", HistGradientBoostingRegressor(random_state=2026)),
])
busqueda = GridSearchCV(canal, {"reducir__n_components": [2, 4, 6, 8]}, cv=5,
                        scoring="neg_mean_absolute_error")
busqueda.fit(X_tr, y_tr)
```

Así el número de componentes se convierte en un **hiperparámetro** más, que se elige según el rendimiento en validación. Si PCA se ajustara con todo el conjunto antes de dividir, la información del test se colaría en el entrenamiento.

{{< practicas "2.6" >}}

## 7. Documentar la reducción

El trabajo de reducción se documenta con todo lo necesario para entenderlo y repetirlo:

| Qué | Ejemplo |
|---|---|
| Conjunto y variables de entrada | personas, 8 variables numéricas, filas sin ausentes |
| Preprocesado previo | estandarización; `log1p` en viajes |
| Técnica | PCA |
| **Parámetros concretos** | `n_components=0.9`, `random_state=2026` |
| Resultados | número de componentes obtenido y varianza explicada; gráfico de varianza acumulada |
| Interpretación | PC1 = intensidad de uso; PC2 = uso en fin de semana frente a días laborables |
| Ficheros | `datos/reducido/personas_pca.parquet`, `pca.joblib`, `pca.json` |
| Conclusiones | si se recomienda usar las componentes para el agrupamiento y por qué |

Lo mismo para cada técnica probada (t-SNE con su perplejidad, el autocodificador con su arquitectura, activación, tasa de aprendizaje y error de reconstrucción), también las que dieron peores resultados.

{{< practicas "2.7" >}}

## Autoevaluación

{{< quiz >}}
- q: "¿Por qué hay que estandarizar las variables antes de aplicar PCA?"
  options: ["Porque PCA no admite decimales", "Porque PCA busca varianza y, sin estandarizar, dominan las variables con números más grandes", "Para que sea más rápido", "No hace falta"]
  answer: 1
  explain: "La varianza depende de las unidades; estandarizar pone todas en igualdad."
- q: "Con PCA(n_components=0.9) se obtienen 4 componentes. ¿Qué significa?"
  options: ["Que hay 4 grupos", "Que hacen falta 4 componentes para explicar el 90 % de la varianza", "Que se han eliminado 4 variables", "Que el modelo acierta el 90 %"]
  answer: 1
  explain: "El valor decimal fija la proporción de varianza que hay que conservar."
- q: "En un mapa de t-SNE, dos grupos aparecen muy separados. ¿Qué se puede concluir?"
  options: ["Que son muy distintos en una medida concreta", "Que forman grupos, pero la distancia entre ellos en el mapa no tiene un significado fiable", "Que hay un error", "Que hay que usar PCA"]
  answer: 1
  explain: "t-SNE conserva vecindades, no distancias globales ni tamaños."
- q: "¿Qué parte de un autocodificador da la representación latente?"
  options: ["La salida", "La capa central (cuello de botella), tras el codificador", "La entrada", "El error"]
  answer: 1
  explain: "El código latente es lo que sale del codificador."
- q: "¿Qué técnica no puede ir dentro de una canalización para transformar datos nuevos?"
  options: ["PCA", "t-SNE", "Un autocodificador", "StandardScaler"]
  answer: 1
  explain: "t-SNE no tiene transform: cada ejecución crea un mapa solo para los datos dados."
- q: "¿Por qué PCA se mete en un Pipeline junto al modelo?"
  options: ["Para que el código sea más corto", "Para que se ajuste solo con el entrenamiento en cada pliegue y no haya fuga", "Porque scikit-learn lo exige", "Para que sea no lineal"]
  answer: 1
  explain: "Así la reducción se aprende siempre con los datos de entrenamiento de cada partición."
{{< /quiz >}}

> [!TIP]
> **Ponte a prueba.** ¿Has terminado la unidad? Intenta ganar la medalla en el [juego](/ud02-reduccion-dimension/ud02-juego/): quiz, parejas y caza de errores.
