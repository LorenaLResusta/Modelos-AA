---
title: "UD01 · Teoría"
weight: 1
bookToc: true
---

# UD01 · Correlaciones y variables de entrada

## Resumen del tema

Antes de diseñar un modelo hay que saber **qué variables de entrada explican la variable que queremos predecir**. En esta unidad buscas correlaciones lineales y no lineales con técnicas de la estadística y del aprendizaje automático, codificas las variables categóricas, aplicas las transformaciones que pide la distribución de cada variable, seleccionas las más explicativas y lo documentas para que el equipo pueda tomar decisiones de diseño.

{{< ra "RA1:a,b,c,d,e" >}}

> [!TIP]
> **Desde cero.** Si quieres adivinar cuánta gente irá mañana a la playa, sabes que la temperatura ayuda mucho, el día de la semana bastante y el color de tu camiseta nada. Buscar correlaciones es medir eso con números en lugar de intuirlo, y descubrir también relaciones que no se te habrían ocurrido.

### Objetivos de aprendizaje

- Distinguir las variables de entrada y la variable objetivo de un problema.
- Buscar correlaciones lineales y no lineales con estadística y con aprendizaje automático.
- Codificar variables categóricas con mapas de bits (one-hot) y otras técnicas.
- Aplicar transformaciones matemáticas según la distribución de cada variable.
- Seleccionar las variables de entrada más explicativas.
- Documentar las variables y las correlaciones para el diseño de los modelos.

---

## 1. Variables de entrada y variable objetivo

En aprendizaje supervisado hay una **{{< g "objetivo" "variable objetivo" >}}** (o de salida), que es la que queremos predecir, y unas **variables de entrada** con las que la predecimos. En BiciTuria:

| Problema | Variable objetivo | Algunas variables de entrada |
|---|---|---|
| Demanda | `viajes_siguiente_hora` (número) | hora, día de la semana, festivo, temperatura, lluvia, retardos, medias móviles, capacidad |
| Vaciado | `vacia_siguiente_hora` (0 o 1) | bicis ahora, hora, día de la semana, media de viajes reciente |
| Grupos de personas | ninguna (no supervisado) | viajes, minutos, proporción en hora punta y en fin de semana |

Buscar correlaciones **antes** de diseñar los modelos sirve para tres cosas: saber si el problema tiene solución con estos datos (si nada se relaciona con el objetivo, ningún modelo hará milagros), elegir las variables de entrada y escoger el tipo de modelo (si las relaciones son lineales, un modelo lineal puede bastar).

{{< practicas "1.1" >}}

## 2. Correlaciones lineales

El **coeficiente de {{< g "correlacion" "correlación" >}} de Pearson** mide lo bien que una recta describe la relación entre dos variables numéricas. Va de −1 (relación lineal decreciente perfecta) a 1 (creciente perfecta); 0 significa que no hay relación **lineal**, no que no haya relación.

```python
import pandas as pd
from scipy.stats import pearsonr

tr = pd.read_parquet("datos/modelo/demanda_entrenamiento.parquet")
num = ["viajes_siguiente_hora", "temp", "lluvia_mm", "viento_kmh", "lag_1", "lag_24", "lag_168", "media_24h"]
print(tr[num].corr()["viajes_siguiente_hora"].sort_values())
r, p = pearsonr(tr["temp"], tr["viajes_siguiente_hora"])
```

La **matriz de correlaciones** (`df.corr()`) muestra a la vez la relación de cada variable con el objetivo y entre las variables de entrada: dos entradas muy correlacionadas entre sí (`lag_24` y `media_7d_misma_hora`) aportan casi la misma información.

Tres advertencias que hay que tener siempre presentes:

- **Correlación no implica causalidad.** La lluvia y el número de avisos de avería pueden ir juntos porque ambos dependen del invierno.
- Con cientos de miles de filas, **cualquier** correlación por pequeña que sea sale estadísticamente significativa (valor p diminuto). Lo que importa es su **tamaño**.
- Pearson es muy sensible a los **atípicos**: un puñado de valores extremos puede crear o esconder una correlación.

{{< ilustra id="ud01-correlacion" alt="Tres nubes de puntos. Correlación cercana a más 1: suben juntas. Cercana a 0: sin forma. Cercana a menos 1: cuando una sube la otra baja." pie="El signo dice la dirección; el tamaño, lo juntos que están los puntos." >}}

{{< practicas "1.2" >}}

## 3. Relaciones no lineales

Muchas relaciones reales no son rectas. La demanda de bicis sube con la temperatura hasta unos 25 °C y baja cuando hace mucho calor; depende de la hora con dos picos (mañana y tarde). Para detectarlas hay técnicas de la estadística y del aprendizaje automático:

| Técnica | Qué detecta | En Python |
|---|---|---|
| **Spearman** y **Kendall** | relaciones monótonas (siempre crecen o siempre decrecen), aunque no sean rectas | `df.corr(method="spearman")` |
| **{{< g "informacion_mutua" "Información mutua" >}}** | cualquier dependencia, también en forma de U o con varios picos | `mutual_info_regression`, `mutual_info_classif` |
| **Razón de correlación** | cuánto explica una categórica a una numérica | varianza de las medias por grupo / varianza total |
| **Importancia en un modelo** | qué variables usa un bosque aleatorio para predecir | `RandomForestRegressor().feature_importances_` |
| **{{< g "permutacion" "Importancia por permutación" >}}** | cuánto empeora un modelo si se desordena una variable | `sklearn.inspection.permutation_importance` |

```python
from sklearn.feature_selection import mutual_info_regression

X = tr[["temp", "hora_dia", "dia_semana", "lluvia_mm", "lag_24", "media_24h"]]
mi = mutual_info_regression(X, tr["viajes_siguiente_hora"], random_state=2026)
print(pd.Series(mi, index=X.columns).sort_values(ascending=False))
```

La hora del día tiene una correlación de Pearson baja con la demanda (los dos picos se compensan), pero una información mutua alta: es una relación fuerte que no es lineal. Por eso no basta con mirar la matriz de correlaciones.

La importancia por permutación es una técnica de **aprendizaje automático**: se entrena un modelo flexible, se desordena una columna de la validación y se mide cuánto empeora. Funciona con cualquier modelo y tiene en cuenta las interacciones entre variables, pero hay que interpretarla con cuidado cuando dos variables están muy correlacionadas (se reparten la importancia).

{{< animacion titulo="Importancia por permutación" alto="270" >}}
nodos:
  - {id: d, x: 90, y: 110, t: "Validación", sub: "hora, temp, lluvia…", forma: cilindro, w: 120, h: 70, c: 1}
  - {id: mo, x: 300, y: 110, t: "Modelo", sub: "ya entrenado", forma: caja, w: 120, h: 60, c: 3}
  - {id: e, x: 510, y: 110, t: "MAE = 0,31", sub: "error en validación", forma: caja, w: 120, h: 60, c: 2}
  - {id: m, x: 320, y: 230, t: "", forma: texto, w: 600, h: 20}
flechas:
  - {id: f1, de: d, a: mo}
  - {id: f2, de: mo, a: e}
pasos:
  - texto: "Tenemos un modelo ya entrenado y medimos su error con los datos de validación."
    mostrar: [d, mo, e, f1, f2, m]
    cambiar: {m: "Error de referencia: 0,31"}
    viaje: [{de: d, a: mo, t: "datos", c: 1}, {de: mo, a: e, t: "predicción", c: 3}]
  - texto: "Ahora **desordenamos al azar** la columna `hora` de la validación: cada fila recibe la hora de otra. El resto de columnas no se toca."
    cambiar: {d: "hora al azar", m: "Se desordena una sola columna"}
    resaltar: [d]
  - texto: "El error se dispara: sin la hora de verdad el modelo se equivoca mucho. La **hora es importante**."
    cambiar: {e: "MAE = 0,52", m: "La hora es importante"}
    viaje: [{de: d, a: mo, t: "hora al azar", c: 1}, {de: mo, a: e, t: "peor", c: 3}]
    resaltar: [e]
  - texto: "Si desordenamos `viento` y el error apenas cambia (0,31 → 0,32), el modelo casi no la usa. Se repite varias veces con cada variable y se promedia."
    cambiar: {d: "viento al azar", e: "MAE = 0,32", m: "El viento apenas importa"}
    viaje: [{de: d, a: mo, t: "viento al azar", c: 1}, {de: mo, a: e, t: "igual", c: 3}]
{{< /animacion >}}

> [!TIP]
> **Dibuja antes de calcular.** Hay datos con la misma media y la misma correlación que forman una recta, una curva o un dinosaurio. El número no lo dice, el gráfico sí.

{{< practicas "1.3" >}}

## 4. Categorizar y codificar las variables

Los modelos trabajan con números, así que las variables categóricas hay que **codificarlas**, y a veces conviene **categorizar** variables numéricas:

- **Mapas de bits ({{< g "one_hot" "one-hot" >}})**: una columna de 0 y 1 por categoría. El barrio, con 12 categorías, se convierte en 12 columnas. Es la codificación por defecto para variables nominales con pocas categorías.
- **Ordinal**: un entero que respeta el orden (`ocasional` = 0, `mensual` = 1, `anual` = 2). Solo para variables ordinales, o para árboles, que no se dejan engañar por un orden ficticio.
- **Codificación por objetivo**: la media de la variable objetivo en cada categoría. Muy útil con muchas categorías (las 60 estaciones), pero hay que calcularla con validación cruzada para no filtrar el objetivo (`TargetEncoder` de scikit-learn lo hace).
- **Categorización** de numéricas en tramos (hora punta / valle / noche; temperatura fría / templada / calurosa) cuando la relación con el objetivo va por escalones o se quiere un modelo más fácil de explicar.

```python
from sklearn.preprocessing import OneHotEncoder
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).set_output(transform="pandas")
barrios = ohe.fit_transform(tr[["barrio"]])        # columnas barrio_Ruzafa, barrio_Benimaclet…
```

Con la variable ya codificada se puede volver a medir su correlación con el objetivo: cada columna one-hot es una variable 0/1 y su correlación dice si estar en ese barrio aumenta o reduce la demanda.

{{< ilustra id="ud01-onehot" alt="La columna tiempo con sol, lluvia y nubes se convierte en tres columnas de ceros y unos. Con 1, 2 y 3 el modelo creería que nubes es el triple que sol." pie="Una columna por valor: así no se inventa un orden que no existe." >}}

{{< practicas "1.4" >}}

## 5. Transformaciones según la distribución

Algunas técnicas funcionan mejor si las variables tienen una distribución parecida a la normal y escalas comparables. La {{< g "transformacion" "transformación" >}} adecuada depende de **cómo se distribuyen los valores**:

| Distribución | Ejemplo | Transformación |
|---|---|---|
| Cola larga a la derecha, valores ≥ 0 | viajes por persona, minutos, lluvia | `np.log1p(x)` (logaritmo de 1 + x) |
| Asimétrica, con valores negativos | variación de bicis respecto a la hora anterior | Yeo-Johnson (`PowerTransformer`) |
| Asimétrica, valores > 0 | km | Box-Cox o Yeo-Johnson |
| Atípicos fuertes | cualquier variable con extremos | transformación por cuantiles (`QuantileTransformer`) o escalado robusto |
| Cíclica | hora, día de la semana, mes | seno y coseno |
| Escalas muy distintas | km (0-20) frente a viajes (0-900) | estandarización o reescalado |

```python
import numpy as np
from sklearn.preprocessing import PowerTransformer

pt = PowerTransformer(method="yeo-johnson")          # además estandariza el resultado
p = pd.read_parquet("datos/modelo/personas.parquet")
p_t = pt.fit_transform(p[["viajes", "minutos_medianos", "km_medianos"]])
print(pd.DataFrame(p_t).skew())                      # la asimetría baja mucho
```

Las transformaciones que **aprenden** de los datos (los parámetros de Box-Cox, la media de la estandarización) se ajustan solo con el entrenamiento. Y hay que **mirar el resultado**: un histograma antes y después dice más que cualquier número.

Los árboles y los bosques no necesitan transformaciones monótonas (solo les importa el orden de los valores), pero las redes neuronales, las SVM, k-medias y los modelos lineales sí.

{{< ilustra id="ud01-log" alt="A la izquierda, un histograma con casi todos los valores pequeños y una cola larga. A la derecha, los mismos datos tras el logaritmo: la forma queda simétrica." pie="El logaritmo encoge la cola y reparte los valores." >}}

{{< practicas "1.5" >}}

## 6. Seleccionar las variables más explicativas

Con las correlaciones medidas, se seleccionan las variables de entrada que **más explican** el objetivo y se descartan las que no aportan o repiten información. Menos variables significa modelos más rápidos, más fáciles de explicar y con menos riesgo de {{< g "sobreajuste" "sobreajuste" >}}.

| Método | Cómo funciona | En scikit-learn |
|---|---|---|
| **Filtro** | ordena por correlación o información mutua con el objetivo y se queda con las *k* mejores | `SelectKBest(mutual_info_regression, k=8)` |
| **Eliminar redundantes** | de cada pareja de entradas con correlación muy alta, quita una | a mano con la matriz de correlaciones |
| **Envoltura** | entrena el modelo con distintos subconjuntos y se queda con el mejor | `RFECV`, `SequentialFeatureSelector` |
| **Integrado** | el propio modelo descarta variables al entrenar | Lasso, importancias de un bosque con `SelectFromModel` |

```python
from sklearn.feature_selection import SelectKBest, mutual_info_regression

sel = SelectKBest(mutual_info_regression, k=8).fit(X_tr, y_tr)
print(X_tr.columns[sel.get_support()])
```

La selección automática es una **propuesta**: hay que revisarla con criterio. Una variable con poca correlación global puede ser clave en un grupo (la lluvia apenas importa de madrugada pero mucho en hora punta), y una muy correlacionada puede ser una fuga que se coló en la preparación.

{{< practicas "1.6" >}}

## 7. El documento de variables

Todo lo anterior se recoge en un documento que el equipo usará para **tomar decisiones durante el diseño** de los modelos. Una estructura útil:

1. **El problema**: qué se predice, para qué y con qué conjunto de datos.
2. **Variable de salida**: definición exacta, unidades, distribución (histograma) y, en clasificación, proporción de cada clase.
3. **Variables de entrada**: una tabla con nombre, descripción, tipo, codificación aplicada, transformación aplicada y si se selecciona o no, con el motivo.
4. **Correlaciones encontradas**: lineales (matriz) y no lineales (información mutua, importancia por permutación), con las gráficas que las muestran y su interpretación.
5. **Relaciones entre entradas**: grupos de variables redundantes.
6. **Recomendaciones para el diseño**: qué tipo de modelos parecen adecuados (si las relaciones son lineales o no), qué variables usar y qué dudas quedan.

{{< practicas "1.7" >}}

## Autoevaluación

{{< quiz >}}
- q: "La correlación de Pearson entre la hora del día y la demanda es casi 0. ¿Qué se puede concluir?"
  options: ["Que la hora no influye en la demanda", "Que no hay relación lineal, pero puede haber una relación no lineal fuerte", "Que hay un error en los datos", "Que hay que eliminar la hora"]
  answer: 1
  explain: "Los dos picos diarios no forman una recta; la información mutua sí los detecta."
- q: "¿Qué técnica detecta una relación en forma de U entre temperatura y demanda?"
  options: ["Pearson", "Spearman", "Información mutua", "Ninguna"]
  answer: 2
  explain: "Spearman solo detecta relaciones monótonas; la información mutua, cualquier dependencia."
- q: "¿Cómo se codifica el barrio (12 categorías sin orden) para una red neuronal?"
  options: ["Con un entero del 1 al 12", "Con 12 columnas de ceros y unos (one-hot)", "Con su nombre", "No se puede usar"]
  answer: 1
  explain: "Es nominal: un entero inventaría un orden que no existe."
- q: "Los minutos medianos por persona tienen una cola larga a la derecha. ¿Qué transformación es adecuada?"
  options: ["Seno y coseno", "Logaritmo (log1p) o Yeo-Johnson", "One-hot", "Ninguna, nunca se transforma"]
  answer: 1
  explain: "Reducen la asimetría de distribuciones con cola larga."
- q: "En la importancia por permutación, si al desordenar una variable el error no cambia…"
  options: ["La variable es la más importante", "El modelo apenas usa esa variable", "El modelo está mal entrenado", "Hay fuga de datos"]
  answer: 1
  explain: "Si da igual su valor, el modelo no depende de ella."
- q: "Dos variables de entrada tienen una correlación de 0,97 entre sí. ¿Qué se suele hacer?"
  options: ["Usar las dos siempre", "Quedarse con una, porque aportan casi la misma información", "Eliminar las dos", "Multiplicarlas"]
  answer: 1
  explain: "Son redundantes; una de ellas basta y el modelo queda más simple."
{{< /quiz >}}

> [!TIP]
> **Ponte a prueba.** ¿Has terminado la unidad? Intenta ganar la medalla en el [juego](/ud01-correlaciones/ud01-juego/): quiz, parejas y caza de errores.
