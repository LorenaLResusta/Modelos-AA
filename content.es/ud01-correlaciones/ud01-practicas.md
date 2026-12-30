---
title: "UD01 · Prácticas"
weight: 2
bookToc: true
---

# UD01 · Prácticas

{{< ra "RA1:a,b,c,d,e" >}}

| Práctica | Tipo | Nivel | Horas | CE principales |
|---|---|---|--:|---|
| [1.1 Correlaciones lineales](#práctica-11--correlaciones-lineales) | Guiada | ●○○ | 1,5 | RA1: a |
| [1.2 Relaciones no lineales](#práctica-12--relaciones-no-lineales) | Guiada | ●●○ | 2 | RA1: a |
| [1.3 Codificar y transformar](#práctica-13--codificar-y-transformar) | Guiada | ●●○ | 2 | RA1: b, c |
| [1.4 Seleccionar las variables](#práctica-14--seleccionar-las-variables) | Autónoma | ●●○ | 1,5 | RA1: d |
| [Tarea del proyecto · El documento de variables](#tarea-del-proyecto--el-documento-de-variables) | Proyecto | ●●○ | 1 | RA1: a, b, c, d, e |
| **Total** | | | **8 h** | |

---

## Práctica 1.1 · Correlaciones lineales

{{< practica num="1.1" tipo="Guiada" duracion="1,5 h" nivel="1" ra="RA1: a" teo="1.1 1.2" entorno="Python 3.12 · pandas · SciPy · seaborn" entrega="cuadernos/p1_1-correlaciones.ipynb" >}}

{{< teoria "1.1" >}}

#### Objetivo

Buscar correlaciones lineales entre las variables de entrada y la variable objetivo con técnicas estadísticas.

#### Desarrollo

{{% steps %}}

1. **Carga** los conjuntos de entrenamiento de demanda y personas (o genéralos con `preparar.py`, como se explica en la [guía del proyecto](/guia/proyecto/)).
2. **Entradas y salida.** Haz una tabla con todas las columnas del conjunto de demanda, separando la variable objetivo, las entradas y las columnas que no deben usarse (identificadores, la otra etiqueta).
3. **Matriz.** Calcula la matriz de Pearson de las variables numéricas y dibújala como mapa de calor. Ordena las entradas por su correlación con `viajes_siguiente_hora`.
4. **Significación y tamaño.** Calcula el valor p de las tres correlaciones más bajas. ¿Son significativas? ¿Son importantes? Explica la diferencia.
5. **Atípicos.** Repite la correlación entre `lluvia_mm` y el objetivo quitando las horas de lluvia más intensa (el 1 % superior). ¿Cambia mucho?
6. **Redundancia.** Lista las parejas de entradas con correlación mayor que 0,8 entre sí.

{{% /steps %}}

#### Lista de comprobación

- [ ] Entradas, salida y columnas excluidas identificadas.
- [ ] Matriz de correlaciones dibujada y ordenada.
- [ ] Diferencia entre significativa e importante explicada.
- [ ] Efecto de los atípicos y parejas redundantes.

---

## Práctica 1.2 · Relaciones no lineales

{{< practica num="1.2" tipo="Guiada" duracion="2 h" nivel="2" ra="RA1: a" teo="1.3" entorno="Python 3.12 · scikit-learn · seaborn" entrega="cuadernos/p1_2-no-lineales.ipynb" >}}

{{< teoria "1.2" >}}

{{< ilustra id="ud01-p-anscombe" alt="Dos nubes con la misma correlación. Una es una recta con ruido y la otra una curva. El número es igual y la forma no: hay que dibujar antes de decidir." pie="Mismo número y distinta forma: dibuja siempre antes de decidir." >}}

#### Objetivo

Buscar correlaciones no lineales aplicando técnicas de la estadística y del aprendizaje automático.

#### Desarrollo

{{% steps %}}

1. **Spearman.** Calcula la matriz de Spearman y compárala con la de Pearson. ¿Qué variables cambian más? ¿Por qué?
2. **Información mutua.** Calcula la información mutua de cada entrada con el objetivo y compara el orden con el de Pearson. Fíjate en `hora_dia`.
3. **Ver la forma.** Dibuja la media del objetivo por hora del día y por tramos de temperatura de 2 °C. Describe la forma de cada relación.
4. **Clasificación.** Para `vacia_siguiente_hora` (solo estaciones con sensor), calcula `mutual_info_classif` y la proporción de horas vacías según `bicis_ahora`.
5. **Con un modelo.** Entrena un `RandomForestRegressor(n_estimators=100, max_depth=10, random_state=2026)` con una muestra de 50 000 filas y calcula las importancias integradas y por permutación sobre la validación. Compara los dos órdenes.
6. **Conclusión.** ¿Qué relaciones habría pasado por alto si solo hubieras mirado Pearson?

{{% /steps %}}

#### Lista de comprobación

- [ ] Spearman frente a Pearson.
- [ ] Información mutua para regresión y clasificación.
- [ ] Forma de las relaciones dibujada.
- [ ] Importancias de un bosque y por permutación comparadas.

---

## Práctica 1.3 · Codificar y transformar

{{< practica num="1.3" tipo="Guiada" duracion="2 h" nivel="2" ra="RA1: b, c" teo="1.4 1.5" entorno="Python 3.12 · scikit-learn · seaborn" entrega="cuadernos/p1_3-codificar-transformar.ipynb" >}}

{{< teoria "1.3" >}}

#### Objetivo

Aplicar procedimientos de categorización y codificación de variables y las transformaciones matemáticas adecuadas a su distribución.

#### Desarrollo

{{% steps %}}

1. **Mapas de bits.** Codifica `barrio` con `OneHotEncoder` y calcula la correlación de cada columna con el objetivo. ¿Qué barrios tienen más demanda?
2. **Otras codificaciones.** Codifica la estación con `TargetEncoder` y el abono de las personas con `OrdinalEncoder`. Explica cuándo usarías cada una.
3. **Categorizar.** Crea `franja` (madrugada, mañana punta, mediodía, tarde punta, noche) y `sensacion` (frío, templado, calor) y compara su información mutua con la de las variables originales.
4. **Distribuciones.** Dibuja el histograma de `viajes`, `minutos_medianos`, `km_medianos` y `antiguedad_dias` de las personas y calcula su asimetría.
5. **Transformar.** Aplica a cada una la transformación que creas adecuada (`log1p`, Yeo-Johnson, cuantiles) y dibuja el antes y el después. Justifica cada elección.
6. **Ciclos.** Comprueba con un gráfico de dispersión de `hora_sen` frente a `hora_cos` que las 23 h y las 0 h quedan juntas.

{{% /steps %}}

#### Lista de comprobación

- [ ] One-hot con correlaciones por categoría.
- [ ] Codificación por objetivo y ordinal justificadas.
- [ ] Categorizaciones comparadas con las originales.
- [ ] Transformaciones elegidas según la distribución, con gráficas.

---

## Práctica 1.4 · Seleccionar las variables

{{< practica num="1.4" tipo="Autónoma" duracion="1,5 h" nivel="2" ra="RA1: d" teo="1.6" entorno="Python 3.12 · scikit-learn" entrega="cuadernos/p1_4-seleccion.ipynb" >}}

{{< teoria "1.4" >}}

#### Objetivo

Seleccionar las variables de entrada más explicativas considerando su correlación con la variable objetivo.

#### Desarrollo

{{% steps %}}

1. **Filtro.** Selecciona las 8 mejores entradas con `SelectKBest` y `mutual_info_regression`, y las 8 mejores con `f_regression`. ¿Coinciden?
2. **Redundancia.** De las parejas redundantes de la práctica 1.1, decide cuál quitar en cada caso.
3. **Envoltura.** Con una muestra de 30 000 filas, aplica `RFECV` con un árbol de decisión y mira cuántas variables elige.
4. **Comprobación rápida.** Entrena un `HistGradientBoostingRegressor` con todas las variables y con tu selección final y compara el error absoluto medio en la validación.
5. **Decisión** final razonada: lista de variables seleccionadas y descartadas con su motivo.

{{% /steps %}}

#### Lista de comprobación

- [ ] Dos selecciones por filtro comparadas.
- [ ] Redundancias resueltas.
- [ ] Selección por envoltura.
- [ ] Comprobación con un modelo y decisión razonada.

---

## Tarea del proyecto · El documento de variables

{{< practica etiqueta="Proyecto" num="UD01" tipo="Proyecto" duracion="1 h" nivel="2" ra="RA1: a, b, c, d, e" teo="1.7" entorno="Markdown" entrega="informes/variables.md" >}}

{{< teoria "1.P" >}}

Redacta `informes/variables.md` con la estructura de la teoría para el problema de la demanda y, más brevemente, para el del vaciado: el problema, la variable de salida con su distribución, la tabla de variables de entrada (tipo, codificación, transformación, seleccionada o no y por qué), las correlaciones lineales y no lineales encontradas con sus gráficas e interpretación, las variables redundantes y tus recomendaciones para el diseño de los modelos.
