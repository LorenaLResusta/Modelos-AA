---
title: "UD02 · Prácticas"
weight: 2
bookToc: true
---

# UD02 · Prácticas

{{< ra "RA2:a,b,c,d" >}}

| Práctica | Tipo | Nivel | Horas | CE principales |
|---|---|---|--:|---|
| [2.1 PCA paso a paso](#práctica-21--pca-paso-a-paso) | Guiada | ●○○ | 2 | RA2: a, b |
| [2.2 Mapas con t-SNE](#práctica-22--mapas-con-t-sne) | Guiada | ●●○ | 1,5 | RA2: a |
| [2.3 Un autocodificador](#práctica-23--un-autocodificador) | Guiada | ●●○ | 2 | RA2: a, b |
| [2.4 Reducir dentro de la canalización](#práctica-24--reducir-dentro-de-la-canalización) | Guiada | ●●○ | 1,5 | RA2: c |
| [Tarea del proyecto · Variables latentes de las personas](#tarea-del-proyecto--variables-latentes-de-las-personas) | Proyecto | ●●○ | 2 | RA2: a, b, c, d |
| **Total** | | | **9 h** | |

---

## Práctica 2.1 · PCA paso a paso

{{< practica num="2.1" tipo="Guiada" duracion="2 h" nivel="1" ra="RA2: a, b" teo="2.1 2.2" entorno="Python 3.12 · scikit-learn · seaborn" entrega="cuadernos/p2_1-pca.ipynb + datos/reducido/" >}}

{{< teoria "2.1" >}}

#### Objetivo

Aplicar el análisis de componentes principales e interpretar sus resultados, creando una copia transformada del conjunto.

#### Desarrollo

{{% steps %}}

1. **Prepara** las 8 variables numéricas de las personas (con `log1p` en las de cola larga) y separa un 20 % como prueba con `random_state=2026`.
2. **Sin estandarizar.** Aplica PCA a las variables tal cual y mira qué variable domina la primera componente. Explica por qué.
3. **Estandarizado.** Repite con `StandardScaler` antes. Dibuja la varianza explicada por componente y la acumulada, y decide cuántas componentes conservar.
4. **Cargas.** Dibuja las cargas de las dos primeras componentes como mapa de calor y ponles nombre.
5. **Proyección.** Dibuja las personas en el plano PC1-PC2 coloreadas por tipo de abono. ¿Se separan?
6. **Copia.** Escribe `guardar_reducido()` como en la teoría y guarda la copia transformada, el modelo y sus parámetros.

{{% /steps %}}

#### Lista de comprobación

- [ ] Efecto de no estandarizar explicado.
- [ ] Varianza explicada y número de componentes decidido.
- [ ] Componentes interpretadas por sus cargas.
- [ ] Copia transformada con modelo y parámetros guardados.

---

## Práctica 2.2 · Mapas con t-SNE

{{< practica num="2.2" tipo="Guiada" duracion="1,5 h" nivel="2" ra="RA2: a" teo="2.3" entorno="Python 3.12 · scikit-learn · seaborn" entrega="cuadernos/p2_2-tsne.ipynb" >}}

{{< teoria "2.2" >}}

#### Objetivo

Utilizar una técnica no lineal de reducción de la dimensión para visualizar los datos y conocer el efecto de sus parámetros.

#### Desarrollo

{{% steps %}}

1. **Mapa.** Aplica t-SNE a las personas estandarizadas y dibuja el mapa coloreado por abono y por proporción de viajes en fin de semana.
2. **Perplejidad.** Repite con perplejidad 5, 30 y 100 y dibuja los tres mapas juntos. Describe qué cambia.
3. **Semilla.** Repite con tres semillas distintas. ¿Se mantienen los grupos? ¿Y su posición?
4. **PCA antes.** Reduce primero a 5 componentes con PCA y aplica t-SNE sobre ellas. Compara tiempo y resultado.
5. **Advertencias.** Escribe tres conclusiones que **no** se pueden sacar de estos mapas.

{{% /steps %}}

#### Lista de comprobación

- [ ] Mapa coloreado por dos variables.
- [ ] Efecto de la perplejidad y de la semilla.
- [ ] Combinación PCA + t-SNE.
- [ ] Límites de la técnica explicados.

---

## Práctica 2.3 · Un autocodificador

{{< practica num="2.3" tipo="Guiada" duracion="2 h" nivel="2" ra="RA2: a, b" teo="2.4 2.5" entorno="Python 3.12 · scikit-learn" entrega="src/bicituria/modelos/reduccion.py + cuadernos/p2_3-autocodificador.ipynb" >}}

{{< teoria "2.3" >}}

#### Objetivo

Reducir la dimensión con un autocodificador basado en redes neuronales y programar la copia del conjunto con sus variables latentes.

#### Desarrollo

{{% steps %}}

1. **Entrena** un autocodificador `(6, 2, 6)` con activación `tanh` sobre las personas estandarizadas del entrenamiento. Anota el número de iteraciones y el error de reconstrucción en entrenamiento y prueba.
2. **Latentes.** Programa `codificar()` y dibuja las personas en el plano de las dos variables latentes. Compáralo con el de PCA.
3. **Arquitectura.** Prueba cuellos de botella de 1, 2 y 3 neuronas y activaciones `tanh` y `relu` (adaptando `codificar()`). Haz una tabla con el error de reconstrucción de cada combinación.
4. **Anomalías.** Lista las 10 personas con mayor error de reconstrucción y mira sus variables originales. ¿Qué tienen de raro?
5. **Clase reutilizable.** Escribe en `reduccion.py` una clase `Autocodificador` con métodos `fit` y `transform` (que envuelva el `MLPRegressor`), para poder usarla en una canalización. Comenta el papel de cada parámetro.

{{% /steps %}}

#### Lista de comprobación

- [ ] Autocodificador entrenado con su error de reconstrucción.
- [ ] Variables latentes visualizadas y comparadas con PCA.
- [ ] Tabla de arquitecturas probadas.
- [ ] Anomalías analizadas y clase reutilizable comentada.

---

## Práctica 2.4 · Reducir dentro de la canalización

{{< practica num="2.4" tipo="Guiada" duracion="1,5 h" nivel="2" ra="RA2: c" teo="2.6" entorno="Python 3.12 · scikit-learn" entrega="cuadernos/p2_4-canalizacion.ipynb" >}}

{{< teoria "2.4" >}}

#### Objetivo

Aplicar las transformaciones de reducción durante el entrenamiento, antes de que las muestras se usen como entrada de los modelos.

#### Desarrollo

{{% steps %}}

1. **La forma incorrecta.** Ajusta PCA con **todas** las personas y después divide en entrenamiento y prueba. Explica dónde está la fuga.
2. **La correcta.** Construye una canalización `StandardScaler → PCA → KMeans(n_clusters=4)` y ajústala solo con el entrenamiento. Aplícala a la prueba.
3. **Como hiperparámetro.** En el problema de la demanda, con una muestra de 50 000 filas, busca con `GridSearchCV` el número de componentes (2, 4, 8, todas) de una canalización `StandardScaler → PCA → Ridge`. ¿Mejora o empeora reducir?
4. **Autocodificador en la canalización.** Sustituye PCA por tu clase `Autocodificador` y compara.
5. **Tiempo.** Mide el tiempo de entrenamiento con y sin reducción.

{{% /steps %}}

#### Lista de comprobación

- [ ] Fuga de la forma incorrecta explicada.
- [ ] Canalización con reducción ajustada solo con entrenamiento.
- [ ] Número de componentes elegido como hiperparámetro.
- [ ] Autocodificador en la canalización y tiempos comparados.

---

## Tarea del proyecto · Variables latentes de las personas

{{< practica etiqueta="Proyecto" num="UD02" tipo="Proyecto" duracion="2 h" nivel="2" ra="RA2: a, b, c, d" teo="2.5 2.7" entorno="Python 3.12 · scikit-learn · Markdown" entrega="src/bicituria/modelos/reduccion.py e informes/reduccion.md" >}}

{{< teoria "2.P" >}}

Deja en `reduccion.py` una orden que genere en `datos/reducido/` las copias del conjunto de personas reducidas con PCA y con tu autocodificador, cada una con su modelo y sus parámetros en JSON. Redacta `informes/reduccion.md` con la tabla de la teoría para cada técnica probada (PCA, t-SNE y autocodificador): variables de entrada, preprocesado, **valores concretos de los parámetros**, resultados (varianza explicada, error de reconstrucción, gráficas) e interpretación, y recomienda qué representación usar para agrupar a las personas en la UD04.
