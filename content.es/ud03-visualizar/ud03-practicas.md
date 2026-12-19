---
title: "UD03 · Prácticas"
weight: 2
bookToc: true
---

# UD03 · Prácticas

{{< ra "RA3:a,b,c,d" >}}

| Práctica | Tipo | Nivel | Horas | CE principales |
|---|---|---|--:|---|
| [3.1 Gráficas que verifican correlaciones](#práctica-31--gráficas-que-verifican-correlaciones) | Guiada | ●○○ | 2 | RA3: a, c |
| [3.2 Gráficas de transformaciones y reducción](#práctica-32--gráficas-de-transformaciones-y-reducción) | Guiada | ●●○ | 2 | RA3: a, d |
| [3.3 El informe de gráficas](#práctica-33--el-informe-de-gráficas) | Autónoma | ●●○ | 1,5 | RA3: c, d |
| [Tarea del proyecto · La presentación al equipo](#tarea-del-proyecto--la-presentación-al-equipo) | Proyecto | ●●○ | 1,5 | RA3: b |
| **Total** | | | **7 h** | |

---

## Práctica 3.1 · Gráficas que verifican correlaciones

{{< practica num="3.1" tipo="Guiada" duracion="2 h" nivel="1" ra="RA3: a, c" teo="3.1 3.2" entorno="Python 3.12 · matplotlib · seaborn · scikit-learn" entrega="src/bicituria/modelos/graficas.py + informes/img/" >}}

{{< teoria "3.1" >}}

#### Objetivo

Generar con programas varias representaciones que verifiquen las correlaciones encontradas.

#### Desarrollo

{{% steps %}}

1. **Funciones.** Escribe en `graficas.py` funciones que reciban un *DataFrame* y unos nombres de columna y guarden la gráfica en `informes/img/`: histograma, dispersión con tendencia, media por tramos, cajas por grupo, mapa de calor de correlaciones y líneas temporales.
2. **Correlaciones lineales.** Dibuja las tres entradas más correlacionadas con la demanda según la UD01 con dispersión y tendencia (muestra y transparencia).
3. **No lineales.** Dibuja la demanda media por hora del día (separando laborables y fines de semana) y por tramos de temperatura.
4. **Matriz.** Mapa de calor de correlaciones de Spearman con valores y paleta divergente; `pairplot` de las 5 variables más relevantes coloreado por fin de semana.
5. **Lo que ha aprendido un modelo.** Entrena un `HistGradientBoostingRegressor` con una muestra y dibuja la dependencia parcial de la hora y la temperatura. ¿Coincide con las gráficas anteriores?

{{% /steps %}}

#### Lista de comprobación

- [ ] Funciones de gráficas reutilizables.
- [ ] Correlaciones lineales y no lineales verificadas.
- [ ] Mapa de calor y matriz de dispersión.
- [ ] Dependencia parcial comparada con la exploración.

---

## Práctica 3.2 · Gráficas de transformaciones y reducción

{{< practica num="3.2" tipo="Guiada" duracion="2 h" nivel="2" ra="RA3: a, d" teo="3.3" entorno="Python 3.12 · matplotlib · seaborn · SciPy" entrega="cuadernos/p3_2-graficas-reduccion.ipynb" >}}

{{< teoria "3.2" >}}

#### Objetivo

Verificar visualmente las transformaciones y la reducción de la dimensión aplicadas, y valorar la relación entre las variables latentes y las de salida.

#### Desarrollo

{{% steps %}}

1. **Transformaciones.** Para las variables transformadas en la UD01, dibuja histogramas antes y después y un gráfico Q-Q de la versión transformada.
2. **PCA.** Dibuja la varianza explicada y acumulada, el mapa de calor de las cargas y un *biplot* de las dos primeras componentes.
3. **Latentes y salida.** Colorea las proyecciones de PCA, t-SNE y autocodificador por tipo de abono y por número de viajes. Calcula la correlación de Spearman de cada variable latente con esas dos salidas y preséntala en una tabla.
4. **Autocodificador.** Histograma del error de reconstrucción, marcando el umbral a partir del cual consideras una persona anómala.
5. **Valoración.** Para cada gráfica, escribe en una celda de texto qué se observa y qué valoración haces.

{{% /steps %}}

#### Lista de comprobación

- [ ] Transformaciones verificadas con histogramas y Q-Q.
- [ ] Gráficas de PCA completas.
- [ ] Relación entre latentes y salidas mostrada y cuantificada.
- [ ] Valoración de cada gráfica.

---

## Práctica 3.3 · El informe de gráficas

{{< practica num="3.3" tipo="Autónoma" duracion="1,5 h" nivel="2" ra="RA3: c, d" teo="3.4 3.5" entorno="Markdown · Python 3.12" entrega="informes/graficas.md" >}}

{{< teoria "3.3" >}}

#### Objetivo

Recoger las gráficas en un informe con una explicación de cómo se obtuvieron y una valoración de cada una.

#### Desarrollo

{{% steps %}}

1. **Organiza** el informe por preguntas: qué explica la demanda, cómo se relacionan las entradas, qué conservan las reducciones, qué personas son raras.
2. **Selecciona** las 8-10 gráficas más útiles de las prácticas anteriores. Rehazlas aplicando las buenas prácticas de la teoría (títulos que dicen la conclusión, unidades, paletas accesibles).
3. **Escribe** para cada una: pregunta, cómo se obtuvo (datos, muestra, transformaciones, función), qué se observa con cifras y valoración.
4. **Revisión cruzada.** Intercambia el informe con otra persona del grupo y anota sus dudas: ¿se entienden las gráficas sin tu explicación oral?

{{% /steps %}}

#### Lista de comprobación

- [ ] Informe organizado por preguntas.
- [ ] Gráficas rehechas con buenas prácticas.
- [ ] Obtención, observación y valoración de cada gráfica.
- [ ] Revisión de otra persona incorporada.

---

## Tarea del proyecto · La presentación al equipo

{{< practica etiqueta="Proyecto" num="UD03" tipo="Proyecto" duracion="1,5 h" nivel="2" ra="RA3: b" teo="3.6" entorno="Marp, Quarto o el programa de presentaciones que prefieras" entrega="informes/presentacion.md (o .pdf) e informes/infografia.png" >}}

{{< teoria "3.P" >}}

Prepara una presentación de 8-10 diapositivas para el equipo de BiciTuria con lo que has descubierto en las tres primeras unidades: el problema, 3-5 hallazgos (uno por diapositiva, con una gráfica simplificada y un título que enuncie la idea), tu propuesta de variables y de representación para los modelos, y las preguntas que el equipo debe decidir. Acompáñala de una infografía de una página. Se presenta en clase en 5 minutos y se recogen las conclusiones del grupo al final del informe de gráficas.
