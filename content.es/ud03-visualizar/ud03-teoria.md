---
title: "UD03 · Teoría"
weight: 1
bookToc: true
---

# UD03 · Representar y comunicar con gráficos

## Resumen del tema

Una correlación calculada o una reducción de la dimensión no están comprobadas hasta que **se ven**: un coeficiente de 0,6 puede esconder una relación limpia o una nube con un par de atípicos. En esta unidad aprendes a elegir y programar las gráficas que verifican las correlaciones y las transformaciones, a valorar lo que muestra cada una, a reunirlas en un informe y a preparar con ellas una presentación para que el equipo saque conclusiones en común.

{{< ra "RA3:a,b,c,d" >}}

> [!TIP]
> **Desde cero.** Un buen gráfico responde a **una** pregunta y se entiende sin que nadie lo explique. Antes de dibujar, escribe la pregunta («¿la lluvia reduce los viajes?») y después elige el gráfico que mejor la contesta, no al revés.

### Objetivos de aprendizaje

- Elegir la representación gráfica según la pregunta y el tipo de variables.
- Programar gráficas que verifiquen las correlaciones encontradas.
- Programar gráficas que verifiquen las transformaciones y la reducción de la dimensión.
- Aplicar buenas prácticas de visualización.
- Recoger las gráficas en un informe con una valoración de cada una.
- Preparar diapositivas o infografías para presentar los resultados al equipo.

---

## 1. Un gráfico para cada pregunta

| Pregunta | Variables | Gráfico |
|---|---|---|
| ¿Cómo se distribuye? | una numérica | histograma, densidad, caja, violín |
| ¿Cuántos de cada? | una categórica | barras (ordenadas) |
| ¿Se relacionan? | dos numéricas | dispersión (con transparencia o hexágonos si hay muchos puntos), con línea de tendencia |
| ¿Cambia según el grupo? | numérica y categórica | cajas o violines por grupo, medias con intervalo |
| ¿Cómo se combinan? | dos categóricas | mapa de calor de una tabla cruzada |
| ¿Cómo evoluciona? | numérica y tiempo | líneas |
| ¿Qué variables van juntas? | muchas numéricas | matriz de correlaciones como mapa de calor, matriz de dispersión (`pairplot`) |
| ¿Se forman grupos? | muchas variables | proyección en 2D (PCA, t-SNE) coloreada |

En Python, **matplotlib** da el control total y **seaborn** construye sobre él los gráficos estadísticos con una línea. Para gráficos interactivos que se pueden explorar con el ratón (útiles en presentaciones), existen Plotly o Altair.

```python
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
fig, ax = plt.subplots(figsize=(7, 4))
sns.barplot(data=tr, x="hora_dia", y="viajes_siguiente_hora", errorbar=("ci", 95), ax=ax)
ax.set(title="Viajes por hora del día", xlabel="Hora", ylabel="Viajes por estación y hora")
fig.savefig("informes/img/viajes-hora.png", dpi=150, bbox_inches="tight")
```

{{< practicas "3.1" >}}

## 2. Verificar correlaciones con gráficos

Cada {{< g "correlacion" "correlación" >}} importante de la UD01 se comprueba con un gráfico:

- **Dispersión con tendencia** (`sns.regplot`, o `lowess=True` para una curva suave): muestra si la relación es una recta, una curva o una nube sin forma, y si unos pocos atípicos la están creando. Con cientos de miles de puntos se usa una muestra, transparencia (`alpha`) o hexágonos (`plt.hexbin`).
- **Media del objetivo por tramos** de la variable de entrada: la forma más clara de ver relaciones no lineales, como la demanda según la temperatura.
- **Mapa de calor de la matriz de correlaciones**, con los valores escritos y una paleta divergente centrada en 0 (`cmap="RdBu_r", center=0`).
- **Matriz de dispersión** (`sns.pairplot`) de las 4-6 variables más relevantes, coloreada por una categoría.
- **Dependencia parcial** de un modelo (`PartialDependenceDisplay`): cómo cambia la predicción al variar una entrada, con las demás fijas. Verifica lo que ha aprendido el modelo.

```python
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
muestra = tr.sample(20_000, random_state=2026)
sns.regplot(data=muestra, x="lag_24", y="viajes_siguiente_hora", x_jitter=.2,
            scatter_kws={"alpha": .1}, line_kws={"color": "C1"}, ax=ax[0])
tr.groupby(pd.cut(tr["temp"], range(-2, 42, 2)), observed=True)["viajes_siguiente_hora"].mean().plot(ax=ax[1], marker="o")
ax[1].set(title="Demanda media por tramo de temperatura", xlabel="°C", ylabel="Viajes")
```

{{< practicas "3.2" >}}

## 3. Verificar transformaciones y reducciones

Las transformaciones y la reducción de la dimensión también se comprueban viéndolas:

| Qué se verifica | Gráfico |
|---|---|
| Que una transformación reduce la asimetría | histogramas antes y después, lado a lado |
| Que una variable se aproxima a la normal | gráfico cuantil-cuantil (Q-Q) |
| Cuántas componentes conservar | varianza explicada por componente (barras) y acumulada (línea) |
| Qué significa cada componente | mapa de calor de las cargas, o *biplot* (puntos y flechas de las variables) |
| Si la reducción separa grupos | proyección en 2D coloreada por una categoría |
| **Si las variables latentes se relacionan con la salida** | proyección coloreada por la variable objetivo; correlación de cada latente con la salida |
| Qué tal reconstruye un autocodificador | histograma del error de reconstrucción |

Este último punto es el que pide explícitamente el BOE: valorar la **correlación entre las variables latentes y las variables de salida**. Si la primera componente principal de las personas («intensidad de uso») se relaciona fuertemente con el tipo de abono, la reducción ha capturado algo relevante para el problema; si las latentes no se relacionan con nada de interés, quizás se ha perdido la información útil.

```python
import numpy as np
lat = pd.DataFrame(Z_tr[:, :3], columns=["PC1", "PC2", "PC3"], index=p_tr.index)
lat["anual"] = (p_tr["abono"] == "anual").astype(int)
print(lat.corr(method="spearman")["anual"])
sns.scatterplot(data=lat, x="PC1", y="PC2", hue=p_tr["abono"], alpha=.4, s=10)
```

{{< animacion titulo="Del dato a la conclusión: valorar una gráfica" alto="270" >}}
nodos:
  - {id: p, x: 90, y: 110, t: "Pregunta", sub: "¿la lluvia reduce viajes?", forma: caja, w: 150, h: 60, c: 1}
  - {id: g, x: 270, y: 110, t: "Gráfica", sub: "media por tramo de lluvia", forma: caja, w: 150, h: 60, c: 3}
  - {id: o, x: 450, y: 110, t: "Observación", sub: "baja un 40 % con > 1 mm", forma: caja, w: 150, h: 60, c: 3}
  - {id: c, x: 550, y: 210, t: "Conclusión", sub: "usar la lluvia", forma: caja, w: 120, h: 60, c: 2}
  - {id: m, x: 300, y: 240, t: "", forma: texto, w: 420, h: 20}
flechas:
  - {id: f1, de: p, a: g}
  - {id: f2, de: g, a: o}
  - {id: f3, de: o, a: c}
pasos:
  - texto: "Todo empieza con una **pregunta** concreta, no con un gráfico. (Los valores de este ejemplo son ilustrativos.)"
    mostrar: [p, m]
    cambiar: {m: "Primero la pregunta"}
  - texto: "Se elige la **gráfica** que mejor la contesta: para una relación quizá no lineal, la media de viajes por tramos de lluvia, con su intervalo."
    mostrar: [g, f1]
    cambiar: {m: "La gráfica adecuada"}
  - texto: "Se describe lo que **se ve**, con números: «con más de 1 mm de lluvia, la demanda media baja un 40 %; con lluvia débil apenas cambia»."
    mostrar: [o, f2]
    cambiar: {m: "Observación objetiva"}
  - texto: "Y se **valora**: qué significa para el proyecto y cuánto podemos fiarnos (¿hay pocas horas con lluvia fuerte?). Esa valoración acompaña a cada gráfica del informe."
    mostrar: [c, f3]
    cambiar: {m: "Valoración y decisión"}
{{< /animacion >}}

{{< practicas "3.3" >}}

## 4. Buenas prácticas

Un gráfico mal hecho puede ocultar una relación o inventar una que no existe. Reglas básicas:

- **Título que diga la conclusión** o la pregunta, ejes con nombre y **unidades**, leyenda solo si hace falta.
- **El eje de las barras empieza en 0**; en líneas y dispersión puede no hacerlo, pero indícalo.
- **Ordenar** las barras por valor, salvo que la categoría tenga un orden natural (horas, meses).
- **Color con intención**: una paleta secuencial para cantidades, divergente para valores con un centro (correlaciones), categórica para grupos. Comprueba que se entiende sin color (daltonismo): paletas como `viridis` o `colorblind`.
- **Nada de 3D ni de gráficos de tarta** con muchas porciones: distorsionan las proporciones.
- **Muchos puntos**: muestra, transparencia o hexágonos; un borrón negro no enseña nada.
- **Misma escala** al comparar gráficos lado a lado (`sharey=True`).
- **Honestidad**: no recortar ejes ni periodos para exagerar un efecto, y mostrar la incertidumbre (intervalos, número de datos) cuando la hay.

> [!TIP]
> **La prueba de los cinco segundos.** Enseña el gráfico a alguien cinco segundos y tápalo. ¿Qué recuerda? Si no es tu mensaje, simplifica.

{{< practicas "3.4" >}}

## 5. El informe de gráficas

Las gráficas se recogen en un **informe** organizado por preguntas, no por tipo de gráfico. Cada gráfica va con:

1. **Qué pregunta responde.**
2. **Cómo se ha obtenido**: datos usados (todo el conjunto, una muestra, el entrenamiento), transformaciones aplicadas y el código o la función que la genera.
3. **Qué se observa**, con cifras.
4. **Valoración**: qué significa para el diseño del modelo, cuánto podemos fiarnos y qué dudas deja; en las reducciones, la relación entre las variables latentes y la salida.

Lo más práctico es escribir el informe en Markdown con las imágenes guardadas por el propio cuaderno (`fig.savefig`), o directamente en un cuaderno de Jupyter que se exporta a HTML o PDF. Las gráficas se generan **con código**, nunca se retocan a mano, para que se puedan rehacer si cambian los datos.

{{< practicas "3.5" >}}

## 6. Presentar al equipo

El objetivo de presentar no es enseñar todas las gráficas, sino que el **equipo saque conclusiones en común** y tome decisiones. Para eso:

- **Una idea por diapositiva**, con un título que la enuncie («La demanda depende más de la hora que del tiempo») y una sola gráfica, simplificada respecto a la del informe.
- **Estructura**: el problema → lo que hemos encontrado (3-5 hallazgos) → lo que proponemos → lo que hay que decidir juntos.
- **Preguntas para el equipo** al final de cada bloque: ¿alguien ve otra explicación? ¿falta algún dato?
- Una **infografía** de una página resume los hallazgos para quien no estuvo en la reunión: pocas cifras grandes, iconos, una o dos gráficas.

Herramientas que convierten Markdown en diapositivas, para no copiar y pegar gráficas: **Marp**, **Quarto** (que también genera informes) o las diapositivas de **Jupyter** con `jupyter nbconvert --to slides`. También sirven los programas de presentaciones habituales.

{{< practicas "3.6" >}}

## Autoevaluación

{{< quiz >}}
- q: "Quieres comprobar si la relación entre temperatura y demanda es lineal. ¿Qué gráfico es más útil?"
  options: ["Un gráfico de tarta", "La media de la demanda por tramos de temperatura, o una dispersión con curva suave", "Un histograma de la demanda", "Un mapa de calor de barrios"]
  answer: 1
  explain: "Muestra la forma de la relación, sea recta o curva."
- q: "Tienes 300 000 puntos para un diagrama de dispersión. ¿Qué haces?"
  options: ["Dibujarlos todos sin más", "Usar una muestra, transparencia o hexágonos", "Hacer un gráfico 3D", "Cambiar a un gráfico de tarta"]
  answer: 1
  explain: "Si no, el gráfico es un borrón y no deja ver la densidad."
- q: "¿Qué paleta de color usarías para un mapa de calor de correlaciones entre −1 y 1?"
  options: ["Una categórica", "Una divergente centrada en 0", "Una secuencial de blanco a negro", "Colores al azar"]
  answer: 1
  explain: "Los valores tienen un centro con significado (sin correlación)."
- q: "Para valorar una reducción de la dimensión, el BOE pide fijarse en…"
  options: ["El tiempo de cálculo", "La correlación entre las variables latentes y las variables de salida", "El número de filas", "El color de los puntos"]
  answer: 1
  explain: "Indica si la reducción conserva la información relevante para el problema."
- q: "¿Qué debe acompañar a cada gráfica del informe?"
  options: ["Solo el título", "La pregunta, cómo se obtuvo, qué se observa y una valoración", "El código de colores", "Nada"]
  answer: 1
  explain: "Sin explicación y valoración, una gráfica no ayuda a decidir."
- q: "¿Cuál es el objetivo principal de la presentación al equipo?"
  options: ["Enseñar todas las gráficas hechas", "Que el equipo saque conclusiones en común y decida", "Demostrar que se sabe programar", "Sustituir al informe"]
  answer: 1
  explain: "Por eso se seleccionan pocas ideas y se plantean preguntas."
{{< /quiz >}}

> [!TIP]
> **Ponte a prueba.** ¿Has terminado la unidad? Intenta ganar la medalla en el [juego](/ud03-visualizar/ud03-juego/): quiz, parejas y caza de errores.
