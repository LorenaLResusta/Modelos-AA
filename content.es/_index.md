---
title: "Diseño y evaluación de modelos"
weight: 1
bookToc: true
---

# Diseño y evaluación de modelos

> [!NOTE]
> **Este módulo pertenece al curso de especialización** **Aprendizaje automático: gestión de datos y entrenamiento** ([RD 183/2026](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2026-5869)). No confundir con los otros dos cursos de IA: los tienes [más abajo](#los-cursos-de-especialización).

Apuntes y prácticas del módulo **5134 · Diseño y evaluación de modelos basados en aprendizaje automático**, del curso de especialización de grado superior **Aprendizaje automático: gestión de datos y entrenamiento** (familia profesional Inteligencia Artificial y Data), establecido por el [Real Decreto 183/2026](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2026-5869). 75 horas, 9 ECTS. Curso **2026/27**.

Este es el módulo en el que, por fin, se entrenan modelos. Pero no se trata de probar algoritmos a ciegas: primero buscas qué variables explican lo que quieres predecir, reduces la dimensión cuando hay demasiadas, compruebas con gráficos lo que has encontrado y lo cuentas al equipo. Después **diseñas** modelos de regresión, clasificación y agrupamiento, los **ensayas** con experimentos ordenados y los **evalúas** con métricas adecuadas y datos que no han visto, hasta poder decir con argumentos cuál funciona mejor y cuánto te puedes fiar de él.

| Característica | Valor |
|---|---|
| **Duración** | **75 horas** · 30 h de teoría y 45 h de prácticas |
| **Resultados de aprendizaje** | 5 (RA1 a RA5). Consulta la [guía](/guia/ra-ce/) |
| **Acceso al curso** | Técnico Superior en ASIR, DAM o DAW |
| **Profesorado** | Informática |
| **Lenguajes y herramientas** | Python 3.12 · pandas · scikit-learn · matplotlib y seaborn · SciPy · JupyterLab |
| **Proyecto común** | [BiciTuria](/guia/proyecto/): predecir la demanda, anticipar estaciones vacías y agrupar a las personas abonadas |

> [!NOTE]
> Este módulo parte de los conjuntos de entrenamiento que se preparan en [Depuración, limpieza y clasificación de datos](https://lorenalresusta.github.io/Depuracion-Datos/). Si no los tienes, la [guía del proyecto](/guia/proyecto/) explica cómo generarlos en unos minutos.

## El hilo del módulo

```mermaid
flowchart LR
    A[Variables<br/>y correlaciones · UD01] --> B[Reducir<br/>la dimensión · UD02]
    A --> C[Ver y<br/>comunicar · UD03]
    B --> C
    C --> D[Diseñar y<br/>ensayar modelos · UD04]
    D --> E[Evaluar<br/>con test · UD05]
    E -. rediseñar .-> D
```

## Unidades didácticas

<div class="sad-cards">
  <div class="sad-card"><span class="sad-card-ra">RA1 · 14 h</span><h3>UD01 · Correlaciones y variables de entrada</h3><p>Correlaciones lineales y no lineales, información mutua, importancia de variables, codificación de categorías, transformaciones según la distribución y selección de las variables más explicativas.</p><div class="sad-card-links"><a href="ud01-correlaciones/ud01-teoria/">Teoría</a> · <a href="ud01-correlaciones/ud01-practicas/">Prácticas</a> · <a href="ud01-correlaciones/ud01-juego/">Juego</a></div></div>
  <div class="sad-card"><span class="sad-card-ra">RA2 · 14 h</span><h3>UD02 · Reducción de la dimensión</h3><p>La maldición de la dimensión, variables latentes, PCA y varianza explicada, t-SNE, autocodificadores con redes neuronales, copias transformadas del conjunto y transformaciones dentro del entrenamiento.</p><div class="sad-card-links"><a href="ud02-reduccion-dimension/ud02-teoria/">Teoría</a> · <a href="ud02-reduccion-dimension/ud02-practicas/">Prácticas</a> · <a href="ud02-reduccion-dimension/ud02-juego/">Juego</a></div></div>
  <div class="sad-card"><span class="sad-card-ra">RA3 · 11 h</span><h3>UD03 · Representar y comunicar con gráficos</h3><p>Elegir el gráfico, histogramas, dispersión, mapas de calor, pares de variables, gráficos de variables latentes, informes con gráficas y presentaciones para el equipo.</p><div class="sad-card-links"><a href="ud03-visualizar/ud03-teoria/">Teoría</a> · <a href="ud03-visualizar/ud03-practicas/">Prácticas</a> · <a href="ud03-visualizar/ud03-juego/">Juego</a></div></div>
  <div class="sad-card"><span class="sad-card-ra">RA4 · 22 h</span><h3>UD04 · Diseñar y ensayar modelos</h3><p>Tipos de problema, línea base, árboles, bosques, SVM, mezclas de gaussianas, k-medias y redes neuronales; hiperparámetros, búsqueda en rejilla y aleatoria, métricas de regresión, clasificación y agrupamiento, código comentado y documentación.</p><div class="sad-card-links"><a href="ud04-disenar-modelos/ud04-teoria/">Teoría</a> · <a href="ud04-disenar-modelos/ud04-practicas/">Prácticas</a> · <a href="ud04-disenar-modelos/ud04-juego/">Juego</a></div></div>
  <div class="sad-card"><span class="sad-card-ra">RA5 · 14 h</span><h3>UD05 · Evaluar modelos</h3><p>Subconjunto de test, entrenamiento y validación estratificados, validación cruzada, parada temprana y elección de la iteración, media y varianza de las métricas, comparación de modelos e informe de evaluación.</p><div class="sad-card-links"><a href="ud05-evaluar-modelos/ud05-teoria/">Teoría</a> · <a href="ud05-evaluar-modelos/ud05-practicas/">Prácticas</a> · <a href="ud05-evaluar-modelos/ud05-juego/">Juego</a></div></div>
</div>

## Tu progreso

Cada unidad tiene un **juego** con tres retos: quiz, parejas y caza de errores. Complétalos para ganar su medalla y subir de nivel. Las marcas se guardan solo en este navegador.

{{< progreso >}}

## Relación entre unidades y resultados de aprendizaje

| Unidad | RA1 | RA2 | RA3 | RA4 | RA5 | Horas |
|---|:-:|:-:|:-:|:-:|:-:|--:|
| UD01 · Correlaciones y variables de entrada | ● |  |  |  |  | 14 |
| UD02 · Reducción de la dimensión |  | ● |  |  |  | 14 |
| UD03 · Representar y comunicar con gráficos |  |  | ● |  |  | 11 |
| UD04 · Diseñar y ensayar modelos |  |  |  | ● |  | 22 |
| UD05 · Evaluar modelos |  |  |  |  | ● | 14 |

## Los cursos de especialización

Este módulo es el cuarto paso del curso: con los conjuntos de entrenamiento que preparaste en [Depuración, limpieza y clasificación de datos](https://lorenalresusta.github.io/Depuracion-Datos/), aquí buscas relaciones, reduces la dimensión, diseñas, ensayas y evalúas modelos. En [Desarrollo de componentes software](https://lorenalresusta.github.io/Componentes-AA/) los convertirás en programas reutilizables.

Hay **tres cursos de especialización** relacionados con la inteligencia artificial. Son títulos distintos, cada uno con su real decreto, y se pueden cursar por separado. Este sitio forma parte de una serie de apuntes que cubre **solo los módulos que imparte el profesorado de Informática**.

| Curso de especialización | Real decreto | Familia profesional | Horas | ¿Incluye este módulo? |
|---|---|---|--:|:-:|
| Aprendizaje automático: gestión de datos y entrenamiento | [RD 183/2026](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2026-5869) | Inteligencia Artificial y Data | 800 | **Sí** |
| Aprendizaje automático: instalación, despliegue y explotación de sistemas | [RD 184/2026](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2026-5870) | Inteligencia Artificial y Data | 540 | No |
| Inteligencia artificial y big data | [RD 279/2021](https://www.boe.es/buscar/act.php?id=BOE-A-2021-7686) | Informática y Comunicaciones | 600 | No |

Las horas son las del real decreto, con la formación en empresa incluida.

### Aprendizaje automático: gestión de datos y entrenamiento

[RD 183/2026](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2026-5869), 800 h en total.

| Código | Módulo | Horas | Apuntes |
|---|---|--:|---|
| 5144 | Inteligencia artificial y aprendizaje automático | 45 | [abrir](https://lorenalresusta.github.io/IA-Aprendizaje-Automatico/) |
| 5104 | Extracción, transformación y carga de datos desde fuentes múltiples | 115 | [abrir](https://lorenalresusta.github.io/ETL-Datos/) |
| 5109 | Depuración, limpieza y clasificación de datos | 75 | [abrir](https://lorenalresusta.github.io/Depuracion-Datos/) |
| 5134 | Diseño y evaluación de modelos basados en aprendizaje automático | 75 | **estás aquí** |
| 5149 | Desarrollo de componentes software para sistemas de aprendizaje automático | 90 | [abrir](https://lorenalresusta.github.io/Componentes-AA/) |

### Aprendizaje automático: instalación, despliegue y explotación de sistemas

[RD 184/2026](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2026-5870), 540 h en total.

| Código | Módulo | Horas | Apuntes |
|---|---|--:|---|
| 5144 | Inteligencia artificial y aprendizaje automático | 45 | [abrir](https://lorenalresusta.github.io/IA-Aprendizaje-Automatico/) |
| 5170 | Instalación y mantenimiento de sistemas de aprendizaje automático | 65 | sin apuntes (Sistemas y Aplicaciones Informáticas) |
| 5171 | Despliegue de sistemas de aprendizaje automático | 70 | sin apuntes (Sistemas y Aplicaciones Informáticas) |
| 5172 | Explotación de servicios de procesamiento y analítica de datos | 90 | [abrir](https://lorenalresusta.github.io/Analitica-Datos/) |

### Inteligencia artificial y big data

[RD 279/2021](https://www.boe.es/buscar/act.php?id=BOE-A-2021-7686), 600 h en total (en la Comunitat Valenciana, el Decreto 95/2026 amplía los módulos a 90, 90, 210, 90 y 120 horas).

| Código | Módulo | Horas | Apuntes |
|---|---|--:|---|
| 5071 | Modelos de inteligencia artificial | 40 | [abrir](https://lorenalresusta.github.io/Modelos-IA/) |
| 5072 | Sistemas de aprendizaje automático | 50 | [abrir](https://lorenalresusta.github.io/Sistemas-AA/) |
| 5073 | Programación de inteligencia artificial | 110 | [abrir](https://lorenalresusta.github.io/Programacion-IA/) |
| 5074 | Sistemas de big data | 55 | sin apuntes (Sistemas y Aplicaciones Informáticas) |
| 5075 | Big data aplicado | 75 | sin apuntes (Sistemas y Aplicaciones Informáticas) |

