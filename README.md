# Predicting-Soil-Grain-Size-Distributions-from-Images
Predict the cumulative grain size distribution of a soil sample from photographs of its surface.

Proyecto integrador de la materia de **Reconocimiento de Patrones** para la competencia de Kaggle [Predicting Soil Grain Size Distributions from Images](https://www.kaggle.com/competitions/soil-grain-size-from-photos/overview).

## 1. El problema

En esta competencia hay que predecir la **curva granulométrica** de un suelo, o sea el porcentaje acumulado que pasa por cada tamiz, usando solo **fotos de celular** de su superficie. Esa curva dice cómo drena, se asienta y se erosiona un suelo, así que poder estimarla con unas fotos serviría para decidir en campo u obra sin esperar días de laboratorio.

Tenemos 127 fotos de 24 suelos con etiqueta para entrenar (tomadas con Motorola Edge y Samsung A52) y 35 fotos de 10 suelos nuevos sin etiqueta para probar (iPhone 14 y 16). Cada etiqueta son 11 porcentajes acumulados en los tamices fijos de la norma DIN EN ISO 14688-1: `0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63, 200 mm`.

Kaggle califica con la distancia de Wasserstein (EMD) con peso logarítmico:

`EMD = suma |F_i − F̂_i| · (log10(x_{i+1}) − log10(x_i))`, i = 0..9

En palabras simples es el área entre la curva real y la predicha cuando el eje de tamaños va en escala logarítmica. Da 0 con predicción perfecta y 500 en el peor caso. Como los 10 intervalos pesan casi lo mismo (≈ 0.5), la EMD es más o menos 5 veces el error absoluto medio. El peso logarítmico tiene sentido porque los tamices cubren 5 órdenes de magnitud: equivocarse 10 puntos en arcilla (0.002 mm) cuenta igual que en grava (20 mm), como se acostumbra en geotecnia. El score final promedia los suelos evaluados (menos es mejor) y el lugar en la tabla se define con el score privado.

## 2. Los datos

Las etiquetas vienen limpias: 24 suelos × 11 columnas, sin faltantes, todo entre 0 y 100, curvas monótonas que terminan en 100 %. Pero las 24 curvas se ven muy distintas entre sí (están graficadas en la libreta 01), así que hasta adivinar el promedio de entrenamiento ya es difícil. De hecho ese promedio es nuestra línea base sin foto.

Cada suelo trae entre 3 y 8 fotos. En entrenamiento hay Motorola Edge (69 fotos de 22 suelos), Samsung A52 (55 de 22) y Motorola Edge 60 Fusion (3 de 1 sola muestra); en prueba, iPhone 14 (14 fotos de 3 suelos) e iPhone 16 (21 de 7). Lo que más nos preocupó desde el inicio: **entrenamiento y prueba no comparten ninguna cámara**. Además los nombres de prueba vienen con espacios y paréntesis (como `Münster`), así que los normalizamos (`Muenster`) para que el envío no falle.

Otro detalle importante salió de `ppm_updated.csv`. Esa tabla da los píxeles-por-mm del sensor, pero las fotos de entrenamiento vienen reducidas en disco y su resolución real es de apenas ≈ 4.6 px/mm, mientras que las de prueba están completas (13.9 el iPhone 14 y 19.5 el 16). Por eso reescalamos todo a 4.6 px/mm con el `ppm_efectivo`: así un grano de 1 mm mide lo mismo en píxeles sin importar la cámara.

De la exploración nos quedamos con cuatro cosas que marcaron el resto del proyecto. Primero, como las cámaras no se comparten, validamos agrupando por suelo, agregamos un chequeo entrenando con Motorola y validando con Samsung (y al revés), usamos aumento de datos de color e iluminación y decidimos no usar el color como atributo. Segundo, el brillo cambia mucho entre celulares (Android ≈ 0.50, iPhone ≈ 0.61–0.65), así que normalizamos cada foto como `(recorte − media) / desviación` y medimos la textura en 6 escalas como fracciones que suman 1. Tercero, parte de las fotos de prueba cae fuera del rango visto en entrenamiento (el iPhone 16 trae más energía fina, `dog_frac_0` ≈ 0.54 contra ≈ 0.42), entonces el modelo va a tener que extrapolar y ya sabemos que el leaderboard saldrá peor que la validación. Y cuarto, como hay varias fotos por muestra, trabajamos una fila por foto, unimos cada suelo con la mediana (aguanta fotos malas con sombras) y el `GroupKFold` va por `sample_id` para no mezclar fotos del mismo suelo.

## 3. La validación

En la prueba hay 10 suelos que el modelo nunca vio, fotografiados con iPhone. Para imitar eso validamos con `GroupKFold` agrupado por `sample_id`: 24 pliegues y cada suelo completo queda fuera una vez. Ningún modelo ve ni una foto del suelo que le toca predecir. Además no depende de semilla, así que todos los experimentos se comparan con exactamente las mismas 24 particiones.

Con tan pocas muestras el peligro era la fuga: cada suelo tiene 3–8 fotos con la misma curva, y si unas quedan en entrenamiento y otras en validación el modelo "ya conoce" la respuesta. Para comprobarlo hicimos la prueba mal a propósito con `KFold` por foto y dio 37.53 contra 41.76 agrupado. Esos ~4 puntos de diferencia son la fuga, por eso la cifra por foto solo se reporta como advertencia y nunca se usa para elegir.

También agregamos un chequeo de cámara porque la prueba usa otros celulares: entrenar con Motorola y validar con Samsung, y al revés. El error entre cámaras siempre sale más alto que el GroupKFold, lo que desde el inicio nos avisó que en Kaggle saldría peor que en validación.

**Validación vs. leaderboard** (EMD; menor es mejor):

| Envío | Validación (GKF) | Público | Privado |
|---|---|---|---|
| 02_uniforme | 95.66 | 111.56 | 99.92 |
| 02_promedio | 89.89 | 102.37 | 83.61 |
| 02_ridge_textura | 41.76 | 78.97 | 79.77 |
| 03_svr_piramide_opt | 37.58 | 85.59 | 66.56 |
| 04_final (SVR logit) | 36.95 | 92.08 | 64.64 |

Con las líneas base el orden se conserva (uniforme > promedio > Ridge). Pero con los modelos buenos el público baila mucho porque usa muy pocos suelos: el Ridge gana en público y aun así pierde en privado. El privado, que es el que define el lugar, sí respetó nuestra validación: cada mejora en GroupKFold mejoró el privado (79.77 → 66.56 → 64.64). Por eso elegimos todo con validación y sin mirar el leaderboard. El salto que queda entre validación y Kaggle se explica por el cambio de cámara más los suelos nuevos, no por haber sobreajustado al público.

## 4. La línea base y la ruta de mejora

Primero medimos qué tan bien se puede predecir sin ver las fotos, calculando todo dentro de cada pliegue para no hacer trampa: uniforme 95.66, **promedio 89.89** y mediana 97.25. Nos sorprendió que la mediana perdiera aunque en teoría es la mejor constante para un error absoluto, pero con 24 suelos tan distintos la teoría no aplica. La base a vencer quedó en el promedio, y cualquier modelo con fotos tenía que ganarle por mucho.

La base con foto (libreta 02) reescala a 4.6 px/mm, saca 6 números de textura por foto (brillo, contraste y detalle en 4 escalas) y ajusta un Ridge con `StandardScaler`, uniendo cada suelo con la mediana. Da **41.76** y le gana al promedio en 22 de 24 suelos.

De ahí probamos mejoras una por una en la libreta 03, siempre con la misma validación:

1. Quitar el brillo (43.98) empeoró el GroupKFold y entre cámaras quedó mixto: mejora de Motorola a Samsung pero empeora al revés. Quitar solo el brillo no basta.
2. La pirámide invariante a la cámara (Ridge 43.87) normaliza cada foto y mide 6 fracciones de energía DoG que suman 1. Al menos comprobamos que las fracciones sí capturan el grano: la fina correlaciona +0.76 con los finos y las gruesas −0.9 con el porcentaje que pasa 2 mm.
3. Comparamos 7 modelos con los mismos 6 atributos. El MLP fue un fracaso rápido (≈ 50.6, 24 suelos no alcanzan para una red). Después Ridge 43.9, Random Forest 41.8, KNN 41.7, Gradient Boosting 41.7, ExtraTrees 41.3 y **SVR 40.1, el mejor de todos**.
4. Afinamos el SVR con una grilla chica de 3×3 (`C` × `gamma`, `epsilon=0.5` fijo), elegida solo con GroupKFold. Quedó en `C=20, gamma=0.03` con **37.58**, y también mejoró entre cámaras (43.9/42.0).
5. Promediar SVR + ExtraTrees dio 39.94, o sea peor que el SVR solo, así que lo **descartamos**.
6. La mediana le ganó al promedio uniendo las fotos (37.58 vs 38.04), como esperábamos por las fotos malas con sombras.
7. Por último predecimos la curva en escala logit en vez de directa (`p → log(p/(1−p))` y de regreso con sigmoide). Llegó a **36.95** y mejoró en las dos direcciones de cámara (≈ 41.1 en promedio), así que ese fue el **modelo final**.

Todo, incluyendo lo que no funcionó, quedó anotado en `experimentos.csv`.

## 5. El modelo final

Nos quedamos con un **SVR (`C=2, gamma=0.02, epsilon=0.05`) que predice la curva en escala logit**, sobre las 6 fracciones de textura de la pirámide. La receta completa es: reescalar cada foto a 4.6 px/mm, sacar las 6 fracciones, pasar los porcentajes a `z = log(p/(1−p))`, predecir `z` con el SVR, regresar con la sigmoide, unir las fotos de cada suelo con la mediana y ajustar la curva para que sea válida (entre 0 y 100, sin bajar, terminando en 100). Todo eso está tal cual en la libreta 04.

Los hiperparámetros salieron de dos grillas chicas de 3×3 en la libreta 03, elegidas solo con el GroupKFold por muestra. El cambio de cámara lo usamos nada más para verificar que el ganador también aguantaba entre celulares. Nada se eligió mirando el leaderboard de Kaggle, y eso lo podemos sostener: cuando subimos los envíos, el privado se comportó como decía nuestra validación.

Entrenarlo no cuesta nada: los atributos de las ~160 fotos se calculan una sola vez en un par de minutos y el ajuste con los 24 suelos tarda unos segundos en CPU. Usamos semilla fija (42) y dejamos las versiones en `pyproject.toml`, así que cualquiera puede reproducir el envío final siguiendo los comandos del punto 9.

## 6. El resultado


## 7. Qué haríamos con más tiempo

## 8. Equipo y uso de IA

| Integrante | Usuario de Kaggle | Aportación principal |
| --- | --- | --- |
| Karol Burrola | `karolburrola` |  |
| Melina González | `melinagonzlez` |  |

## 9. Cómo reproducirlo
