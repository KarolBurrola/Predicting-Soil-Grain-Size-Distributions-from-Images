# Predicting-Soil-Grain-Size-Distributions-from-Images
Predict the cumulative grain size distribution of a soil sample from photographs of its surface.

Proyecto integrador de la materia de **Reconocimiento de Patrones** para la competencia de Kaggle [Predicting Soil Grain Size Distributions from Images](https://www.kaggle.com/competitions/soil-grain-size-from-photos/overview).

## 1. El problema

Predecir la **curva granulométrica** de un suelo —el porcentaje acumulado que pasa por cada tamiz— a partir de **fotografías de celular** de su superficie. Esa curva gobierna cómo drena, se asienta y se erosiona un suelo; estimarla con unas fotos permitiría decidir en campo y obra sin esperar días de laboratorio.

**Datos.** 127 fotos de 24 suelos con etiqueta (Motorola Edge y Samsung A52) para entrenar, y 35 fotos de 10 suelos nuevos sin etiqueta (iPhone 14 y 16) para probar. La etiqueta de cada suelo son 11 porcentajes acumulados en los tamices fijos de la norma DIN EN ISO 14688-1: `0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63, 200 mm`.

**Métrica.** Distancia de Wasserstein (EMD) con peso logarítmico:

`EMD = suma |F_i − F̂_i| · (log10(x_{i+1}) − log10(x_i))`, i = 0..9

Es el área entre la curva real y la predicha con el eje de tamaños en escala logarítmica. Vale 0 si la predicción es perfecta y 500 en el peor caso; como los 10 intervalos pesan ≈ 0.5 cada uno, equivale a ~5 veces el error absoluto medio. Tiene sentido porque los tamices cubren 5 órdenes de magnitud: en escala log, equivocarse 10 puntos en arcilla (0.002 mm) pesa lo mismo que en grava (20 mm), igual que en la práctica geotécnica. El score final es el promedio sobre los suelos evaluados (menor es mejor) y el lugar se define con el score privado.

## 2. Los datos

**Etiquetas.** 24 suelos × 11 columnas, sin valores faltantes, en rango [0, 100], todas monótonas y terminando en 100 %. Las 24 curvas son muy distintas entre sí (ver libreta 01), así que predecir el promedio de entrenamiento ya es un reto: ese promedio es nuestra línea base sin foto.

**Fotos.** Cada suelo tiene entre 3 y 8 fotos. En entrenamiento: Motorola Edge (69 fotos de 22 suelos), Samsung A52 (55 de 22) y Motorola Edge 60 Fusion (3 de 1). En prueba: iPhone 14 (14 fotos de 3 suelos) e iPhone 16 (21 de 7). **Entrenamiento y prueba no comparten cámaras.** Los nombres de prueba traen espacios y paréntesis (p. ej. `Münster`), que normalizamos (`Muenster`) para el envío.

**Escala física.** La tabla `ppm_updated.csv` da los píxeles-por-mm del sensor, pero las fotos de entrenamiento vienen reducidas en disco: su resolución efectiva es ≈ 4.6 px/mm, contra 13.9 (iPhone 14) y 19.5 (iPhone 16) en prueba. Reescalamos todas las fotos a 4.6 px/mm con el `ppm_efectivo` para que un grano de 1 mm mida lo mismo en píxeles venga de la cámara que venga.

**Hallazgos que cambiaron lo que hicimos:**

1. **Cámaras distintas** → validar agrupando por suelo, chequeo extra entrenando con Motorola y validando con Samsung (y al revés), aumento de datos de color/iluminación y nada de color como atributo.
2. **Brillo distinto** (Android ≈ 0.50, iPhone ≈ 0.61–0.65) → normalizar cada foto `(recorte − media) / desviación` y medir textura en 6 escalas como fracciones que suman 1.
3. **Texturas fuera de rango**: el iPhone 16 trae más energía fina (`dog_frac_0` ≈ 0.54 vs ≈ 0.42 en entrenamiento) y parte del iPhone 14 cae fuera del rango visto → el modelo tendrá que extrapolar y el leaderboard saldrá peor que la validación.
4. **Varias fotos por muestra** → una fila por foto, predicción por muestra con la mediana (robusta a fotos malas) y `GroupKFold` por `sample_id` para no mezclar fotos del mismo suelo entre entrenamiento y validación.

## 3. La validación

## 4. La línea base y la ruta de mejora

## 5. El modelo final

## 6. El resultado

## 7. Qué haríamos con más tiempo

## 8. Equipo y uso de IA

| Integrante | Usuario de Kaggle | Aportación principal |
| --- | --- | --- |
| Karol Burrola | `karolburrola` |  |
| Melina González | `melinagonzlez` |  |

## 9. Cómo reproducirlo
