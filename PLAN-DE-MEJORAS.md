# EKO-OPENAI · Plan de mejoras

**28 de noviembre de 2026 · Simulador de ecocardiografía transtorácica (ETT) · Copia local**

## Qué cambiar primero

Calibrar la anchura del haz del modo de imagen habitual y contrastarla con una adquisición independiente. A 2,5 MHz y 9 cm, un reflector puntual da una anchura lateral de **2,87 mm** en el modo habitual y de **3,67 mm** en la referencia numérica del proyecto. La diferencia de **−21,8 %** puede hacer que dos reflectores próximos parezcan más fáciles de separar. Su efecto en una imagen adquirida está por medir.

### Medición inicial del modo B

Anchura de la envolvente lineal a media amplitud (FWHM), antes de comprimir la imagen. Valores en mm. Foco a 6 cm y transmisión fundamental a 2,5 MHz.

| Profundidad | Modo habitual, lateral | COLE, lateral | Referencia DAS, lateral |
|---|---|---|---|
| 4 cm | 1,59 | 1,66 | 1,71 |
| 6 cm | 1,91 | 2,35 | 2,38 |
| 9 cm | 2,87 | 3,60 | 3,67 |

Se ensayaron cinco combinaciones de frecuencia y profundidad. Con un margen exploratorio de ±15 % en ambos ejes, el modo habitual cumplió en **1 de 5** y COLE en **5 de 5**. COLE comparte el modelo de pulso y de apertura con la referencia por suma y retardo (DAS). Una referencia de otro origen permitirá decidir si conviene ajustar el modo habitual o ampliar el uso de COLE.

### Qué cambió desde la auditoría

El informe tomó como referencia `8f1103d`. La copia parte de `0fffa48`, dos commits posteriores. Incluye aberración de fase aproximada, variación cíclica de la retrodispersión miocárdica y diez casos clínicos. Ya existen Doppler tisular, un campo de flujo compartido por varias modalidades, una anatomía volumétrica Rodero y formación experimental de imagen COLE con dispersores ligados al tejido. La propuesta es medir esas rutas antes de ampliarlas.

<!-- page -->

## Lo que ya se puede verificar

**Modo B.** El nuevo banco inyecta un punto de amplitud unitaria en la señal compleja y mide la respuesta axial y lateral en la etapa de envolvente de la CPU. Cubre tres frecuencias en el foco y dos profundidades adicionales. Una variación superior al 5 % frente a los anchos guardados o la pérdida de estrechamiento al subir la frecuencia hace fallar la comprobación ordinaria. El margen frente a DAS se comprueba por separado.

**Doppler.** Catorce combinaciones de velocidad, ángulo, frecuencia y repetición de pulsos comprueban dirección, flujo transversal y plegamiento a ambos lados del límite de Nyquist. El máximo error absoluto de la mediana de color Kasai fue **0,00134 m/s**. El del pico Doppler pulsado (PW), con 16 paquetes promediados, fue **0,00320 m/s**. El banco suministra la proyección de velocidad sobre el haz. El operador y la colocación anatómica de la muestra quedan para una etapa posterior.

**Textura granular (speckle).** Dos pruebas fijan una misma realización de dispersores débiles en COLE. Una comprueba repetibilidad de la señal compleja y la inversión de fase al desplazar un cuarto de longitud de onda el alcance de la muestra seguida. Otra compara la correlación medida en 1.024 posiciones con el solapamiento esperado del perfil de elevación a cuatro distancias. El cine con corazón y sonda en movimiento sigue pendiente.

**Paridad de imagen.** En Chromium con WebGL2 por software (SwiftShader), pasaron 18 comparaciones a baja resolución. La coincidencia de etiquetas de tejido en el ensayo de modo B fue del 99,986 %. La mayor diferencia de velocidad entre CPU y WebGL2 en los cuatro escenarios Doppler fue de 0,00314 m/s. La velocidad de respuesta de un equipo físico requiere otra medición.

### Reproducir desde la carpeta EKO-OPENAI

```sh
npm run check
npm run --silent calibrate:psf
npm run --silent calibrate:doppler -- --json
npm run --silent calibrate:psf -- --strict-reference
```

`check` ejecuta tipos, pruebas, calibraciones ordinarias y compilación de producción. En esta entrega pasaron las 515 pruebas. El último comando devuelve código **1** en la base actual porque cuatro configuraciones del modo habitual exceden ±15 % frente a DAS. Los informes detallados de esta ejecución están en `docs/validacion/`. Para abrir el simulador desde la copia, ejecutar `npm run dev` y abrir la dirección local indicada por Vite.

<!-- page -->

## Primera iteración con referencia independiente

Propuesta de diez jornadas de ingeniería tras disponer del primer archivo UFF y de un equipo de prueba. Puede cerrarse con una decisión documentada de conservar la calibración actual si los datos la respaldan.

| Orden | Trabajo y responsable propuesto | Evidencia para darlo por cerrado |
|---|---|---|
| Días 1–2 | Acústica. Elegir un fantoma de puntos de USTB, identificar si procede de Field II o de una adquisición física y reproducir su reconstrucción. | Manifiesto con versión, archivo, SHA-256, autoría, condiciones de uso, geometría de sonda, frecuencia, foco, unidades y procesamiento. Separar las escenas de ajuste y las reservadas para evaluación. |
| Días 3–5 | Acústica y gráficos. Igualar el muestreo y la apertura entre la referencia y EKO. Obtener perfiles del mismo blanco, con igual convención de envolvente. | FWHM axial y lateral por profundidad, nivel del primer lóbulo lateral en dB y curvas superpuestas. Proponer ±15 % para FWHM y fijar por adelantado una tolerancia en dB para lóbulos. Registrar exclusiones por muestreo insuficiente. |
| Días 6–8 | Gráficos. Si se reproduce la diferencia lateral, ajustar el ancho del haz con las escenas de ajuste. Repetir en CPU y WebGL2 y comparar con las escenas reservadas. | Tabla por escenario y por modo con error firmado. Medir también contraste y relación contraste-ruido en un fantoma con cavidades. Documentar la decisión sobre el modo habitual y el motivo de cada cambio de línea base. |
| Días 9–10 | QA y docencia. Recorrer PLAX → PSAX y A4C → A2C, registrar 2D y color, con reproducción de la misma trayectoria. | Vídeo y tiempos por fotograma sobre un equipo con gráfica integrada y otro de referencia; registrar resolución, navegador, equipo y calentamiento. Metas propuestas: p95 ≤33,3 ms por fotograma y p95 <50 ms desde el control hasta su efecto visible. |

Para el blanco inicial, el catálogo de USTB identifica `FI_P4_point_scatterers.uff` como simulación Field II con sonda sectorial. Para una comparación anatómica posterior ofrece `Verasonics_P2-4_parasternal_long_small.uff`, con datos de canal. Conviene emparejar la geometría de la sonda y distinguir el origen de cada archivo. Los requisitos de cita están en sus metadatos UFF. [Catálogo y metadatos de USTB](https://unioslo.github.io/USTB/datasets.html)

<!-- page -->

## Hitos después de la calibración

| Prioridad y dependencia | Cambio previsto | Criterio de salida propuesto |
|---|---|---|
| 1 · Speckle dinámico. Tras el fantoma de puntos. | Comparar el modo habitual y COLE con sonda fija, traslación axial/lateral y barrido fuera de plano. Congelar o reproducir fase, respiración, controles y semilla. | Medir autocorrelación por desplazamiento y error de seguimiento de una región que se deforma. Fijar bandas sobre un fantoma móvil independiente y comprobarlas en trayectorias reservadas. |
| 2 · Corazón 4D y flujo. Tras fijar la geometría de referencia. | Vincular la deformación tisular, la apertura valvular y los flujos al mismo latido. Empezar por normal, estenosis aórtica e insuficiencia mitral. Reutilizar TDI, color, PW y CW. | Comparar EDV, ESV y FE de Simpson con los volúmenes del modelo; integrar entradas y salidas con sus signos por cámara, incluida la regurgitación. Comparar el mismo chorro, fase y ángulo en color y espectral. Meta inicial: mediana del error de velocidad <5 % en los fantomas con velocidad de referencia distinta de cero. |
| 3 · Pared torácica y artefactos. Tras medir la respuesta básica. | Calibrar por separado atenuación, error del tiempo de vuelo y primera reverberación en medios estratificados. Usar un solver de ondas fuera del navegador para escenas seleccionadas. | Comparar profundidad aparente, posición de sombra y demora de ecos con la referencia. Incorporar un efecto cuando supere su ensayo y respete el presupuesto de tiempo por fotograma. |
| 4 · WebGPU y extensión a ETE/3D. Tras perfilar el motor y estabilizar la anatomía. | Probar WebGPU en el cálculo más costoso. En una línea posterior, añadir esófago, sonda multiplano y reconstrucción biplanar al mismo corazón. | Para WebGPU, demostrar mejora de tiempo y paridad frente a WebGL2. Para ETE, demostrar que el mismo punto anatómico coincide en planos enlazados y que la sonda recorre posiciones físicamente posibles. |
| 5 · Evaluación experta y apariencia aprendida. Tras los hitos físicos. | Diseñar la lectura ciega y una tarea interactiva de adquisición. Considerar un corrector aprendido solo si persiste una discrepancia visual medible. | Propuesta del informe: 8–12 lectores, puntuación ≥4/5 en ≥80 % de clips. Medir acuerdo, intervalos de incertidumbre y éxito al adquirir vistas. Exigir conservación de interfaces y mediciones para cualquier corrector. |

**Recursos y decisiones.** Empezar con acústica computacional y gráficos, con revisión de un ecocardiografista para seleccionar tareas y tolerancias. Reestimar al completar el primer contraste independiente. Las ocho partidas del informe suman **35–70 persona-meses**; el total publicado de 24–48 requiere reconciliación antes de presupuestar. El solapamiento de tareas cambia el calendario.

**Trazabilidad.** El repositorio incluye metadatos de procedencia para la anatomía Rodero y estadísticas agregadas de CAMUS. Registrar por separado los permisos para evaluación, entrenamiento y distribución de cada recurso nuevo. La base técnica de esta copia puede consultarse en el [commit de origen](https://github.com/DanielOpazoD/EKO-neon/commit/0fffa48c68ed277a547231158563a03d43032abc).
