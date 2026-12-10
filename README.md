# EKO-OPENAI

Simulador educativo de ecocardiografía transtorácica en adultos. La sonda, el corazón y los controles de adquisición permiten explorar diez casos en modo B, M, color, PW, CW y Doppler tisular. Esta copia local proviene de EKO-neon, revisión `0fffa48`.

## Abrir en terreno desde macOS

Extrae por completo **EKO-OPENAI-offline-macOS.zip** y abre **Iniciar-EKO.command**. Mantén abierta la Terminal mientras usas el navegador. El paquete de producción contiene la anatomía Rodero, las fuentes y los módulos COLE. El lanzador sirve estos recursos en la interfaz local con el Apache incluido en macOS. Ctrl+C lo detiene. Para un sistema con Python 3, el LEEME de la carpeta indica el comando alternativo.

## Desarrollo y pruebas

Con Node moderno compatible con Vite (se verificó con Node 26) y npm, usa `npm ci` al instalar un checkout limpio. `npm run dev` inicia el simulador y `npm run check` comprueba tipos, pruebas, calibraciones y compilación.

| Comando desde la raíz | Resultado |
|---|---|
| `npm run cine:export` | Cuatro cines del barrido de inclinación que parte de A4C, un comparador sincronizado y los manifiestos en `docs/paso-1/cines/`. El exportador usa FFmpeg y ffprobe. |
| `npm run cine:canonical` | Cuatro cines entre las poses predefinidas exactas A4C y A5C, guardados en `docs/paso-1/cines/entre-presets/`. |
| `node scripts/packageBlindReading.mjs build/lectura-ciega` | Empaqueta cuatro cines del barrido para el lector y guarda una clave aleatoria separada para el coordinador. La hoja permite rechazar un plano y registrar pérdida y recuperación del TSVI. |
| `npm run --silent baseline:maneuvers` | Medición basal de A4C→A5C, A4C→A2C y PLAX→PSAX a fase fija, en JSON. |
| `npm run --silent calibrate:phantom -- --out docs/paso-1/fantoma` | Perfiles del reflector, quiste anecoico, referencias de fondo, señal IQ y envolventes en amplitud lineal. |
| `npm run --silent calibrate:psf` | Regresión axial y lateral a varias frecuencias y profundidades. Con `-- --strict-reference`, comprueba también el objetivo exploratorio frente al DAS interno. |
| `npm run --silent calibrate:doppler -- --json` | Errores en 14 configuraciones analíticas de color y Doppler pulsado. |
| `npm run offline:package` | Compila el simulador y crea el ZIP de macOS en `build/`. |
| `npm run offline:verify -- dist docs/paso-1/offline/verificacion.json` | Comprueba el paquete con Chromium. Admite `EKO_OFFLINE_URL` para probar el lanzador que ya esté sirviendo en 127.0.0.1. |

Para la auditoría del navegador, instala Playwright y Chromium en un entorno de herramientas o usa los ya disponibles. `PLAYWRIGHT_MODULE` admite el paquete playwright-core y `CHROMIUM_EXECUTABLE` la ruta al navegador. Para empaquetar de nuevo hacen falta macOS, Node y las dependencias de compilación. Para utilizar el ZIP preparado bastan macOS y un navegador compatible.

## Imagen 2D del paso 2

El simulador usa **red** por defecto. El brillo de las valvas varía con el tejido y la pared de raíz aórtica conserva la respuesta que usa el cáliper. En diez casos se conservaron los 140 cálipers PLAX con ambos formadores. COLE se puede seleccionar en el panel de desarrollador. [Resultados y decisión](docs/paso-2/RESULTADOS.md) · [Cine apical red/COLE en WebGL2](docs/paso-2/cine-red-COLE-webgl2.mp4) · [Reproducir la comparación](docs/paso-2/REPRODUCCION.md)

## Maniobras y aparato valvular del paso 3

En el panel Vistas, A5C muestra las cuatro cavidades y la salida aórtica. Desde A4C se llega por tilt anterior. Continuar el mismo movimiento alinea el TSVI para Doppler. Desde A4C, la rotación antihoraria de 64° lleva a A2C. Desde el PLAX de partida, la rotación horaria de 90° muestra el eje corto papilar. El simulador conserva la orientación física de la sonda entre maniobras sucesivas.

[Resultados de los diez casos](docs/paso-3/RESULTADOS.md) · [Protocolo y reproducción de los cines](docs/paso-3/cine/PROTOCOLO.md) · [Cambios en valvas, cuerdas y anillos](docs/paso-3/anatomia/README.md)

## Medir la FEVI por Simpson

En **Medir → VI y AI · Volúmenes**, adquiere telediástole y telesístole en A4C o A2C para obtener la FEVI de esa vista. Al completar los cuatro contornos calibrados, la consola y el informe muestran también la FEVI y el volumen sistólico biplanos. Si las dos fases disponibles pertenecen a vistas distintas, ambas quedan en **Capturas** hasta que completes una pareja.

En práctica, EKO indica en qué fase y vista conviene revisar el ápex cuando las longitudes difieren más del 10 % respecto del eje mayor. Cuando las dos capturas de una vista guardan la posición de la sonda, comprueba también si cambió entre fases. Los avisos acompañan los valores medidos en la hoja, en el informe y al copiarlo. El 10 % es un umbral docente de EKO. [Método de discos y adquisición apical en la guía ASE/EACVI](https://www.asecho.org/wp-content/uploads/2016/02/2015_ChamberQuantificationREV.pdf)

En la carpeta del proyecto se guardaron la comprobación en los diez casos y el recorrido con los controles del simulador. [Resultados de la verificación](build/simpson/RESULTADOS.md)

## Trazar la FAC del ventrículo derecho

En **Medir → VD 2D + basal**, revisa el borde en diástole y sístole. En estos cines usamos el contorno automático como referencia docente. Para calibrar una lectura manual, guarda primero el trazo sobre el gris y compara después el septo, el ápex y las inserciones tricuspídeas en el mismo latido. [Cines de los diez casos y comparación de ambos lectores por pared](docs/validacion/fac-vd.md)

Para explorar el septo durante la contracción, abre **Vistas → VD**, inclina la sonda y vuelve al plano inicial. Los vídeos emparejados muestran el sector gris y el contorno del mismo cuadro en las cuatro posiciones. [Apical enfocada del VD y lectura ciega de Fable](docs/validacion/septo-vd.md)

En **Vistas → A4C**, compara la cara derecha del septo con el contorno de fin de sístole. Si el corte pierde el anillo tricuspídeo, **Medir → VD 2D + basal** adquiere la vista enfocada. La revisión incluye las dos anatomías en los diez casos. [Septo en A4C, área del VD y cines antes y después](docs/validacion/septo-apical-cuatro-camaras.md)

## Leer la motilidad regional del VI

Abre **Medir → Motilidad VI**. Observa el engrosamiento y el movimiento endocárdico en el cine 2D, elige la vista que interpretas y registra los segmentos que puedas valorar. Cada lectura conserva las referencias de TD y TS del mismo latido. Mientras los cuadros estén en el cine, puedes congelarlo y volver a ellos.

El informe muestra la puntuación por segmento, las vistas declaradas y la cobertura del índice de motilidad (WMSI). En EKO una discordancia entre vistas queda pendiente hasta que la revises. En práctica, **Comparar con el caso** contrasta tus segmentos puntuados con el patrón programado. En examen la comparación se habilita al finalizar. [Método ASE/EACVI, sección 3.2](https://www.asecho.org/wp-content/uploads/2016/02/2015_ChamberQuantificationREV.pdf)

La verificación recorre los diez casos y mide el desplazamiento y el engrosamiento de dos paredes en cada uno. [Resultados, cine del infarto y reproducción](docs/validacion/motilidad-regional.md) · [Segmentos y colores del eje corto papilar](docs/validacion/segmentos-papilares.md)

En la MCHO con SAM, **Medir → VTI TSVI** busca el flujo proximal en A5C y A3C. La opción **Medir en esta muestra** permite comprobar qué ocurre al avanzar hacia la obstrucción. [VTI antes y después, controles PW y gradiente CW](docs/validacion/vti-proximal-sam.md)

## Doppler espectral del paso 4

Se compararon las tiras de la consola en dos adquisiciones, PW del TSVI del caso normal y CW aórtico del caso de estenosis severa, con espectros clínicos y trazas del operador de EchoXFlow. El informe incluye la forma de las envolventes, VTI, gradientes y fondo visible, junto con la respuesta al tilt en el simulador.

[Ajustes de textura PW y pico CW, con comparación antes y después](docs/paso-4/ajustes/RESULTADOS.md) · [Línea basal del paso 4](docs/paso-4/RESULTADOS.md) · [Procedencia de las tiras clínicas](docs/paso-4/echoxflow/README.md) · [Piloto interactivo para lectores](docs/paso-4/LECTURA-CIEGA.md)

La comprobación con el cursor fijo cubre 50 adquisiciones en los cinco casos del piloto. El simulador general guarda los intentos PW fuera del TSVI para su revisión y excluye de los cálculos de flujo los que tienen colocación explícitamente inválida. El informe calcula el índice adimensional con ambos VTI aunque todavía falte el diámetro. [Resultados y prueba en la consola](docs/paso-4/decision-tecnica/RESULTADOS.md)

El piloto ciego integrado se entrega en `build/piloto-ciego-doppler/`. Distribuye el ZIP individual de `lectores/` y conserva `coordinacion/` con la clave. Cada lector realiza cinco exploraciones y dos comparaciones A/B en la misma hoja offline. Para generar otra edición con su propia asignación, ejecuta `npm run piloto:preparar -- build/otra-edicion`. [Protocolo del piloto](scripts/piloto/PROTOCOLO.md)

En macOS, `npm run piloto:verificar -- build/otra-edicion` prueba los cuatro lanzadores con Chromium, Metal y conexiones externas bloqueadas. Requiere Python 3 y Playwright. Se puede indicar la instalación existente con `PLAYWRIGHT_MODULE` y `CHROMIUM_EXECUTABLE`. Un segundo argumento opcional recibe el informe técnico y las capturas de los pares.

## Referencias de investigación

- [Resultados y límites del paso 1](docs/paso-1/RESULTADOS.md). El estudio del reflector en PyMUST se puede repetir con Python y `python -m pip install pymust==0.1.9`, seguido de `python scripts/referencias/punto_pymust.py` y `python scripts/referencias/comparar_perfiles.py`. Las versiones de la ejecución constan en el JSON de resultados.
- [Procedencia de los dos fotogramas PLAX](docs/paso-1/referencias/TUe/procedencia.json). Los archivos locales permiten revisarlos sin conexión. El script `python scripts/referencias/capturas_tue.py`, con Pillow, verifica los hashes de los GIF de origen antes de extraer el primer fotograma.
- [Plan técnico inicial](PLAN-DE-MEJORAS.md) y [aviso de licencia](LICENSE).
