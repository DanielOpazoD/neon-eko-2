# EchoTwin TTE — EcoCardio Sim (neon-eko-2)

Simulador educativo de ecocardiografía transtorácica en adultos. La sonda, el corazón y los controles de adquisición permiten explorar diez casos en modo B, M, color, PW, CW y Doppler tisular. Este repositorio deriva de EKO-OPENAI, copia local de EKO-neon, revisión `0fffa48`.

Los enlaces a resultados en `docs/` y `build/` remiten al proyecto de origen EKO-OPENAI; esas carpetas no se incluyen en este repositorio.

## Abrir en terreno desde macOS

Extrae por completo **EKO-OPENAI-offline-macOS.zip** y abre **Iniciar-EKO.command**. Mantén abierta la Terminal mientras usas el navegador. El paquete de producción contiene la anatomía Rodero, las fuentes y los módulos COLE. El lanzador sirve estos recursos en la interfaz local con el Apache incluido en macOS. Ctrl+C lo detiene. Para un sistema con Python 3, el LEEME de la carpeta indica el comando alternativo.

## Desarrollo y pruebas

Hace falta Node moderno compatible con Vite (se verificó con Node 26). El repositorio guarda el `bun.lock` que generó Google AI Studio y no incluye `package-lock.json`, así que `npm ci` no sirve. Con Bun, instala con `bun install`. Con npm, usa `npm install --legacy-peer-deps`: `package.json` conserva esbuild ^0.25.0 en las dependencias de desarrollo, aunque el código no lo usa directamente, y npm, que resuelve las dependencias peer de forma estricta, lo rechaza porque Vite 8 solo admite esbuild ^0.27.0 o ^0.28.0 como dependencia peer opcional. `npm run dev` inicia el simulador, `npm test` ejecuta las pruebas y `npm run check` comprueba tipos, pruebas y compilación. Las calibraciones van aparte con `npm run calibrate`.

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

## Salida acústica y ALARA

En **Ajustes** de cualquier modo, la tarjeta **Salida acústica · ALARA** regula la potencia de transmisión, de −20 a 0 dB. En 2D, color, modo M y Color M, el control **Potencia** actúa sobre todo lo que transmite el modo. En PW, TDI y CW hay dos controles: **Potencia 2D**, para la imagen 2D del dúplex, y **Potencia Doppler**, para el haz espectral.

La tarjeta muestra MI, TIS e I_SPTA.3 (en mW/cm²), y también TIB en los modos de haz estacionario (modo M, Color M, PW, TDI y CW). El MI mostrado es el mayor de los componentes, casi siempre el del 2D, y cada TI suma los de todos los componentes; en los modos combinados, el aporte de cada componente aparece al pasar el puntero sobre el índice. La tarjeta solo escribe algo cuando hay que actuar: si la consola limitó la potencia, o si el TIS pasa de 2, donde el tiempo de exploración recomendado (AIUM, exámenes del adulto) baja a 60 min o menos; el índice marca entonces ese tiempo. Hasta 2 no hay límite que alcance un estudio transtorácico. El TIB cuenta con hueso en el foco, algo que un haz transtorácico no encuentra, así que no genera avisos. Con la imagen congelada o al recorrer el cine, la tarjeta muestra los índices con que se adquirió el cuadro, los mismos del HUD, y los controles siguen ajustando la potencia que se aplicará al descongelar.

El HUD de la imagen muestra FR, MI y TIS, y también TIB en los modos estacionarios. Una potencia por debajo de 0 dB aparece en la línea de parámetros 2D como «Pot», o «Pot 2D» en los modos espectrales. La potencia Doppler reducida aparece en una línea propia, «Pot Doppler». Bajar la potencia reduce el eco frente a un ruido del receptor que no cambia: la ganancia recupera el brillo pero no la relación señal/ruido. En THI la caída es doble, porque el armónico crece con el cuadrado de la presión. En color y Color M, el color se pierde primero en la profundidad, y antes con una frecuencia más alta o con THI; el flujo más cercano al transductor es lo último que desaparece. En PW, TDI y CW, el sonido del flujo baja con la potencia; el siseo del receptor aparece cuando la señal se debilita en la pantalla. Donde los límites de salida ya bajaban el pulso, la imagen solo cambia cuando la potencia baja de ese nivel. El tutor culpa a la potencia de una imagen oscura solo si le quita al menos 3 dB de eco, y al menos la mitad de lo que la ganancia y la TGC quedan, en promedio, por debajo de 0 dB; si no, la causa es la ganancia. En PW, TDI y CW la llama «Potencia 2D».

Los índices son estimaciones docentes de un transductor modelo, no los de un equipo concreto. Siguen IEC 62359: MI = p_r.3/√f con atenuación de 0,3 dB/cm/MHz, TIS y TIB para modos barridos y estacionarios, y suma de TI en los modos combinados. La consola respeta los límites FDA Track 3, MI ≤ 1,9 e I_SPTA.3 ≤ 720 mW/cm², y un tope de diseño de 6 para TIS y TIB, porque la FDA pide justificar un TI mayor. El MI se limita en cada componente. La I_SPTA.3 y el tope del TI se reparten entre los componentes de un modo combinado. Cuando un componente llega a su límite o a su parte, la consola baja su potencia, aunque la suma mostrada no llegue al límite. La tarjeta dice qué límite actuó y en qué componente.

En color, la caja preestablecida de cada vista no da avisos: que el flujo llegue a su borde es lo normal dentro de una cámara, y ensancharla costaría frecuencia de cuadros. En PLAX sigue reencuadrándose sola hacia el flujo. Si mueves la caja y el flujo llega a su borde, aparece un solo botón, «Ampliar caja», con el motivo en su tooltip. Sobre la imagen, cada medida lleva la abreviatura de la consola («E», «TD E», «e′ sept»); el nombre completo queda en la lista de medidas y en el informe. El resumen de una medida automática correcta desaparece a los 5 s, porque la imagen ya muestra el resultado.

## Consola, Doppler y navegador

**Imagen 2D.** El rango dinámico pivota en el gris medio: bajarlo oscurece las cavidades y conserva las paredes, como en un equipo; a 70 dB la imagen es idéntica a la calibrada. La compensación de profundidad por defecto se detiene en el nivel que alcanza al fondo de la imagen calibrada (unos 37 dB), así que a 5 MHz o a 24 cm el campo lejano no se llena de ruido blanco; la TGC y la ganancia del usuario siguen sumándose encima. **Penetración** usa armónicos a 1,75 MHz. **Auto-Opt** lleva el miocardio a la mediana de CAMUS (≈97) sin aclarar la sangre por encima de ≈56, lee solo cuadros de la vista y el preset actuales, y una segunda pulsación ya no cambia la TGC.

**Doppler.** El e′ automático del TDI se lee en la banda densa (media de tres columnas), no en su borde a −7 dB; el error frente al valor declarado queda por debajo del 8 % en hipertensión pulmonar e IC con FE reducida. La tolerancia del e′ tiene un suelo de 0,5 cm/s. En Color M, **Medir → Vp** mide la pendiente del borde de aliasing con dos clics (A4C, barrido 100 mm/s). El audio Doppler toca una vez cada clic valvular de la tira, aunque caiga entre dos cuadros. Con respiración **Libre**, una traza «Resp» sobre el ECG muestra la respiración que modula E. La cabecera de la tira dice solo modo, barrido, PRF y filtro de pared («PW 50 mm/s PRF 3.9 kHz WF 8 cm/s»). El ángulo haz-flujo θ es una ayuda: se oculta en examen y con las ayudas de vista apagadas.

**Medir.** Al congelar aparecen hasta tres medidas del corte y la modalidad («E · A · TD E»); un clic arma la medida y, al terminarla, se arma la siguiente de la secuencia sobre la misma imagen. En práctica, una automedición sobre tu imagen congelada mide esa imagen en vez de readquirir, salvo las comparaciones de ventanas (IT, TSVI) y la VCI. Atajos: **O** = Auto (ganancia 2D o escala Doppler, en vivo) y **−/+** = ganancia del modo activo.

**Corte y navegador.** El corte ecográfico usa las abreviaturas de la consola (VI, VD, AI, AD, Ao…) sin rótulos de contexto, y dibuja el cursor, el volumen de muestra, la caja de color y el punto de orientación del cuadro mostrado. En el torso 3D, agarrar la sonda la desliza sin salto; el corazón late tras cuatro de sus 16 fases; las costillas se dibujan donde las pone la física de la imagen (A4C en el 5.º espacio) y la capa **Ventanas** muestra el borde pulmonar izquierdo, que se desplaza con la respiración y la posición. En portátiles (≤1535 px) las columnas laterales se estrechan para que la imagen crezca.

El corte muestra siempre el sector completo con la sonda en el vértice; con zoom, un rectángulo discontinuo marca la ventana ampliada. Al pasar el puntero por la imagen se ilumina en el corte la estructura que hay debajo, con su nombre. Los colores destacan el corazón: grasa, hueso, diafragma y mediastino quedan atenuados, y la zona oculta por aire es casi negra, como en la imagen. En el torso, el modo de arrastre **Ángulo** inclina (↕) y angula (↔) la sonda sin teclado. En **Vistas → Paciente**, **Posición: DLI | Supino** cambia la posición con un toque (en la ventana subcostal, supino es el subcostal). El aviso de examen ocupa una línea y desaparece al finalizar.

**Color y artefactos.** La paleta de varianza usa el rango real del estimador de Kasai: los chorros turbulentos (EAo, IT, IM, IAo) muestran el mosaico verde, mientras que el flujo laminar sigue rojo o azul. Por encima de +8 dB de ganancia color aparece ruido en la caja (hasta un 30 % de las celdas vacías a +20 dB), fuera de la sangre y de la sombra acústica, para practicar «subir hasta ver ruido y bajar». El ruido no entra en las medidas. La presión de la sonda se aplica una sola vez y atenúa todas las líneas por igual (imagen tenue, sin peine de líneas caídas).

**Informe y casos.** El informe se ordena por secciones (VI, AI, aorta, mitral y diástole, corazón derecho, presiones), con un valor por parámetro («(3 lat.)» si se promedian), coma decimal, la precisión clínica de cada unidad y una píldora solo para «alto» o «bajo». La conclusión añade tu propio valor («FEVI conservada (63 %)»). El radio PISA se compara con su valor teórico a la Nyquist que usaste, y la verdad de PISA y vena contracta sigue el orificio dinámico de la IM funcional. La onda E mitral se puntúa contra su valor telespiratorio. En la IAo, la automedición del flujo mitral se retiene si el volumen de muestra recoge el chorro regurgitante. Se corrigieron valores de los casos que caían en el límite de una guía (PSAP en la EAo, e′ en el infarto inferior, PAD coherente con la VCI) y se añadió la variación respiratoria al taponamiento.

**TSVI apical.** La entrada del TSVI tiene un tramo plano de 1,2 cm bajo la válvula, y en su núcleo el flujo subvalvular se orienta hacia el ápex antes de alinearse con el eje aórtico en el anillo. Con buena técnica, el VTI apical del TSVI queda a ±1–7 % del modelo (antes −8 a −15 %), y el ángulo θ del gate automático baja de 26–30° a 5–14°. El gate de un clic sigue la eyección completa en EAo y MHO, y el trazado automático del TSVI se corta en el valle sistólico para no sumar el chorro de IAo con aliasing.

**Consola y teclado.** Tras mover un deslizador, las letras y Esc vuelven a ser atajos (el deslizador solo conserva las flechas). Con la imagen congelada, ← → recorren el cine (Shift: 5 cuadros) y la sonda, la profundidad y la ganancia no cambian a escondidas. El barrido está a un clic en PW/CW/TDI, Color tiene «Ganancia 2D», y Auto devuelve la ganancia espectral a 0 si estaba más de 6 dB fuera. El preset Endocardio usa 2,5 MHz y separa mejor pared y cavidad, y el zoom HD ya no baja la cadencia en GPU.

**Corrección, corte y 3D.** La tabla de puntuación muestra Medido · Modelo · Δ con signo · Pts, y una línea con el motivo solo cuando se pierden puntos. Tras corregir aparecen «Otras medidas» (FEVI, VS, AVA, E/e′ prom., PSVD, IVAI) y la «Conclusión del caso». El corte ecográfico atenúa lo que queda tras una costilla o el esternón («· sombra costal»), nombra en ámbar la estructura bajo el volumen de muestra y da prioridad a los nombres de las cavidades. En el navegador 3D, la pared torácica ya no se mueve al cambiar DLI/supino o la respiración, el abanico cae en el plano de corte, la sonda no aparece flotando antes del torso y, con las ayudas, una etiqueta indica el espacio intercostal («3.º EIC»).

**Ejes cortos paraesternales.** El PSAX mitral se toma desde el espacio del PLAX (3.º EIC). Antes subía al 2.º, donde las costillas que lo limitan sombreaban entre un cuarto y la mitad del corazón; ahora la sombra queda entre 0 y 11 % y el puntaje medio del preset sube de 77 a 84 (el peor caso, de 50 a 79). A cambio, el corte queda algo más oblicuo y entra un borde de aurícula; en el taponamiento el preset baja de 90 a 83. El PSAX aórtico sigue un espacio más arriba: desde el 3.º el corte queda 13° oblicuo a la raíz e infla la planimetría de la estenosis aórtica. En la insuficiencia aórtica, el PLAX sube un espacio para que quepa la raíz dilatada, pero el PSAX papilar gira desde el 3.º (sombra 61 → 3 %, puntaje 76 → 95), sin la frecuencia de 2 MHz que antes compensaba esa sombra. El corte nombra primero las cuatro cavidades, y las guías indican en qué espacio rotar.

**Foco, presets y Doppler.** Mover el foco ya no aclara el campo cercano: la compensación lee la lente de elevación en su propio foco (9 cm), y un foco profundo oscurece el campo cercano en vez de sumarle 3 dB. Cada preset pulsado abre a la profundidad de su vista (PSAX 16 cm tras el A4C a 18, subcostal 18), y la profundidad que fija el usuario se respeta. El TD automático termina al inicio de la onda A cuando esta interrumpe la desaceleración (IC-FEr: 202 → 147 ms, modelo 140). El PISA lee la velocidad de aliasing del lado hacia el que se movió la línea base, en la imagen congelada tal como se ve. Una pendiente libre «TD / PHT» en CW se guarda como el PHT de la válvula que cruza el cursor.

**Informe, estenosis mitral y guía.** El informe incluye el gradiente medio aórtico. En la estenosis mitral, «Gradiente / PHT mitral» da con un clic el gradiente, la E y el PHT en CW con su AVM (E 2,03 m/s, PHT 189-197 ms, AVM 1,1-1,2 cm²); sin estenosis solo da el gradiente. Una medida libre cuenta solo para los ítems de su vista. Los mensajes de técnica nombran el objetivo una vez, y los chips al congelar siguen al cursor y ponen primero lo que pide el caso. «Acortamiento» se menciona solo en las vistas apicales, y la sombra en las ventanas subcostal y supraesternal sugiere Penetración en vez de costillas o espiración, salvo que ya esté puesta. La guía de inclinación dice hacia dónde barre el haz («hacia la base», «hacia el hombro izquierdo») junto con su tecla, y el VD enfocado se puntúa contra el plano de su propio preset (HOCM 35 → 52, EM 57 → 89). En el corte ecográfico, cada nombre se ancla en un lugar que su estructura realmente ocupa: en el taponamiento, «Derrame» se ve en vivo y no solo al congelar. El corte ya no escribe «Pericardio» y aleja los nombres del punto de orientación y de las cifras de profundidad.

## Referencias de investigación

- [Resultados y límites del paso 1](docs/paso-1/RESULTADOS.md). El estudio del reflector en PyMUST se puede repetir con Python y `python -m pip install pymust==0.1.9`, seguido de `python scripts/referencias/punto_pymust.py` y `python scripts/referencias/comparar_perfiles.py`. Las versiones de la ejecución constan en el JSON de resultados.
- [Procedencia de los dos fotogramas PLAX](docs/paso-1/referencias/TUe/procedencia.json). Los archivos locales permiten revisarlos sin conexión. El script `python scripts/referencias/capturas_tue.py`, con Pillow, verifica los hashes de los GIF de origen antes de extraer el primer fotograma.
- [Plan técnico inicial](PLAN-DE-MEJORAS.md) y [aviso de licencia](LICENSE).
