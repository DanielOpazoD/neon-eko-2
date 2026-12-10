# Piloto ciego de adquisición y lectura Doppler

## Preparación

Asigna R1 y R2 a los dos primeros ecocardiografistas. Si se incorporan más, asigna R3 y después R4. Entrega a cada persona únicamente el ZIP de su lector. Antes de comenzar, acuerda las mismas condiciones de tiempo y equipo para todos. Anota cualquier incidencia técnica con el código de lector y observación. Los casos y las tiras son sintéticos.

Mantén esta carpeta en coordinación. La clave vincula cada observación con el caso y cada lado A/B con la versión de la señal. Las hojas en blanco están en `hojas/` y cada lector tiene una copia en su ZIP. El campo `edicion` identifica los cuatro paquetes de una misma generación. Desde la carpeta del piloto se pueden comprobar los archivos con `shasum -a 256 -c coordinacion/huellas.sha256`.

## Instrucción común para leer en voz alta

«En cada exploración, mueve la sonda e intenta adquirir un PW del TSVI y un CW aórtico. Desalinea y vuelve a alinear el haz. Registra para cada modalidad si la señal es interpretable, si la obtuviste pero no es interpretable o si no la obtuviste. Anota tu interpretación, aunque sea indeterminada. Las mediciones y las puntuaciones son opcionales. Después de las cinco exploraciones verás dos pares de tiras. Para cada par, indica cuál se parece más a una adquisición clínica. Puedes señalar que no aprecias diferencia o que el par no es valorable.»

## Durante la sesión

1. El lector extrae su ZIP y abre `Iniciar-EKO.command`. Se admiten las maniobras y los controles habituales del simulador. Mantén las ayudas docentes cerradas y reserva la discusión clínica para el final.
2. Cada lector recibe los cinco casos en un orden asignado. Al volver a la hoja puede retomar el mismo caso antes de pulsar **Registrar y continuar**. Puede guardar una tira con **Descargar captura PNG**. El archivo incluye el código de observación. Al registrar se cierra la respuesta. Una adquisición fallida también es un resultado.
3. La comparación se abre tras las cinco exploraciones. Contiene un par PW del TSVI normal y un par CW aórtico de estenosis severa. Cada par usa una captura previa y otra ajustada, con igual adquisición y ejes. **Un latido** y **Barrido completo** cambian simultáneamente la ventana de las dos tiras. La aplicación sortea la posición A/B y el orden de modalidades al preparar la edición. R1/R2 y R3/R4 tienen asignaciones complementarias.
4. Recoge un **CSV final** por participante, con cinco exploraciones y dos pares, antes de consultar la clave. Si se interrumpe la sesión, el borrador se conserva en ese navegador y puerto. La hoja CSV en blanco sirve de respaldo para transcripción. Una observación ausente conserva su estado pendiente. El tiempo automático suma los segundos con la exploración abierta en una pestaña visible e incluye la espera inicial de carga.

## Lectura de resultados

Une la hoja y `clave.csv` por `edicion`, `lector`, `bloque` y `codigo`. Verifica que cada lector aporte como máximo una fila por observación. Para cada caso, conserva por separado los dos estados de adquisición y las mediciones disponibles. En la interpretación libre codifica el nivel de obstrucción descrito como valvular, subvalvular dinámica, otra interpretación o indeterminada. Contrasta esa clasificación con el caso asignado, especialmente en la estenosis aórtica y la miocardiopatía obstructiva. Revisa en qué casos la desalineación o el fondo dificultaron la adquisición.

Para los pares, traduce cada A/B a su versión con la fila correspondiente. Presenta por modalidad el recuento de preferencias por la versión previa y por la ajustada, empates, lecturas no valorables y ausencias. Conserva los motivos y la variabilidad individual. Dos a cuatro lectores permiten priorizar una corrección y preparar una evaluación posterior. Una sola pareja de capturas por modalidad y este tamaño del piloto limitan la generalización.
