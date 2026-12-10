# Tres fallos en cine que se comprueban con cada PR

Ejecuta `npm run test:visual-cine`. Este comando forma parte de `npm run check`. Las tres escenas proceden de adquisiciones WebGL2 físicas de Rodero. El pipeline de CI reproduce la consulta de tejidos y la automedición a partir de la sonda y del reloj guardados.

| Caso y escena | Medida de regresión | Revisión previa | Resultado actual |
| --- | --- | --- | --- |
| Hipertensión pulmonar, apical enfocada VD, cuadro 96 | Espacio extracardíaco entre paredes en al menos tres filas contiguas junto al ápex | Antes de #101, 12,75 mm | 0,00 mm, 37 filas con ambas paredes |
| Insuficiencia aórtica severa, PLAX −4°, TD 101 y TS 106 | Tejido a continuación del extremo posterior del calibrador de VI | Antes de #104, alcanzaba la unión mitral | Diámetro 3,250 cm, 22/22 muestras en miocardio |
| Insuficiencia aórtica severa, PLAX, cuadro 63 | Sangre en los dos antiguos salientes y tejido valvular en el cuerpo de ambos velos | Antes de #108, 0/9 muestras de sangre en cada saliente | 9/9 de sangre en cada saliente y 9/9 de válvula en cada cuerpo |

Los dos mapas polares comprimidos preservan las etiquetas adquiridas en TD y TS. La prueba pide la medición por su acceso público y vuelve a muestrear el tejido más allá del extremo devuelto. Las otras dos escenas vuelven a cortar el modelo nativo de la revisión bajo prueba en las coordenadas físicas de la adquisición. Esto detecta la geometría que causó aquellos ecos. La textura y el movimiento continuo requieren además inspección en WebGL2.

La repetición física de PLAX y de la apical enfocada cubrió los diez casos, ambas anatomías y 0°, +4°, −4° y regreso al centro. El [registro de los 40 cines](verificacion-fisica.csv) compara sonda, reloj y bytes del sector y de los mapas anatómicos con la adquisición de referencia.

Para comprobar que un cambio realmente reintroduce el defecto, ejecuta el comando desde el checkout histórico con sus dependencias. El primer argumento selecciona el árbol cuyo código y volumen se cargan.

```sh
node --import tsx /ruta/al/scripts/verifyVisualCineRegressions.mjs . apex
node --import tsx /ruta/al/scripts/verifyVisualCineRegressions.mjs . caliper
node --import tsx /ruta/al/scripts/verifyVisualCineRegressions.mjs . cusps
```
