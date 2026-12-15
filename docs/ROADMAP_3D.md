# Hoja de ruta y traspaso: líneas de campo B y versión 3D

Documento de traspaso para continuar el proyecto (otra rama, otro modelo de IA o persona).
Léelo junto con `docs/em_fields_documentation.pdf` (física y método) y `README.md`.

## 1. Estado actual (versión 2D)

- **Física:** campos exactos de Liénard–Wiechert de una carga puntual con trayectoria impuesta.
  Unidades c = 1 y q/(4πε₀) = 1; longitud L arbitraria, tiempo T = L/c.
- **Trayectorias:** fuerza constante a tramos (`A = d(γβ)/dt`), posición en forma cerrada
  (`lw/trajectory.py`): `force`, `coast`, `rest`, `brake`, `restoring` (oscilador relativista).
  La velocidad nunca alcanza c por construcción.
- **Motores de campo:** NumPy (`lw/fields.py`, referencia) y Numba (`lw/fast.py`, por defecto).
  Los vectores ya tienen tres componentes; el motor ya es 3D, lo que es 2D es el muestreo y el dibujo.
- **Renderizado:** `render.py` (videos de E y B, o fotogramas sueltos con `--still`) y `compose.py`
  (video resumen sin recalcular campos).
- **Opciones de color:** `--scale linear|log`, `--vmax`, `--e-mode magnitude|signed`, `--square`.
- **Líneas de campo E:** RK4 con el campo exacto (backend Numba). Siembra por flujo igual
  (`--seeding flux`, `lw/seeding.py`).
- **Escenarios:** `uniform_motion`, `electron_moving`, `electron_oscillating`, `electron_antenna`.

## 2. Verificación existente (no romper)

`python -m pytest -q tests` → 13 pruebas. Valores de referencia:

| Prueba | Error |
|---|---|
| Trayectoria cerrada vs integración numérica | 3.6e-9 |
| Continuidad entre segmentos | 1.4e-9 |
| Carga en reposo vs Coulomb | 1.1e-16 |
| Velocidad constante vs Heaviside–Feynman | 5.8e-15 |
| Residuo del tiempo retardado | 1.3e-12 |
| Ley de Gauss con carga acelerada | 3.2e-4 |
| Potencia radiada vs Larmor | 4e-3 |
| Numba vs NumPy | 2.9e-11 |
| Oscilador: deriva de energía | 6.8e-6 |

Toda función nueva debe tener su prueba contra un resultado analítico antes de usarse.

## 3. Hallazgos y límites conocidos (importante)

- **Codo de las líneas de E al detenerse la carga:** es físico, no un error. La aceleración salta,
  y el salto de E en el frente de luz es `q[(n·β̇)n − β̇]/R`, de módulo `q·a·sinθ/R`
  (medido y predicho coinciden a 4 cifras). Con una parada suave desaparece.
- **B se anula en t = 18.5** (escenario `electron_moving`) en todos los puntos informados por
  el frenado: `B_z ≈ a·τ/R²`. Es la simetría temporal del movimiento hiperbólico, no
  propagación instantánea.
- **Siembra por flujo:** solo es válida con simetría axial (movimiento a lo largo de x).
  Calcula el flujo por casquetes de una esfera con un solo corte plano. Fuera del eje, el programa
  vuelve a la siembra uniforme en ángulo (las líneas siguen siendo tangentes a E, pero su
  espaciado no es significativo).
- **Fuera del plano z = 0:** E_z ≠ 0 y las líneas dibujadas con (Eₓ, E_y) serían solo una
  proyección de las líneas reales.
- **Escala lineal de color:** el campo cae como 1/R, así que `--vmax` hay que ajustarlo por
  escenario (antena: 0.03).
- **Antena:** el pico de |B_z| coincide con la fórmula de dipolo a 0.1 % en R = 12 y 0.8 % en R = 4.
  La serie temporal difiere hasta 12 % de la amplitud en R = 8 por términos de campo cercano.

## 4. Fase A (hecha, 15 dic. 2026): líneas de campo magnético

**Implementado**
- `FastEngine.trace3d(seeds, t, kind="B"|"E", h, max_length, box)` en `lw/fast.py`: RK4 en 3D
  con el campo exacto en cada etapa; detecta el cierre (la línea vuelve a la semilla) y mide
  el error de cierre con un último paso de longitud exacta. **Sirve tal cual para la Fase B.**
- `render_bplane.py`: plano x = const perpendicular al movimiento (fijo con `--x0` o siguiendo
  a la carga con `--follow`). Color B_φ; lazos de B con flujo igual por línea
  (∫|B_φ| dρ constante entre lazos, fijo en el tiempo), flecha de sentido en cada lazo.
- `tests/test_blines.py`: (1) las líneas de B de la antena se cierran, con eje x y con eje
  inclinado (1,1,1): error de cierre < 1e-6, quedan en el plano ⟂ al eje (< 1e-9) y con radio
  constante (< 1e-6); (2) ∇·B = 0: flujo de B por esferas cerradas ≤ 1.3e-3 del flujo absoluto
  (error de cuadratura).
- Medido en fotogramas de la antena (x0 = 0, t = 12, 16, 20): 54 lazos, todos cerrados
  (error ≤ 2e-6) y con el sentido de giro igual al signo de B_φ. Coste ≈ 0.36 s/fotograma a 720p.

**Pendiente menor:** cerca de la carga B ∝ 1/ρ² y los lazos de flujo igual se amontonan;
ajustar `--rmin` y `--flux-per-line` por escenario.

### Plan original de la Fase A (referencia)

**Problema geométrico a resolver primero.** Para movimiento a lo largo de x, B es azimutal
alrededor del eje x: sus líneas son círculos que rodean el eje. En el plano z = 0 de la
simulación, B apunta perpendicular al plano (solo B_z), así que ahí las líneas de B son
puntos (⊙/⊗), no curvas. Opciones:

1. **Corte perpendicular al movimiento** (plano y–z a un x fijo, o siguiendo la carga): las líneas
   son círculos concéntricos. Es la forma natural de mostrarlas en 2D.
2. **Corte longitudinal** (plano x–z): aparecen como cruces ⊙/⊗ con densidad ∝ |B|.
3. **Vista 3D** de unos pocos lazos cerrados (solapa con la Fase B).

Tareas sugeridas:
- Decidir con el usuario cuál corte quiere. Empezar por la opción 1 o 2.
- Trazar líneas de B con el campo exacto: reutilizar el kernel RK4 (`_trace_kernel` en
  `lw/fast.py`) con B en lugar de E (generalizar la dirección).
- Siembra por flujo magnético (B no tiene fuentes: las líneas son cerradas), de modo que
  la densidad de líneas sea proporcional a |B|.
- Pruebas: para velocidad constante B = β × E (círculos exactos alrededor del eje); para el
  dipolo, B_z en fase con E_ψ (ya medido).
- Opciones de CLI nuevas: p. ej. `--b-lines`, y documentarlas en el README.

## 5. Fase B: versión 3D (siguiente, en otra rama)

Rama sugerida: `git switch -c 3d`.

**Lo que ya existe y se reutiliza:** el motor de campos 3D, el solver de tiempo retardado,
las trayectorias y las pruebas.

**Lo que hay que construir**
1. **Muestreo:** una malla N³ cuesta ~N veces más por fotograma que el plano. Muestrear
   superficies y cortes, no el volumen: tres planos ortogonales; esfera de radiación (patrón
   "dónut"); y/o un volumen solo para isosuperficies.
2. **Líneas de campo 3D** de E y B: ya existe `FastEngine.trace3d` (verificado). La siembra por flujo necesita
   la integral sobre toda la esfera (sin la hipótesis de simetría axial).
3. **Visualización 3D:** PyVista (isosuperficies, cortes, cámara), o Manim si se quiere estilo
   3Blue1Brown. Decidir si el resultado es video pregenerado (lo actual) o interactivo.
4. **Rendimiento:** Numba por procesos funciona para cortes. Para volúmenes, valorar GPU
   (Numba CUDA o CuPy). Medir antes de optimizar.
5. **Varias cargas:** la superposición ya está en el motor; faltan trayectorias en
   interacción (reacción de radiación y fuerzas entre cargas), que es otro problema de física.

**Primer hito sugerido:** tres planos de corte y líneas de campo 3D de la antena (una carga
oscilando), con una prueba que reproduzca el patrón de dipolo sin radiación sobre el eje.

## 6. Preferencias del proyecto

- Código y comentarios en inglés; salida con fondo blanco; videos pregenerados (no tiempo real).
- Los videos y salidas pesadas van en `output/<nombre>/`, no se versionan.
- El usuario corre los renders largos en su PC; la IA verifica con fotogramas sueltos (`--still`).
- Respuestas breves y con verificación numérica; avisar de cualquier error o hipótesis.

## 7. Cómo retomar

```
git switch -c 3d
python -m pytest -q tests
python render.py scenarios/electron_antenna.py --still 20 --square --no-lines --e-mode signed --vmax 0.03
```
