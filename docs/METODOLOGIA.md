# Metodología experimental

## Objetivo

Contrastar si distintas familias de estrategias son capaces de generar resultados prospectivos netos y si un evaluador puede seleccionar candidatas mejores que referencias sencillas, controlando el riesgo y la correlación de la cartera.

## Tres familias

1. **PPO:** políticas neuronales entrenadas mediante interacción con un simulador.
2. **Paramétricas:** combinaciones y umbrales de indicadores definidos en el motor, evolucionados mediante entrenamiento.
3. **Simbólicas:** expresiones matemáticas generadas a partir de un conjunto acotado de variables y operadores, con límites de tamaño y profundidad.

Las expresiones simbólicas no son programación libre y sus operadores permitidos siguen siendo predefinidos. Todas las familias pasan por el mismo proceso de evaluación posterior.

## Diseño cronológico

- **TRAIN:** datos usados para generar o ajustar una estrategia.
- **OOS / robustez:** diagnósticos históricos con pesos o fórmulas congelados, no garantía de independencia estadística total.
- **Replay futuro:** período que todavía no se había revelado al emitir cada predicción.
- **Holdout:** tramo cronológico final donde deben congelarse los procesos adaptativos para medir generalización.

La reutilización de un histórico en numerosos experimentos puede sobreajustar también la metodología. Cambios de parámetros después de inspeccionar el holdout invalidan su condición de prueba final independiente.

## Qué medir

- Beneficio neto y drawdown futuros, ajustados por exposición y costes.
- Discriminación del ranking y calibración de probabilidades de éxito frente a referencias simples.
- Resultados de IA frente a exploración aleatoria, conservando el modo de selección en cada decisión.
- Rendimiento por fecha de decisión y por familia de generación.
- Correlación de rendimientos alineados y coincidencia de pérdidas en TOP.
- Volumen de datos temporalmente distintos y dependencia entre etiquetas solapadas.

## Comparaciones

Una comparación A/B válida requiere el mismo universo, períodos de decisión, costes, límites de riesgo, capital y presupuesto de investigación. Debe incluir múltiples semillas y una evaluación cronológica independiente. El script `comparar_laboratorios.py` facilita una comparación simulada, pero no sustituye la validación posterior en PAPER.

## Limitaciones

Los datos OHLCV no reconstruyen exactamente el libro de órdenes, los deslizamientos, los rechazos ni la liquidez disponible. El aprendizaje sobre resultados históricos no demuestra por sí mismo que una estrategia pueda operar con beneficios futuros.

No se debe utilizar el porcentaje de estrategias aprobadas como sinónimo de calidad ni interpretar miles de etiquetas solapadas como miles de experimentos independientes.
