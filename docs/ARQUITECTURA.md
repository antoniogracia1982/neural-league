# Arquitectura

Neural League es una aplicación local basada en Python, FastAPI, JavaScript y SQLite. La interfaz y el servidor se ejecutan en la máquina del usuario.

## Componentes

| Módulo | Responsabilidad principal |
| --- | --- |
| `app.py` | API, control de modos, endpoints del dashboard y descargas. |
| `market.py` y `universe.py` | Acceso a datos de mercado y selección de universos. |
| `laboratory.py` | Descarga histórica, reloj virtual y avance cronológico. |
| `neural.py` | Políticas neuronales PPO y observaciones de mercado. |
| `indicators.py` | Estrategias basadas en combinaciones paramétricas evolucionables. |
| `symbolic.py` | Árboles matemáticos generados y evolucionados dentro de una gramática restringida. |
| `robustness.py` | Evaluación por tramos y curvas de robustez. |
| `evaluator.py` y `nonlinear_evaluator.py` | Aprendizaje y predicción de resultados prospectivos. |
| `manager.py` y `adaptive_manager.py` | Admisión, seguimiento y rotación simulada de cartera. |
| `counterfactual.py` | Resultados posteriores de políticas congeladas. |
| `storage_v5.py`, `archive_store.py` | Estados, históricos, archivo e índices locales SQLite. |
| `research_diagnostics.py` | Comparación de selecciones, calidad del ranking y familias. |
| `static/` | Dashboard web local. |

## Separación temporal

El laboratorio fija un ancla histórica y un cursor virtual. Las decisiones y los entrenamientos deben trabajar exclusivamente con información disponible hasta dicho cursor. Las predicciones se almacenan antes de resolver su horizonte futuro.

Los resultados posteriores no se interpretan como ensayos independientes cuando comparten ventanas o períodos de mercado. La etapa final de holdout restringe nuevas adaptaciones. Véase [Metodología](METODOLOGIA.md).

## Estado y recuperación

Se utilizan bases SQLite por modalidad y un archivo de histórico del laboratorio. Antes de cambiar la configuración científica, realiza una copia consistente con la aplicación detenida. Nunca ejecutes dos instancias contra las mismas bases.

## Alcance operativo

El código implementa simulación y lectura de datos públicos. No contiene un módulo de ejecución de órdenes reales de Binance como producto validado.
