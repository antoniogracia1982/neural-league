# Configuración

## Modalidades

- **DEMO sintético:** validación funcional usando un mercado generado.
- **Binance PAPER:** consume información de mercado pero mantiene cuentas simuladas.
- **Laboratorio:** reproduce un universo histórico real mediante reloj virtual y genera resultados prospectivos simulados.

## Temporalidades disponibles

`5m`, `15m`, `30m`, `1h`, `4h`, `8h`, `1d` y `1w`. La interfaz muestra etiquetas adaptadas a la región.

Los valores de TRAIN, OOS y robustez son **números de velas**, no duraciones fijas. Al cambiar de temporalidad, cambia el tiempo real que representan las mismas 2.000 velas. Comprueba que exista suficiente histórico continuo antes de iniciar.

## Parámetros del laboratorio

| Campo | Descripción |
| --- | --- |
| Histórico total | Cantidad de velas a solicitar al proveedor para el experimento. |
| Inicio | Ventana previa que queda disponible antes de empezar a investigar. |
| TRAIN / OOS | Longitudes de entrenamiento y evaluación. |
| Tramos / velas por tramo | Evaluaciones históricas adicionales de estrategias congeladas. |
| Avance / ciclo | Velas procesadas en cada iteración de reloj real. |
| Segundos / ciclo | Espera mínima entre ciclos; 0 omite la espera artificial. |
| Investigar cada N velas | Cadencia de nuevas candidatas en tiempo virtual. |
| Gestora cada N velas | Cadencia de evaluación y rotaciones de cartera. |
| Horizonte futuro | Velas posteriores necesarias antes de resolver cada predicción. |
| Exploración IA | Fracción exploratoria de decisiones del evaluador. |
| Holdout final | Porción cronológica reservada para evaluación congelada. |
| PPO / simbólicas | Fracciones entre 0 y 1; la diferencia corresponde a indicadores paramétricos. |

## Variables de entorno

Consulta `.env.example` para las variables completas. Copia el archivo a `.env` para sobrescribir valores locales. **No publiques `.env`**.

## Reanudación

Guarda la configuración antes de iniciar. No cambies parámetros científicos dentro de un experimento activo. Detén el motor antes de respaldar o restaurar `data/`. El historial local es específico de cada modalidad y temporalidad.
