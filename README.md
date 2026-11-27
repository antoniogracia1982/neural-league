# Neural League

**Neural League 1.0.0** es una plataforma local de investigación cuantitativa para BTC/USDC. Integra generación y evaluación de estrategias, reproducción histórica cronológica, simulación PAPER, análisis de correlación y gestión experimental de carteras.

> **Estado:** software de investigación. Ninguna estrategia, predicción o resultado simulado constituye una garantía de rentabilidad ni una recomendación de inversión. El proyecto **no envía órdenes reales a Binance**.

## Capacidades

| Área | Funcionalidad |
| --- | --- |
| Investigación | Tres familias de modelos: políticas PPO, indicadores paramétricos evolucionados y fórmulas simbólicas generadas mediante programación genética. |
| Laboratorio | Replay cronológico de velas históricas de Binance con un reloj virtual y restricciones de información futura. |
| Evaluación | TRAIN, OOS, robustez multi-tramo, predicción de resultados posteriores y resolución de etiquetas contrafactuales. |
| Cartera | Clasificación TOP/SHADOW, análisis de correlación, rotaciones y límites operativos. |
| Análisis | Equity, drawdown, diagnósticos de ranking predictivo y comparación con referencias de selección. |
| Operación | Modos Demo Sintético, Binance PAPER y Laboratorio; almacenamiento local SQLite. |

## Requisitos

- Python **3.11 o posterior**.
- Windows, Linux o macOS.
- Conexión a internet para instalar dependencias y descargar velas históricas.
- No requiere credenciales de trading para la simulación con datos públicos de Binance.

## Inicio rápido

**Windows:** extrae el proyecto y ejecuta `iniciar_windows.bat`. Para usar el puerto alternativo, ejecuta `iniciar_windows_8502.bat`.

**Linux / macOS:**

```bash
chmod +x iniciar_linux_mac.sh
./iniciar_linux_mac.sh
```

Después abre `http://127.0.0.1:8501` (o `:8502` para el iniciador alternativo). El primer inicio crea el entorno virtual e instala dependencias.

**Configuración manual:**

```bash
python -m venv .venv
# Activa el entorno virtual según tu sistema
python -m pip install -r requirements.txt
python app.py
```

Copia `.env.example` a `.env` si quieres modificar los parámetros locales. Los ajustes científicos del laboratorio también se configuran desde su panel antes de iniciar un experimento.

## Cómo realizar un experimento

1. Selecciona **Binance Laboratorio**.
2. Elige temporalidad y volumen histórico disponible para el instrumento.
3. Configura TRAIN, OOS, robustez, horizonte futuro, holdout y las fracciones de las tres familias.
4. Guarda la configuración y comienza el replay.
5. Analiza resultados prospectivos, calidad de las selecciones, correlaciones y riesgo agregado.
6. Examina el **holdout final sin reajustarlo repetidamente**; contrasta después con PAPER prospectivo.

El histórico disponible depende del listado del contrato y de la temporalidad. El programa no debe inventar velas para completar una solicitud.

## Diseño técnico

```text
                       Mercado histórico / DEMO / Binance PAPER
                                      │
                               Investigación
                     ┌────────────────┼───────────────────┐
                     │                │                   │
                    PPO       Indicadores          Programación
                              paramétricos           simbólica
                     └────────────────┼───────────────────┘
                                      │
                             TRAIN / OOS / Robustez
                                      │
                          Evaluadora de resultados
                                      │
                            TOP / SHADOW / gestora
                                      │
                        Replay PAPER / contrafactual
                                      │
                            Registro y diagnósticos
```

La implementación principal reside en `laboratory.py`, `neural.py`, `indicators.py`, `symbolic.py`, `evaluator.py`, `manager.py` y `storage_v5.py`. Más detalles en [Arquitectura](docs/ARQUITECTURA.md).

## Documentación

- [Arquitectura del sistema](docs/ARQUITECTURA.md)
- [Metodología y límites de validación](docs/METODOLOGIA.md)
- [Configuración y temporalidades](docs/CONFIGURACION.md)
- [Política de seguridad y divulgación](SECURITY.md)
- [Colaboración y pruebas](CONTRIBUTING.md)

## Pruebas

```bash
python -m pip install pytest
python -m pytest -q tests
```

La batería local usada para preparar 1.0.0 terminó con **166 pruebas correctas**. Ese resultado valida rutas cubiertas por pruebas; no demuestra rentabilidad ni ausencia de fallos en todos los entornos.

## Seguridad, datos y privacidad

Los históricos descargados, los estados de laboratorio, los logs y los archivos `.env` son locales. **No incluyas `data/`, `logs/`, SQLite ni credenciales en commits o incidencias públicas**. Estas rutas están excluidas en `.gitignore`.

## Estado del proyecto

**Versión 1.0.0.** Plataforma de investigación y simulación. Los backtests y replay sobre OHLCV no reproducen todos los costes y condiciones de ejecución reales. No se ha demostrado una ventaja rentable y persistente en mercados futuros.

No se ha incluido una licencia de distribución o reutilización; corresponde al titular del repositorio decidirla antes de habilitar contribuciones o reutilización de terceros.
