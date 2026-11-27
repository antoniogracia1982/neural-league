# Colaboración

## Reportar problemas

Abre una incidencia con versión, sistema operativo, pasos reproducibles, resultado esperado y resultado observado. Oculta cualquier credencial, dato personal o base local.

## Proponer cambios

Mantén separados los cambios funcionales, optimizaciones de rendimiento y modificaciones metodológicas. Para cambios de cálculo o simulación, adjunta pruebas deterministas que comparen resultados antes y después.

## Pruebas

```bash
python -m pip install -r requirements.txt
python -m pip install pytest
python -m pytest -q tests
```

Las contribuciones deben conservar la separación temporal del laboratorio y no permitir la consulta de datos futuros desde entrenamiento o selección.

El titular del repositorio debe definir los permisos de reutilización antes de aceptar contribuciones externas.
