# Simulación de la carga de un servidor web (difusión + Monte Carlo)

## Ejecutar
    pip install -r requirements.txt
    python simulacion.py                  # imprime resultados y abre las figuras
    SIN_PANTALLA=1 python simulacion.py   # solo guarda archivos, sin ventanas

Semilla fija (2026): los números son reproducibles. Requiere NumPy >= 2.0 (usa np.trapezoid).

## Archivos que genera el código (ya incluidos, de la corrida con semilla 2026)
- fig_trayectorias.pdf, fig_loglog.pdf: figuras del reporte
- tabla_saturacion.tex: tabla del reporte
- resultados.json: todos los números

## Reporte
reporte.tex usa los tres archivos anteriores (\input y \includegraphics); compílalo en esta misma carpeta
(pdflatex reporte.tex, dos veces). Antes de compilar, rellena autores y enlaces.

## Estudio
guia_teoria_y_guion.md: teoría, resultados y guion del video.
