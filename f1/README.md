# Modelo de apuestas de Fórmula 1 (Winamax)

Estudio de todas las carreras de F1 (1950 → Qatar 2026) y modelo de probabilidades por piloto para
los mercados de Winamax: **ganador, podio, top 6, top 10 (puntos), pole, duelo de compañeros,
abandono, número de abandonos, safety car, VSC y bandera roja**.

## Cómo usarlo

```bash
python f1/descargar_f1.py              # baja/actualiza el histórico (tras cada GP)
python f1/estadisticas_f1.py           # estudio: circuitos, temporadas, pilotos, paradas, duelos
python f1/entrenar_y_backtest_f1.py    # backtest 2018-2026 y guarda el modelo (≈20 s)
python f1/predecir_f1.py --gp australia                                       # antes de la clasificación
python f1/predecir_f1.py --gp australia --parrilla f1/entradas/parrilla.csv   # con la parrilla del sábado
python f1/predecir_f1.py --gp australia --cuotas f1/entradas/cuotas_winamax.csv   # busca valor (EV > 5 %)
python f1/predecir_f1.py                                                       # ranking "GP neutro"
```

**Para 2027**: copia `f1/entradas/alineacion_2027.csv` (la parrilla de Qatar 2026), cambia los
pilotos que muden de equipo y pásalo con `--parrilla`. Sin columna `parrilla` el modelo trabaja
"antes de la clasificación"; con ella, usa la parrilla. Los novatos heredan el nivel del coche.
El modelo reduce la forma de los equipos en cada pretemporada (más aún en años de cambio de
reglamento: 2009, 2014, 2017, 2022, 2026), así que conviene ir con stakes bajos las 3-4 primeras
carreras de 2027 hasta que se vea el orden real.

`cuotas_winamax_ejemplo.csv` lleva **cuotas inventadas**, solo para ver el formato
(`piloto,mercado,cuota`; mercados: victoria, podio, top6, top10, pole, termina, abandono).

## Fuentes (gratis, sin clave)

| Fuente | Qué da |
|---|---|
| [F1DB](https://github.com/f1db/f1db) | resultados, clasificación, parrilla, paradas en boxes (desde 1994), vuelta rápida — 1950-2026 |
| [TracingInsights RaceData](https://github.com/TracingInsights/RaceData) | safety cars, VSC (desde 2015) y banderas rojas carrera a carrera |

La API de Jolpica/Ergast y FastF1 no eran accesibles desde aquí; F1DB tiene los mismos datos.
No hay histórico gratuito de cuotas de F1, así que **el backtest mide la calidad de las
probabilidades (log loss, calibración), no el beneficio**. Para saber si hay ventaja real hay que
apuntar las cuotas de Winamax de cada GP y comparar (como el CLV del modelo de fútbol).

## Estudio histórico (`estadisticas_f1.py`, era híbrida 2014-2026)

Temporadas recientes (% de GPs):

| Año | Safety car | VSC | SC o VSC | Bandera roja | Abandonos/GP | Gana el poleman |
|---|---|---|---|---|---|---|
| 2022 | 73 % | 64 % | 91 % | 14 % | 2,8 | 45 % |
| 2023 | 59 % | 45 % | 64 % | 18 % | 2,2 | 64 % |
| 2024 | 33 % | 29 % | 50 % | 13 % | 1,9 | 46 % |
| 2025 | 54 % | 38 % | 75 % | 0 % | 2,2 | 67 % |
| 2026 | 50 % | 64 % | 95 % | 23 % | 3,6 | 68 % |

Circuitos (probabilidad suavizada hacia la media cuando hay pocas ediciones; `circuitos.csv`):

| GP | Safety car | SC o VSC | Bandera roja | Gana el poleman |
|---|---|---|---|---|
| Arabia Saudí | 80 % | 87 % | 16 % | 60 % |
| Gran Bretaña | 78 % | 81 % | 20 % | 46 % |
| São Paulo | 72 % | 78 % | 24 % | 67 % |
| Bakú | 63 % | 91 % | 19 % | 33 % |
| Australia | 61 % | 79 % | 16 % | 45 % |
| Singapur | 61 % | 72 % | 3 % | 73 % |
| Mónaco | 57 % | 74 % | 22 % | 58 % |
| … | | | | |
| Hungría | 36 % | 58 % | 9 % | 31 % |
| Abu Dabi | 32 % | 42 % | 3 % | 92 % |

Parrilla → resultado (2014-2026, `parrilla_historica.csv`): desde la pole se gana el 55 % y se sube
al podio el 82 %; desde 2.º, 24 % / 71 %; desde 3.º, 10 % / 54 %; desde 5.º o más atrás, < 3 % de
victorias.

Otros archivos: `pilotos_2026.csv` (victorias, podios, poles, conversión pole→victoria, abandonos,
posiciones ganadas), `pilotos_historico.csv`, `duelos_2026.csv` (compañeros en clasificación y
carrera), `paradas_equipos_2026.csv` (tiempo en pit lane frente a la mediana de cada carrera;
Red Bull el más rápido, Cadillac el más lento, ~1,9 s peor).

## El modelo (`modelo_f1.py`)

1. Antes de cada GP y **solo con carreras anteriores**: medias móviles de forma en carrera,
   ritmo a una vuelta, ritmo del coche, podios, victorias, poles y fiabilidad; especialidad del
   piloto en ese circuito; abandonos del circuito.
2. **Plackett-Luce** (logit ordenado, el estándar en carreras) para el orden de llegada, en dos
   versiones: antes de la clasificación y con la parrilla. El ganador sale de un modelo entrenado
   solo con el 1.º (k=1) y podio/top 6/top 10 de uno con el top 3 (k=3): en el backtest es la
   combinación que mejor funciona. Otro Plackett-Luce para la pole.
3. Logística para la probabilidad de abandono de cada piloto.
4. **Monte Carlo** (100.000 carreras) para podio, top 6, top 10, duelos y número de abandonos.
   Safety car / VSC / bandera roja salen de la frecuencia del circuito.

## Backtest 2018-2026 (195 GPs, cada año entrenado solo con los anteriores)

Log loss del ganador (más bajo = mejor):

| Modelo | Log loss ganador | El favorito gana |
|---|---|---|
| Al azar | 3,00 | — |
| Solo la parrilla (histórico por posición de salida) | 1,62 | — |
| **Modelo antes de la clasificación** | **1,55** | 47 % |
| **Modelo con parrilla** | **1,24** | 56 % |

Podio (log loss): parrilla sola 0,235 → modelo con parrilla 0,210. Pole: 3,00 al azar → 1,71.
Calibración (`calibracion.csv`): cuando el modelo con parrilla da 45-60 % de victoria se gana el
58 %; con 60-80 %, el 70 %; podio y top 10 están bien calibrados. El modelo de abandonos apenas
mejora a la media (los abandonos son casi aleatorios): úsalo solo para el mercado de nº de abandonos.

## Registro de cuotas de Winamax (`cuotas_f1.py`)

Para saber si el modelo gana dinero hay que apuntar las cuotas de Winamax de cada GP:

```bash
python f1/cuotas_f1.py calendario     # GPs de 2027 y cuándo apuntar (jueves, sábado y cierre)
python f1/cuotas_f1.py apuntar --gp bahrain --fase pre_quali --archivo cuotas.csv
python f1/cuotas_f1.py apuntar --gp bahrain --fase post_quali --archivo cuotas.csv --parrilla parrilla.csv
python f1/cuotas_f1.py apuntar --gp bahrain --fase cierre --archivo cuotas.csv --parrilla parrilla.csv
python f1/cuotas_f1.py liquidar       # tras python f1/descargar_f1.py
python f1/cuotas_f1.py informe        # ROI, CLV y Brier modelo vs Winamax por mercado
python f1/cuotas_f1.py campeonato [--cuotas campeon.csv]   # campeón 2027 (simula la temporada)
python f1/cuotas_f1.py apuntar --gp campeonato --fase futuro --archivo campeon.csv
```

Plantilla en `f1/entradas/cuotas_plantilla.csv` (`piloto,mercado,cuota,linea`). Duelos:
`"Antonelli vs Russell"` (apuesta a que el primero acaba delante). Base de datos:
`data/f1/cuotas_f1.db`. Si el mercado está completo (todos los pilotos), quita el margen de Winamax
para comparar el Brier del modelo con el de la casa. Revisión seria a partir de ~300 selecciones.

Campeón 2027 (diciembre 2026): el modelo da Antonelli ~49 %, Verstappen ~30 %, Norris ~12 %.
Simula los 24 GPs con un margen de cambio de nivel por equipo en pretemporada; es más pro-Antonelli
que el mercado (las casas ponen a Verstappen favorito), así que tómalo con cautela.
