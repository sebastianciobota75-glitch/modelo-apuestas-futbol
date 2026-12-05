# Modelo ML de apuestas de fútbol (1X2)

Analiza ~18.000 partidos de LaLiga, Premier, Bundesliga, Serie A y Ligue 1 (temporadas 2016/17 a 2025/26, datos de football-data.co.uk con cuotas), estima la probabilidad de 1 / X / 2 y busca **apuestas de valor**: aquellas donde `probabilidad_modelo × cuota > 1`.

## Cómo usarlo

```bash
pip install -r requirements.txt
python descargar_datos.py          # actualiza datos (incluye la temporada 2026/27 en curso)
python entrenar_y_backtest.py      # backtest + guarda el modelo (≈1 min)
python predecir.py                 # probabilidades y apuestas para la próxima jornada
python comparar_modelos.py         # compara los 12 modelos del sector (≈20 min la 1ª vez)
python analizar_equipo.py --equipo Barcelona --partidos partidos.csv   # Montecarlo por mercados
python subir_huggingface.py        # (opcional) sube modelo y datos a Hugging Face privado
```

## Modelos que usa el sector (comparar_modelos.py)

Los modelos reales de las casas de apuestas no son públicos. Lo que sí se conoce es la base pública sobre la que se construyen, y eso es lo que hay aquí, comparado en el mismo backtest (2018/19 a 2025/26, 14.279 partidos, apuesta si la ventaja supera el 5 % con cuotas Bet365):

| Modelo | Log loss | Brier | ROI | CLV |
|---|---|---|---|---|
| Mercado (cuota media sin margen, Shin) | **0,9712** | 0,5772 | — | — |
| Ensamble + mercado | 0,9720 | 0,5777 | +2,2 % (IC −4,4 / +8,4) | −4,0 % |
| Ensamble (solo fútbol) | 0,9864 | 0,5876 | −10,6 % | −6,6 % |
| Regresión logística | 0,9870 | 0,5878 | −10,4 % | −5,8 % |
| Pi-ratings | 0,9918 | 0,5907 | −10,7 % | −6,6 % |
| Poisson bivariante | 0,9918 | 0,5911 | −13,6 % | −6,7 % |
| Dixon-Coles (con decaimiento) | 0,9919 | 0,5911 | −12,1 % | −6,6 % |
| Poisson | 0,9921 | 0,5913 | −14,1 % | −6,8 % |
| Bradley-Terry | 0,9934 | 0,5925 | −11,2 % | −7,1 % |
| Elo | 0,9950 | 0,5934 | −13,0 % | −7,1 % |
| Gradient boosting | 0,9953 | 0,5922 | −6,9 % | −5,8 % |
| "xG" con tiros a puerta | 1,0013 | 0,5975 | −12,9 % | −7,4 % |

CLV (closing line value) = cuánto mejor es tu cuota que la cuota justa de cierre de Pinnacle. Los profesionales lo usan porque es mucho más fiable que el beneficio: **un CLV negativo sostenido indica que no hay ventaja real**, aunque el ROI salga positivo por suerte. Para quitar el margen, Shin y potencia son algo más fiables que el método proporcional (`resultados/comparativa_margen.csv`).

## Montecarlo por mercados (analizar_equipo.py)

Para cada partido: toma el 1X2 del mejor modelo (ensamble + mercado; si no hay cuotas, el ensamble de fútbol), el total de goles de Dixon-Coles, lo ajusta por bajas (`bajas.py`, `data/bajas.csv`) y simula 200.000 marcadores. Devuelve, para 1X2, doble oportunidad, empate no apuesta, más/menos goles, ambos marcan, goles por equipo, portería a cero, hándicaps asiático y europeo, margen de victoria y rangos de goles: probabilidad, frecuencia en los últimos 20 partidos comparables, cuota de la casa (`data/cuotas_winamax.csv`), probabilidad implícita, cuota justa, EV y una justificación.

## Bajas y alineaciones (bajas.py)

Con `API_FOOTBALL_KEY` lee lesionados y sancionados de cada partido y, ≈40 min antes, las alineaciones oficiales; la importancia de cada jugador sale de sus minutos y goles+asistencias. Sin clave, se rellena `data/bajas.csv` a mano. El efecto (≈6 % menos goles por cada jugador clave ausente) **no está validado con backtest**: no hay histórico gratuito de bajas. Las cuotas ya descuentan las bajas conocidas.

`predecir.py` genera `resultados/proximos_partidos.csv`. Opciones: `--umbral 0.10` (ventaja mínima exigida), `--casa PS` (cuotas de Pinnacle en vez de Bet365), `--fuente oddsapi|apifootball|footballdata`, `--archivo mis_partidos.csv`.

## Fuentes de partidos y cuotas en directo

`predecir.py` elige la fuente sola, en este orden:

| Fuente | Variable de entorno | Plan gratis | Dónde sacar la clave |
|---|---|---|---|
| The Odds API (cuotas de muchas casas, incluida Bet365 y Pinnacle) | `ODDS_API_KEY` | 500 peticiones/mes (1 por liga y consulta) | https://the-odds-api.com → "Get API Key" |
| API-Football (calendario + cuotas 1X2) | `API_FOOTBALL_KEY` | 100 peticiones/día; el plan gratis puede no incluir la temporada actual | https://dashboard.api-football.com/register |
| football-data.co.uk `fixtures.csv` | ninguna | gratis, se actualiza 1-2 veces por semana | — |

Si una fuente falla o no devuelve cuotas, pasa a la siguiente. Para poner la clave:
- Windows (PowerShell): `$env:ODDS_API_KEY="tu_clave"`
- Mac/Linux: `export ODDS_API_KEY=tu_clave`

Los nombres de equipos de cada API se traducen automáticamente a los del histórico (p. ej. "Atlético Madrid" → "Ath Madrid"); si alguno no cuadra, el script lo avisa y puedes añadirlo en `ALIAS_EQUIPOS` dentro de `fuentes.py`.

## Hugging Face

`subir_huggingface.py` crea dos repos **privados** en tu cuenta (`sebasca/modelo-apuestas-futbol` con el modelo y el código, y `sebasca/modelo-apuestas-futbol-datos` con los CSV y el backtest). Necesita un token con permiso de escritura de https://huggingface.co/settings/tokens en la variable `HF_TOKEN`.

## Qué hace el modelo

**Variables (todas calculadas solo con información previa al partido):**
- Rating **Elo** de cada equipo (con ventaja de campo, peso por diferencia de goles y vuelta parcial a la media cada verano).
- **Forma** de los últimos 6 partidos: puntos, goles a favor/en contra, tiros a puerta a favor/en contra.
- En el modelo "mercado": la probabilidad implícita de la cuota media del mercado.

**Modelos comparados:** regresión logística multinomial y gradient boosting solo con fútbol, y logística con fútbol + mercado.

**Backtest walk-forward:** para predecir cada temporada (2018/19 → 2025/26) el modelo solo se entrena con las temporadas anteriores. Se apuesta 1 unidad a cada resultado con ventaja esperada mayor que el umbral (cuota ≤ 10).

## Resultados (8 temporadas, 5 ligas)

Calidad de las probabilidades (log loss, menor es mejor): casas de apuestas **0,9716** · modelo fútbol+mercado 0,9727 · logística solo fútbol 0,9905 · gradient boosting 0,9988. **Ningún modelo predice mejor que las propias cuotas.**

| Estrategia (cuotas Bet365) | Apuestas | Acierto | ROI | IC 95 % |
|---|---|---|---|---|
| Apostar a todo (referencia) | 41.849 | 33,9 % | **−6,4 %** | −7,8 / −5,0 |
| Solo fútbol, ventaja > 5 % | 11.001 | 27,0 % | **−9,5 %** | −12,4 / −6,2 |
| Fútbol + mercado, ventaja > 3 % | 5.453 | 28,5 % | **0,0 %** | −4,4 / +4,5 |
| Fútbol + mercado, ventaja > 5 % | 3.850 | 27,7 % | **+1,8 %** | −3,8 / +7,8 |
| Fútbol + mercado, ventaja > 10 % | 1.658 | 27,3 % | **+7,2 %** | −2,2 / +15,8 |

Tabla completa (también con las mejores cuotas del mercado) en `resultados/resumen.csv`; gráfico en `resultados/beneficio.png`.

## Lectura honesta

- El modelo **solo con datos de fútbol pierde dinero** (−9,5 %): las casas ya incorporan Elo, forma y tiros, y además cobran margen.
- El modelo **fútbol + mercado** sale en positivo (+2 % a +7 % con Bet365), pero **el intervalo de confianza incluye pérdidas** y solo gana en 4–5 de 8 temporadas. No es una ventaja demostrada estadísticamente.
- La mayor parte de las apuestas son **empates** (+4,6 % de ROI en ~2.570 apuestas); a los visitantes pierde (−12 %). Es un sesgo conocido del mercado que puede desaparecer.
- Probar varios umbrales y elegir el mejor infla el resultado (sesgo de selección).
- En la realidad las casas limitan cuentas ganadoras, y las cuotas cambian entre que salen y el partido.

Úsalo como herramienta de análisis, apuesta solo lo que puedas permitirte perder y valídalo primero con apuestas simuladas durante la temporada 2026/27.

## Córners, tarjetas y tiros a puerta (estadisticas.py)

Binomial negativa con ratings de cada equipo (lo que genera y lo que concede, con media exponencial y encogidos hacia la media de la liga). Backtest 2023/24-2026/27 en `resultados/backtest_estadisticas.csv`: mejora poco a la media de la liga, y cuando dice "más del 90 %" acierta en realidad un ~80 %. Con la penalización ×10 no sirve para apostar todavía. Además infravalora a los equipos extremos (p. ej. tiros a puerta del Barça). Los tiros a puerta por jugador necesitan datos por jugador (API-Football con clave, o Understat/FBref).

## Garantías de Winamax y seguimiento en vivo

- **Garantía 2 Goles** (winamax.es/garantia-2-goles): la apuesta "Resultado" prepartido se paga si el equipo llega a ir 2 goles arriba, aunque no gane. `montecarlo.ventajas` baraja el orden de los goles de cada simulación y `mercados(..., vmax)` añade el mercado `1X2 + Garantía 2 goles` (misma cuota que el 1X2). Liquidar con `puntos.py liquidar ... --ventaja L-V`.
- **Garantía Sustituto** (winamax.es/garantia-sustituto): en apuestas de jugador (goleador, tiros, tiros a puerta, tarjeta) cuenta lo que haga el sustituto. Pendiente de datos de jugadores.
- **En vivo**: `data/en_vivo.json` guarda marcador y máxima ventaja de cada partido con apuesta; se actualiza con avisos programados que leen el marcador de Winamax.
- Las claves privadas se leen de `~/.config/apuestas/env` (fuera del proyecto).

## Tarjetas y córners con árbitro y rivalidad (tarjetas_corners.py)

```bash
python tarjetas_corners.py backtest                      # ≈1,5 min, resultados en resultados/tarjetas_corners/
python tarjetas_corners.py predecir data/tarjetas/ejemplo_partidos.csv
```

Mercados: total de tarjetas, total de córners, tarjetas y córners de cada equipo, con las líneas de Winamax ("Más de 3,5 tarjetas", "Menos de 10,5 córners"…). Solo saca selecciones con **≥ 80 %** y cada una lleva su justificación con datos.

**Variables** (todas con partidos anteriores): media exponencial de tarjetas propias y provocadas, faltas y córners a favor y en contra de cada equipo; media de la liga; **árbitro** (tarjetas por partido frente a la media de la liga, encogido hacia la media según los partidos que lleve, y su historial con esos dos equipos); **rivalidad** (lista de derbis y clásicos de las 5 ligas y tarjetas/córners de los enfrentamientos directos frente a lo esperado); y del 1X2 del mercado, lo igualado del partido y el favorito. Regresión de Poisson + binomial negativa.

**Árbitros:** football-data solo trae el árbitro en la Premier. En el resto de ligas, al predecir se puede pasar a mano `Arbitro_media` (tarjetas por partido esta temporada) y `Arbitro_partidos`. Ranking de árbitros de la Premier en `resultados/tarjetas_corners/arbitros.csv`.

**Backtest walk-forward 2021/22 – 2026/27 (10.873 partidos):**
- Un árbitro con un 10 % más de tarjetas que la media sube las tarjetas esperadas ≈ 5 %. En la Premier, añadir el árbitro mejora el log loss de "Más de 2,5 tarjetas" de 0,5823 a 0,5785 (`efecto_arbitro_premier.csv`).
- Los derbis tienen 4,68 tarjetas de media frente a 4,22 del resto; solo con las medias de equipo se esperaban 4,33 y el modelo espera 4,76. En córners no cambian nada (`efecto_derbis.csv`).
- Un partido igualado tiene ≈ 30 % más tarjetas por cada punto de "igualdad"; el favorito saca más córners.
- **Calibración** (`calibracion.csv`): cuando el modelo dice 80–85 %, acierta un 81–84 %; cuando dice 85–90 %, un 85–89 %. Está bien calibrado.

**Lo que no se puede probar todavía:** football-data no trae cuotas de tarjetas ni de córners, así que no hay ROI contra la línea real. `cuota_minima` dice a qué cuota habría sido rentable cada tramo (≈ 1,20–1,23 para 80–85 %, ≈ 1,13–1,18 para 85–90 %). Si la casa cobra un margen del 6–8 % en estos mercados (estimación, sin verificar), una selección justa del 82 % se pagaría a ≈ 1,13–1,15, por debajo de esa cuota mínima. **Solo hay valor si la cuota de Winamax supera la `Cuota_mínima`**; hay que anotar las cuotas reales durante unas semanas antes de fiarse.

**Líneas de córners de Winamax.** Winamax casi siempre ofrece solo córners totales "Más/Menos de 7,5" y córners por equipo "Más de 2,5". En esos mercados `predecir` da siempre esa línea, con su probabilidad, su cuota mínima y si cumple el 80 % (`Cumple_80`). En el backtest (`lineas_winamax_corners.csv`):
- "Más de 7,5 córners" entra en el 72 % de los partidos. Solo en ~12 % de ellos el modelo da ≥ 80 %, y ahí acierta un 80,6 % (cuota mínima 1,24). Cuando dice 85–90 % se pasa: acierta un 82,6 %, por eso se usa el acierto histórico de cada línea y no la probabilidad bruta.
- "Menos de 7,5 córners" no llega nunca al 80 %: en ningún partido del backtest pasó del 60 %.
- "Más de 2,5 córners" de un equipo es lo que más pasa el filtro: local con 85–90 % acierta un 87 % (cuota mínima 1,15); visitante, un 86,5 % (1,16).

**Revisión (dic. 2026) y cambios:**
1. *Dispersión por liga.* Con una sola dispersión para las 5 ligas, LaLiga y la Bundesliga salían sobreconfiadas en tarjetas (LaLiga: decía 86,2 % y acertaba 84,8 %). Ahora cada liga tiene la suya.
2. *Media de la liga más rápida.* El sesgo por temporada llegaba a ±0,3 tarjetas (cambios de criterio arbitral, temporada sin público). La media de la liga ahora se adapta en ≈ 5 jornadas; el valor se eligió con 2018/19–2020/21, antes del periodo de test.
3. *Tiros de cada equipo como variable.* No mejora los córners; se deja porque no empeora.
4. *Cuota mínima segura.* `Cuota_mínima_segura` usa el límite inferior (95 %) del acierto histórico del tramo: es la cuota que hay que exigir para no apostar a ciegas.
Resultado: el log loss de tarjetas mejora (0,5509 → 0,5497; la media de la liga da 0,5724); el de córners queda igual.

**Ojo al apostar:**
- Una selección ≥ 80 % no es una buena apuesta si la cuota es menor que `Cuota_mínima`. El filtro del 80 % elige partidos seguros, no apuestas con valor.
- En una combinada, "Más de 7,5 córners" y "Más de 2,5 córners" del mismo partido están muy correlacionadas: la probabilidad conjunta no es el producto.
- football-data cuenta amarillas y rojas por separado. Si Winamax no cuenta la segunda amarilla como amarilla más roja, el modelo sobrestima ≈ 0,05 tarjetas por partido. Hay que confirmarlo en el reglamento de Winamax.

Aviso: football-data solo trae la temporada 2026/27 de LaLiga; en las otras ligas las medias de equipo son de 2025/26 y la justificación lo marca.
