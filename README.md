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

## Goles esperados (xG) e historial de cuotas (experimentos_xg.py, historial_cuotas.py)

```bash
python descargar_xg.py           # xG de Understat, 5 ligas desde 2018/19 (data/xg/understat_partidos.csv)
python experimentos_xg.py        # backtest con y sin xG (≈4 min) -> resultados/xg/
python historial_cuotas.py capturar --ligas SP1 E0   # foto de cuotas (4 créditos de The Odds API)
python historial_cuotas.py cierres                   # cuota de cierre y CLV de las selecciones del registro
python historial_cuotas.py informe                   # dónde paga Winamax más (o menos) que lo justo
```

`xg.py` añade, para cada equipo y antes de cada partido, medias exponenciales de xG a favor y en contra, xG sin penaltis, pases al área ("deep"), presión (PPDA) y "suerte" (goles − xG). Si el CSV de football-data trae `HxG`/`AxG` (como `SP1_2627.csv`), también los usa.

**Resultado del backtest** (12.598 partidos, 2019/20 a 2025/26, entrenando solo con temporadas anteriores; log loss, menos es mejor):

| Mercado | Sin xG | Con xG | Cuotas de las casas | ¿Mejora el xG? |
|---|---|---|---|---|
| 1X2 sin cuotas | 0,9911 | **0,9879** | 0,9725 | Sí (IC 95 % −0,0055 / −0,0007), pero sigue lejos de las casas |
| 1X2 con cuotas | 0,9736 | 0,9769 | **0,9725** | No: con cuotas, el xG añade ruido (las casas ya lo usan) |
| Más/menos 2,5 (Poisson) | 0,6801 | **0,6767** | 0,6708 | Sí frente al Poisson, no frente a la cuota |

Para el Montecarlo de mercados (`analizar_equipo.py`) lo que más importa es el total de goles. Comparado en marcador exacto, más/menos 2,5, ambos marcan y "gana por 2 o más" (`resultados/xg/motor_mercados.csv`), el mejor total sale de **las cuotas de Más/Menos**, después del Poisson con xG y por último del Dixon-Coles que se usaba. `goles_xg.py` aplica ese orden: si `data/cuotas_winamax.csv` trae "Goles totales", el total sale de ahí; si no, del Poisson con xG; si tampoco, Dixon-Coles. El resumen dice qué fuente usó (`Fuente_total_goles`).

**Alineaciones**: no hay histórico gratis de onces confirmados para validar su efecto con backtest; `bajas.py` sigue leyéndolos en directo con `API_FOOTBALL_KEY`.

**Historial de cuotas**: `historial_cuotas.py` guarda cada foto en `data/historial_cuotas.db` (no se sube al repo). La última foto antes del inicio hace de cuota de cierre: rellena `cuota_cierre` y `prob_mercado` (Pinnacle sin margen) en la tabla `selecciones` de `data/apuestas.db` para selecciones de Resultado y Total de goles. Hándicaps, "gana por N goles", combinadas y crear apuesta no vienen en la API y hay que apuntarlas a mano. En la primera foto (5/12/2026, 16 partidos) Winamax FR/DE pagaba de media un 10-12 % menos que la cuota justa de Pinnacle en el 1X2, y en ningún caso más.

## Stake: escala 10-50, Kelly, Martingala y D'Alembert (stakes.py, mejor_apuesta.py)

```bash
python mejor_apuesta.py resultados/analisis_barcelona_mercados.csv   # mejor selección de cada partido
python stakes.py ordenar selecciones.csv                              # stake 10-50, de mayor a menor
python stakes.py stake --banca 106.88 --cuota 1.76 --prob 53.2 --racha GPP
python stakes.py simular                                              # comparación de métodos (resultados/stakes/)
```

- **Stake 10-50** es la valoración de la apuesta, no los puntos: 10 = poco segura, 50 = muy segura. Sale de la probabilidad del modelo (55 % o menos → 10, 90 % o más → 50, de 5 en 5). Todo se lista de mayor a menor stake.
- **Mejor selección por partido**: `mejor_apuesta.py` mira todos los mercados del Montecarlo y elige la que más hace crecer la banca con ¼ de Kelly (premia a la vez acierto y cuota). Da también la más segura con cuota mínima 1,15 y avisa si ninguna tiene valor.
- **Kelly** (¼): apuesta según la ventaja; si el modelo no ve valor, dice 0. **Martingala** dobla tras cada fallo; **D'Alembert** sube una unidad tras fallo y baja una tras acierto. Todos con el tope del 20 % de la banca.

Simulación (`resultados/stakes/simulacion_stakes.csv`, 5.000 series de 300 apuestas a cuota 1,40-2,00 del backtest, banca 106,88):

| Método | Apostando a todo (EV −3,6 %): banca mediana | Prob. de perder la mitad | Solo con valor: banca mediana | Prob. de perder la mitad |
|---|---|---|---|---|
| Plano (2 %) | 85 | 23 % | 110 | 6 % |
| ¼ Kelly | 110 | 0 % | 116 | 1 % |
| Martingala | 45 | 69 % | 112 | 48 % |
| D'Alembert | 14 | 77 % | 125 | 53 % |

Martingala y D'Alembert no cambian el valor de las apuestas: solo concentran el riesgo. Con apuestas sin valor hunden la banca; con valor, la mediana sube algo pero la mitad de las veces se pierde media banca por el camino. ¼ Kelly es el único que protege la banca, porque deja de apostar cuando no hay ventaja.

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
