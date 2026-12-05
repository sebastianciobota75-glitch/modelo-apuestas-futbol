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
python comparador_cuotas.py       # Winamax contra el consenso de 10 casas (necesita ODDS_API_KEY)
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

## Comparador de cuotas entre casas (comparador_cuotas.py)

Busca selecciones en las que **Winamax paga más que la cuota justa del mercado**. La cuota justa sale de Pinnacle sin margen (método de potencia); si Pinnacle no da ese mercado, de la mediana de las demás casas sin margen (mínimo 3). Cubre fútbol (Resultado, Número total de goles, Doble oportunidad y Ganador sin empate derivados del 1X2), NBA (Ganador, Hándicap y Total de puntos, prórroga incluida) y, con `--corners`, córners totales, córners de cada equipo y tarjetas cuando alguna casa los ofrece.

```bash
# 1) Clave gratis en https://the-odds-api.com ("Get API Key", 500 créditos/mes) y guardarla:
echo "ODDS_API_KEY=tu_clave" >> ~/.config/apuestas/env
# 2) Lanzar (13 créditos: 5 ligas × 2 mercados + NBA × 3 mercados)
python comparador_cuotas.py
python comparador_cuotas.py --ligas SP1 --sin-nba           # solo LaLiga: 2 créditos
python comparador_cuotas.py --ligas SP1 --sin-nba --corners # + córners y tarjetas (~2-3 créditos por partido)
python comparador_cuotas.py --cache data/comparador/ejemplo_odds_api.json   # ejemplo sin gastar créditos
```

Casas que pide (10 = 1 crédito por mercado): Pinnacle, Winamax FR, Winamax DE, Betfair Exchange, William Hill, Unibet, Betclic, Marathonbet, 1xBet y 888sport. **The Odds API no tiene Winamax España**: usa Winamax Francia, que casi siempre tiene las mismas cuotas, pero no siempre. Para comparar las cuotas reales de Winamax.es, apúntalas en `data/cuotas_winamax.csv` (o expórtalas con `copy(window.__exportarCSV())` desde `escaner_winamax.js`); tienen prioridad sobre las de Francia.

Salida: `resultados/comparador/comparador_<fecha>.csv`, una fila por selección con la cuota de Winamax, la cuota justa, la probabilidad, el valor esperado, la media y la mejor cuota de las otras casas, y una justificación en el lenguaje de Winamax. Avisos:
- **POSIBLE ERROR DE CUOTA**: EV ≥ 10 %. Antes de nada, comprobar que la línea y el mercado son los mismos; si es un error real, Winamax puede anular la apuesta.
- **VALOR**: EV ≥ 2 %. `cumple_80` marca las que además tienen probabilidad justa ≥ 80 % (regla de sebas).

### Backtest (backtest_comparador.py)

Winamax no está en el histórico de football-data, así que se mide con Bet365 (casa minorista parecida) y con la mejor cuota del mercado, contra Pinnacle sin margen, en 18.077 partidos (2016/17 a 2025/26; Resultado, Más/Menos de 2,5 y Hándicap asiático; cuotas de cierre; se descartan EV > 25 %, que casi siempre son datos erróneos). `resultados/comparador/backtest_comparador.csv`:

| Qué se apuesta | Apuestas | Acierto | ROI | IC 95 % |
|---|---|---|---|---|
| Bet365 por encima de la justa de Pinnacle (EV > 0) | 1.611 | 38,1 % | −8,3 % | −14,9 / −1,6 |
| Bet365, EV > 5 % | 169 | 24,7 % | −18,2 % | −43,1 / +6,6 |
| Mejor cuota del mercado, EV > 2 % | 14.524 | 40,6 % | +1,7 % | −0,8 / +4,2 |
| Mejor cuota del mercado, EV > 5 % | 4.593 | 35,7 % | +5,3 % | +0,1 / +10,6 |
| Mejor cuota, EV > 2 % y probabilidad ≥ 80 % | 198 | 81,3 % | −0,3 % | −7,0 / +6,4 |

Lectura honesta:
- Que **una sola casa** pague por encima de Pinnacle pasa poco (≈2 % de las selecciones) y no ha dado dinero: cuando Bet365 paga más, suele ser porque Pinnacle todavía no se había movido y acierta menos de lo que dice su cuota. Una alerta de Winamax sola es una pista, no una apuesta segura.
- Lo único con ventaja medible es **apostar siempre a la mejor cuota cuando supera la justa en más de un 5 %**: +5,3 %, justo por encima de cero. Exige cuentas en varias casas, y las casas limitan a quien lo hace.
- Con la regla del 80 % casi nunca hay valor: los favoritos claros vienen con poco margen de error en todas las casas (32 casos con EV > 5 % en 10 temporadas).
- Córners, tarjetas y NBA no tienen histórico gratuito con cuotas de varias casas, así que no hay backtest: los avisos de esos mercados no están validados.

### Casas de España (por defecto) y todas las casas (`--casas todas`)

Por defecto (`--casas espana`) solo avisa de casas con licencia de la DGOJ, usando el feed más parecido de la API: Winamax (FR/DE), Betfair Exchange y Sportsbook, William Hill, 888sport, Betway, Marathonbet, Codere (IT) y LeoVegas (UK). El resto de casas solo sirve para calcular la cuota justa. Ojo: la API no trae las versiones .es, y el Exchange de Betfair.es es un mercado aparte, así que la cuota real en España puede ser otra.


`python3 comparador_cuotas.py --casas todas --regiones eu,uk` avisa cuando **cualquier casa** paga por encima de la cuota justa e indica cuál. En este modo la cuota justa de cada casa se calcula sin esa casa ni las de su grupo (p. ej. sin las dos Betfair Exchange). En los exchanges se descuenta la comisión (Betfair 5 %, Matchbook y Smarkets 2 %) y el EV usa la cuota neta. También admite una lista: `--casas betfair_ex_eu,betfair_sb_uk,williamhill`.

Cobertura real de The Odds API: región `eu` (Pinnacle, Betfair Exchange, Winamax FR/DE, 1xBet, 888sport, William Hill, Unibet, Betclic, Marathonbet, Matchbook, Betsson, Tipico, Codere IT…) y `uk` (Betfair Exchange y Sportsbook, Paddy Power, Sky Bet, Ladbrokes, Coral, Betfred, Betway, BetVictor, Smarkets, Unibet UK…). **Bet365 no está disponible**: la API solo la ofrece en Australia, en planes de pago y para AFL/NRL. Cada región cuesta 1 crédito por mercado.

## Córners, tarjetas y tiros a puerta (estadisticas.py)

Binomial negativa con ratings de cada equipo (lo que genera y lo que concede, con media exponencial y encogidos hacia la media de la liga). Backtest 2023/24-2026/27 en `resultados/backtest_estadisticas.csv`: mejora poco a la media de la liga, y cuando dice "más del 90 %" acierta en realidad un ~80 %. Con la penalización ×10 no sirve para apostar todavía. Además infravalora a los equipos extremos (p. ej. tiros a puerta del Barça). Los tiros a puerta por jugador necesitan datos por jugador (API-Football con clave, o Understat/FBref).

## Garantías de Winamax y seguimiento en vivo

- **Garantía 2 Goles** (winamax.es/garantia-2-goles): la apuesta "Resultado" prepartido se paga si el equipo llega a ir 2 goles arriba, aunque no gane. `montecarlo.ventajas` baraja el orden de los goles de cada simulación y `mercados(..., vmax)` añade el mercado `1X2 + Garantía 2 goles` (misma cuota que el 1X2). Liquidar con `puntos.py liquidar ... --ventaja L-V`.
- **Garantía Sustituto** (winamax.es/garantia-sustituto): en apuestas de jugador (goleador, tiros, tiros a puerta, tarjeta) cuenta lo que haga el sustituto. Pendiente de datos de jugadores.
- **En vivo**: `data/en_vivo.json` guarda marcador y máxima ventaja de cada partido con apuesta; se actualiza con avisos programados que leen el marcador de Winamax.
- Las claves privadas se leen de `~/.config/apuestas/env` (fuera del proyecto).
