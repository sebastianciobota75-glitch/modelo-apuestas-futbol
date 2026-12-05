# Modelo NBA (ganador, hándicap y total de puntos)

Misma filosofía que el modelo de fútbol: variables calculadas solo con partidos anteriores,
entrenamiento temporada a temporada (walk-forward) y comparación honesta con el mercado.

## Cómo usarlo

```bash
python nba/descargar_nba.py            # 2007/08-ene 2026 + temporada 2026/27 (Hugging Face) + últimos días (ESPN)
python nba/entrenar_y_backtest_nba.py  # backtest + guarda resultados/nba/modelo_nba.joblib (≈30 s)
python nba/predecir_nba.py --archivo nba/ejemplo_partidos_nba.csv   # o con ODDS_API_KEY
```

`predecir_nba.py` escribe las selecciones como Winamax: *Gana Boston Celtics*,
*Boston Celtics gana por más de 13,5 puntos*, *Boston Celtics no gana por más de 13,5 puntos*,
*Más de 224,5 puntos en el partido*. Opciones: `--prob-min 0.84`, `--banca 112`, `--beneficio 5`, `--umbral 0.02`.

## Datos

- Resultados, moneyline, hándicap y línea de total de cada partido desde 2007/08: base pública
  `OddsData.sqlite` del proyecto github.com/kyleskom/NBA-Machine-Learning-Sports-Betting (recogida de SportsbookReview).
  Es **una sola casa americana**, no la mejor cuota ni Winamax. Margen medio de la moneyline: 3,9 %.
  Esa base no trae el precio del hándicap ni del total: se supone 1,91 (-110).
- Hasta 2021/22 el hándicap venía sin signo; se reconstruye con la moneyline.
- Temporada 2026/27: dataset público de Hugging Face `minmaxxxer/nba-odds-2026-27` (resultado, cuotas de cierre de
  consenso sin margen, hándicap y total de cierre; se actualiza cada lunes). Hay una copia en `data/nba/nba_2026_27_odds.csv`.
- Lo que falte después (los días desde el último lunes): solo resultado, de la API pública de ESPN.
- Hueco conocido: de enero a junio de 2026 no hay datos; el Elo lo nota poco porque se regresa a la media cada verano.

## Resultados del backtest (2010/11 a 2026/27, 19.947 partidos fuera de muestra)

| Probabilidad de ganador | Log loss | Brier | Acierto |
|---|---|---|---|
| **Mercado sin margen** (proporcional) | **0,5938** | **0,2042** | 68,0 % |
| Modelo logístico + mercado | 0,5956 | 0,2050 | 68,0 % |
| Modelo logístico (solo baloncesto) | 0,6136 | 0,2128 | 66,0 % |
| Gradient boosting | 0,6169 | 0,2140 | 65,8 % |
| Elo | 0,6212 | 0,2160 | 65,4 % |

**El modelo no supera al mercado.** Con las cuotas de cierre ya incorporadas, el modelo empeora un poco la
probabilidad del mercado en vez de mejorarla. Apostando cuando el modelo ve ventaja, el ROI es negativo
(−2,4 % a −5 %) en todos los umbrales; apostar siempre al favorito pierde un −4,3 %.

Hándicap y total: el modelo parte de la línea del mercado y solo predice cuánto se desvía (muy regularizado).
Falla lo mismo que la línea (9,85 frente a 9,84 puntos en hándicap; 14,18 frente a 14,17 en total) y sus
probabilidades se quedan entre 46 % y 54 %: no encuentra ventaja, y con cuotas de 1,88-1,90 ninguna sale rentable.

### Sesgo "Más de X puntos en todos los partidos" (corregido el 5-dic-2026)

Pedía "Más de" en los 9 partidos al 54-59 %. Había tres causas:
1. Faltaba la temporada 2026/27: la forma de cada equipo venía de enero de 2026 (≈233 puntos por partido) y las
   líneas de este año son más bajas. Ahora se cargan los 296 partidos jugados hasta el 29-nov.
2. El modelo de totales usaba puntos absolutos, y la NBA ha pasado de ~200 a ~230 puntos por partido desde 2010.
   Ahora los puntos van relativos a la media reciente de la liga y se predice (puntos − línea), centrado en la mediana.
3. Al faltar los últimos días de resultados, parecía que todos los equipos llevaban una semana descansando, y el
   descanso empuja los puntos al alza (+2 puntos). Ahora, si faltan días, el descanso se trata como desconocido.

En el backtest la probabilidad media de "Más de" es 49,4 % y salen 49,8 %: ya no hay sesgo. En los 9 partidos de
este fin de semana el modelo da entre 48,6 % y 50,5 % (5 "Más de" y 4 "Menos de").

### Reglas de 80 % / 84 %

Los favoritos de 84 % o más aciertan de verdad (88 %), pero pagan de media 1,09-1,10 y pierden un −4 % a la larga:
el margen de la casa se come todo. Filtrando además por "ventaja > 0" quedan 59 apuestas en 16 años, a ROI ≈ 0.

Además, las reglas chocan entre sí: con cuota 1,10, ganar 5 € exige apostar 50 €, pero el límite del 10 %
con 100 € deja apostar 10 € (que ganan 1 €). Para ganar 5 € apostando 10 € hace falta cuota ≥ 1,50, es decir
una selección de ≈ 65 %, no de 84 %.

Simulación de banca (100 € → 200 €, empezando cada mes desde 2010): **ninguna simulación llega a 200 €**;
sin exigir ventaja, el 77 % se arruina (<20 €); exigiendo ventaja casi nunca se apuesta y la banca se queda en ≈100 €.

Archivos: `resultados/nba/resumen_nba.csv`, `lineas_nba.csv`, `reglas_80_nba.csv`, `calibracion_nba.csv`,
`banca_nba.csv`, `beneficio_nba.png`.
