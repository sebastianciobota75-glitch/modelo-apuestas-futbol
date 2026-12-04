# Modelo NBA (ganador, hándicap y total de puntos)

Misma filosofía que el modelo de fútbol: variables calculadas solo con partidos anteriores,
entrenamiento temporada a temporada (walk-forward) y comparación honesta con el mercado.

## Cómo usarlo

```bash
python nba/descargar_nba.py            # 23.600 partidos 2007/08-hoy (cuotas hasta ene-2026, después resultados de ESPN)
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
- Partidos posteriores a enero de 2026: solo resultado, de la API pública de ESPN.

## Resultados del backtest (2010/11 a 2025/26, 19.651 partidos fuera de muestra)

| Probabilidad de ganador | Log loss | Brier | Acierto |
|---|---|---|---|
| **Mercado sin margen** (proporcional) | **0,5939** | **0,2043** | 68,0 % |
| Modelo logístico + mercado | 0,5957 | 0,2050 | 68,0 % |
| Modelo logístico (solo baloncesto) | 0,6136 | 0,2128 | 66,0 % |
| Gradient boosting | 0,6169 | 0,2140 | 65,8 % |
| Elo | 0,6212 | 0,2160 | 65,4 % |

**El modelo no supera al mercado.** Con las cuotas de cierre ya incorporadas, el modelo empeora un poco la
probabilidad del mercado en vez de mejorarla. Apostando cuando el modelo ve ventaja, el ROI es negativo
(−2,4 % a −5 %) en todos los umbrales; apostar siempre al favorito pierde un −4,3 %.

En hándicap el modelo falla de media 9,84 puntos y la línea del mercado 9,83; en total, 14,19 frente a 14,16.
La única pista es el total de puntos con 3+ puntos de diferencia frente a la línea (+4,8 %, 755 apuestas,
IC95 −1,8 % / +11,4 %, 10 de 16 temporadas en positivo): no es significativo y depende de la cuota supuesta de 1,91.

### Reglas de 80 % / 84 %

Los favoritos de 84 % o más aciertan de verdad (88 %), pero pagan de media 1,09-1,10 y pierden un −4 % a la larga:
el margen de la casa se come todo. Filtrando además por "ventaja > 0" quedan 59 apuestas en 16 años, a ROI ≈ 0.

Además, las reglas chocan entre sí: con cuota 1,10, ganar 5 € exige apostar 50 €, pero el límite del 10 %
con 100 € deja apostar 10 € (que ganan 1 €). Para ganar 5 € apostando 10 € hace falta cuota ≥ 1,50, es decir
una selección de ≈ 65 %, no de 84 %.

Simulación de banca (100 € → 200 €, empezando cada mes desde 2010): **ninguna de las 183 simulaciones llega a 200 €**;
sin exigir ventaja, el 81 % se arruina (<20 €); exigiendo ventaja casi nunca se apuesta y la banca se queda en ≈100 €.

Archivos: `resultados/nba/resumen_nba.csv`, `lineas_nba.csv`, `reglas_80_nba.csv`, `calibracion_nba.csv`,
`banca_nba.csv`, `beneficio_nba.png`.
