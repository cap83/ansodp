# Pipeline и блочный executor

Дата: 2026-12-16.

## Что сделано

Добавлен opt-in режим `SqlPlanner(..., pipeline=True)` для полностью
колокейтед-запросов (все используемые таблицы доступны на одной ноде).
Обычный пошаговый режим не изменился.

Два пути исполнения:

1. **Fused pipeline** — исходный SQL выполняется одним DuckDB-запросом над
   temp view'ами таблиц; промежуточные parquet между шагами не пишутся.
2. **Block aggregate pipeline** — для глобальной агрегации (`count/sum/min/max`,
   без `GROUP BY`, `HAVING`, `ORDER BY`, `LIMIT`, `DISTINCT`) и при
   `max_workers > 1` большая таблица режется на файлы-блоки. Каждый блок
   выполняется отдельной задачей в нашем пуле с `threads=1` у DuckDB, затем
   частичные агрегаты объединяются одной финальной задачей.

Если запрос не подходит под условия или таблицы не колокейтед, планировщик
возвращается к обычному пошаговому плану. Задачи pipeline пишутся в трассу с
`kind=pipeline` и `details.mode = fused | block | combine`.

Условия корректности block-пути:

- глобальная агрегация без группировки;
- только воспроизводимые агрегаты `count`, `sum`, `min`, `max`;
- `DISTINCT` внутри агрегата (`count(DISTINCT x)`) не поддерживается block-путём
  и уходит в fused-исполнение;
- выбранная block-таблица сканируется по одному файлу на задачу, остальные
  таблицы читаются целиком;
- таблица в запросе не self-join (иначе используется fused-путь).

## Замеры

5M × 500k, 8 блоков, 1 поток DuckDB на задачу; медиана не измерялась
(один прогон на вариант):

| вариант | время, мс |
|---|---:|
| обычный planner (join → gather → aggregate) | 2 344 |
| direct DuckDB, 1 поток | 285 |
| pipeline fused, workers=1 | 355 |
| pipeline blocks, workers=2 | 133 |
| pipeline blocks, workers=4 | 101 |
| pipeline blocks, workers=8 | 122 |

50M × 5M, 64 блока:

| вариант | время, мс |
|---|---:|
| обычный planner | 16 377 |
| direct DuckDB, 1 поток | 2 239 |
| pipeline fused, workers=1 | 2 537 |
| pipeline blocks, workers=4 | 1 632 |
| pipeline blocks, workers=8 | 1 212 |

Значения результата совпали с direct-запросом на обоих наборах.

## Наблюдения

- Block-путь убирает пошаговую материализацию и даёт нашему пулу управлять
  параллелизмом: на 5M это ускорение с 2.3 с до ~0.1 с, на 50M — с 16.4 с до
  ~1.2 с.
- Обратная сторона: каждая block-задача заново читает не-block таблицы
  (например, dim). При большом broadcast-side выигрыш меньше; fused-путь
  остаётся безопасным fallback'ом.
- Pipeline пока не использует C2 cost-модель и не поддерживает multi-node
  исполнение; это отдельные следующие шаги.

## Воспроизведение

```bash
cd C:\code\ansodp

# 5M, 8 блоков, обычный и pipeline-режим
python -m ansodp.single_node --work data/single_pipeline \
  --facts-rows 5000000 --dim-rows 500000 --facts-parts 8 \
  --repeats 1 --pipeline-workers 4

# 50M, 64 блока через large_data
python -m ansodp.large_data --work data/large_50m_64b \
  --facts-rows 50000000 --dim-rows 5000000 --blocks 64 \
  --generate-only --sketch-mode none --pipeline-workers 8
```

Тесты: [tests/test_pipeline.py](C:/code/ansodp/tests/test_pipeline.py).
