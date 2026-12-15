# Большие синтетические данные и стоимость sidecar-статистики

Дата: 2026-12-15. Данные синтетические, без персональной информации.

## Зачем

На маленьких датасетах fixed overhead и построение Bloom/HLL могут занимать
больше времени, чем сам запрос. Для будущего обучения нужны наборы, где
масштаб, число блоков и распределение ключей ближе к рабочим нагрузкам.

Генератор: [ansodp/large_data.py](C:/code/ansodp/ansodp/large_data.py).

- `facts` пишется в `blocks` parquet-файлов (блоки), `dim` — одним файлом;
- ключ `k` имеет горячее значение в `hot_fraction` строк, остальные —
  `range % dim_rows`;
- есть служебные колонки `i` (уникальная) и `v` (7 значений), чтобы видеть
  разницу между high-NDV и low-NDV статистикой;
- датасет можно генерировать в любом размере, каталог `data/` не хранится в git.

## Замер стоимости статистики

`benchmark_stats` измеряет base-статистику (rows/null/NDV/min/max/top-k) и
отдельный проход с Bloom/HLL. Время — сумма по блокам и колонкам; второй проход
повторяет base-SQL, поэтому `extra_ms = sketch_ms - base_ms` — ориентир
дополнительной стоимости, а не идеальный изолированный замер.

| facts × dim | blocks | sketch limit | base, мс | с Bloom/HLL, мс | extra, мс | sketch records | stats.jsonl |
|---|---:|---:|---:|---:|---:|---:|---:|
| 500k × 50k | 8 | 100k | 115.3 | 3 599.7 | 3 484.4 | 24 | 1.06 MB |
| 5M × 500k | 8 | 100k | 262.1 | 328.7 | 66.6 | 15 | 90 KB |
| 5M × 500k | 8 | 1M | 230.3 | 32 086.8 | 31 856.5 | 24 | 9.31 MB |

После разделения режимов на том же 5M-наборе (limit 1M, колонки `i/k/v`):

| режим | base, мс | sketch, мс | extra, мс | records | stats.jsonl |
|---|---:|---:|---:|---:|---:|
| HLL full | 254.5 | 12 069.2 | 11 814.7 | 24 HLL | 137 KB |
| HLL sample 10% | 239.0 | 1 771.5 | 1 532.5 | 24 HLL | 138 KB |
| Bloom full | 233.5 | 23 624.9 | 23 391.4 | 24 Bloom | 9.18 MB |

На 50M × 5M, 64 блока (локально `data/large_50m_64b`, ~230 MB):

| режим | base, мс | sketch, мс | extra, мс | records | stats.jsonl |
|---|---:|---:|---:|---:|---:|
| base, sketch limit 100k | 2 024.9 | — | — | — | 56.6 KB |
| HLL sample 10%, limit 100k | 1 995.0 | 17 890.5 | 15 895.5 | 192 HLL | 1.11 MB |

Текущий Executor + planner на 50M (64 блока, 1 поток DuckDB): direct DuckDB
~2 239 мс, наш план ~16 377 мс, 3 задачи, значения совпали; overhead ~7.3×.
Полный Bloom/HLL на 50M не запускался — по масштабированию это уже сотни
секунд и десятки мегабайт sidecar.

Наборы 500k и 5M (sketch limit 100k) — в `data/large_500k_8b` и
`data/large_5m_8b`; вариант с полным high-NDV Bloom/HLL — в
`data/large_5m_8b_fullsketch`. Эти данные локальные и в репозиторий не входят.

## Выводы

- На 500k строк Bloom/HLL для всех колонок/блоков стоят ~3.5 с против ~0.1 с
  base-статистики. На таких данных overhead действительно доминирует.
- На 5M со штатным лимитом NDV=100k Bloom/HLL почти ничего не стоят, но
  high-NDV ключи (`i`, `k`) вообще не получают sketch'и. Это плохо для
  pruning join-ключей.
- Если поднять лимит до 1M, на 5M полный сбор Bloom/HLL занимает ~32 с и даёт
  ~9.3 MB sidecar. Значит, «просто включить with_sketches для всего» не
  масштабируется.
- Bloom для pruning обязан покрывать все ключи блока (сэмплирование даёт
  false negatives и ломает корректность). HLL можно считать по сэмплу как
  оценку NDV. Собирать это надо в фоне, по выбранным колонкам и блокам, а не в
  query path.
- Режимы HLL и Bloom теперь разделены (`with_hll`, `with_bloom`), HLL умеет
  сэмплирование (`hll_sample_fraction`); на 5M HLL по 10% сэмплу ~1.8 с против
  ~12 с полного HLL и ~24 с Bloom. Сэмплированный HLL помечается и не
  используется для корректностных решений вроде skew-fallback.
- Следующий шаг: фоновый сбор с бюджетом/приоритетом по выбранным колонкам и
  блокам, затем сбор трасс на больших блоках. Текущий executor уже умеет
  работать с тем, что есть: статистика опциональна, а Bloom-pruning
  применяется только при корректных полных фильтрах.

## Манифест, фоновые задачи и большой planner

`large_data` умеет писать снимки facts/dim (`--manifest-dir`), а
`stats_jobs` — запускать задачи сбора статистики из снимка с приоритетом и
бюджетом:

```bash
python -m ansodp.large_data --work data/large_5m_8b \
  --facts-rows 5000000 --dim-rows 500000 --blocks 8 \
  --hot-fraction 0.9 --sketch-limit 100000 \
  --manifest-dir data/large_5m_8b/manifest

python -m ansodp.stats_jobs \
  --manifest-root data/large_5m_8b/manifest --table facts \
  --columns k,i,v --priority-columns k --mode hll --hll-sample 0.1 \
  --budget-s 1 --out data/large_5m_8b/budget_stats.jsonl
```

Проверка на 5M-наборе:

- 24 jobs (8 блоков × 3 колонки), приоритет `k`;
- при бюджете 1 с выполнено 11 jobs, пропущено 13, `stop_reason=max_seconds`;
- при бюджете 5 с выполнены все 24 jobs; записи привязаны к `snapshot_id`;
- текущий `Executor` + planner на 5M (8 блоков, 1 поток DuckDB): direct
  DuckDB — ~285 мс, наш план — ~2 344 мс, 3 задачи, результат совпал;
  это ~8× overhead пошаговой материализации.
- на 50M (64 блока) — direct ~2 239 мс, наш план ~16 377 мс, overhead ~7.3×;
  результат также совпал.

Манифест и задачи статистики — фундамент для фонового data-management
контура (ADR-022); сам layout-менеджер и вторая модель пока не реализованы.

## Воспроизведение

```bash
cd C:\code\ansodp
python -m ansodp.large_data --work data/large_5m_8b \
  --facts-rows 5000000 --dim-rows 500000 --blocks 8 \
  --hot-fraction 0.9 --sketch-limit 100000

python -m ansodp.large_data --work data/large_5m_8b_fullsketch \
  --facts-rows 5000000 --dim-rows 500000 --blocks 8 \
  --hot-fraction 0.9 --sketch-limit 1000000

# 50M × 5M, 64 блока, с манифестом
python -m ansodp.large_data --work data/large_50m_64b \
  --facts-rows 50000000 --dim-rows 5000000 --blocks 64 \
  --hot-fraction 0.9 --generate-only \
  --manifest-dir data/large_50m_64b/manifest
```

Снимки, бюджетный сбор и planner-benchmark:

```bash
python -m ansodp.large_data --work data/large_5m_8b \
  --facts-rows 5000000 --dim-rows 500000 --blocks 8 \
  --hot-fraction 0.9 --manifest-dir data/large_5m_8b/manifest \
  --planner-benchmark

python -m ansodp.stats_jobs \
  --manifest-root data/large_5m_8b/manifest --table facts \
  --columns k,i,v --priority-columns k --mode hll --hll-sample 0.1 \
  --budget-s 1 --out data/large_5m_8b/budget_stats.jsonl
```
