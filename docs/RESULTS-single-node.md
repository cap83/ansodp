# Single-node: DuckDB против нашего плана

Дата: 2026-12-15. Исполнение настоящее, один виртуальный узел (`n0`), локальный
DuckDB.

## Контроль над потоками DuckDB

DuckDB по умолчанию запускается с 12 потоками. Теперь `Executor` принимает
`duckdb_threads`; для каждого thread-local соединения выполняется
`SET threads = N`. Для контролируемых экспериментов используем `N=1` и
параллелим только задачи нашего плана.

## Бенчмарк 500k × 200k

`facts` — 500 000 строк с 90% горячим ключом, `dim` — 200 000 строк; запрос:

```sql
SELECT count(*) AS n FROM facts f JOIN dim d ON f.k = d.k
```

Повторов 3, медиана; значения результата совпали.

| Вариант | Потоки | Медиана, мс |
|---|---:|---:|
| прямой DuckDB | 1 | 13.41 |
| прямой DuckDB | 12 | 12.02 |
| наш Executor + planner | 1 | 164.32 |

Первый прогон плана был 263.5 мс (прогрев/кэш), дальше 144–164 мс. Наш план
делает 3 задачи (join, gather, aggregate) и материализует промежуточные
parquet-файлы; прямой DuckDB выполняет запрос одним планом. Это ожидаемая цена
контролируемой пошаговой модели; для production нужен pipeline/mini-batch режим
или минимизация materialization points.

## Single-node C2

Собраны трассы одного узла: 24 сценария (facts 20k/100k/300k, dim 5k/50k,
hot 0.3/0.9, DuckDB threads 1/2), 48 прогонов, 144 задачи. В признаки добавлены
`threads` и `workers`, `nodes=1`; сетевые признаки не используются.

- holdout (6 сценариев): q-error median **1.14**, p90 **1.37**, p99 **1.50**;
- baseline: median 2.34, p90 3.08;
- модель 155 347 байт, reload diff 0, инференс медиана 71.9 мкс, бюджет OK;
- kinds в датасете: 3 (join/gather/aggregate).

Данные маленькие (144 задачи), поэтому это стартовая модель, а не финальное
качество. Задача выбора стратегии здесь тривиальна (все записи — `single`);
следующие итерации должны добавить block-level варианты и память/размер блока.

## Sidecar-статистики

`ansodp.stats_catalog` измеряет и хранит вне parquet (JSONL) для каждого
`(subset, column)`:

- rows, null_count, ndv;
- top-k значения;
- min/max;
- sample_fraction.

`attach_to_executor` подставляет эти `ColumnStats` в subset'ы; планировщик
использует top-k для детекта перекоса без обязательного `measure_stats`.
Тест показывает, что с предзагруженной статистикой salt срабатывает при
`measure_skew=False`. Bloom/HLL и использование min/max/histogram для
pruning — следующий шаг.

## Воспроизведение

```bash
cd C:\code\ansodp
python -m ansodp.single_node --work data/single_node_500k \
  --facts-rows 500000 --dim-rows 200000 --repeats 3

python -m ansodp.single_node_dataset \
  --out data/single_node_tasks.jsonl --work data/single_node_dataset

python -m ansodp.train_cost \
  --data data/single_node_tasks.jsonl --out data/single_node_cost.txt
```
