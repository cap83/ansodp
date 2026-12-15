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

Собраны трассы одного узла: 96 сценариев (facts 20k/100k/300k, dim 5k/50k,
hot 0.3/0.9, DuckDB threads 1/2, memory 256/1024 MB, facts blocks 1/4),
192 прогона, 576 задач. В признаки добавлены `threads`, `workers`,
`memory_mb` и `blocks`; `nodes=1`; сетевые признаки не используются.

- holdout (24 сценария): q-error median **1.11**, p90 **1.32**, p99 **1.59**;
- baseline: median 2.48, p90 4.20;
- модель 444 925 байт, reload diff 0, инференс медиана 79.5 мкс, бюджет OK;
- kinds в датасете: 3 (join/gather/aggregate).

Данные небольшие (576 задач), поэтому это стартовая модель, а не финальное
качество. Задача выбора стратегии здесь тривиальна (все записи — `single`);
блочный executor (параллельное выполнение блоков) — следующая итерация.

## Sidecar-статистики

`ansodp.stats_catalog` измеряет и хранит вне parquet (JSONL) для каждого
`(subset, column)`:

- rows, null_count, ndv;
- top-k значения;
- min/max;
- sample_fraction;
- опционально `bloom` и `hll` (base64-сериализованные `BloomFilter` и
  `HyperLogLog` из `ansodp.sketches`).

Bloom/HLL строятся по DISTINCT-значениям (полный скан, при `with_sketches=True`);
sketch'и переносятся в `ColumnStats.bloom/hll`. `attach_to_executor` подставляет
статистику в subset'ы; планировщик использует top-k для детекта перекоса без
обязательного `measure_stats`. Тест показывает, что с предзагруженной
статистикой salt срабатывает при `measure_skew=False`.

Bloom уже используется в планировщике для **pruning broadcast-кандидатов**: если
Bloom малого subset и Bloom больших subset'ов на ноде доказуемо не пересекаются,
join на этой ноде пропускается (false positives только мешают pruning, но не
нарушают корректность). Тест проверяет, что нода с заведомо несовпадающими
ключами не получает replicate/join.

HLL используется как fallback для NDV в детекте перекоса: если top-k нет, но
HLL показывает один не-null ключ и его доля выше `skew_threshold`, salt
срабатывает. `ColumnStats` теперь несёт ещё и `null_count`. Использование HLL
для оценки join-cardinality и semi-join reduction — следующий шаг.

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

`single_node_dataset` по умолчанию использует `--threads 1,2`,
`--memory 256,1024` и `--parts 1,4` (число блоков facts).
