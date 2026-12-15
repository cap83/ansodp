# ANSODP

**Agent-Native, Self-Optimizing Data Platform.**

Научно-инженерный проект: **распределённый SQL-слой, в котором размещение данных
и стратегию межнодового обмена выбирает небольшая обучаемая модель**, а не
администратор. Опора — [`mdtpdb`](https://github.com/cap83/mdtpdb).

Требование к модели — обязательное: на выходе артефакт ≤ 1 МБ, инференс только
на CPU и ≤ 100 мкс на решение. Обучать можно на GPU, на рантайм это не влияет
(см. ADR-011 и `VISION.md`, раздел 6.1).

Читать по порядку:

1. **[VISION.md](VISION.md)** — идея, тезис, архитектура, исследовательские
   вопросы, фазы, риски. Начинать отсюда.
2. **[docs/DECISIONS.md](docs/DECISIONS.md)** — что уже решено и почему (ADR).
3. **[docs/PLAN-phase1.md](docs/PLAN-phase1.md)** — первый эксперимент, который
   выполняется на одной машине без кластера.
4. **[docs/RESULTS-phase1.md](docs/RESULTS-phase1.md)** — первый прогон и его
   разбор: что получилось и что сломалось.
5. **[docs/RESULTS-cost.md](docs/RESULTS-cost.md)** — первая cost-модель по
   трассам задач: датасет, бюджет, качество, выбор стратегии.
6. **[docs/RESULTS-uber.md](docs/RESULTS-uber.md)** — прогон на реальных данных
   TLC FHV: сгенерированные `bases`/`locations`, join-запросы и результаты.
7. **[docs/RESULTS-mdtpdb.md](docs/RESULTS-mdtpdb.md)** — mdtpdb 0.3.2 в Docker
   на двух машинах, загрузка FHV через Arrow Flight, запросы и результаты.
8. **[docs/NEEDS-mdtpdb.md](docs/NEEDS-mdtpdb.md)** — список необходимых
   доработок mdtpdb для нашей распределённой системы.
9. **[docs/RESULTS-mdtpdb-ai.md](docs/RESULTS-mdtpdb-ai.md)** — развёртывание
   образа `dev-ai-methods` и проверка новых Flight-методов на двух нодах.
10. **[docs/RESULTS-uber-models.md](docs/RESULTS-uber-models.md)** — C1 и C2 на
    реальных Uber-запросах: поправка кардинальности и cost-модель трасс задач.
11. **[docs/RESULTS-online-cost.md](docs/RESULTS-online-cost.md)** — онлайн-выбор
    broadcast/shuffle по cost-модели и его проверка на mdtpdb.
12. **[docs/RESULTS-mdtp-plan.md](docs/RESULTS-mdtp-plan.md)** — исполнение
    плана планировщика на реальных mdtpdb-нодах через Flight-исполнитель.
13. **[docs/RESULTS-skew-real.md](docs/RESULTS-skew-real.md)** — проверка соли
    на реальном перекосе FHV: broadcast / shuffle / salted / adaptive.
14. **[docs/RESULTS-skew-big.md](docs/RESULTS-skew-big.md)** — стресс-тест на
    35,7 млн строк: перекос кладёт 95% данных в один бакет.
15. **[docs/RESULTS-net-emulation.md](docs/RESULTS-net-emulation.md)** — 10
    виртуальных нод с разной сетью: где broadcast проигрывает shuffle.
16. **[docs/RESULTS-single-node.md](docs/RESULTS-single-node.md)** — single-node
    бенчмарк DuckDB vs наш planner, single-node C2 и sidecar-статистики.
17. **[docs/RESULTS-large-data.md](docs/RESULTS-large-data.md)** — большие
    синтетические данные и измерение стоимости Bloom/HLL-статистики.
18. **[docs/RESULTS-pipeline.md](docs/RESULTS-pipeline.md)** — fused/block
    pipeline executor на 5M и 50M данных.

## Что уже есть в коде

| Модуль | Зачем |
|---|---|
| `ansodp/plan_extract.py` | достаёт пары `(оценка, факт)` из планов DuckDB в JSONL-лог |
| `ansodp/report.py` | baseline q-error по логу — число, которое должна побить модель |
| `ansodp/train_correction.py` | обучение поправки (LightGBM) и оценка на отложенных шаблонах |
| `ansodp/telemetry.py` | схема лога исполнения (контракт датасета) |
| `ansodp/metrics.py` | q-error, перцентили, сравнение |
| `ansodp/correction.py` | поправка к оценке + интервал уверенности (conformal) |
| `ansodp/netmodel.py` | модель канала виртуального кластера (bandwidth / rtt) |
| `ansodp/vcluster.py` | N процессов `mdtpdb` на одной машине = N виртуальных нод |
| `ansodp/budget.py` | бюджет рантайма модели: размер, задержка, признаки (ADR-011) |
| `ansodp/subset.py` | данные и работа: `Subset` (на одной ноде + реплики), `Step`, `Task` (ADR-019) |
| `ansodp/dag.py` | исполняемый план: фрагменты, обмены, валидатор DAG (ADR-012, ADR-014) |
| `ansodp/world.py` | снимок мира: топология, ёмкость узлов, статистика таблиц и колонок, нагрузки (ADR-016, ADR-017) |
| `ansodp/stats_refresh.py` | пересбор статистики по полям: полный скан или выборка (ADR-018) |
| `ansodp/executor.py` | каркас пошагового исполнителя: subset'ы на виртуальных нодах, шаги filter/project/shuffle/replicate/gather/join/aggregate/sort/limit/measure_stats, трасса, отказы (ADR-020); opt-in `pipeline_query` (fused + block aggregate) |
| `ansodp/planner.py` | SQL (v1) → шаги: `SELECT`, `WHERE` (pushdown/остаток после join), несколько `INNER JOIN` по равенству, `GROUP BY`/агрегаты, `ORDER BY`, `LIMIT`; правило broadcast/shuffle |
| `ansodp/scenario.py` | перекошенный join: политики rule/shuffle/salted/adaptive, concentrated, повторы |
| `ansodp/cost_dataset.py` | сбор трасс задач по конфигурациям сценария (датасет для cost-модели) |
| `ansodp/train_cost.py` | обучение лёгкой CPU cost-модели по трассам, оценка и выбор стратегии |
| `ansodp/uber_scenario.py` | реальные данные TLC FHV: генерация `bases`/`locations` из данных, join и агрегация через планировщик |
| `ansodp/mdtpdb_client.py` | минимальный клиент mdtpdb по Arrow Flight: login, do_put, query, health, ai-methods actions |
| `ansodp/uber_c1.py` | C1 на реальных Uber-запросах: 24 шаблона, пары оценка/факт, обученная поправка |
| `ansodp/uber_c2.py` | C2-датасет трасс задач на реальных Uber-запросах (планировщик/исполнитель) |
| `ansodp/cost_model.py` | загрузка C2-модели с метаданными и предсказание задержки задачи |
| `ansodp/mdtp_uber.py` | загрузка Uber FHV в mdtpdb-ноды через Flight и проверочные SQL-запросы |
| `ansodp/mdtp_executor.py` | исполнитель поверх mdtpdb-нод: materialize, copy_table, table_stats |
| `ansodp/mdtp_plan.py` | запуск запроса планировщика на mdtpdb-нодах с проверкой эталона |
| `ansodp/mdtp_skew.py` | генерация большого перекошенного `skew_facts` и сравнение стратегий на mdtpdb |
| `ansodp/net_experiment.py` | 10-нодовая эмуляция с разными профилями сети и оценкой сетевой стоимости обменов |
| `ansodp/single_node.py` | single-node бенчмарк direct DuckDB vs наш planner, с `duckdb_threads` |
| `ansodp/single_node_dataset.py` | сбор single-node трасс задач с признаками threads/workers |
| `ansodp/stats_catalog.py` | sidecar-статистики (NDV/top-k/min-max/null-count) вне parquet |
| `ansodp/sketches.py` | сериализуемые BloomFilter и HyperLogLog для sidecar-статистик |
| `ansodp/large_data.py` | генератор больших блочных parquet-датасетов, манифест снимков и замер стоимости статистики |
| `ansodp/manifest.py` | версионированные BlockRef/Snapshot и атомарный ManifestStore |
| `ansodp/stats_jobs.py` | приоритетные фоновые задачи статистики с бюджетом времени/числа задач |
| `ansodp/world_features.py` | признаки из снимка мира, присоединяемые к операторам (таблицы, NDV, перекос, ёмкость) |

Зависимостей у ядра нет. `duckdb` нужен только для извлечения планов, `lightgbm`
— только для обучения (см. `pyproject.toml`, extra `extract` и `train`).

## Быстрый старт

Извлечь датасет из встроенного демо-набора (офлайн, без данных не нужно):

```powershell
python -m ansodp.plan_extract --demo --out data/demo.jsonl
python -m ansodp.report --log data/demo.jsonl
```

На реальном наборе:

```powershell
# TPC-H (первый запуск тянет расширение duckdb)
python -m ansodp.plan_extract --tpc-h 1 --repeat 2 --out data/tpch-sf1.jsonl

# то же самое, но с фиксацией снимка мира (топология, свободное место, статистика)
python -m ansodp.plan_extract --tpc-h 1 --repeat 2 --out data/tpch-sf1.jsonl `
    --world data/tpch-sf1.world.jsonl --cluster-nodes 5

# или свой файл запросов, разделитель ';'
python -m ansodp.plan_extract --sql-file my_queries.sql --out data/my.jsonl
```

Отчёт сразу показывает, где оценки врут: на демо-наборе join даёт p90 q-error
в десятки тысяч, то есть ровно ту картину, ради которой всё затевается.

Виртуальные ноды:

```powershell
python -m ansodp.vcluster --root . --nodes 5 --materialize
```

Создаёт `nodes/n0..n4`, у каждой свой `config/server.yaml` (свои порты, свой
каталог, `compaction` выключен), свой `data/`. Запуск — `--start`.

Для контролируемых single-node экспериментов можно отключить внутренний
параллелизм DuckDB: `Executor(..., nodes=("n0",), duckdb_threads=1)` — тогда
параллелизм задаёт только наш планировщик/пул задач. В mdtpdb аналогично
задаётся `threads_per_session`.

## Что умеет планировщик SQL (v1)

`SqlPlanner` принимает таблицы как отображение «имя → список subset id» и исполняет:

```python
planner = SqlPlanner(executor, {"a": [...], "b": [...]})
result = planner.run("SELECT a.i, b.v FROM a JOIN b ON a.k = b.k WHERE b.v < 5")
result.rows, result.path, result.tasks
```

Поддерживается: `SELECT` обычных колонок (можно с алиасами) или `*`; цепочка
`INNER JOIN` по равенству колонок (`AND`-цепочки допускаются), в том числе с
`GROUP BY` и агрегатами (`count`, `sum`, `min`, `max`, `avg`…), в том числе без
`GROUP BY`; `WHERE` — предикаты по одной таблице проталкиваются как `filter` до
join'а, предикаты с несколькими таблицами применяются после; `ORDER BY` по
выходным колонкам и `LIMIT`. При совпадении имён колонок в join'е правая
колонка получает имя `<alias>__<column>` (и для `SELECT *` тоже).

Отклоняется с `UnsupportedQueryError`: `HAVING`, `DISTINCT`, outer-join,
не-равенство, self-join, выражения в `SELECT` (кроме агрегатов), подзапросы.

Перекошенный сценарий:

```powershell
python -m ansodp.scenario --root data/scenario --rows 200000 --parts 4
```

Он строит таблицу с горячим ключом (половина строк) и маленький справочник,
прогоняет один join при четырёх политиках обмена — `rule` (broadcast меньшей
стороны), `shuffle` (принудительный hash-shuffle), `salted` (измеряется
статистика ключа, соль ×4 применяется принудительно при перекосе) и `adaptive`
(статистика измеряется, соль включается, только если оценка выигрыша от
балансировки выше цены переписывания) — и печатает время, число задач и
перемещённые байты. На одной машине время шумное; значимая разница здесь —
объём перемещённых данных и состав задач. Флаг `--concentrated` кладёт все
горячие строки на одну ноду, `--runs` и `--warmup` задают число измерений и
прогрев (время — медиана), `--parallel` включает пул потоков (у каждого потока
своё соединение DuckDB; задачи над разными subset'ами идут параллельно).

Выбор exchange по умолчанию — детерминированное правило: меньшая сторона не
больше `broadcast_max_rows` → реплицируется на ноды большей; иначе обе стороны
hash-shuffle в `partitions` партиций. Если планировщику передать cost-модель C2
(`cost_model=...`), он строит кандидатов `broadcast_left`/`broadcast_right`/
`shuffle`, сравнивает предсказанные задержки задач и исполняет самый дешёвый;
правило остаётся fallback. Результат собирается на координаторе (по умолчанию
первая нода).

## Реальные данные (Uber FHV)

На машине с данными TLC FHV:

```powershell
python -m ansodp.uber_scenario --data-dir /srv/data/fhv `
    --months 2019-02,2019-03,2019-04 --work data/uber `
    --strategies rule,shuffle --queries single,two
```

Модуль берёт реальные месячные parquet-файлы, генерирует из значений данных две
маленькие таблицы (`bases` по `dispatching_base_num` и `locations` по
`PUlocationID`), раскладывает файлы по виртуальным нодам и выполняет два
агрегирующих join-запроса, сверяя результат с прямым запросом DuckDB.

## Тесты

```powershell
python -m pytest -q
```

Если pytest падает с `No usable temporary directory` — процесс не может писать в
системный `%TEMP%` (бывает под песочницей). Лечится указанием каталога:

```powershell
$env:TEMP="$PWD\.tmp"; $env:TMP="$PWD\.tmp"; python -m pytest -q
```

## Текущие ограничения

- C1 и C2 обучены на ограниченных наборах; cost-модель для задач виртуальных
  нод применена к mdtpdb как OOD-проверка механики, а не как оценка качества.
- mdtpdb-исполнитель пока последовательный (`parallel_map` не параллелит),
  промежуточные таблицы на нодах не удаляются, `shuffle`/`replicate` переносят
  целые таблицы (`copy_part` нет).
- `execute_fragment` возвращает только итоговые факты, без промежуточного
  прогресса; нет SQL над явным списком частей и партиционированного
  `materialize`; `table_stats` — выборочная.
- План на mdtpdb медленнее прямого SQL на ноде (12 с против ~1.8 с) — цена
  пошаговой материализации и gather.
- В реальных прогонах участвовали 3 месяца FHV (5,1 млн строк); 2019-01
  (23 млн строк) не проверялся.
- Синтетические salted/adaptive-прогоны собраны до исправления разбиения соли
  (см. `docs/RESULTS-skew-real.md`); датасет и cost-модель стоит пересобрать.
- На стресс-датасете 35,7 млн строк shuffle кладёт 95% строк в один бакет;
  соль балансирует бакеты, но в прототипе сильно дороже broadcast, а adaptive
  выбирает соль только по дисбалансу, без оценки её стоимости
  (см. `docs/RESULTS-skew-big.md`).
- 10-нодовая эмуляция с неоднородной сетью показывает crossover broadcast vs
  shuffle при большой правой таблице. `SqlPlanner` уже умеет учитывать
  `NetworkModel` в выборе стратегии (при наличии cost-модели), но C2 пока не
  обучена на сетевых профилях и 10–100 нодах (см. `docs/RESULTS-net-emulation.md`).
- В пошаговом режиме single-node executor медленнее прямого DuckDB
  (164 против 13 мс на 500k×200k, 16.4 с против 2.2 с на 50M). Добавлен
  opt-in `pipeline=True`: fused-исполнение и блочная глобальная агрегация
  (на 50M — ~1.2 с при 8 workers, см. `docs/RESULTS-pipeline.md`).
- Полный сбор Bloom/HLL на high-NDV ключах дорог: на 5M строк и лимите 1M это
  ~32 с и ~9 MB sidecar. Режимы HLL/Bloom разделены, HLL умеет сэмплирование;
  нужен фоновый сбор по выбранным колонкам/блокам и полный Bloom только там,
  где он используется для pruning (см. `docs/RESULTS-large-data.md`).
- Снимки таблиц и бюджетные stats-задачи уже есть (`manifest.py`,
  `stats_jobs.py`); фоновый layout-менеджер и вторая модель для
  переразбиения/сортировки блоков пока не реализованы (см. ADR-022).
- Для масштабных проверок сгенерирован локальный набор 50M × 5M (64 блока,
  ~230 MB parquet): planner на нём ~7.3× медленнее прямого DuckDB; base-статистика
  ~2 с, HLL по 10% сэмплу ~17.9 с (см. `docs/RESULTS-large-data.md`).

## Статус

- **P0** (телеметрия) — есть: `ansodp/plan_extract.py`, `telemetry.py`, `report.py`.
- **P1/C1** (поправка кардинальности) — LightGBM, TPC-H и реальные Uber-запросы;
  результаты: `docs/RESULTS-uber-models.md`.
- **C2** (cost-модель трасс) — обучение, метаданные, онлайн-выбор join-стратегии;
  результаты: `docs/RESULTS-online-cost.md`.
- **mdtpdb** — Docker-ноды, Arrow Flight-загрузка, ai-methods API и исполнение
  плана на реальных нодах; см. `docs/RESULTS-mdtpdb-ai.md`,
  `docs/RESULTS-mdtp-plan.md`.
