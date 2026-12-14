# План на реальных mdtpdb-нодах (Flight-исполнитель)

Дата: 2026-12-14. Узлы: `n0 = grpc://node-a:58815`,
`n1 = grpc://node-b:58815`, база `uber`, образ
`cap83/mdtpdb:dev-ai-methods`.

## Данные на нодах

- `node-a`: `fhv` — 3 183 219 строк (2019-02 + 2019-03, 26 частей);
- `node-b`: `fhv` — 1 937 850 строк (2019-04);
- `bases` (615) и `locations` (262) — на обеих нодах (зарегистрированы как
  subset'ы с репликами).

## Исполнитель

`ansodp/mdtp_executor.py` — `MdtpExecutor` с интерфейсом, который ждёт
планировщик:

- subset = таблица на ноде; шаги (`filter`, `project`, `derive`, `aggregate`,
  `sort`, `limit`, `join`) материализуются серверно через action `materialize`;
- `shuffle` материализует бакеты на домашней ноде и переносит их на целевые
  через `copy_table` (целые таблицы);
- `replicate`/`gather` — `copy_table` между нодами;
- `measure_stats` — action `table_stats`;
- метаданные — `list_tables` и `SELECT ... LIMIT 0` для схемы;
- итоговая таблица скачивается в локальный parquet для `QueryResult.path`.

## Результаты

`python -m ansodp.mdtp_plan --query two --verify`:

| режим | время, мс | задач | kind'ы задач | = эталон DuckDB |
|---|---|---|---|---|
| broadcast (по правилу) | 12 043.0 | 10 | filter, join, gather, aggregate, sort, limit | да |
| broadcast + cost-модель | 11 785.6 | 10 | filter, join, gather, aggregate, sort, limit | да |
| принудительный shuffle (`--broadcast-max-rows 0`) | 46 658.2 | 22 | filter, shuffle, join, gather, aggregate, sort, limit | да |

Все три результата (10 строк) совпали с прямым DuckDB-запросом по тем же
месяцам и сгенерированным размерностям. Решения по join: правило и модель
выбрали `broadcast_right`; при `--broadcast-max-rows 0` — `shuffle`.

## Ограничения и что дальше

- План на mdtpdb медленнее прямого SQL на ноде (12 с против ~1.8 с): каждый шаг
  материализуется в отдельную таблицу, результат gather'ится копированием
  таблиц. Это ожидаемая цена пошагового исполнения; оптимизации (меньше
  materialize, потоковый gather, параллельные задачи) впереди.
- `parallel_map` в mdtpdb-исполнителе пока последовательный (одна Flight-сессия
  на ноду); параллельное выполнение задач — следующий шаг.
- Промежуточные таблицы на нодах не удаляются после запроса.
- `shuffle` копирует бакеты целыми таблицами (нет `copy_part`).
- Модель C2 обучена на виртуальных нодах, а не на трассах mdtpdb.
- `measure_stats` проверен на action `table_stats`; в этих прогонах он не
  требовался (соль выключена).
