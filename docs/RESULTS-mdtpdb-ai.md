# mdtpdb ai-methods: развёртывание и проверка новых Flight-методов

Дата: 2026-12-14. Образ `cap83/mdtpdb:dev-ai-methods`
(digest `sha256:486a32f88a4c6ec9caba3cb73cbda86183fa438352fd6a0695aaec53d2f48ac0`,
ветка `ai-methods`, коммит `ae024cd`). Версия в `health` осталась 0.3.2.

## Развёртывание

Старые контейнеры 0.3.2 остановлены и удалены. Новые:

```bash
# node-a — порт метрик 59091 (59090 занят другим контейнером)
docker run -d --name ansodp-mdtp-ai-a --shm-size=1g \
  -p 55432:5432 -p 58815:8815 -p 59091:9090 \
  -e MDTPDB_USER=admin -e MDTPDB_PASSWORD="<password>" \
  -e MDTPDB_BOOTSTRAP_PASSWORD_MUST_CHANGE=0 \
  -e MDTPDB_METRICS_HOST=0.0.0.0 \
  -v ansodp_ai_a_data:/app/data cap83/mdtpdb:dev-ai-methods

# node-b — то же, имя ansodp-mdtp-ai-b, метрики 59090, volume ansodp_ai_b_data
```

Оба контейнера поднялись, Flight `health` отвечает, в `health` появился объект
`node` (CPU, load average, память, свободное место, дисковые и сетевые
счётчики, активные сессии/запросы, `sampled_at`).

База `uber` создана уже новым действием Flight `ensure_database` (без psycopg):

```
ensure_database {"name":"uber"} -> {"ok": true, "database": "uber"}
```

## Загрузка данных через потоковый do_put

Тот же сценарий `ansodp.mdtp_uber`:

- node-a: `fhv` за 2019-02 + 2019-03 — **3 183 219** строк (26 parquet-частей);
- node-b: `fhv` за 2019-04 — **1 937 850** строк;
- `bases` (615 строк) и `locations` (262 строки) — на обеих нодах.

Потоковый `do_put` действительно режет загрузку на части (26 файлов на node-a —
это батчи по 131 072 строки); сервер больше не делает `reader.read_all()`.

Проверочные запросы через Flight SQL снова совпали с DuckDB-эталоном:

| нода | запрос | время, мс | = эталон |
|---|---|---|---|
| node-a | single | 55.4 | да |
| node-a | two | 78.5 | да |
| node-b | single | 104.4 | да |
| node-b | two | 151.8 | да |

## Проверка новых методов

Все вызовы делались из `ansodp/mdtpdb_client.py` (обёртки над Flight actions).

### Каталог и части

`list_tables` на node-a:

```text
fhv: rows 3 183 219, bytes 43 844 705, file_count 26, 7 колонок с типами
```

`table_parts` (лимит 5) возвращает по каждой части: `partition`, `path`,
`absolute_path`, `rows`, `bytes`, `row_groups` и min/max/null_count по всем
колонкам. Пример части: `rows=131072, bytes=1751040, row_groups=1`,
`pickup_datetime min=2019-02-01T00:00:00, max=2019-02-03T01:59:56`.

`table_stats` по `fhv.dispatching_base_num` с `sample_rows=200000`:
`sampled_rows=200000, full=false, ndv_approx=442`, top-k с count-ами
(`B01145: 6214`, `B00900: 5145`, …), `exact=false`.

### Факты фрагмента и материализация

`execute_fragment("SELECT count(*) FROM fhv WHERE pickup_datetime < '2019-03-01'")`:

```json
{"query_id": "...", "done": true, "rows": 1, "bytes": 8, "elapsed_seconds": 0.468, "schema": [{"name": "n", "type": "int64"}]}
```

`materialize` создал таблицу `uber.public.fhv_feb_top` из агрегатного запроса
(`mode=overwrite`): `rows=5, bytes=395, files=["part-b5625ef9a276.parquet"]`,
`created=true`. Запрос к ней вернул ожидаемые топ-5.

CTAS через Flight SQL тоже работает:
`CREATE OR REPLACE TABLE ctas_probe AS SELECT 1 AS x` → `SELECT * FROM ctas_probe` = `[(1,)]`.

### Перенос между нодами

`copy_table` на node-b с источником `node-a:58815`:

```json
{"source": "grpc://node-a:58815", "source_table": "bases",
 "table": "bases_copy", "rows": 615, "bytes": 17554, "batches": 1}
```

Данные шли напрямую между нодами, без участия клиента; `bases_copy` на node-b
содержит 615 строк.

## Что осталось нереализованным (по ai-api.md)

- нет `copy_part`/передачи отдельной части или партиции;
- `execute_fragment` возвращает только итоговые факты, без промежуточных
  событий прогресса;
- нет SQL над явным списком частей/партиций без создания таблицы в каталоге;
- `materialize` не поддерживает партиции (целевая таблица должна быть
  непартиционированной);
- `table_stats` — выборочная, не персистентная статистика;
- `information_schema` через Flight показывает только session-local объекты —
  каталог смотреть через `list_tables`;
- UPDATE/DELETE и compaction для партиционированных таблиц не реализованы;
- `sample_interval_seconds` в `health.node` на этих нодах может быть `null`
  (платформозависимый сэмплер).
