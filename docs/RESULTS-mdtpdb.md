# mdtpdb в Docker: загрузка Uber через Arrow Flight

Дата: 2026-12-14. Два узла — `node-a` и `node-b`; на каждом контейнер
`cap83/mdtpdb:0.3.2`.

## Развёртывание

На node-a (порт метрик 59091 — 59090 был занят другим контейнером):

```bash
docker run -d --name ansodp-mdtp-a \
  -p 55432:5432 -p 58815:8815 -p 59091:9090 \
  -e MDTPDB_USER=admin -e MDTPDB_PASSWORD="<password>" \
  -e MDTPDB_BOOTSTRAP_PASSWORD_MUST_CHANGE=0 \
  -e MDTPDB_METRICS_HOST=0.0.0.0 \
  -v ansodp_a_data:/app/data cap83/mdtpdb:0.3.2
```

На node-b — то же, `--name ansodp-mdtp-b`, метрики на 59090. Оба контейнера
поднялись, Flight `health` отвечает `status=ok, version=0.3.2`.

База `uber` создана через PostgreSQL (`psycopg`): Flight не выполняет
`CREATE DATABASE`.

## Загрузка данных через Arrow Flight

Скрипт: `python -m ansodp.mdtp_uber --work ...` (запускается на node-a, где лежат
исходные файлы и установлены pyarrow + psycopg).

- Таблица `fhv`:
  - node-a — `2019-02` (1 707 650 строк) и `2019-03` (1 475 569 строк) → **3 183 219**;
  - node-b — `2019-04` (1 937 850 строк) → **1 937 850**.
- Таблицы `bases` (615 строк) и `locations` (262 строки), сгенерированные из
  реальных значений, загружены на обе ноды (`mode=overwrite`).
- Загрузка: `pyarrow.parquet.read_table` → Flight `do_put`
  (`overwrite` для первого файла, `append` для второго). Для загрузки на node-b
  данные шли по сети через Arrow Flight с node-a.
- Проверка: `SELECT count(*) FROM fhv` на каждой ноде совпал с числом строк
  загруженных месяцев.

## Запросы через Flight SQL

Запросы `single` и `two` (join с `bases`, опционально с `locations`, агрегация,
`ORDER BY`, `LIMIT 10`) выполнены на каждой ноде через Flight
(`get_flight_info` + `do_get`). Результат сверен с прямым DuckDB-запросом по тем
же файлам и сгенерированным размерностям — **совпадение на обеих нодах**.

| нода | месяцы | строк | запрос | строк результата | время, мс | = эталон |
|---|---|---|---|---|---|---|
| node-a | 2019-02, 2019-03 | 3 183 219 | single | 10 | 65.9 | да |
| node-a | 2019-02, 2019-03 | 3 183 219 | two | 10 | 89.6 | да |
| node-b | 2019-04 | 1 937 850 | single | 10 | 97.7 | да |
| node-b | 2019-04 | 1 937 850 | two | 10 | 147.8 | да |

Для сравнения: локальный виртуальный исполнитель на тех же трёх месяцах
материализовал шаги и тратил 1.7–3.6 с (см. `RESULTS-uber.md`). Это не совсем
сравнимое измерение: mdtpdb выполняет один SQL серверно и не материализует
промежуточные subset'ы, а наш исполнитель делает шаги и копирует данные через
папки. Но по порядку величины разница существенная.

## Что пока не делается

- Запрос выполняется **в пределах одной ноды**: распределённого join между
  node-a и node-b нет — mdtpdb не предоставляет для этого API, а наш планировщик ещё
  не переведён на mdtpdb-ноды (сейчас он работает с локальными папками).
- Метаданные (`information_schema`, `mdp.table_sizes`) через Flight SQL не
  работают; те же запросы через PostgreSQL-порт работают. Подробности и список
  необходимых доработок — в `NEEDS-mdtpdb.md`.
- 2019-01 (23 млн строк) не загружался: `do_put` на сервере делает
  `reader.read_all()`, и большой объём ест память целиком.

## Воспроизведение

```bash
# на node-a
cd /srv/ansodp
PYTHONPATH=/srv/ansodp /srv/ansodp-venv/bin/python -m ansodp.mdtp_uber \
  --work /srv/ansodp-work/mdtp_work
```

Модуль `ansodp.mdtpdb_client` — минимальный клиент Flight (login/do_put/query/
health/logout); `ansodp.mdtp_uber` — загрузка и проверочные запросы.
