# Лечение перекоса на реальных данных FHV

Дата: 2026-12-14. Два узла mdtpdb (`dev-ai-methods`), запрос `two`:
`fhv JOIN bases` по `dispatching_base_num`, затем `JOIN locations` по
`PUlocationID`, `WHERE` по времени, `GROUP BY`, `ORDER BY`, `LIMIT 10`.
5 121 069 строк `fhv` (2019-02..04), `bases` 615, `locations` 262.

Перекос ключей (см. `RESULTS-uber.md`): по `dispatching_base_num` умеренный
(топ-1 ~2.3%), по `PUlocationID` сильный — `264` даёт 82–85% строк. Первый join
по base не перекошен, второй join с `locations` — перекошен.

## Что пришлось исправить перед прогоном

1. `MdtpExecutor.measure_stats`: `table_stats` возвращает top-k по выборке
   (`sampled_rows`), а не по всей таблице. Без масштабирования 85% перекос
   выглядел как ~5% и не срабатывал. Теперь counts домножаются на
   `rows / sampled_rows`.
2. Разбиение соли: DuckDB `hash(0..3) % 2` даёт один бакет (все хеши маленьких
   целых чётные), поэтому salted join оставлял бакет пустым, а `copy_table`
   пустой таблицы не создаёт. Теперь соль разбивается по `__salt % partitions`
   (`by_hash=False`), обычные ключи хешируются через `hash(CAST(... AS VARCHAR))`,
   а пустой бакет остаётся на домашней ноде. Добавлен регрессионный тест.

## Прогоны (все результаты совпали с DuckDB-эталоном)

Команда с общими флагами: `python -m ansodp.mdtp_plan --query two --verify`.

| Режим | флаги | соль? | задач | время, мс |
|---|---|---|---:|---:|
| broadcast | по умолчанию | нет | 10 | 12 790 |
| adaptive, порог 0.1 | `--salt-factor 4 --measure-skew` | перекос найден, но соль отклонена (`gain 0.0608 < 0.1`) | 14 | 12 805 |
| adaptive, порог 0.05 | `--salt-factor 4 --measure-skew --salt-min-gain 0.05` | да, на join с `locations` | 20 | 32 105 |
| salted (принудительно) | `--salt-factor 4 --measure-skew --salt-min-gain 0` | да | 20 | 31 957 |
| shuffle | `--broadcast-max-rows 0` | нет | 22 | 34 664 |

В решениях по соли: для join с `bases` `skewed=false`; для join с `locations`
`skewed=true`, `imbalance_gain=0.0608`. При пороге 0.05 соль включается и для
обоих солёных прогонов оба бакета получают примерно по 2.56 млн строк
(50/50).

## Вывод

- Механика лечения перекоса на реальном перекошенном ключе работает: соль
  обнаруживается, применяется, результат корректен.
- На этом запросе соль **не выгодна**: `bases`/`locations` — крошечные правые
  таблицы, broadcast и так дешёвый (12.8 с); соль добавляет derive + shuffle +
  дополнительную материализацию и даёт 32 с. Adaptive с дефолтным порогом 0.1
  правильно её отклоняет.
- Принудительный shuffle медленнее broadcast (34.7 с) и чуть медленнее salted
  (32.0 с), но здесь salted-путь — это «соль левой стороны + broadcast правой»,
  а не полноценный salted shuffle обеих сторон. Для настоящего shuffle-join с
  большим правым ключом нужен отдельный salted-путь и cost-модель, а не
  rule-порог `salt_min_gain`.
- Синтетические прогоны salted/adaptive в `RESULTS-cost.md` были собраны до
  исправления разбиения соли; их стоит пересобрать после фикса. Модель C2 на
  реальных Uber-трассах также обучена до изменения hash-функции shuffle — для
  строгого вывода нужен пересбор датасета.

## Воспроизведение

```bash
cd ~/ansodp
export PYTHONPATH=~/ansodp
export MDTPDB_PASSWORD='<password>'
VENV=~/aidsql-venv
NODES='n0=grpc://<node-a>:58815,n1=grpc://<node-b>:58815'

$VENV/bin/python -m ansodp.mdtp_plan --nodes "$NODES" --password "$MDTPDB_PASSWORD" \
  --data-dir ~/mdtpdb-parquet/fhv --work ~/ansodp-work/mdtp_broadcast \
  --query two --verify

$VENV/bin/python -m ansodp.mdtp_plan --nodes "$NODES" --password "$MDTPDB_PASSWORD" \
  --data-dir ~/mdtpdb-parquet/fhv --work ~/ansodp-work/mdtp_salted \
  --query two --verify --salt-factor 4 --measure-skew --salt-min-gain 0
```
