# Большой перекошенный датасет на mdtpdb

Дата: 2026-12-14. Цель — сделать так, чтобы перекос ключа и раскладки
«убивал» параллелизм, и проверить на этом broadcast / adaptive / salted /
shuffle.

## Генерация

`ansodp.mdtp_skew` создаёт на каждой ноде таблицу `skew_facts` из существующей
`fhv`:

- множители: `node-a` ×10, `node-b` ×2;
- 90% строк получают горячий ключ `B00256`
  (`hash(dispatching_base_num, pickup_datetime, PUlocationID) % 100 < 90`), остальные
  сохраняют исходный ключ;
- итого: **35 707 890 строк** (31 832 190 на `node-a`, 3 875 700 на `node-b`,
  то есть 89% / 11% по нодам), 90% строк на одном ключе;
- таблица содержит одну колонку `base`, поэтому parquet всего ~5.6 МБ; это
  стресс-тест числа строк и перекоса ключа, а не байтовой нагрузки.

Запрос:

```sql
SELECT f.base AS base, b.region AS region, count(*) AS trips
FROM skew_facts f JOIN bases b ON f.base = b.base
GROUP BY f.base, b.region
ORDER BY trips DESC, base, region LIMIT 10
```

Размеры ключей: `bases` — 615 строк, реплицирована на обе ноды.

## Результаты

Все режимы вернули одинаковый результат (10 строк).

| Режим | время, мс | задач | соль | перекос найден |
|---|---:|---:|---|---|
| broadcast | 9 717 | 6 | нет | — |
| adaptive (порог 0.1) | 134 544 | 14 | да | `skewed=true`, `gain=0.196` |
| salted (порог 0) | 100 013 | 14 | да | `skewed=true`, `gain=0.196` |
| shuffle | 185 919 | 12 | нет | — |

## Что с перекосом

Shuffle по ключу `base` кладёт почти всё в один бакет:

| shuffle-задачи `skew_facts` | бакет | нода | строк |
|---|---:|---|---:|
| часть с `node-a` | 1 | `n1` | 30 366 210 |
| часть с `node-b` | 1 | `n1` | 3 697 752 |
| часть с `node-a` | 0 | `n0` | 1 465 980 |
| часть с `node-b` | 0 | `n0` | 177 948 |

То есть **34,1 млн из 35,7 млн строк (95,4%)** попадают в один join-бакет на
одной ноде; вторая нода получает 1,6 млн (4,6%). Параллелизм фактически
убит — почти вся работа идёт на одной ноде.

Salted-режим с солью ×4 и двумя партициями даёт ровные бакеты: по 15 916 095
строк с части `node-a` и по 1 937 850 с части `node-b` в каждый бакет, то есть
по ~17,85 млн строк на ноду. Перекос по строкам устранён.

## Вывод

- Перекос действительно убивает параллелизм: в shuffle 95% строк уходят в один
  бакет на одну ноду.
- Соль перекос лечит: бакеты становятся 50/50.
- Но на этом запросе broadcast всё равно в 10–19 раз быстрее соли и shuffle:
  правая таблица — 615 строк, её broadcast дёшев, а salted-путь в прототипе
  включает derive + shuffle + материализацию 35,7 млн строк. Adaptive выбирает
  соль по `imbalance_gain >= 0.1`, потому что он не оценивает её стоимость.
- Это аргумент за cost-aware решение по соли: `salt_min_gain` должен учитывать
  не только дисбаланс нод, но и стоимость derive/shuffle/копирования относительно
  broadcast, либо salted-путь надо оптимизировать. Для сценариев, где broadcast
  недоступен (большая правая сторона), перекос будет действительно критичен.

## Воспроизведение

```bash
cd ~/ansodp
export PYTHONPATH=~/ansodp
export MDTPDB_PASSWORD='<password>'
VENV=~/aidsql-venv
NODES='n0=grpc://<node-a>:58815,n1=grpc://<node-b>:58815'

# сгенерировать skew_facts (×10 на первой ноде, ×2 на второй) и прогнать все режимы
$VENV/bin/python -m ansodp.mdtp_skew --nodes "$NODES" --password "$MDTPDB_PASSWORD" \
  --scales 10,2 --modes broadcast,adaptive,salted,shuffle \
  --work ~/ansodp-work/mdtp_skew_all

# повторный прогон без перегенерации
$VENV/bin/python -m ansodp.mdtp_skew --nodes "$NODES" --password "$MDTPDB_PASSWORD" \
  --modes broadcast,adaptive,salted,shuffle \
  --work ~/ansodp-work/mdtp_skew_rerun
```
