# Руководство по обучению и CLI

## 1. Установка и проверка

Требуется Python 3.10+ и PyTorch под вашу систему (CPU или GPU).

```bash
python -m venv .venv
source .venv/bin/activate

# Для NVIDIA Tesla P100 (Pascal, sm_60, CUDA 12.6):
./scripts/install_p100.sh

# Или вручную:
# pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
# pip install -r requirements.txt
```

> [!NOTE]
> Для видеокарт Pascal (включая Tesla P100) последняя версия PyTorch с готовыми колёсами — `2.14.x` (сборка CUDA 12.6).

После установки проверьте окружение и прогоните тесты:

```bash
python -m autopilot check   # Проверка PyTorch, CUDA и совместимости с GPU
python -m autopilot test    # Модульные тесты (tests/)
python -m autopilot sim     # Быстрая проверка 6-DoF физики и среды
```

---

## 2. Консольный интерфейс обучения (TUI)

Запуск:

```bash
python -m autopilot         # или python -m autopilot tui (или ./scripts/tui.sh)
```

Управление с клавиатуры (`?` открывает справку внутри интерфейса):

| Клавиша | Действие |
|---|---|
| `Tab` / `Shift-Tab`, `1`–`6` | Переключение вкладок |
| `s` | Запустить обучение с параметрами из вкладки Config |
| `p` | Пауза / продолжение (срабатывает после текущего обновления PPO) |
| `x` / `X` | Плавная остановка с сохранением `latest.pt` |
| `K` | Принудительное завершение (`kill -9`, с подтверждением, без сохранения) |
| `e` | Запустить оценку (`eval`) сейчас |
| `c` | Сохранить чекпоинт сейчас |
| `[` / `]` | Понизить / повысить этап curriculum |
| `a` | Включить / выключить auto-curriculum |
| `q` | Выход (можно отсоединиться, оставив обучение в фоне, или остановить его) |

### Вкладки TUI

1. **Dashboard** — прогресс, скорость (`steps/s`), ETA, текущий этап, графики потерь, энтропия, KL, история наград и последние события.
2. **Config** — параметры запуска. `Enter` — редактировать, `Space` — переключить флаг, `d` — сбросить по умолчанию. Параметры со звёздочкой (`*`) применяются на лету к запущенному обучению.
3. **Curriculum** — этапы обучения и последний результат оценки. `Enter` — переключиться на выбранный этап.
4. **Eval** — метрики оценки по этапам (успех, выживаемость, ошибки по высоте, скорости и курсу).
5. **Runs** — список запусков в `runs/`. `Enter` — подключиться, `R` — продолжить с `latest.pt`, `N` — создать новый.
6. **Logs** — живой просмотр `train.log` (`f` — автопрокрутка).

Тренер работает как отдельный фоновый процесс: закрытие TUI (через detach) его не останавливает. При повторном запуске TUI автоматически подключится к активному процессу.

---

## 3. Веб-пульт обучения

```bash
python -m autopilot web --host 0.0.0.0 --port 8080
# или ./scripts/web.sh
```

Для режима без вкладок обучения:

```bash
python -m autopilot web --host 0.0.0.0 --port 8080 --no-train
```

На вкладке дашборда веб-пульта есть подсказки по весам наград (`autopilot/rl/forecast.py`): система анализирует последние `reward_terms` из `metrics.jsonl` и предлагает небольшие корректировки в пределах `REWARD_BOUNDS`. Они не применяются автоматически — изменения отправляются только по нажатию кнопки.

---

## 4. Запуск из командной строки (без UI)

```bash
# Обучение PPO (задачи: --task goal | ils | takeoff)
python -m autopilot train --run-name myrun --task goal --device cuda:0 --start-stage 1 --total-timesteps 5000000

# Продолжение обучения
python -m autopilot train --run-name myrun --resume auto

# Оценка чекпоинта (задача goal/ils/takeoff определяется автоматически)
python -m autopilot eval --checkpoint runs/myrun/checkpoints/latest.pt --stages 1 --num-envs 256
python -m autopilot eval --checkpoint models/takeoff.pt --num-envs 64 --json-out eval_takeoff.json

# Оценка в условиях задержки канала X-Plane (2 такта = 80 мс при 25 Гц)
python -m autopilot eval --checkpoint runs/myrun/checkpoints/best.pt --stages 5 6 --eval-delay 2

# Behavioral Cloning по JSONL-логу из X-Plane
python -m autopilot bc --data artifacts/flights/flight.jsonl --checkpoint models/cruise.pt

# Сравнение двух чекпоинтов на Sim-to-Real сценариях
python -m autopilot compare --a runs/a/checkpoints/best.pt --b runs/b/checkpoints/best.pt

# Стресс-бенчмарк посадки: PPO против классического PID
python -m autopilot bench --checkpoint models/ils_landing.pt

# Быстрый полёт goal-политики во встроенном симуляторе
python -m autopilot fly --checkpoint models/cruise.pt

# Построение PNG-графиков из JSONL-лога
python -m autopilot plot --log runs/myrun/metrics.jsonl
```

Полный список флагов любой команды доступен через `-h`, например: `python -m autopilot train -h`.

### Размер батча (`num_envs`)

При `num_envs = 0` выбирается `1024` на GPU и `128` на CPU. Можно увеличить до `2048` или `4096` и сравнить `steps/s` на дашборде.

---

## 5. Вспомогательные скрипты (`scripts/`)

| Скрипт | Назначение |
|---|---|
| `scripts/install_p100.sh` | Установка окружения и `torch==2.14.1` (CUDA 12.6) для NVIDIA Tesla P100 (`sm_60`). |
| `scripts/check_debian_p100.sh` | Диагностика Debian-сервера с P100 (драйвер NVIDIA, `persistenced`, Python, PyTorch). |
| `scripts/silence_xpc_log.sh` | Перенаправление `XPCLog.txt` плагина XPlaneConnect в `/dev/null` (с бэкапом `.bak`). |
| `scripts/sync_server.sh` | Безопасная синхронизация проекта на сервер по SSH без перезаписи `.venv` и `runs/`. |
| `scripts/train_headless.sh` | Запуск фонового обучения без UI (не обрывается при закрытии терминала). |
| `scripts/tui.sh` | Быстрый запуск TUI-монитора из любой директории. |
| `scripts/web.sh` | Проверка окружения и запуск локального веб-пульта обучения. |
| `scripts/audit_goals.py` | Проверка целей curriculum и eval-наборов на энергетическую выполнимость. |
| `scripts/bench_speed.py` | Профилирование скорости PPO-пайплайна с разбивкой по фазам. |

---

## 6. Мост к X-Plane 11 и миссии

Для штатных полётов используйте единый веб-кокпит `python -m autopilot infer` (см. [RUN_INFERENCE_RU.md](RUN_INFERENCE_RU.md)).

Низкоуровневый CLI-мост (по умолчанию безопасный режим `--shadow` без захвата управления):

```bash
python -m autopilot bridge --checkpoint models/cruise.pt --shadow
```

CLI-диспетчер миссии (встроенный 6-DoF симулятор или прямой запуск в X-Plane 11):

```bash
python -m autopilot mission -h
```

---

## 7. Структура папки запуска (`runs/<name>/`)

- `command.txt` — точная команда запуска (дописывается при каждом resume).
- `config.json` — параметры последнего запуска.
- `train.log` — консольный вывод тренера.
- `metrics.jsonl` — метрики обновлений, оценки и события (по одной JSON-строке).
- `status.json` — текущее состояние для UI.
- `control.jsonl` — команды, отправленные из UI (`pause`, `stage`, `set`, `reward`, `load`).
- `changes.jsonl` — журнал изменений параметров на лету.
- `autopilot_weights.pt` — веса лучшего чекпоинта (для инференса).
- `checkpoints/latest.pt` — полное состояние (модель, оптимизатор, счётчики, статистика наград, RNG) для продолжения обучения.
- `checkpoints/best.pt` — лучший чекпоинт на текущем этапе.
- `checkpoints/stage_N_done.pt` — снимок при завершении этапа `N`.

---

## 8. Частые проблемы

| Симптом | Что делать |
|---|---|
| Статус `CRASHED` | Откройте вкладку **Logs** (`6`) или файл `runs/<name>/train.log` — там будет traceback. |
| `torch.cuda.is_available()` возвращает `False` | Проверьте драйвер NVIDIA и соответствие версии PyTorch вашей CUDA. |
| `no kernel image is available` | Установлен PyTorch новее `2.14` без поддержки Pascal (`sm_60`). Переустановите `torch==2.14.1` с `cu126` (`./scripts/install_p100.sh`). |
| Не хватает памяти (OOM) | Уменьшите `num_envs` или `minibatch_size`. |
| `Loss` стал `NaN` | Остановите обучение, уменьшите `lr`, проверьте `entropy` и `approx_kl`. |
| Этап не переключается сам | Порог перехода — `min(advance_success, 0.9 * потолок этапа)` (таблица `STAGE_CEILING` в `autopilot/rl/config.py`); лог пишет «не хватает X». При необходимости переключите этап вручную клавишей `]`. |
| Битые символы рамок в TUI | Используйте UTF-8 локаль (`LANG=en_US.UTF-8`). |
| Ошибка «Terminal too small» | Увеличьте окно терминала (минимум `72×20`). |

---

## 9. Графики обучения и оценки

![Оценка моделей по всем этапам](assets/stages_eval_summary.png)

![Сводка прогресса обучения](assets/training_progression.png)

![Графики обучения p7_trim_0607](assets/p7_trim_training.png)

График любого прогона можно построить офлайн из `metrics.jsonl`:

```bash
python -m autopilot plot --log runs/<name>/metrics.jsonl --out training.png
```

Во вкладке **Обучение** веб-пульта (`autopilot/ui/web_page.py`) отображаются 8 графиков по последним 200 апдейтам (и 100 точкам `eval`):

| График | Поле в `metrics.jsonl` | Что показывает и на что смотреть |
|---|---|---|
| **Награда (`ep_return`)** | `ep_return` | Средняя суммарная награда за завершённый эпизод. При нормальной схеме (`REWARD_VERSION >= 9`) должна быть в плюсе (`+1000…+1600`); падение в глубокий минус означает перегруз штрафов или ранние аварии. |
| **Ошибка высоты (`\|ΔH\|, м`)** | `alt_err_m` | Средняя абсолютная ошибка по высоте на тренировочных эпизодах (включая сложные манёвры и `hard_spawn`). |
| **Ошибка скорости (`\|ΔV\|, м/с`)** | `spd_err_ms` | Средняя абсолютная ошибка по приборной скорости (IAS). |
| **Ошибка курса (`\|ΔHDG\|, °`)** | `hdg_err_deg` | Средняя абсолютная ошибка по курсу. |
| **Энтропия политики (`entropy`)** | `entropy` | Мера случайности действий (`-2.8…-1.5` — нормальная фокусировка; резкий рост к `0` и выше — «взрыв» шума, политика теряет управление). |
| **KL шага PPO (`approx_kl`)** | `approx_kl` | Величина изменения политики за один апдейт. Ориентир — около `target_kl` (`0.01`). Значение `< 0.001` при активном `adapt_lr` говорит об очень малом шаге, `> 0.03` — о слишком агрессивном. |
| **Тайминги апдейта (`мс`)** | `rollout_ms`, `update_ms` | Время сбора rollout на GPU и время PPO-обновления весов за один апдейт. При `--separate-vf` `update_ms` выше примерно в 1.5 раза. |
| **Eval: общий score и по этапам** | `score`, `results[stage].success` | Общий средний `eval score` (жирная зелёная линия) и доля успешных эпизодов по каждому этапу `s1…s7` (цветные линии). Главный критерий реального качества политики. |
