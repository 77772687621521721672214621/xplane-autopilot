# Руководство пользователя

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
python -m autopilot sim     # Быстрая проверка физики и среды
```

---

## 2. Консольный интерфейс (TUI)

Запуск:

```bash
python -m autopilot         # или python -m autopilot tui
```

Управление с клавиатуры (`?` открывает справку внутри интерфейса):

| Клавиша | Действие |
|---|---|
| `Tab` / `Shift-Tab`, `1`–`6` | Переключение вкладок |
| `s` | Запустить обучение с параметрами из вкладки Config |
| `p` | Пауза / продолжение (срабатывает после текущего обновления PPO) |
| `x` / `X` | Плавная остановка с сохранением `latest.pt` |
| `K` | Принудительное завершение (`kill -9`, с подтверждением, без сохранения) |
| `e` | Запустить оценку (eval) сейчас |
| `c` | Сохранить чекпоинт сейчас |
| `[` / `]` | Понизить / повысить этап curriculum |
| `a` | Включить / выключить auto-curriculum |
| `q` | Выход (можно отсоединиться, оставив обучение в фоне, или остановить его) |

### Вкладки TUI

1. **Dashboard** — прогресс, скорость (`steps/s`), ETA, текущий этап, графики потерь, энтропия, KL, история наград и последние события.
2. **Config** — параметры запуска. `Enter` — редактировать, `Space` — переключить флаг, `d` — сбросить к значению по умолчанию. Параметры со звёздочкой (`*`) применяются на лету к запущенному обучению.
3. **Curriculum** — этапы обучения и последний результат оценки. `Enter` — переключиться на выбранный этап.
4. **Eval** — метрики оценки по этапам (успех, выживаемость, ошибки по высоте, скорости и курсу).
5. **Runs** — список запусков в `runs/`. `Enter` — подключиться, `R` — продолжить с `latest.pt`, `N` — создать новый.
6. **Logs** — живой просмотр `train.log` (`f` — автопрокрутка).

Тренер работает как отдельный фоновый процесс: закрытие TUI (через detach) его не останавливает. При повторном запуске TUI автоматически подключится к активному процессу.

---

## 3. Веб-пульт

```bash
python -m autopilot web --host 0.0.0.0 --port 8080
```

Для режима только инференса (без вкладок обучения):

```bash
python -m autopilot web --host 0.0.0.0 --port 8080 --no-train
```

На вкладке дашборда веб-пульта есть подсказки по весам наград: система анализирует последние `reward_terms` из `metrics.jsonl` и предлагает небольшие корректировки в пределах `REWARD_BOUNDS`. Они не применяются автоматически — изменения отправляются только по нажатию кнопки.

---

## 4. Запуск из командной строки (без UI)

```bash
# Обучение
python -m autopilot train --run-name myrun --device cuda:0 --start-stage 1 --total-timesteps 5000000

# Продолжение обучения
python -m autopilot train --run-name myrun --resume auto

# Оценка чекпоинта
python -m autopilot eval --checkpoint runs/myrun/checkpoints/latest.pt --stages 1 --num-envs 256

# Сравнение двух чекпоинтов на Sim-to-Real сценариях
python -m autopilot compare --a runs/a/checkpoints/best.pt --b runs/b/checkpoints/best.pt

# Бенчмарк посадки: PPO против PID
python -m autopilot bench --checkpoint runs/myrun/checkpoints/best.pt

# Построение графиков из JSONL-лога
python -m autopilot plot --log runs/myrun/metrics.jsonl
```

Полный список флагов любой команды доступен через `-h`, например: `python -m autopilot train -h`.

### Размер батча (`num_envs`)

При `num_envs = 0` выбирается `1024` на GPU и `128` на CPU. Можно увеличить до `2048` или `4096` и сравнить `steps/s` на дашборде.

---

## 5. Мост к X-Plane 11 и миссии

Подключение к X-Plane 11 по UDP (`RREF` или плагин `XPlaneConnect`). По умолчанию используется безопасный режим наблюдения `--shadow` (только чтение телеметрии без отправки управляющих воздействий):

```bash
python -m autopilot bridge --checkpoint runs/myrun/checkpoints/best.pt --shadow
```

Для запуска полного сценария полёта (`Goal → ILS → Rollout`) используется диспетчер миссий:

```bash
python -m autopilot mission -h
```

---

## 6. Структура папки запуска (`runs/<name>/`)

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

## 7. Частые проблемы

| Симптом | Что делать |
|---|---|
| Статус `CRASHED` | Откройте вкладку **Logs** (`6`) или файл `runs/<name>/train.log` — там будет traceback. |
| `torch.cuda.is_available()` возвращает `False` | Проверьте драйвер NVIDIA и соответствие версии PyTorch вашей CUDA. |
| `no kernel image is available` | Установлен PyTorch новее `2.14` без поддержки Pascal (`sm_60`). Переустановите `torch==2.14.1` с `cu126`. |
| Не хватает памяти (OOM) | Уменьшите `num_envs` или `minibatch_size`. |
| `Loss` стал `NaN` | Остановите обучение, уменьшите `lr`, проверьте `entropy` и `approx_kl`. |
| Этап не переключается сам | Уменьшите `advance_success` на лету или переключите этап вручную клавишей `]`. |
| Битые символы рамок в TUI | Используйте UTF-8 локаль (`LANG=en_US.UTF-8`). |
| Ошибка «Terminal too small» | Увеличьте окно терминала (минимум `72×20`). |
