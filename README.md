# X-Plane Autopilot (Cessna 172S Skyhawk SP)

Исследовательский проект автономного виртуального пилота для **Cessna 172S Skyhawk SP (G1000)** на базе обучения с подкреплением (**PPO**, PyTorch) с собственной векторизованной 6-DoF физикой на GPU и мостом к **X-Plane 11**.

> [!IMPORTANT]
> Проект предназначен **исключительно для компьютерной симуляции**. Он не является сертифицированным автопилотом и не предназначен для управления реальными воздушными судами или оборудованием.

---

## Возможности

- **GPU-ускоренная 6-DoF физика (`autopilot/sim/`)** — батчевая динамика полёта (`BatchedFlightDynamics`) и fused CUDA-ядро RK4 (`cuda_dynamics.cu`), позволяющие симулировать тысячи сред параллельно в VRAM (оптимизировано под `float32`, включая NVIDIA Tesla P100 `sm_60`).
- **Обучение с подкреплением (`autopilot/rl/`)** — PPO (tanh-squashed Gaussian) с curriculum learning (этапы от удержания горизонтального полёта до разворотов, захода на посадку по ILS, взлёта и Sim-to-Real адаптации), поведенческим клонированием (`bc`) по логам X-Plane и автоматическим восстановлением при деградации метрик.
- **Мост к X-Plane 11 (`autopilot/bridge/`)** — UDP-взаимодействие через `RREF` или плагин `XPlaneConnect` с поддержкой безопасного режима наблюдения (`--shadow`), диспетчером миссий (`Goal → ILS → Rollout`) и записью телеметрии в JSONL.
- **Веб-пульт и TUI (`autopilot/ui/`)** — локальный веб-интерфейс на стандартной библиотеке Python (`http.server.ThreadingHTTPServer`, без внешних зависимостей) и консольный TUI для мониторинга обучения, управления полётом, запуска тестов и скачивания чекпоинтов.

---

## Быстрый старт

### 1. Установка

Требуется Python 3.10+ и PyTorch под вашу конфигурацию GPU/CPU (см. [requirements.txt](requirements.txt)).

```bash
# Клонирование и создание окружения
python -m venv .venv
source .venv/bin/activate

# Установка PyTorch (пример для Tesla P100 / CUDA 12.6)
./scripts/install_p100.sh

# Или вручную для своей системы:
# pip install torch --index-url https://download.pytorch.org/whl/cu126
# pip install -r requirements.txt
```

### 2. Проверка окружения и тесты

```bash
python -m autopilot check   # Проверка PyTorch, CUDA и архитектуры GPU
python -m autopilot test    # Прогон модульных тестов (tests/)
python -m autopilot sim     # Быстрый дымовой тест физики и среды
```

### 3. Запуск пульта инференса (полёт в X-Plane) и обучения

```bash
# Пульт «Пилот» в X-Plane (локально на ПК, http://127.0.0.1:1489):
# кнопки Взлёт / Лететь / Посадить / Стоп, полоса берётся из X-Plane сама
python -m autopilot infer

# Взлёт с ВПП одной командой (полоса — по координатам из apt.dat; можно --rwy USSS/26R)
python -m autopilot mission --goal-checkpoint models/cruise.pt \
  --ils-checkpoint models/ils_landing.pt --takeoff-checkpoint models/takeoff.pt \
  --xplane --control --transport xpc --xpc-port 49009 \
  --action takeoff --alt 800 --ias 46

# Веб-пульт обучения (на сервере с GPU, http://127.0.0.1:8080)
python -m autopilot web --host 0.0.0.0 --port 8080

# Консольный TUI
python -m autopilot tui
```

Готовые финальные модели — ровно три, в `models/`: `takeoff.pt` (взлёт), `cruise.pt` (маршрут
по задатчикам ALT/IAS/HDG), `ils_landing.pt` (заход, выравнивание, касание). Пульт `infer`
подставляет их по умолчанию и не запускает полёт, если нужной модели не хватает.
Полосу пилот находит сам: `apt.dat` X-Plane + координаты самолёта (`autopilot/bridge/runways.py`).
Подробная инструкция по запуску — [docs/RUN_INFERENCE_RU.md](docs/RUN_INFERENCE_RU.md).

---

## Основные команды CLI

Единая точка входа: `python -m autopilot <команда> [опции]`.

| Команда | Назначение |
|---|---|
| `tui` | Консольный интерфейс (по умолчанию) |
| `web` | Веб-пульт управления обучением |
| `infer` | Пульт «Пилот» в X-Plane (`http://127.0.0.1:1489`): Взлёт / Лететь / Посадить / Стоп, маршрут по точкам |
| `fly` | Быстрый полёт в штатном симуляторе (без X-Plane) |
| `train` | Обучение PPO без UI (`python -m autopilot train -h` для списка флагов) |
| `eval` | Оценка чекпоинта на наборе целевых сценариев |
| `bc` | Дообучение политики (Behavioral Cloning) по JSONL-логу из X-Plane |
| `compare` | Сравнение двух чекпоинтов на одинаковых Sim-to-Real сценариях |
| `bench` | Стресс-бенчмарк посадки: PPO против классического PID-регулятора |
| `plot` | Построение PNG-графиков полёта из JSONL-лога или eval-траектории |
| `bridge` | UDP-мост к X-Plane 11 (`RREF` или `XPlaneConnect`, по умолчанию `--shadow`) |
| `mission` | Диспетчер миссии (`Goal → ILS → Rollout`) для симулятора и X-Plane 11 |
| `check` | Проверка PyTorch / CUDA перед обучением |
| `test` | Запуск всех модульных тестов |
| `sim` | Дымовой тест физики и среды |

### Примеры использования

```bash
# Запуск обучения с этапа 1
python -m autopilot train \
  --run-name level_flight_v001 \
  --device cuda:0 \
  --start-stage 1 \
  --total-timesteps 5000000

# Оценка сохранённого чекпоинта
python -m autopilot eval \
  --checkpoint runs/level_flight_v001/checkpoints/latest.pt \
  --stages 1 \
  --num-envs 256 \
  --device cuda:0

# Подключение к X-Plane 11 через XPlaneConnect с живыми задатчиками
python -m autopilot bridge --checkpoint models/cruise.pt --transport xpc --xpc-port 49009 --control --alt 1000 --ias 55 --hdg 67
```

---

## Структура проекта

```text
xplane-autopilot/
├── autopilot/
│   ├── bridge/         # UDP-мост к X-Plane 11 (xplane.py) и диспетчер миссий (mission.py)
│   ├── rl/             # PPO, BC, конфиги, прогноз весов, метрики, оценка, сравнение и графики
│   ├── sim/            # 6-DoF физика, CUDA-ядро RK4, среды (goal, ils, takeoff) и sim2real
│   ├── ui/             # Пульт полёта (infer.py), веб-пульт обучения (web.py, web_page.py) и TUI
│   ├── check.py        # Диагностика PyTorch / CUDA
│   └── cli.py          # Единая точка входа CLI
├── docs/               # Подробная документация (см. docs/README.md)
├── scripts/            # Вспомогательные bash/python-скрипты (установка, запуск, бенчмарки)
├── tests/              # Модульные тесты (unittest)
├── requirements.txt    # Зависимости Python (кроме PyTorch)
├── train_gpu.py        # Скрипт запуска обучения на GPU
└── evaluate.py         # Скрипт оценки
```

---

## Диагностика обучения (ILS, этап 2)

Быстрая проверка «почему этап не едет» без чтения логов:

```bash
# Оценка по этапам и причины терминации (ворота / коридор / крен / сваливание / тайм-лимит)
python -m autopilot eval --checkpoint runs/<run>/checkpoints/best.pt --stages 1 2 --num-envs 192
python scripts/diag_ils_s2.py --checkpoint runs/<run>/checkpoints/best.pt --stage 2
```

Что уже проверено на `runs/ils_v7_from_v1` (декабрь 2026):

- на этапе 2 `success` = `survival` = 0.00, но `|gs| = 12 м` (допуск 18) и `|hdg| = 7–10°`
  (порог 8°) — то есть заход по глиссаде сходится, а эпизод всё равно гибнет;
- `scripts/diag_ils_s2.py` показал единственную причину: **крен 60.5° при жёстком
  `max_roll_deg = 60`**, то есть политика сама загоняла себя в летальный крен на перехвате
  LOC (штраф `w_bank_excess` был меньше штрафа за боковое смещение);
- исправление: `w_bank_excess` 10 → 50 и `bank_turn_extra_deg` 20 → 30 (предел свободного
  крена 40° вместо 30°), `REWARD_VERSION` 11;
- при возобновлении с чекпоинта другой `REWARD_VERSION` нормировщик возврата больше **не
  обнуляется** (`autopilot/rl/ppo.py`): обнуление давало преимущества в ~2000 раз больше
  обычных, и политика разваливалась за 20 млн шагов (`s1: 1.00 → 0.00`);
- `--separate-vf` при возобновлении обязателен, если чекпоинт обучался с ним: смена
  архитектуры сбрасывает оптимизатор и голову критика;
- `--mix-current 1.0` (100 % сред на новом этапе) забывает предыдущий этап за ~20 млн шагов —
  для пробития этапа держите 0.5.

---

## Документация

Подробные руководства находятся в каталоге [`docs/`](docs/README.md):

- [Быстрый старт (RU)](docs/START_HERE_RU.md)
- [Руководство пользователя](docs/MANUAL.md)
- [Архитектура проекта (RU)](docs/ARCHITECTURE_RU.md)
