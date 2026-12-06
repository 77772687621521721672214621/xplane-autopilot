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
# Пульт полёта в X-Plane (локально на ПК, http://127.0.0.1:1489)
python -m autopilot infer

# Веб-пульт обучения (на сервере с GPU, http://127.0.0.1:8080)
python -m autopilot web --host 0.0.0.0 --port 8080

# Консольный TUI
python -m autopilot tui
```

---

## Основные команды CLI

Единая точка входа: `python -m autopilot <команда> [опции]`.

| Команда | Назначение |
|---|---|
| `tui` | Консольный интерфейс (по умолчанию) |
| `web` | Веб-пульт управления обучением |
| `infer` | Локальный пульт полёта в X-Plane (`http://127.0.0.1:1489`) с живыми задатчиками |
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
python -m autopilot bridge --checkpoint goal_best_07156.pt --transport xpc --xpc-port 49009 --control --alt 1000 --ias 55 --hdg 67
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

## Документация

Подробные руководства находятся в каталоге [`docs/`](docs/README.md):

- [Быстрый старт (RU)](docs/START_HERE_RU.md)
- [Руководство пользователя](docs/MANUAL.md)
- [Архитектура проекта (RU)](docs/ARCHITECTURE_RU.md)
