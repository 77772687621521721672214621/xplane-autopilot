# X-Plane Autopilot (Cessna 172S Skyhawk SP)

Автономный ИИ-пилот для **Cessna 172S Skyhawk SP** в **X-Plane 11**, обученный методом **PPO** (PyTorch) в собственной векторизованной 6-DoF физике на GPU.

> [!IMPORTANT]
> Проект предназначен **исключительно для авиасимулятора**. Не является сертифицированным автопилотом и не предназначен для реальной авиации.

---

## Архитектура инференса

Пилот состоит из **трёх специализированных нейросетей** в `models/` и единого in-process роутера ([`autopilot/bridge/router.py`](autopilot/bridge/router.py)), который держит постоянный 25 Гц цикл обмена с X-Plane и плавно переключает фазы полёта:

| Модель | Файл | Назначение |
|---|---|---|
| Взлёт | `models/takeoff.pt` | Разбег по оси ВПП, отрыв, набор до 120 м AGL |
| Маршрут | `models/cruise.pt` | Удержание высоты / скорости / курса (ALT / IAS / HDG) и полёт по точкам |
| Посадка | `models/ils_landing.pt` | Захват LOC/GS, снижение по глиссаде, выравнивание (flare), касание |

```text
TAKEOFF ──▶ CRUISE / TRANSIT (точки маршрута или точка входа в створ)
               │
               ▼
         ILS_APPROACH ──▶ FLARE ──▶ ROLLOUT ──▶ LANDED
               │
               └── (отклонение / кнопка «2-й круг») ──▶ GO_AROUND ──▶ TRANSIT
```

### Возможности пульта «Пилот» (`python -m autopilot infer`)

- **Один процесс, без перезапусков и утечек памяти**: модели и справочник ВПП (`apt.dat`) загружаются один раз при старте; все буферы в памяти имеют фиксированный размер, запись JSONL-логов включается отдельной кнопкой.
- **Режим Standby + тумблер `AP MASTER`**: пульт сразу подключается к X-Plane и показывает живую телеметрию без захвата управления. Включение/выключение `override` (или клавиша **`Esc`**) происходит мгновенно и без рывка.
- **Живой веб-кокпит (SSE 8 Гц, без внешних зависимостей)**:
  - кнопки режимов: **Взлёт**, **Лететь**, **Посадить**, **Держать** (Sync), **По точкам**, **2-й круг**;
  - задатчики **ALT / IAS / HDG** применяются на лету, переключение единиц **`м / м/с` ↔ `ft / kt`**;
  - **2D-навигация (Canvas)**: самолёт, полоса, ось захода, точка входа в створ (`GATE`), след полёта и добавление точек маршрута кликом по карте;
  - **авиагоризонт + стрелки LOC/GS** и индикаторы рулей/газа;
  - **автоопределение и поиск ВПП** из `apt.dat` X-Plane (список ближайших полос + поиск по ICAO/названию + смена на лету).
- **Аварийный конверт (`SAFE`)**: при угрозе сваливания, критическом крене/тангаже или малой высоте над землёй (AGL) автоматически снимает `override` и переводит роутер в `Standby`.

---

## Быстрый старт

### 1. Установка

Требуется Python 3.10+ и PyTorch (CPU достаточно для инференса; GPU нужен для обучения).

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch
pip install -r requirements.txt
```

Для сервера с NVIDIA Tesla P100 (`sm_60`): `./scripts/install_p100.sh`.

### 2. Проверка окружения

```bash
python -m autopilot check   # PyTorch / CUDA
python -m autopilot test    # модульные тесты
```

### 3. Полёт в X-Plane 11

1. Запустите **X-Plane 11** с **Cessna 172SP** и включённым плагином **XPlaneConnect** (UDP `49009`, основной канал) либо встроенным UDP `RREF` (`49000`).
2. Запустите пульт:

```bash
python -m autopilot infer
# Открыть в браузере: http://127.0.0.1:1489
# Для доступа с телефона/планшета в локальной сети:
python -m autopilot infer --host 0.0.0.0 --port 1489
```

Если X-Plane установлен в нестандартный каталог, укажите его для чтения `apt.dat`:
```bash
export XPLANE_DIR="/путь/к/X-Plane 11"
```

Подробная шпаргалка по полётам и разбору ситуаций: [docs/RUN_INFERENCE_RU.md](docs/RUN_INFERENCE_RU.md).

---

## Команды CLI

Единая точка входа: `python -m autopilot <команда> [опции]`.

| Команда | Назначение |
|---|---|
| `infer` | Веб-кокпит и роутер инференса для X-Plane 11 (`http://127.0.0.1:1489`) |
| `mission` | CLI-диспетчер миссии (встроенный 6-DoF симулятор или прямой запуск в X-Plane) |
| `bridge` | Низкоуровневый UDP-мост к X-Plane 11 (`--shadow` / `--control`) |
| `fly` | Быстрый полёт goal-политики во встроенном симуляторе по задатчикам |
| `train` | Обучение PPO (`python -m autopilot train -h`) |
| `eval` | Оценка чекпоинта на наборе сценариев |
| `bc` | Behavioral Cloning по JSONL-логу из X-Plane |
| `compare` | Сравнение двух чекпоинтов на одинаковых Sim-to-Real сценариях |
| `bench` | Бенчмарк посадки: PPO против классического PID |
| `plot` | Построение PNG-графиков полёта из JSONL-лога |
| `web` | Веб-пульт управления обучением |
| `tui` | Консольный TUI-монитор |
| `check` | Проверка PyTorch / CUDA |
| `test` | Прогон всех модульных тестов |

### Автономная проверка миссии без X-Plane

```bash
python -m autopilot mission \
  --goal-checkpoint models/cruise.pt \
  --ils-checkpoint models/ils_landing.pt \
  --dist 4800 --lat 220 --hdg -25 --crosswind 3
```

---

## Структура проекта

```text
xplane-autopilot/
├── autopilot/
│   ├── bridge/
│   │   ├── router.py     # Единый in-process роутер 25 Гц (Standby / AP Master / SSE)
│   │   ├── mission.py    # Конечный автомат фаз полёта (Takeoff → Cruise → ILS → Rollout)
│   │   ├── runways.py    # Индекс и поиск ВПП из apt.dat X-Plane (с RAM- и gzip-кэшем)
│   │   ├── trim.py       # Интегральная доводка курса и высоты
│   │   └── xplane.py     # UDP-клиенты XPlaneConnect (GETD/DREF) и RREF/DREF
│   ├── rl/               # PPO, BC, политики, метрики, оценка, графики, takeoff_pilot
│   ├── sim/              # Векторизованная 6-DoF физика, CUDA-ядро RK4, среды обучения
│   ├── ui/               # Веб-кокпит (infer.py, infer_page.py), пульт обучения (web.py) и TUI
│   ├── check.py          # Диагностика PyTorch / CUDA
│   └── cli.py            # Точка входа `python -m autopilot`
├── docs/                 # Документация (см. docs/README.md)
├── models/               # Финальные веса (не в git): takeoff.pt, cruise.pt, ils_landing.pt
├── scripts/              # Утилиты установки и запуска (install_p100.sh, silence_xpc_log.sh и др.)
├── tests/                # Модульные тесты (unittest)
└── requirements.txt      # Зависимости Python (кроме PyTorch)
```

---

## Документация

- [docs/RUN_INFERENCE_RU.md](docs/RUN_INFERENCE_RU.md) — шпаргалка по запуску ИИ-пилота в X-Plane 11
- [docs/ARCHITECTURE_RU.md](docs/ARCHITECTURE_RU.md) — архитектура физики, обучения и моста
- [docs/MANUAL.md](docs/MANUAL.md) — руководство по обучению и CLI
