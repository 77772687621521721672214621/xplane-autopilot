# Автономный виртуальный пилот Cessna 172SP

**Версия проекта:** 0.2.0  
**Текущая цель:** обучение агента устойчивому горизонтальному полёту (Stage 1) в GPU-векторизованной 6-DoF симуляции с локальным веб-пультом и опциональным Ollama/Qwen-супервайзером.  
**Алгоритм:** PPO (Proximal Policy Optimization, tanh-squashed Gaussian), PyTorch (строго `float32`, без `bfloat16` и `torch.compile`).  
**Целевая конфигурация:** NVIDIA Tesla P100 12 GB (`sm_60`, Pascal) + слабый CPU (например, Intel Xeon E3-1240).

> [!IMPORTANT]
> Это исследовательский проект **только для компьютерной симуляции**. Он не является сертифицированным автопилотом и не предназначен для управления настоящим самолётом или реальным оборудованием. На текущем этапе связь с X-Plane 11 (`autopilot.bridge.xplane`) имеет статус `planned` и ещё не реализована: агент учится в изолированной 6-DoF модели.

---

## 1. Вычисления на GPU (почему слабый CPU не тормозит обучение)

Вся тренировочная петля (`BatchedFlightDynamics`, `GoalFlightEnv`, `ActorCriticNet`, буферы rollout, расчёт GAE и `ppo_update`) целиком живёт в VRAM видеокарты (`cuda:0`):

- при `num_envs = 0` и `minibatch_size = 0` на GPU с `VRAM >= 10 GiB` (Tesla P100 12 GB) автоматически выбираются **`num_envs = 2048`** и **`minibatch_size = 16384`** (итого батч `2048 × 64 = 131 072` шагов на update);
- на GPU с `VRAM < 10 GiB` автовыбор ставит `1024` / `8192`, на CPU — `128` / `8192`;
- `autopilot/check.py` и `check_cuda_arch()` проверяют поддержку `sm_60`, принудительно включают `torch.float32`, отключают `torch.compile` (`TORCH_COMPILE_DISABLE=1`, `torch._dynamo.config.disable = True`) и отключают `bfloat16`/autocast/TF32;
- в горячем цикле `GoalFlightEnv` кэшируются тензор весов `_track_w` и пустые тензоры `_empty_f` / `_empty_l`, а `ppo.py` накапливает `reward_terms` в предвыделенном GPU-тензоре `[num_terms]` с единственным `.cpu()` в конце rollout-окна.

> [!TIP]
> Если вы запускаете **Ollama с Qwen ~8B** на той же Tesla P100 12 GB одновременно с обучением PPO, модель займёт ~5.5–6.5 GB VRAM, а обучение `num_envs = 2048` — менее ~0.5 GB VRAM. Если Ollama всё же упрётся в память, уменьшите `--num-envs 1024` или ограничьте контекст в Ollama.

---

## 2. Быстрый старт (Debian / Arch Linux + Tesla P100)

### 2.1. Установка и проверка сервера

```bash
# Безопасное копирование с локальной машины на Debian-сервер (не трогает .venv и runs/ на сервере):
./scripts/sync_server.sh user@server-ip ~/xplane-autopilot

# На сервере (Debian без монитора, нужна ветка драйвера NVIDIA 560..580; 590+ отбросила Pascal):
# sudo apt install --no-install-recommends nvidia-driver firmware-misc-nonfree nvidia-kernel-dkms nvidia-persistenced
./scripts/check_debian_p100.sh
./scripts/install_p100.sh
source .venv/bin/activate
```

Проверка совместимости GPU (`sm_60`, `float32`, `torch.compile` отключён) и тестов:

```bash
python -m autopilot check
python -m autopilot.sim.physics_report
python -m autopilot test
```

### 2.2. Запуск локального веб-пульта управления

Веб-пульт реализован на стандартной библиотеке Python (`http.server.ThreadingHTTPServer`), без внешних CDN и сторонних веб-фреймворков:

```bash
./scripts/web.sh
# или вручную:
python -m autopilot web --host 0.0.0.0 --port 8080
```

Откройте в браузере `http://127.0.0.1:8080` (или `http://<ip-сервера>:8080`).

Что есть в веб-пульте (опрос каждые 1.5 сек):
- **Верхняя панель:** выбор прогона, статус, PID, текущий Stage, прогресс-бар, SPS, загрузка / VRAM / температура GPU (`nvidia-smi`), кнопки `Start / Pause / Resume / Save / Eval / Stop / Kill`.
- **Телеметрия и графики:** карточки метрик и SVG-графики (`ep_return`, `success`, ошибки `|alt|`, `|spd|`, `|hdg|`, `entropy`, `approx_kl`, `value_loss`, `explained_var`) + столбчатая диаграмма `reward_terms`.
- **PPO и Curriculum:** изменение живых параметров через `control.jsonl` с кнопками `×0.5 / ×0.8 / ×1.25 / ×2.0`, переключатель `Stage 1..5`, форма запуска нового или продолжения существующего прогона.
- **Веса награды:** редактирование всех `REWARD_BOUNDS` (включая `w_vz`), пресеты и пакетная отправка в `control.jsonl`.
- **Qwen-супервайзер:** кнопка **«Подключить Qwen (~8B) и запустить»**, выбор URL и модели Ollama (`/api/tags`), тумблер `Off / Dry-Run / Auto-Apply`, кнопка «Вызвать сейчас», лента `agent.jsonl` и `changes.jsonl` с откатом конкретных правок.
- **Чекпоинты и Логи:** список `checkpoints/*.pt` с `Rollback`, `Eval`, кнопкой **«Траектория»** (16-секундный замкнутый прогон с SVG-графиками высоты/скорости, крена/тангажа и рулей) и живым `train.log` с фильтром.

#### REST API веб-пульта

| Метод и путь | Назначение |
|---|---|
| `GET /` | Одностраничный тёмный веб-интерфейс |
| `GET /api/system` | Статус `nvidia-smi`, список моделей Ollama `/api/tags`, описания `PARAMS` и `REWARD_BOUNDS` |
| `GET /api/runs` | Список всех прогонов в `runs/` |
| `GET /api/run/<name>/state` | Состояние, последние 300 train-записей, evals, события, чекпоинты, `agent_status`, `agent.jsonl`, `changes.jsonl` |
| `GET /api/run/<name>/log?lines=200` | Хвост `train.log` |
| `POST /api/run/launch` | Запуск нового или `--resume auto` прогона |
| `POST /api/run/<name>/control` | Команды в `control.jsonl` (`pause`, `resume`, `save`, `eval`, `stop`, `sigterm`, `kill`, `stage`, `set`, `reward`, `load`, `eval_checkpoint`) |
| `POST /api/run/<name>/agent` | Управление `AgentRunner` (`auto_connect`, `start`, `stop`, `mode`, `config`, `run_cycle`, `revert`) |

---

## 3. CLI-запуск обучения и оценки

### 3.1. Обучение (Stage 1)

```bash
# Скрипт этапа 1
./scripts/train_level_flight.sh

# Или напрямую (автовыбор 2048 envs / 16384 minibatch на P100)
python -m autopilot train \
  --run-name level_flight_v001 \
  --device cuda:0 \
  --start-stage 1 \
  --no-auto-curriculum \
  --total-timesteps 5000000 \
  --eval-interval 10 \
  --save-interval 10
```

Для экспериментального старта с этапов `2..5` требуется явный флаг `--allow-unvalidated-stage` (в обычном режиме `core.py` блокирует старт не с Stage 1).

### 3.2. Оценка чекпоинта

```bash
python -m autopilot eval \
  --checkpoint runs/level_flight_v001/checkpoints/latest.pt \
  --stages 1 \
  --num-envs 256 \
  --device cuda:0 \
  --seed 20261112
```

### 3.3. Консольный TUI

```bash
./scripts/tui.sh
# или: python -m autopilot tui
```

---

## 4. Супервайзер на локальной Ollama (Qwen ~7B/8B)

Поднимите локальный сервер Ollama и загрузите модель (например `qwen2.5:7b-instruct` или `qwen3:8b`):

```bash
ollama serve
ollama pull qwen2.5:7b-instruct
# или: ollama pull qwen3:8b
```

Затем либо нажмите **«Подключить Qwen (~8B) и запустить»** на вкладке **Qwen-супервайзер** в веб-пульте, либо запустите из терминала:

```bash
python -m autopilot agent \
  --run level_flight_v001 \
  --url http://127.0.0.1:11434/v1 \
  --model qwen2.5:7b-instruct
# добавить --apply для реального применения правок (иначе dry-run)
```

Особенности работы супервайзера:
- получает в `get_status` средние за 10 апдейтов значения всех `reward_terms` из `metrics.jsonl`, а в `get_trend` — `ep_length`, `alt_err_m`, `spd_err_ms`, `hdg_err_deg`, `kl_early_stop`, `approx_kl`, `entropy`, `value_loss`, `explained_var`;
- при текущем нулевом значении параметра/веса (`cur == 0`) агенту разрешён первый шаг вверх в диапазоне `[0, 0.1 * (hi - lo)]`, далее действует мультипликативный лимит (`REWARD_MAX_RATIO = 2.0` / `MAX_RATIO`) и пауза в `5` апдейтов между правками одного параметра;
- фоновый контроллер `AgentController` / `AgentRunner` пишет `<run>/agent_status.json`, позволяет переключать `dry-run / apply` на лету, вызывать цикл принудительно и откатывать конкретные записи из `changes.jsonl`.

---

## 5. Справочник всех параметров

### 5.1. Параметры обучения и CLI (`autopilot/rl/config.py`)

| Параметр | По умолчанию | Live | Описание |
|---|---:|:---:|---|
| `run_name` | `""` | — | Имя папки прогона в `runs/` (пусто = timestamp) |
| `runs_dir` | `"runs"` | — | Корневой каталог прогонов |
| `resume` | `""` | — | Путь к `.pt` или `'auto'` для `latest.pt` |
| `seed` | `1` | — | Начальное зерно генератора |
| `device` | `""` | — | `cuda:0` / `cpu` (пусто = автовыбор) |
| `total_timesteps` | `50_000_000` | — | Общий бюджет шагов среды |
| `max_updates` | `0` | — | Лимит PPO-апдейтов за сессию (`0` = без лимита) |
| `num_envs` | `0` | — | Параллельные среды (`0` = авто: `2048` GPU `>=10 GiB`, `1024` GPU, `128` CPU) |
| `num_steps` | `64` | — | Длина rollout на одну среду |
| `epochs` | `4` | — | Число эпох оптимизации на rollout |
| `minibatch_size` | `0` | — | Размер мини-батча (`0` = авто: `16384` GPU `>=10 GiB`, `8192` иначе) |
| `lr` | `3e-4` | `*` | Learning rate (`[1e-6, 1e-3]`) |
| `anneal_lr` | `False` | — | Линейное затухание `lr` до `0` |
| `gamma` | `0.995` | — | Фактор дисконтирования |
| `gae_lambda` | `0.97` | — | Параметр GAE |
| `clip_coef` | `0.2` | `*` | Клиппинг PPO (`[0.05, 0.4]`) |
| `ent_coef` | `0.005` | `*` | Вес энтропии (`[0.0, 0.05]`) |
| `vf_coef` | `0.5` | `*` | Вес функции ценности (`[0.1, 2.0]`) |
| `max_grad_norm` | `0.5` | — | Клиппинг нормы градиента |
| `target_kl` | `0.03` | `*` | Порог KL early-stop по эпохе (`[0.0, 0.1]`, `0` = выкл) |
| `hidden` | `"256,256"` | — | Размеры скрытых слоёв MLP |
| `start_stage` | `1` | — | Стартовый этап curriculum (`1..5`) |
| `allow_unvalidated_stage` | `False` | — | Разрешить старт со стадий `2..5` (`--allow-unvalidated-stage`) |
| `auto_curriculum` | `True` | `*` | Автопереход на следующий этап после успешного eval |
| `advance_success` | `0.85` | `*` | Порог `success` для перехода (`[0.5, 0.99]`) |
| `min_stage_steps` | `3_000_000` | `*` | Минимум шагов на этапе (`[0, 50_000_000]`) |
| `mix_current` | `0.5` | `*` | Доля эпизодов текущего этапа (`[0.2, 1.0]`) |
| `noise_scale` | `1.0` | — | Множитель шума датчиков |
| `eval_interval` | `25` | `*` | Частота eval в апдейтах (`[1, 500]`) |
| `eval_envs` | `128` | — | Число сред для оценки |
| `save_interval` | `20` | `*` | Частота сохранения `latest.pt` (`[1, 500]`) |

### 5.2. Параметры среды `GoalEnvConfig` (`autopilot/sim/goal_env.py`)

| Параметр | По умолчанию | Диапазон (`REWARD_BOUNDS`) | Описание |
|---|---:|---|---|
| `max_episode_steps` | `400` | — | Длина эпизода (`16 с` при 25 Гц) |
| `tol_alt` | `20.0` | — | Допуск по высоте (м) для `goal_bonus` и `success` |
| `tol_spd` | `3.0` | — | Допуск по скорости (м/с) |
| `tol_hdg_deg` | `8.0` | — | Допуск по курсу (°) |
| `stage1_trim_prob` | `0.5` | — | Вероятность триммированного старта на Stage 1 (иначе возмущение `0.35`) |
| `w_alt` | `1.0` | `[0.0, 5.0]` | Вес ошибки высоты |
| `w_spd` | `0.5` | `[0.0, 3.0]` | Вес ошибки скорости |
| `w_hdg` | `1.0` | `[0.0, 5.0]` | Вес ошибки курса |
| `w_progress` | `5.0` | `[0.0, 20.0]` | Вес потенциального прогресса по ошибкам |
| `w_goal_bonus` | `0.5` | `[0.0, 3.0]` | Бонус за шаг в пределах всех допусков |
| `w_phi` | `1.0` | `[0.0, 5.0]` | Штраф за крен вне разворота |
| `w_theta` | `2.0` | `[0.0, 10.0]` | Штраф за тангаж вне набора/снижения |
| `w_bank_excess` | `10.0` | `[0.0, 20.0]` | Штраф за превышение допустимого крена |
| `w_pitch_excess` | `10.0` | `[0.0, 20.0]` | Штраф за превышение допустимого тангажа |
| `w_beta` | `3.0` | `[0.0, 10.0]` | Штраф за скольжение `beta` |
| `w_rates` | `0.25` | `[0.0, 2.0]` | Штраф за угловые скорости `p, q, r` |
| `w_rate_excess` | `2.0` | `[0.0, 10.0]` | Штраф за превышение безопасных угловых скоростей |
| `w_smooth` | `0.15` | `[0.0, 1.0]` | Штраф за резкие изменения действий |
| `w_vz` | `1.2` | `[0.0, 10.0]` | Штраф за отклонение вертикальной скорости от целевой |
| `survival_bonus` | `0.5` | `[0.0, 3.0]` | Базовая награда за выживание на шаге |
| `terminal_penalty` | `20.0` | `[0.0, 200.0]` | Штраф при аварийном завершении эпизода |

---

## 6. Статус и дорожная карта к X-Plane 11 (Cessna 172SP G1000)

- **Готово сейчас:** GPU-симулятор воздушного полёта (`dynamics.py` + `goal_env.py`), PPO-обучение и оценка (`ppo.py` + `evaluate.py`), TUI и веб-пульт управления (`tui.py` + `web.py`), Ollama/Qwen-супервайзер (`supervisor.py` + `tools.py`).
- **Пока не реализовано:** модель земли/шасси/закрылков/полосы, задачи взлёта и захода на посадку по ILS, диспетчер миссий (`flight_manager`).
- **Экспериментальный UDP-мост X-Plane 11:** `python -m autopilot bridge --checkpoint <путь.pt> --host 127.0.0.1` (по умолчанию только чтение `--shadow`; `--control` включает передачу команд с автосбросом `override`). Для подготовки к сетевой задержке X-Plane используйте `--action-delay 1` или `2`.
- **Ollama на P100 12 GB:** запускайте `OLLAMA_CONTEXT_LENGTH=4096 ollama serve` и проверяйте `ollama ps` (`100% GPU`).
- **Подробнее об архитектуре:** см. [docs/ARCHITECTURE_RU.md](docs/ARCHITECTURE_RU.md) и [docs/MANUAL.md](docs/MANUAL.md).
