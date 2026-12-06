"""Статическая HTML-страница веб-пульта (4 вкладки, без внешних зависимостей)."""

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AUTOPILOT C172 — Control Deck</title>
<style>
:root{
  /* Полёт/X-Plane и бенчмарк вынесены в отдельный локальный пульт инференса
     (`autopilot infer --port 1489`): в пульте обучения их вкладок больше нет. */
  --bg:#0b0f16; --panel:#121824; --panel2:#182030; --border:#273246;
  --text:#e6edf7; --muted:#8b9bb4; --acc:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --bad:#ef4444;
  --mono:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;font-size:13px;line-height:1.45}
button,input,select{font:inherit;color:var(--text);background:var(--panel2);border:1px solid var(--border);border-radius:6px;padding:5px 9px}
button{cursor:pointer;transition:background .12s,border-color .12s}
button:hover{border-color:var(--acc);background:#1e293b}
button.primary{background:#0284c7;border-color:#0ea5e9;color:#fff;font-weight:600}
button.primary:hover{background:#0369a1}
button.ok{background:#15803d;border-color:#22c55e;color:#fff}
button.warn{background:#b45309;border-color:#f59e0b;color:#fff}
button.bad{background:#991b1b;border-color:#ef4444;color:#fff}
button:disabled{opacity:.45;cursor:not-allowed}
.mono{font-family:var(--mono)}
.muted{color:var(--muted)}
.app{display:grid;grid-template-rows:auto auto 1fr;min-height:100vh}
.topbar{display:flex;gap:14px;align-items:center;flex-wrap:wrap;padding:10px 16px;background:var(--panel);border-bottom:1px solid var(--border);position:sticky;top:0;z-index:20}
.brand{color:var(--acc);font-weight:800;letter-spacing:.6px}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.pill{display:inline-flex;align-items:center;gap:5px;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600;border:1px solid var(--border);background:var(--panel2);font-family:var(--mono)}
.pill.ok{color:var(--ok);border-color:rgba(34,197,94,.45)}
.pill.warn{color:var(--warn);border-color:rgba(245,158,11,.45)}
.pill.bad{color:var(--bad);border-color:rgba(239,68,68,.45)}
.pill.acc{color:var(--acc);border-color:rgba(56,189,248,.45)}
.tabs{display:flex;gap:4px;padding:8px 16px 0;background:var(--panel);border-bottom:1px solid var(--border);overflow-x:auto}
.tab{padding:8px 14px;border-radius:8px 8px 0 0;border:1px solid transparent;border-bottom:none;background:transparent;color:var(--muted);font-weight:600}
.tab.active{background:var(--bg);color:var(--acc);border-color:var(--border)}
#tab-flight,#tab-eval{display:none}
.main{padding:14px 16px;display:none}
.main.active{display:block}
.grid{display:grid;gap:12px}
.g2{grid-template-columns:repeat(auto-fit,minmax(380px,1fr))}
.g3{grid-template-columns:repeat(auto-fit,minmax(260px,1fr))}
.g4{grid-template-columns:repeat(auto-fit,minmax(160px,1fr))}
.card{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:12px}
.card h3{margin:0 0 10px;font-size:13px;color:var(--acc);display:flex;justify-content:space-between;align-items:center;gap:8px}
.kpi{background:var(--panel2);border:1px solid var(--border);border-radius:8px;padding:8px 10px}
.kpi .lbl{font-size:11px;color:var(--muted)}
.kpi .val{font-size:17px;font-weight:700;font-family:var(--mono);margin-top:2px}
svg.chart{width:100%;height:200px;display:block;background:#090d14;border:1px solid var(--border);border-radius:8px}
svg.chart.small{height:150px}
.prog-wrap{display:flex;flex-direction:column;gap:4px;min-width:240px}
.prog-bar{height:8px;background:#090d14;border:1px solid var(--border);border-radius:99px;overflow:hidden}
.prog-fill{height:100%;background:linear-gradient(90deg,#0284c7,#22c55e);width:0%;transition:width .25s}
.logbox{background:#090d14;border:1px solid var(--border);border-radius:8px;padding:10px;font-family:var(--mono);font-size:11.5px;height:430px;overflow:auto;white-space:pre-wrap;word-break:break-word}
.range{width:100%;max-width:240px}
.flash{position:fixed;bottom:14px;right:16px;padding:9px 14px;border-radius:8px;background:var(--panel2);border:1px solid var(--acc);color:var(--text);z-index:50;display:none;max-width:480px}
.flash.bad{border-color:var(--bad)}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{padding:6px 8px;border-bottom:1px solid var(--border);text-align:left;vertical-align:middle}
th{color:var(--muted);font-weight:600;font-size:11px;text-transform:uppercase}
label{color:var(--muted);font-size:12px}
@media(max-width:760px){.g2{grid-template-columns:1fr}.topbar{padding:8px}}
</style>
</head>
<body>
<div class="app">
<header class="topbar">
  <div class="brand">AUTOPILOT C172</div>
  <div class="row" style="flex:1">
    <span id="pillRun" class="pill">run: —</span>
    <span id="pillBridge" class="pill bad">X-Plane: off</span>
    <span id="pillTorch" class="pill">PyTorch: —</span>
    <span id="pillGpu" class="pill">GPU: —</span>
  </div>
  <span class="muted mono" id="clock">—</span>
</header>

<nav class="tabs" id="tabBar">
  <button class="tab active" data-tab="train">Обучение</button>
  <button class="tab" data-tab="models">Модели и загрузка</button>
  <button class="tab" data-tab="logs">Логи и Система</button>
</nav>

<!-- ==================== ПОЛЁТ / X-PLANE BRIDGE ==================== -->
<section id="tab-flight" class="main">
  <div class="grid g2">
    <div class="card">
      <h3>Мост X-Plane 11 <span id="brStatusPill" class="pill bad">off</span></h3>
      <div class="row" style="margin-bottom:8px">
        <label>Чекпоинт <select id="brCkpt" style="min-width:220px"></select></label>
        <label>Транспорт
          <select id="brTransport">
            <option value="auto" selected>auto</option>
            <option value="xpc">xpc</option>
            <option value="rref">rref</option>
          </select>
        </label>
        <label>Режим
          <select id="brMode" onchange="toggleMissionMode()">
            <option value="goal" selected>Goal (ALT/IAS/HDG)</option>
            <option value="mission">Mission + ILS</option>
          </select>
        </label>
        <label id="brIlsWrap" style="display:none">ILS-чекпоинт
          <select id="brIlsCkpt"><option value="">(PID)</option></select>
        </label>
      </div>
      <div class="row" style="margin-bottom:8px">
        <label>Порт X-Plane <input id="brPort" type="number" value="49000" style="width:86px"></label>
        <label>Порт XPC <input id="brXpcPort" type="number" value="49009" style="width:86px"></label>
        <label><input id="brShadow" type="checkbox" checked> Shadow (только чтение)</label>
        <label><input id="brNoSafety" type="checkbox"> Без защит</label>
      </div>
      <div class="grid g3" style="margin-bottom:10px">
        <label>Elev scale <span class="mono" id="brElevVal">1.00</span>
          <input id="brElev" class="range" type="range" min="0.1" max="2" step="0.05" value="1.00">
        </label>
        <label>Ail scale <span class="mono" id="brAilVal">0.85</span>
          <input id="brAil" class="range" type="range" min="0.1" max="2" step="0.05" value="0.85">
        </label>
        <label>Rud scale <span class="mono" id="brRudVal">0.65</span>
          <input id="brRud" class="range" type="range" min="0.1" max="2" step="0.05" value="0.65">
        </label>
      </div>
      <div class="row">
        <button class="primary" id="brStart" onclick="startBridge()">Запустить мост</button>
        <button class="bad" id="brStop" onclick="stopBridge()">Остановить</button>
        <span class="muted mono" id="brPid">PID —</span>
      </div>
    </div>

    <div class="card">
      <h3>Задатчики на лету</h3>
      <div class="row" style="margin-bottom:10px">
        <label>ALT, м <input id="brAlt" type="number" value="" placeholder="выкл" style="width:92px"></label>
        <label>IAS, м/с <input id="brIas" type="number" value="" placeholder="40–68" min="40" max="68" step="0.5" style="width:92px"></label>
        <label>HDG, ° <input id="brHdg" type="number" value="" placeholder="выкл" style="width:92px"></label>
        <button class="ok" onclick="applyTargets()">Применить</button>
      </div>
      <div class="grid g4">
        <div class="kpi"><div class="lbl">Высота</div><div class="val" id="telAlt">—</div></div>
        <div class="kpi"><div class="lbl">IAS</div><div class="val" id="telIas">—</div></div>
        <div class="kpi"><div class="lbl">Крен</div><div class="val" id="telRoll">—</div></div>
        <div class="kpi"><div class="lbl">Тангаж</div><div class="val" id="telPitch">—</div></div>
        <div class="kpi"><div class="lbl">Курс</div><div class="val" id="telHdg">—</div></div>
        <div class="kpi"><div class="lbl">Vz</div><div class="val" id="telVz">—</div></div>
        <div class="kpi"><div class="lbl">Elev / Ail / Rud</div><div class="val" id="telSurf">—</div></div>
        <div class="kpi"><div class="lbl">Газ</div><div class="val" id="telThr">—</div></div>
      </div>
    </div>
  </div>

  <div class="card" style="margin-top:12px">
    <h3>Телеметрия моста <span class="muted mono" id="brUpdated">—</span></h3>
    <div class="grid g2">
      <svg id="brChartH" class="chart"></svg>
      <svg id="brChartRoll" class="chart"></svg>
    </div>
  </div>
</section>

<!-- ==================== ОБУЧЕНИЕ ==================== -->
<section id="tab-train" class="main active">
  <div class="grid g2">
    <div class="card">
      <h3>Запуск / Fine-tuning</h3>
      <div class="row" style="margin-bottom:8px">
        <label>Имя прогона <input id="trRunName" placeholder="авто" style="width:180px"></label>
        <label>Чекпоинт (resume)
          <select id="trCkpt" style="min-width:210px"><option value="">(с нуля)</option></select>
        </label>
      </div>
      <div class="row" style="margin-bottom:8px">
        <label>Задача
          <select id="trTask"><option value="goal" selected>goal</option><option value="ils">ils</option><option value="takeoff">takeoff</option></select>
        </label>
        <label>Устройство
          <select id="trDevice"><option value="cuda:0" selected>cuda:0</option><option value="cpu">cpu</option></select>
        </label>
        <label>Curriculum stage <select id="trStage"></select></label>
        <label>Макс. апдейтов <input id="trUpdates" type="number" value="300" style="width:86px"></label>
        <label>Всего шагов <input id="trTotal" type="number" value="6000000000" style="width:120px"></label>
        <label>Action delay <input id="trDelay" type="number" value="3" style="width:64px"></label>
        <label>Mix current <input id="trMix" type="number" step="0.05" value="0.85" style="width:70px"></label>
      </div>
      <div class="row">
        <button class="primary" onclick="startTraining(false)">Запустить обучение</button>
        <button class="ok" onclick="startTraining(true)">Fine-tune от чекпоинта</button>
        <button class="warn" onclick="trainCmd('pause')">Пауза</button>
        <button onclick="trainCmd('save')">Сохранить</button>
        <button class="bad" onclick="trainCmd('stop')">Остановить</button>
      </div>
      <p class="muted" style="margin:8px 0 0">Fine-tune учит последний этап выбранной задачи, action delay 3 и allow-unvalidated. Curriculum goal теперь 1–7 (6–7 — перенос в X-Plane), ils/takeoff — 1–5.</p>
    </div>

    <div class="card">
      <h3>Текущий прогон <select id="trRunSelect" onchange="selectRun(this.value)"></select></h3>
      <div class="row" style="margin-bottom:8px">
        <span id="trStatePill" class="pill">idle</span>
        <span id="trStagePill" class="pill acc">curriculum —</span>
        <span id="trSps" class="pill mono">0 sps</span>
        <span id="trGpuPill" class="pill mono">GPU —</span>
      </div>
      <div class="prog-wrap">
        <div class="row" style="justify-content:space-between;font-size:11.5px">
          <span id="trProgress" class="mono">0 / 0</span>
          <span id="trUpdatesLabel" class="mono muted">updates —</span>
        </div>
        <div class="prog-bar"><div id="trProgFill" class="prog-fill"></div></div>
      </div>
      <div class="grid g2" style="margin-top:12px">
        <svg id="trChartReward" class="chart small"></svg>
        <svg id="trChartAlt" class="chart small"></svg>
        <svg id="trChartSpd" class="chart small"></svg>
        <svg id="trChartHdg" class="chart small"></svg>
        <svg id="trChartEnt" class="chart small"></svg>
        <svg id="trChartKl" class="chart small"></svg>
        <svg id="trChartMs" class="chart small"></svg>
        <svg id="trChartEval" class="chart small"></svg>
      </div>
    </div>

    <div class="card">
      <h3>Веса награды <span id="rwPill" class="pill">—</span></h3>
      <div class="row" style="margin-bottom:8px">
        <button class="primary" onclick="suggestRewards()">Прогноз весов</button>
        <button class="ok" onclick="applyRewards()">Применить введённые</button>
        <button class="warn" onclick="applySuggestedRewards()">Применить прогноз</button>
        <span class="muted" style="font-size:11.5px" id="rwScore">eval score —</span>
      </div>
      <div id="rwList" class="grid g4" style="margin-bottom:10px"></div>
      <div id="rwSuggest" class="logbox" style="height:170px">Прогноз появится здесь после нажатия «Прогноз весов».</div>
    </div>
  </div>
</section>

<!-- ==================== ТЕСТЫ И БЕНЧМАРК ==================== -->
<section id="tab-eval" class="main">
  <div class="grid g2">
    <div class="card">
      <h3>Быстрый прогон чекпоинта <span id="evState" class="pill">idle</span></h3>
      <div class="row" style="margin-bottom:8px">
        <label>Чекпоинт <select id="evCkpt" style="min-width:230px"></select></label>
        <label>ΔH, м <input id="evAlt" type="number" value="60" style="width:70px"></label>
        <label>ΔV, м/с <input id="evSpd" type="number" value="0" step="0.5" style="width:70px"></label>
        <label>ΔКурс, ° <input id="evHdg" type="number" value="0" style="width:64px"></label>
        <label><input id="evPert" type="checkbox"> Возмущение</label>
        <button class="primary" onclick="runQuickEval()">Прогнать</button>
      </div>
      <div class="grid g4">
        <div class="kpi"><div class="lbl">Success</div><div class="val" id="evSuccess">—</div></div>
        <div class="kpi"><div class="lbl">Alt hold RMSE</div><div class="val" id="evRmse">—</div></div>
        <div class="kpi"><div class="lbl">Макс. крен</div><div class="val" id="evRoll">—</div></div>
        <div class="kpi"><div class="lbl">Перерегулирование</div><div class="val" id="evOvershoot">—</div></div>
        <div class="kpi"><div class="lbl">Фин. ΔH</div><div class="val" id="evFinalAlt">—</div></div>
        <div class="kpi"><div class="lbl">Фин. ΔV</div><div class="val" id="evFinalSpd">—</div></div>
      </div>
      <svg id="evChart" class="chart" style="margin-top:12px"></svg>
      <pre id="evError" class="mono" style="white-space:pre-wrap;font-size:11.5px;color:var(--bad);margin:8px 0 0"></pre>
    </div>

    <div class="card">
      <h3>Бенчмарк ILS-посадки <span id="bmState" class="pill">idle</span></h3>
      <div class="row" style="margin-bottom:8px">
        <label>ILS-чекпоинт <select id="bmCkpt" style="min-width:220px"><option value="">(PID)</option></select></label>
        <label>Эпизодов <input id="bmEpisodes" type="number" value="100" style="width:76px"></label>
      </div>
      <div class="row" style="margin-bottom:8px">
        <label>Ветер м/с <input id="bmWind" type="number" value="8" step="0.5" style="width:70px"></label>
        <label>Сдвиг м/с <input id="bmShear" type="number" value="3.5" step="0.5" style="width:70px"></label>
        <label>Смещение, м <input id="bmLat" type="number" value="220" style="width:76px"></label>
        <button class="primary" onclick="runBenchmark()">Запустить бенчмарк</button>
      </div>
      <pre id="bmOut" class="mono" style="white-space:pre-wrap;font-size:11.5px;background:#090d14;border:1px solid var(--border);border-radius:8px;padding:10px;min-height:160px"></pre>
    </div>
  </div>
</section>

<!-- ==================== МОДЕЛИ И ЗАГРУЗКА ==================== -->
<section id="tab-models" class="main">
  <div class="card">
    <h3>Доступные чекпоинты <span class="muted mono" id="mdCount">—</span></h3>
    <p class="muted" style="margin:0 0 10px">Корневые `stage_*.pt`, `best.pt` прогонов и `autopilot_weights.pt`. Скачивание — напрямую с этого пульта.</p>
    <div class="row" style="margin-bottom:10px">
      <select id="mdCkpt" style="min-width:300px"></select>
      <button class="primary" onclick="downloadCheckpoint()">⬇ Скачать</button>
      <a id="mdLink" style="display:none"></a>
    </div>
    <table id="mdTable">
      <thead><tr><th>Модель</th><th>Размер</th><th>Изменён</th><th></th></tr></thead>
      <tbody></tbody>
    </table>
  </div>
</section>

<!-- ==================== ЛОГИ И СИСТЕМА ==================== -->
<section id="tab-logs" class="main">
  <div class="grid g2">
    <div class="card">
      <h3>Системный статус</h3>
      <div class="grid g4" id="sysGrid">
        <div class="kpi"><div class="lbl">PyTorch</div><div class="val" id="sysTorch">—</div></div>
        <div class="kpi"><div class="lbl">CUDA</div><div class="val" id="sysCuda">—</div></div>
        <div class="kpi"><div class="lbl">GPU</div><div class="val" id="sysGpu">—</div></div>
        <div class="kpi"><div class="lbl">X-Plane bridge</div><div class="val" id="sysBridge">—</div></div>
      </div>
    </div>
    <div class="card">
      <h3>Живой лог
        <span class="row">
          <select id="logSource"><option value="train">train.log</option><option value="bridge">bridge.log</option></select>
          <select id="logLines"><option>100</option><option selected>200</option><option>500</option></select>
          <input id="logFilter" placeholder="фильтр" style="width:130px">
          <button onclick="refreshLogs(true)">Обновить</button>
        </span>
      </h3>
      <div id="logBox" class="logbox"></div>
    </div>
  </div>
</section>
</div>
<div id="flash" class="flash"></div>

<script>
const $ = (id) => document.getElementById(id);
const fmt = (v, d = 1) => (v === null || v === undefined || !Number.isFinite(Number(v))) ? "—" : Number(v).toFixed(d);
let activeTab = "train";
let selectedRun = null;
let ckptList = [];
let systemInfo = null;
let polling = false;

function flash(msg, bad = false) {
  const el = $("flash");
  el.textContent = String(msg);
  el.className = "flash" + (bad ? " bad" : "");
  el.style.display = "block";
  clearTimeout(el._t);
  el._t = setTimeout(() => { el.style.display = "none"; }, 4200);
}

async function api(url, opts) {
  const r = await fetch(url, opts || {});
  const text = await r.text();
  let data = null;
  try { data = text ? JSON.parse(text) : {}; } catch (e) { data = {error: text}; }
  if (!r.ok) throw new Error((data && data.error) || ("HTTP " + r.status));
  return data;
}

function setPill(el, text, cls) {
  if (!el) return;
  el.textContent = text;
  el.className = "pill " + (cls || "");
}

function activate(tab) {
  activeTab = tab;
  document.querySelectorAll("#tabBar .tab").forEach(b => b.classList.toggle("active", b.dataset.tab === tab));
  document.querySelectorAll(".main").forEach(m => m.classList.toggle("active", m.id === "tab-" + tab));
  if (tab === "train") { loadRuns(); refreshTrain(); }
  if (tab === "eval") { refreshQuickEval(); refreshBench(); }
  if (tab === "models") { refreshModels(); }
  if (tab === "logs") { loadSystem(); refreshLogs(true); }
}
document.querySelectorAll("#tabBar .tab").forEach(b => b.addEventListener("click", () => activate(b.dataset.tab)));

const COLORS = { h: "#38bdf8", roll: "#f59e0b", alt: "#22c55e", reward: "#a78bfa" };

function fmtAxis(v, span) {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
  const a = Math.max(Math.abs(span || 0), Math.abs(Number(v)) * 1e-6);
  const d = a < 0.05 ? 4 : a < 0.5 ? 3 : a < 5 ? 2 : a < 50 ? 1 : 0;
  return Number(v).toFixed(d);
}

function drawSeries(svg, series, title) {
  if (!svg) return;
  const multiRow = series.length > 3;
  const W = 600, H = 200, padL = 58, padR = 12, padT = multiRow ? 40 : 26, padB = 18;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = "";
  const parseNum = v => (v !== null && v !== undefined && v !== "" && Number.isFinite(Number(v))) ? Number(v) : null;
  const all = [];
  series.forEach(s => (s.values || []).forEach(v => { const n = parseNum(v); if (n !== null) all.push(n); }));
  if (all.length < 2) {
    svg.innerHTML = `<text x="12" y="28" fill="#8b9bb4" font-size="13">${title || ""}: нет данных</text>`;
    return;
  }
  let lo = Math.min(...all), hi = Math.max(...all);
  if (hi - lo < 1e-9) { const pad = Math.max(1e-4, Math.abs(hi) * 0.1 || 1); hi += pad; lo -= pad; }
  const span = hi - lo;
  const ns = "http://www.w3.org/2000/svg";
  const add = (tag, attrs, text) => {
    const el = document.createElementNS(ns, tag);
    Object.entries(attrs || {}).forEach(([k, v]) => el.setAttribute(k, v));
    if (text !== undefined) el.textContent = text;
    svg.appendChild(el);
    return el;
  };
  add("rect", {x: 0, y: 0, width: W, height: H, fill: "#090d14"});
  for (let i = 0; i <= 3; i++) {
    const y = padT + (H - padT - padB) * i / 3;
    add("line", {x1: padL, y1: y, x2: W - padR, y2: y, stroke: "#1e293b", "stroke-width": 1});
    add("text", {x: 4, y: y + 4, fill: "#64748b", "font-size": 10}, fmtAxis(hi - span * i / 3, span));
  }
  const perRow = multiRow ? 4 : 3;
  const colW = (W - padL - padR) / perRow;
  series.forEach((s, si) => {
    const vals = (s.values || []).map(parseNum);
    let d = "";
    let lastVal = null;
    vals.forEach((v, i) => {
      if (v === null) return;
      lastVal = v;
      const x = padL + (W - padL - padR) * i / Math.max(1, vals.length - 1);
      const y = padT + (H - padT - padB) * (1 - (v - lo) / span);
      d += (d ? " L" : "M") + x.toFixed(1) + " " + y.toFixed(1);
    });
    if (d) add("path", {d, fill: "none", stroke: s.color || COLORS.h, "stroke-width": s.width || 2});
    const lbl = (s.label || "") + (lastVal !== null ? ": " + fmtAxis(lastVal, span) : "");
    const col = si % perRow, row = Math.floor(si / perRow);
    add("text", {x: padL + 4 + col * colW, y: 14 + row * 14, fill: s.color || COLORS.h, "font-size": 10.5}, lbl);
  });
  add("text", {x: padL + 4, y: H - 3, fill: "#64748b", "font-size": 10}, title || "");
}

async function loadCheckpoints() {
  try {
    const data = await api("/api/checkpoints");
    ckptList = data.checkpoints || [];
    const labels = ckptList.map(c => c.label);
    const preferred = preferredCheckpoint(labels);
    fillCheckpointSelect($("brCkpt"), labels, preferred);
    fillCheckpointSelect($("evCkpt"), labels, preferred);
    fillCheckpointSelect($("trCkpt"), labels, preferred);
    const ilsLabels = labels.filter(l => l.toLowerCase().includes("ils"));
    fillCheckpointSelect($("brIlsCkpt"), ilsLabels, ilsLabels[0] || "");
    fillCheckpointSelect($("bmCkpt"), ilsLabels, "");
  } catch (e) { flash("Чекпоинты: " + e.message, true); }
}

function preferredCheckpoint(labels) {
  return labels.find(l => l.endsWith("stage_6_xplane.pt")) ||
    labels.find(l => l.endsWith("stage_5_xplane.pt")) ||
    labels.find(l => l.endsWith("stage_4_done.pt")) || labels[0] || "";
}

function fillCheckpointSelect(sel, labels, preferred) {
  if (!sel) return;
  const old = sel.value;
  const empty = sel.id === "trCkpt" ? '<option value="">(с нуля)</option>' : (sel.id === "bmCkpt" ? '<option value="">(PID)</option>' : "");
  sel.innerHTML = empty + labels.map(l => `<option value="${l.replace(/"/g, "&quot;")}">${l}</option>`).join("");
  if (labels.includes(old)) sel.value = old;
  else if (preferred && labels.includes(preferred)) sel.value = preferred;
}

async function loadRuns() {
  try {
    const data = await api("/api/runs");
    const runs = data.runs || [];
    const sel = $("trRunSelect");
    const old = selectedRun;
    sel.innerHTML = runs.map(r => `<option value="${r.name}">${r.name} (${r.state})</option>`).join("");
    if (old && runs.some(r => r.name === old)) sel.value = old;
    else if (runs.length) { selectedRun = runs[0].name; sel.value = selectedRun; }
    if (selectedRun) {
      const row = runs.find(r => r.name === selectedRun);
      setPill($("pillRun"), "run: " + selectedRun, row && row.state === "running" ? "ok" : "");
    }
  } catch (e) { /* до первого запуска прогонов может не быть */ }
}

function selectRun(name) {
  selectedRun = name || null;
  refreshTrain();
}

async function loadSystem() {
  try {
    systemInfo = await api("/api/system");
    const t = systemInfo.torch || {};
    setPill($("pillTorch"), "PyTorch: " + (t.version || (t.installed ? "?" : "нет")), t.installed ? "ok" : "bad");
    const gpu = (systemInfo.gpu && systemInfo.gpu.gpus && systemInfo.gpu.gpus[0]) || null;
    setPill($("pillGpu"), "GPU: " + (gpu ? gpu.name : (t.cuda ? "CUDA" : "cpu")), gpu ? "ok" : "warn");
    $("sysTorch").textContent = t.version || (t.installed ? "installed" : "нет");
    $("sysCuda").textContent = t.cuda ? "available" : "нет";
    $("sysGpu").textContent = gpu ? gpu.name : (t.device || "—");
    const br = systemInfo.bridge || {};
    $("sysBridge").textContent = br.connected ? "connected" : (br.running ? "running" : "off");
    applyUiMode();
  } catch (e) { flash("Система: " + e.message, true); }
}

function applyUiMode() {
  const train = !systemInfo || systemInfo.train_enabled !== false;
  document.querySelectorAll("#tabBar .tab").forEach(b => {
    if (b.dataset.tab === "train" || b.dataset.tab === "eval") b.style.display = train ? "" : "none";
  });
  if (!train && activeTab !== "logs" && activeTab !== "models") activate("logs");
}

function bindRanges() {
  [["brElev", "brElevVal"], ["brAil", "brAilVal"], ["brRud", "brRudVal"]].forEach(([r, v]) => {
    const upd = () => { $(v).textContent = Number($(r).value).toFixed(2); };
    $(r).addEventListener("input", upd); upd();
  });
}

function toggleMissionMode() {
  const mission = $("brMode").value === "mission";
  $("brIlsWrap").style.display = mission ? "inline-flex" : "none";
  ["brAlt", "brIas", "brHdg"].forEach(id => { $(id).disabled = mission; });
}

function bridgePayload() {
  const num = (id) => { const v = $(id).value.trim(); return v === "" ? null : Number(v); };
  return {
    mode: $("brMode").value,
    checkpoint: $("brCkpt").value,
    ils_checkpoint: $("brIlsCkpt").value,
    transport: $("brTransport").value,
    port: Number($("brPort").value),
    xpc_port: Number($("brXpcPort").value),
    shadow: $("brShadow").checked,
    no_safety: $("brNoSafety").checked,
    elev_scale: Number($("brElev").value),
    ail_scale: Number($("brAil").value),
    rud_scale: Number($("brRud").value),
    alt: num("brAlt"), ias: num("brIas"), hdg: num("brHdg"),
  };
}

async function startBridge() {
  try {
    await api("/api/bridge/start", {method: "POST", headers: {"Content-Type": "application/json"},
                                   body: JSON.stringify(bridgePayload())});
    flash("Мост запущен");
    refreshBridge();
  } catch (e) { flash("Мост: " + e.message, true); }
}

async function stopBridge() {
  try {
    await api("/api/bridge/stop", {method: "POST", headers: {"Content-Type": "application/json"}, body: "{}"});
    flash("Мост остановлен");
  } catch (e) { flash("Мост: " + e.message, true); }
  refreshBridge();
}

async function applyTargets() {
  try {
    const num = (id) => { const v = $(id).value.trim(); return v === "" ? null : Number(v); };
    const ias = num("brIas");
    if (ias !== null && (ias < 40 || ias > 68)) throw new Error("IAS должна быть 40–68 м/с");
    await api("/api/bridge/targets", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({alt: num("brAlt"), ias, hdg: num("brHdg")})});
    flash("Задатчики применены");
  } catch (e) { flash("Задатчики: " + e.message, true); }
}

async function refreshBridge() {
  try {
    const st = await api("/api/bridge/status");
    const running = !!st.running, connected = !!st.connected;
    setPill($("brStatusPill"), connected ? "connected" : (running ? "waiting" : "off"), connected ? "ok" : (running ? "warn" : "bad"));
    setPill($("pillBridge"), "X-Plane: " + (connected ? "online" : (running ? "wait" : "off")), connected ? "ok" : (running ? "warn" : "bad"));
    $("brPid").textContent = st.pid ? ("PID " + st.pid) : "PID —";
    const last = st.telemetry;
    if (last) {
      const t = last.telemetry || {};
      const sent = last.sent || [0, 0, 0, 0];
      $("telAlt").textContent = fmt(t.h, 1) + " м";
      $("telIas").textContent = fmt(t.ias, 1) + " м/с";
      $("telRoll").textContent = fmt((t.phi || 0) * 57.2958, 1) + "°";
      $("telPitch").textContent = fmt((t.theta || 0) * 57.2958, 1) + "°";
      $("telHdg").textContent = fmt(((t.psi || 0) * 57.2958 + 360) % 360, 0) + "°";
      $("telVz").textContent = fmt(t.vz, 2);
      $("telSurf").textContent = `${fmt(sent[0], 2)} / ${fmt(sent[1], 2)} / ${fmt(sent[2], 2)}`;
      $("telThr").textContent = fmt(sent[3], 2);
      $("brUpdated").textContent = new Date((last.time || 0) * 1000).toLocaleTimeString();
    }
    const rows = st.recent || [];
    drawSeries($("brChartH"), [{values: rows.map(r => r.telemetry && r.telemetry.h), color: COLORS.h, label: "ALT, м"}], "Высота моста");
    drawSeries($("brChartRoll"), [{values: rows.map(r => r.telemetry && r.telemetry.phi * 57.2958), color: COLORS.roll, label: "Крен, °"}], "Крен моста");
  } catch (e) { setPill($("pillBridge"), "X-Plane: err", "bad"); }
}

async function startTraining(finetune) {
  const ck = $("trCkpt").value;
  if (finetune && !ck) { flash("Выберите чекпоинт для fine-tuning", true); return; }
  const vals = {
    task: $("trTask").value,
    run_name: $("trRunName").value.trim() || null,
    resume: ck || "",
    device: $("trDevice").value,
    start_stage: Number($("trStage").value),
    total_timesteps: Number($("trTotal").value),
    max_updates: Number($("trUpdates").value),
    action_delay: Number($("trDelay").value),
    mix_current: Number($("trMix").value),
  };
  if (finetune) { vals.start_stage = taskStagesCount(vals.task); vals.action_delay = 3; vals.allow_unvalidated_stage = true; }
  else if (vals.start_stage !== 1) { vals.allow_unvalidated_stage = true; }
  try {
    const res = await api("/api/run/launch", {method: "POST", headers: {"Content-Type": "application/json"},
                                              body: JSON.stringify({values: vals})});
    selectedRun = res.run;
    flash("Запущен прогон " + res.run);
    await loadRuns();
    if (selectedRun) $("trRunSelect").value = selectedRun;
    refreshTrain();
  } catch (e) { flash("Обучение: " + e.message, true); }
}

const TASK_STAGE_COUNT = { goal: 7, ils: 5, takeoff: 5 };
function taskStagesCount(task) { return TASK_STAGE_COUNT[task] || 7; }

function updateStageOptions(task) {
  const sel = $("trStage");
  const n = taskStagesCount(task);
  const old = Number(sel.value) || n;
  let html = "";
  for (let i = 1; i <= n; i++) html += `<option value="${i}"${i === old ? " selected" : ""}>${i}</option>`;
  sel.innerHTML = html;
}

function fmtSize(b) {
  if (b === null || b === undefined) return "—";
  if (b < 1024) return b + " B";
  if (b < 1048576) return (b / 1024).toFixed(1) + " KB";
  return (b / 1048576).toFixed(1) + " MB";
}

function downloadCheckpoint() {
  const ck = $("mdCkpt").value;
  if (!ck) { flash("Выберите модель", true); return; }
  window.location.href = "/api/download?checkpoint=" + encodeURIComponent(ck);
}

function downloadThis(label) {
  window.location.href = "/api/download?checkpoint=" + encodeURIComponent(label);
}

async function refreshModels() {
  try {
    const data = await api("/api/checkpoints");
    const list = data.checkpoints || [];
    $("mdCount").textContent = list.length;
    const labels = list.map(c => c.label);
    fillCheckpointSelect($("mdCkpt"), labels, preferredCheckpoint(labels));
    const tb = $("mdTable").querySelector("tbody");
    tb.innerHTML = list.map(c => `<tr>
      <td class="mono">${c.label}</td>
      <td>${fmtSize(c.size)}</td>
      <td>${c.mtime ? new Date(c.mtime * 1000).toLocaleString() : "—"}</td>
      <td><button onclick="downloadThis('${String(c.label).replace(/'/g, "\\'")}')">⬇</button></td>
    </tr>`).join("");
  } catch (e) { flash("Модели: " + e.message, true); }
}

async function trainCmd(cmd) {
  if (!selectedRun) { flash("Нет выбранного прогона", true); return; }
  try {
    await api(`/api/run/${encodeURIComponent(selectedRun)}/control`,
              {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({cmd})});
    flash("Команда " + cmd + " отправлена");
  } catch (e) { flash("Команда: " + e.message, true); }
}

async function refreshTrain() {
  if (!selectedRun) return;
  try {
    const st = await api(`/api/run/${encodeURIComponent(selectedRun)}/state`);
    const status = st.status || {};
    const running = !!st.running;
    setPill($("trStatePill"), st.state || "?", running ? "ok" : (st.state === "dead" || st.state === "error" ? "bad" : ""));
    setPill($("trStagePill"), "curriculum " + (status.stage || 1), "acc");
    $("trSps").textContent = fmt(status.sps, 0) + " sps";
    const gpu0 = (st.gpu && st.gpu.gpus && st.gpu.gpus[0]) || null;
    $("trGpuPill").textContent = gpu0 ? `${Math.round(gpu0.util_avg_pct || 0)}% · ${fmt(gpu0.mem_used_mb, 0)} MB` : "GPU —";
    const step = Number(status.step || 0), total = Number(status.total || 0);
    $("trProgress").textContent = `${step.toLocaleString()} / ${total.toLocaleString()}`;
    $("trUpdatesLabel").textContent = "updates " + fmt(status.update, 0);
    $("trProgFill").style.width = total > 0 ? Math.min(100, 100 * step / total).toFixed(1) + "%" : "0%";
    const rows = (st.train || []).slice(-200);
    drawSeries($("trChartReward"), [{values: rows.map(r => r.ep_return), color: COLORS.reward, label: "ep_return"}], "Награда (ep_return)");
    drawSeries($("trChartAlt"), [{values: rows.map(r => r.alt_err_m), color: COLORS.alt, label: "|ΔH|, м"}], "Ошибка высоты");
    drawSeries($("trChartSpd"), [{values: rows.map(r => r.spd_err_ms), color: "#f472b6", label: "|ΔV|, м/с"}], "Ошибка скорости");
    drawSeries($("trChartHdg"), [{values: rows.map(r => r.hdg_err_deg), color: "#facc15", label: "|ΔHDG|, °"}], "Ошибка курса");
    drawSeries($("trChartEnt"), [{values: rows.map(r => r.entropy), color: "#4ade80", label: "entropy"}], "Энтропия политики");
    drawSeries($("trChartKl"), [{values: rows.map(r => r.approx_kl), color: "#fb923c", label: "approx_kl"}], "KL шага PPO");
    drawSeries($("trChartMs"), [
      {values: rows.map(r => r.rollout_ms), color: "#38bdf8", label: "rollout_ms"},
      {values: rows.map(r => r.update_ms), color: "#f43f5e", label: "update_ms"},
    ], "Тайминги апдейта (мс)");
    const evalRows = (st.evals || []).slice(-100);
    const stageKeys = [];
    evalRows.forEach(e => Object.keys(e.results || {}).forEach(k => { if (!stageKeys.includes(k)) stageKeys.push(k); }));
    stageKeys.sort((a, b) => Number(a) - Number(b));
    const stColors = ["#38bdf8", "#a78bfa", "#facc15", "#fb923c", "#f43f5e", "#2dd4bf", "#e879f9"];
    const evalSeries = [{values: evalRows.map(e => e.score), color: "#22c55e", label: "score", width: 2.5}];
    stageKeys.forEach((k, idx) => {
      evalSeries.push({
        values: evalRows.map(e => (e.results && e.results[k]) ? e.results[k].success : null),
        color: stColors[idx % stColors.length],
        label: "s" + k,
        width: 1.5,
      });
    });
    drawSeries($("trChartEval"), evalSeries, "Eval: общий score и по этапам");
    if (status.reward_weights) renderRewardList(status.reward_weights);
    const lastEval = (st.evals || []).slice(-1)[0];
    if (lastEval) $("rwScore").textContent = "eval score " + fmt(lastEval.score, 3);
  } catch (e) { /* прогон мог ещё не создать status.json */ }
}

function renderRewardList(weights) {
  const bounds = (systemInfo && systemInfo.reward_bounds) || {};
  const names = Object.keys(bounds).sort();
  if (!names.length) return;
  const el = $("rwList");
  el.innerHTML = names.map(n => {
    const lo = bounds[n][0], hi = bounds[n][1];
    const cur = (weights && weights[n] !== undefined && weights[n] !== null) ? Number(weights[n]) : "";
    return `<label>${n} <span class="mono" style="color:var(--acc)">[${lo}, ${hi}]</span>
      <input id="rw_${n}" type="number" step="0.05" min="${lo}" max="${hi}" value="${cur}" style="width:96px"></label>`;
  }).join("");
}

function readRewardInputs() {
  const bounds = (systemInfo && systemInfo.reward_bounds) || {};
  const out = {};
  Object.keys(bounds).forEach(n => {
    const el = $("rw_" + n);
    if (!el || el.value.trim() === "") return;
    const v = Number(el.value);
    if (Number.isFinite(v)) out[n] = v;
  });
  return out;
}

async function applyRewards() {
  if (!selectedRun) { flash("Выберите прогон", true); return; }
  const rewards = readRewardInputs();
  const names = Object.keys(rewards);
  if (!names.length) { flash("Нет введённых весов", true); return; }
  try {
    const r = await api(`/api/run/${encodeURIComponent(selectedRun)}/control`,
      {method: "POST", headers: {"Content-Type": "application/json"},
       body: JSON.stringify({cmd: "reward", rewards})});
    flash("Применено: " + Object.keys(r.applied || {}).join(", "));
    refreshTrain();
  } catch (e) { flash("Веса: " + e.message, true); }
}

async function suggestRewards() {
  if (!selectedRun) { flash("Выберите прогон", true); return; }
  try {
    const r = await api(`/api/run/${encodeURIComponent(selectedRun)}/reward_suggestions`);
    $("rwScore").textContent = (r.last_eval_score !== null && r.last_eval_score !== undefined)
      ? "eval score " + fmt(r.last_eval_score, 3) : "eval score —";
    const box = $("rwSuggest");
    box._suggestions = r.suggestions || [];
    const fc = r.forecast || {};
    const head = fc.summary ? `[${fc.confidence || "?"}] ${fc.summary}\n` : "";
    if (!box._suggestions.length) {
      box.textContent = head + ((fc.over_penalized || fc.regression_detected)
        ? "Прогноз: правки весов исчерпаны или не требуются (проверьте lr / best.pt)."
        : "Прогноз: сейчас веса сбалансированы, правок не требуется.");
      return;
    }
    box.textContent = head + box._suggestions.map(s => `${s.name}: ${s.current} → ${s.suggested}\n   ${s.reason}`).join("\n");
    box.scrollTop = 0;
  } catch (e) { flash("Прогноз: " + e.message, true); }
}

async function applySuggestedRewards() {
  if (!selectedRun) { flash("Выберите прогон", true); return; }
  const box = $("rwSuggest");
  const suggestions = box._suggestions || [];
  if (!suggestions.length) { flash("Сначала нажмите «Прогноз весов»", true); return; }
  const rewards = {};
  suggestions.forEach(s => { rewards[s.name] = s.suggested; });
  try {
    const r = await api(`/api/run/${encodeURIComponent(selectedRun)}/control`,
      {method: "POST", headers: {"Content-Type": "application/json"},
       body: JSON.stringify({cmd: "reward", rewards})});
    flash("Применён прогноз: " + Object.keys(r.applied || {}).join(", "));
    refreshTrain();
  } catch (e) { flash("Прогноз: " + e.message, true); }
}

function computeMetrics(traj) {
  if (traj && traj.metrics) return traj.metrics;
  const s = (traj && traj.series) || {};
  const h = s.h_m || [], phi = s.phi_deg || [], th = s.theta_deg || [];
  if (h.length < 2) return {};
  const target = Number(traj.target_h_m || h[0]);
  const delta = Number((traj.goal && traj.goal.alt_delta_m) || 0);
  const err = h.map(v => Number(v) - target);
  const tail = err.slice(-Math.max(1, Math.floor(err.length / 4)));
  const rms = Math.sqrt(tail.reduce((a, e) => a + e * e, 0) / tail.length);
  const maxAbs = Math.max(...err.map(Math.abs));
  const overshoot = delta > 0 ? Math.max(0, ...err) : (delta < 0 ? Math.max(0, ...err.map(e => -e)) : maxAbs);
  return {
    alt_hold_rmse_m: rms, max_alt_err_m: maxAbs, overshoot_m: overshoot,
    overshoot_pct: delta ? 100 * overshoot / Math.abs(delta) : 0,
    max_roll_deg: Math.max(0, ...phi.map(v => Math.abs(Number(v)))),
    max_pitch_deg: Math.max(0, ...th.map(v => Math.abs(Number(v)))),
    final_alt_err_m: err[err.length - 1],
  };
}

function renderEval(traj) {
  const m = computeMetrics(traj);
  const s = traj.series || {};
  $("evSuccess").textContent = traj.success ? "yes" : (traj.terminated ? "terminated" : "no");
  $("evRmse").textContent = fmt(m.alt_hold_rmse_m, 1) + " м";
  $("evRoll").textContent = fmt(m.max_roll_deg, 1) + "°";
  $("evOvershoot").textContent = fmt(m.overshoot_m, 1) + " м / " + fmt(m.overshoot_pct, 0) + "%";
  $("evFinalAlt").textContent = fmt(traj.final_alt_err_m, 1) + " м";
  $("evFinalSpd").textContent = fmt(traj.final_spd_err_ms, 2) + " м/с";
  $("evError").textContent = "";
  drawSeries($("evChart"), [
    {values: s.h_m || [], color: COLORS.h, label: "h, м"},
    {values: (s.h_m || []).map(() => traj.target_h_m), color: COLORS.alt, label: "цель"},
    {values: s.phi_deg || [], color: COLORS.roll, label: "крен, °"},
  ], "Траектория: высота / цель / крен");
}

async function runQuickEval() {
  const ck = $("evCkpt").value;
  if (!ck) { flash("Выберите чекпоинт", true); return; }
  try {
    await api("/api/quick_eval", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({checkpoint: ck, alt_delta: Number($("evAlt").value), spd_delta: Number($("evSpd").value),
                            hdg_delta: Number($("evHdg").value), perturbed: $("evPert").checked})});
    setPill($("evState"), "running", "warn");
    setTimeout(refreshQuickEval, 400);
  } catch (e) { flash("Eval: " + e.message, true); }
}

async function refreshQuickEval() {
  try {
    const data = await api("/api/quick_eval");
    const job = data.job;
    if (!job) return;
    if (job.running) { setPill($("evState"), "running", "warn"); return; }
    setPill($("evState"), job.error ? "error" : "done", job.error ? "bad" : "ok");
    if (job.error) { $("evError").textContent = job.error; return; }
    if (job.trajectory) renderEval(job.trajectory);
  } catch (e) { /* job ещё не создан */ }
}

async function runBenchmark() {
  try {
    await api("/api/flight/benchmark", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ils_ckpt: $("bmCkpt").value, episodes: Number($("bmEpisodes").value),
                            crosswind_ms: Number($("bmWind").value), wind_shear_ms: Number($("bmShear").value),
                            lat_offset_m: Number($("bmLat").value)})});
    setPill($("bmState"), "running", "warn");
    $("bmOut").textContent = "Бенчмарк запущен...";
    setTimeout(refreshBench, 600);
  } catch (e) { flash("Bench: " + e.message, true); }
}

async function refreshBench() {
  try {
    const data = await api("/api/flight/status");
    const job = data.bench_job;
    if (!job) return;
    if (job.running) { setPill($("bmState"), "running", "warn"); return; }
    setPill($("bmState"), job.error ? "error" : "done", job.error ? "bad" : "ok");
    $("bmOut").textContent = job.error || JSON.stringify(job.report, null, 2);
  } catch (e) { /* ignore */ }
}

let lastLogText = "";

async function refreshLogs(force = false) {
  try {
    const source = $("logSource").value;
    const n = Number($("logLines").value || 200);
    let lines = [];
    if (source === "bridge") {
      const st = await api("/api/bridge/status");
      lines = st.log || [];
    } else if (selectedRun) {
      const data = await api(`/api/run/${encodeURIComponent(selectedRun)}/log?lines=${n}`);
      lines = data.lines || [];
    }
    const q = $("logFilter").value.trim().toLowerCase();
    if (q) lines = lines.filter(l => String(l).toLowerCase().includes(q));
    const text = lines.join("\n");
    const box = $("logBox");
    if (force || text !== lastLogText) {
      const stick = box.scrollTop + box.clientHeight >= box.scrollHeight - 60;
      lastLogText = text;
      box.textContent = text || "нет данных";
      if (force || stick) box.scrollTop = box.scrollHeight;
    }
  } catch (e) { /* лог ещё не создан */ }
}

async function poll() {
  if (polling) return;
  polling = true;
  try {
    $("clock").textContent = new Date().toLocaleTimeString();
    if (activeTab === "flight") await refreshBridge();
    else if (activeTab === "train") await refreshTrain();
    else if (activeTab === "eval") { await refreshQuickEval(); await refreshBench(); }
    else if (activeTab === "models") await refreshModels();
    else if (activeTab === "logs") await refreshLogs(false);
  } finally {
    polling = false;
  }
}

(async function init() {
  bindRanges();
  toggleMissionMode();
  updateStageOptions($("trTask").value);
  $("trTask").addEventListener("change", () => updateStageOptions($("trTask").value));
  await loadCheckpoints();
  await loadRuns();
  await loadSystem();
  if (selectedRun) await refreshTrain();
  await refreshBridge();
  await refreshModels();
  setInterval(poll, 1500);
  setInterval(() => { if (activeTab === "logs") loadSystem(); }, 15000);
})();
</script>
</body>
</html>
"""

