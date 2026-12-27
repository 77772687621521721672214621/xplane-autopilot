"""HTML/CSS/JS веб-пульта «Пилот» для `autopilot infer` (без внешних зависимостей)."""

from __future__ import annotations

HTML = """<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>X-Plane Autopilot — Cockpit</title><style>
:root{--bg:#090d12;--panel:#111822;--panel2:#0c1118;--bd:#1f2a38;--fg:#e2e8f0;--mu:#7f92ab;
--ac:#38bdf8;--ok:#22c55e;--bad:#ef4444;--warn:#f59e0b;--purp:#a78bfa}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:13px/1.4 system-ui,-apple-system,sans-serif}
header{position:sticky;top:0;z-index:20;padding:10px 16px;border-bottom:1px solid var(--bd);
display:flex;gap:8px;align-items:center;flex-wrap:wrap;background:rgba(17,24,34,.96);backdrop-filter:blur(6px)}
h1{font-size:14.5px;margin:0;font-weight:700;letter-spacing:.2px;margin-right:4px}
.pill{font-size:11.5px;padding:3px 9px;border-radius:999px;background:#1e293b;color:var(--fg);font-weight:600;white-space:nowrap}
.pill.ok{background:rgba(34,197,94,.18);color:var(--ok)}
.pill.bad{background:rgba(239,68,68,.18);color:var(--bad)}
.pill.warn{background:rgba(245,158,11,.18);color:var(--warn)}
.pill.ac{background:rgba(56,189,248,.18);color:var(--ac)}
button{background:var(--ac);color:#04101f;border:0;border-radius:7px;padding:7px 11px;font-weight:700;
cursor:pointer;font-size:12.5px;transition:filter .12s,transform .08s}
button:hover{filter:brightness(1.08)}button:active{transform:scale(.98)}
button.sec{background:#1e293b;color:var(--fg);border:1px solid #2c3b4f}
button.ok{background:var(--ok);color:#04140a}
button.bad{background:var(--bad);color:#fff}
button.warn{background:var(--warn);color:#180e02}
button.sm{padding:4px 8px;font-size:11.5px}
button.active{outline:2px solid var(--ac);outline-offset:1px}
button:disabled{opacity:.42;cursor:default;transform:none}
#btnApMaster{padding:7px 14px;font-size:13px;min-width:136px}
.alert-bar{display:none;margin:10px 16px 0;padding:9px 14px;border-radius:8px;
background:rgba(239,68,68,.16);border:1px solid rgba(239,68,68,.45);color:#fecaca;font-size:12.5px;
align-items:center;justify-content:space-between;gap:10px}
.alert-bar.show{display:flex}
.conn-bar{display:none;margin:10px 16px 0;padding:10px 14px;border-radius:8px;
background:var(--panel);border:1px solid var(--bd);gap:10px;align-items:end;flex-wrap:wrap}
.conn-bar.show{display:flex}
main{padding:12px 16px 18px;display:grid;gap:12px;grid-template-columns:360px 1fr;align-items:start}
@media(max-width:980px){main{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--bd);border-radius:10px;padding:12px 14px}
.card h3{margin:0 0 9px;font-size:11.5px;color:var(--ac);text-transform:uppercase;letter-spacing:.6px;
display:flex;align-items:center;justify-content:space-between;gap:8px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:7px}
.grid3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:7px}
.row{display:flex;gap:7px;align-items:center}
.row>*{flex:1}
label{display:block;margin:8px 0 3px;color:var(--mu);font-size:11px}
input,select{width:100%;background:#080c11;color:var(--fg);border:1px solid var(--bd);
border-radius:7px;padding:6px 8px;font-size:13px;font-family:ui-monospace,monospace}
input:focus,select:focus{outline:1px solid var(--ac);border-color:var(--ac)}
.stepper{display:flex;gap:4px;align-items:center}
.stepper button{flex:0 0 auto;padding:6px 8px;font-size:12px;background:#1a2433;color:var(--fg);border:1px solid var(--bd)}
.stepper input{text-align:center}
.rwy-box{background:var(--panel2);border:1px solid var(--bd);border-radius:8px;padding:8px 10px;margin-bottom:8px}
.rwy-title{font-weight:700;font-size:13.5px;font-family:ui-monospace,monospace}
.rwy-sub{font-size:11px;color:var(--mu);margin-top:2px}
.chips{display:flex;gap:5px;flex-wrap:wrap;margin-top:6px}
.chip{background:#182230;color:var(--fg);border:1px solid #283648;border-radius:6px;
padding:4px 7px;font-size:11px;cursor:pointer;font-family:ui-monospace,monospace}
.chip:hover{border-color:var(--ac);color:var(--ac)}
.chip.sel{background:rgba(56,189,248,.18);border-color:var(--ac);color:var(--ac)}
.nd-wrap{display:grid;grid-template-columns:1fr 220px;gap:12px;align-items:stretch}
@media(max-width:740px){.nd-wrap{grid-template-columns:1fr}}
canvas{display:block;width:100%;background:#060a0f;border:1px solid var(--bd);border-radius:8px}
#ndCanvas{height:310px;cursor:grab}
#ndCanvas.dragging{cursor:grabbing}
#vnavCanvas{height:112px;margin-top:8px}
#ilsCanvas{height:180px}
.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:10px}
@media(max-width:600px){.kpis{grid-template-columns:repeat(2,1fr)}}
.kpi{background:var(--panel2);border:1px solid var(--bd);border-radius:8px;padding:8px 10px}
.kpi .lbl{font-size:10.5px;color:var(--mu);text-transform:uppercase;letter-spacing:.3px}
.kpi .val{font-size:18px;font-weight:700;font-family:ui-monospace,monospace;margin-top:1px}
.kpi .sub{font-size:11px;color:var(--mu);font-family:ui-monospace,monospace;margin-top:1px}
.bars{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:8px}
@media(max-width:600px){.bars{grid-template-columns:repeat(2,1fr)}}
.bar-wrap{background:var(--panel2);border:1px solid var(--bd);border-radius:8px;padding:7px 9px}
.bar-track{height:6px;background:#1e293b;border-radius:99px;overflow:hidden;margin-top:5px}
.bar-fill{height:100%;background:var(--ac);width:50%;transition:width .09s linear}
.search-res{margin-top:5px;max-height:140px;overflow:auto;display:flex;flex-direction:column;gap:3px}
.search-item{display:flex;justify-content:space-between;background:#0c121b;border:1px solid var(--bd);
border-radius:6px;padding:5px 8px;cursor:pointer;font-size:11.5px;font-family:ui-monospace,monospace}
.search-item:hover{border-color:var(--ac)}
.papi-box{background:var(--panel2);border:1px solid var(--bd);border-radius:8px;padding:7px 9px;display:none}
.papi-box.show{display:block}
.papi-lamps{display:flex;justify-content:space-around;align-items:center;margin:6px 0 4px}
.papi-lamp{width:18px;height:18px;border-radius:50%;background:#1e293b;border:1px solid #334155}
.papi-lamp.W{background:#f8fafc;border-color:#fff;box-shadow:0 0 10px rgba(248,250,252,.85)}
.papi-lamp.R{background:#ef4444;border-color:#fca5a5;box-shadow:0 0 10px rgba(239,68,68,.9)}
pre{margin:0;white-space:pre-wrap;font-size:11px;max-height:180px;overflow:auto;color:#9fb0c3;
background:#070b10;border:1px solid var(--bd);border-radius:8px;padding:8px 10px;font-family:ui-monospace,monospace}
</style></head><body>
<header>
 <h1>X-Plane Autopilot</h1>
 <span id="connPill" class="pill bad">X-Plane: нет связи</span>
 <button id="btnApMaster" class="bad" onclick="toggleAp()">AP MASTER: OFF</button>
 <span id="phasePill" class="pill">STANDBY</span>
 <span id="legPill" class="pill ac" style="display:none">—</span>
 <span id="elapsed" style="color:var(--mu);font-family:ui-monospace,monospace;font-size:12px"></span>
 <span style="flex:1"></span>
 <button id="btnUnits" class="sec sm" onclick="toggleUnits()">Ед: м / м/с</button>
 <button id="btnRec" class="sec sm" onclick="toggleRecord()">● REC</button>
 <button class="sec sm" onclick="$('connBar').classList.toggle('show')">⚙ Канал</button>
</header>

<div id="alertBar" class="alert-bar">
 <span id="alertText"></span>
 <button class="sec sm" onclick="$('alertBar').classList.remove('show')">OK</button>
</div>

<div id="connBar" class="conn-bar">
 <div style="min-width:190px"><label style="margin-top:0">Транспорт</label>
  <select id="transport" onchange="$('port').value=this.value==='xpc'?49009:49000">
   <option value="xpc" selected>XPlaneConnect (xpc :49009)</option>
   <option value="rref">Встроенный UDP RREF (:49000)</option>
   <option value="auto">Авто (RREF → XPC)</option>
  </select></div>
 <div style="width:140px"><label style="margin-top:0">Host</label><input id="host" value="127.0.0.1"></div>
 <div style="width:90px"><label style="margin-top:0">Порт</label><input id="port" value="49009"></div>
 <button onclick="applyConn()">Переподключить</button>
</div>

<main>
 <!-- Левая колонка: пульт режимов (MCP) + ВПП -->
 <div style="display:flex;flex-direction:column;gap:12px">
  <div class="card">
   <h3>Режимы полёта <span id="modelsTag" class="pill" style="font-size:10px">—</span></h3>
   <div class="grid2">
    <button id="actTakeoff" onclick="sendCmd('takeoff')" style="padding:11px">▲ Взлёт</button>
    <button id="actFly" class="sec" onclick="sendCmd('fly')" style="padding:11px">✈ Лететь</button>
   </div>
   <div class="grid2" style="margin-top:7px">
    <button id="actLand" class="ok" onclick="sendCmd('land')" style="padding:11px">▼ Посадить</button>
    <button id="actHold" class="sec" onclick="sendCmd('hold')" style="padding:11px">◎ Держать</button>
   </div>
   <div class="grid2" style="margin-top:7px">
    <button id="actRoute" class="sec" onclick="sendCmd('route')">⤤ По точкам (<span id="wpCount">0</span>)</button>
    <button id="actGA" class="warn" onclick="sendCmd('go_around')">↺ 2-й круг</button>
   </div>
   <label style="display:flex;align-items:center;gap:7px;margin-top:8px;cursor:pointer;color:var(--fg);font-size:12px">
    <input id="landAfter" type="checkbox" checked style="width:auto;margin:0">
    Автопосадка после маршрута
   </label>

   <label id="lblAlt">Высота, м MSL</label>
   <div class="stepper">
    <button onclick="bump('alt',-1)">−</button>
    <input id="alt" type="number" step="10" value="1000" onchange="pushTargets()">
    <button onclick="bump('alt',1)">+</button>
   </div>

   <label id="lblIas">Скорость (IAS), м/с</label>
   <div class="stepper">
    <button onclick="bump('ias',-1)">−</button>
    <input id="ias" type="number" step="1" value="46" onchange="pushTargets()">
    <button onclick="bump('ias',1)">+</button>
   </div>

   <label>Курс (HDG), ° магн.</label>
   <div class="stepper">
    <button onclick="bump('hdg',-1)">−10°</button>
    <input id="hdg" type="number" step="1" placeholder="авто" onchange="pushTargets()">
    <button onclick="bump('hdg',1)">+10°</button>
    <button onclick="$('hdg').value='';pushTargets()">Авто</button>
   </div>
  </div>

  <div class="card">
   <h3>Полоса (apt.dat) <button class="sec sm" onclick="selectRunway('AUTO')">Авто</button></h3>
   <div class="rwy-box">
    <div class="rwy-title" id="rwyTitle">—</div>
    <div class="rwy-sub" id="rwySub">—</div>
   </div>
   <input id="rwySearch" placeholder="Фильтр (USSS, USCC, 26R...)" oninput="filterSelect('rwySelect', this.value, true)">
   <select id="rwySelect" style="margin-top:6px" onchange="if(this.value) selectRunway(this.value)">
    <option value="AUTO">Авто (ближайшая ВПП)</option>
   </select>
  </div>

  <div class="card">
   <h3>Перелёт A → B</h3>
   <div class="rwy-box" id="destBox" style="display:none">
    <div class="rwy-title" id="destTitle">—</div>
    <div class="rwy-sub" id="destSub">—</div>
   </div>
   <input id="destSearch" placeholder="Поиск города / ICAO (USSS, UUEE, KJFK...)" oninput="filterSelect('destSelect', this.value, false)">
   <select id="destSelect" style="margin-top:6px">
    <option value="">— Выберите полосу назначения —</option>
   </select>
   <div class="grid2" style="margin-top:8px">
    <button class="sec" onclick="planFlight(false)">Построить</button>
    <button class="ok" onclick="planFlight(true)">Взлёт → Посадка</button>
   </div>
  </div>
 </div>

 <!-- Правая колонка: 2D Радар + ILS + Приборы + Лог -->
 <div style="display:flex;flex-direction:column;gap:12px">
  <div class="card">
   <h3>Навигация и заход
    <span class="row" style="flex:0 0 auto;gap:5px">
     <button class="sec sm" onclick="setZoom(5)">5 км</button>
     <button class="sec sm" onclick="setZoom(20)">20 км</button>
     <button class="sec sm" onclick="setZoom(80)">80 км</button>
     <button class="sec sm" onclick="setZoom(220)">220 км</button>
     <button id="btnCenter" class="sec sm" onclick="toggleCenter()">Центр: Самолёт</button>
    </span>
   </h3>
   <div class="nd-wrap">
    <div>
     <canvas id="ndCanvas"></canvas>
     <canvas id="vnavCanvas"></canvas>
     <div class="row" style="margin-top:7px;flex-wrap:wrap;justify-content:flex-end">
      <button class="sec sm" style="flex:0 0 auto" onclick="makeCircuit('left')">↻ Круг</button>
      <button class="sec sm" style="flex:0 0 auto" onclick="popWp()">↩ Убрать</button>
      <button class="sec sm" style="flex:0 0 auto" onclick="clearWp()">✕ Очистить</button>
     </div>
    </div>
    <div style="display:flex;flex-direction:column;gap:8px">
     <canvas id="ilsCanvas"></canvas>
     <div id="papiBox" class="papi-box">
      <div class="row"><span class="lbl" style="font-size:10.5px;color:var(--mu);text-transform:uppercase">PAPI (3.0°)</span><span id="papiAng" class="sub" style="text-align:right">—</span></div>
      <div class="papi-lamps">
       <div id="papi0" class="papi-lamp"></div>
       <div id="papi1" class="papi-lamp"></div>
       <div id="papi2" class="papi-lamp"></div>
       <div id="papi3" class="papi-lamp"></div>
      </div>
      <div id="papiPos" class="sub" style="font-size:10.5px;color:var(--mu)">—</div>
     </div>
     <div class="kpi" style="flex:1">
      <div class="lbl">Заход / ВПП</div>
      <div class="val" id="kDist" style="font-size:16px">—</div>
      <div class="sub" id="kLat">боковое —</div>
      <div class="sub" id="kGs">глиссада —</div>
     </div>
    </div>
   </div>

   <div class="kpis">
    <div class="kpi"><div class="lbl">Высота MSL</div><div class="val" id="kAlt">—</div><div class="sub" id="kAltSub">—</div></div>
    <div class="kpi"><div class="lbl">Скорость IAS</div><div class="val" id="kSpd">—</div><div class="sub" id="kSpdSub">—</div></div>
    <div class="kpi"><div class="lbl">Курс HDG</div><div class="val" id="kHdg">—</div><div class="sub" id="kHdgSub">—</div></div>
    <div class="kpi"><div class="lbl">Крен / Тангаж</div><div class="val" id="kPhi">—</div><div class="sub" id="kTheta">—</div></div>
    <div class="kpi"><div class="lbl">Верт. скорость</div><div class="val" id="kVz">—</div><div class="sub" id="kAgl">—</div></div>
    <div class="kpi"><div class="lbl">Газ / Тормоз</div><div class="val" id="kThr">—</div><div class="sub" id="kBrake">—</div></div>
   </div>

   <div class="bars">
    <div class="bar-wrap"><div class="row"><span class="lbl">Элероны</span><span id="vAil" class="sub" style="text-align:right">—</span></div><div class="bar-track"><div id="bAil" class="bar-fill"></div></div></div>
    <div class="bar-wrap"><div class="row"><span class="lbl">Руль высоты</span><span id="vElev" class="sub" style="text-align:right">—</span></div><div class="bar-track"><div id="bElev" class="bar-fill"></div></div></div>
    <div class="bar-wrap"><div class="row"><span class="lbl">Руль направл.</span><span id="vRud" class="sub" style="text-align:right">—</span></div><div class="bar-track"><div id="bRud" class="bar-fill"></div></div></div>
    <div class="bar-wrap"><div class="row"><span class="lbl">Газ</span><span id="vThr" class="sub" style="text-align:right">—</span></div><div class="bar-track"><div id="bThr" class="bar-fill" style="background:var(--ok)"></div></div></div>
   </div>
  </div>

  <div class="card">
   <h3>Журнал роутера</h3>
   <pre id="log"></pre>
  </div>
 </div>
</main>

<script>
const $ = id => document.getElementById(id);
const M2FT = 3.28084, MS2KT = 1.94384, MS2FPM = 196.8504;
let aviationUnits = false;      // false = м & м/с, true = ft & kt
let ndRangeKm = 8;
let ndCenterPlane = true;
let panN = 0, panE = 0;
let dragState = null;
let lastState = null;
let filterTimers = {};
let ndTransform = null;
let lastNearbyKey = "";
let lastLogKey = "";
let destLoadedOnce = false;

function fmt(v, d=1){ return (v===undefined||v===null||!Number.isFinite(Number(v))) ? "—" : Number(v).toFixed(d); }
function showErr(msg){
  if(!msg){ $("alertBar").classList.remove("show"); return; }
  $("alertText").textContent = msg;
  $("alertBar").classList.add("show");
}
async function post(url, body){
  try{
    const r = await fetch(url, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body||{})});
    const j = await r.json();
    if(!j.ok && j.error) showErr(j.error); else if(j.ok) showErr("");
    return j;
  } catch(e){ showErr("Ошибка связи с сервером пульта"); return {ok:false}; }
}

function uiToSiTargets(){
  const aRaw = $("alt").value, iRaw = $("ias").value, hRaw = $("hdg").value;
  return {
    alt: aRaw === "" ? null : (aviationUnits ? Number(aRaw)/M2FT : Number(aRaw)),
    ias: iRaw === "" ? null : (aviationUnits ? Number(iRaw)/MS2KT : Number(iRaw)),
    hdg: hRaw === "" ? null : ((Number(hRaw) % 360) + 360) % 360,
  };
}
function toggleUnits(){
  const si = uiToSiTargets();
  aviationUnits = !aviationUnits;
  $("btnUnits").textContent = aviationUnits ? "Ед: ft / kt" : "Ед: м / м/с";
  $("lblAlt").textContent = aviationUnits ? "Высота, ft MSL" : "Высота, м MSL";
  $("lblIas").textContent = aviationUnits ? "Скорость (IAS), kt" : "Скорость (IAS), м/с";
  $("alt").step = aviationUnits ? "100" : "10";
  $("ias").step = aviationUnits ? "2" : "1";
  if(si.alt !== null) $("alt").value = Math.round(aviationUnits ? si.alt*M2FT : si.alt);
  if(si.ias !== null) $("ias").value = Math.round(aviationUnits ? si.ias*MS2KT : si.ias);
  if(lastState) render(lastState);
}
function bump(field, dir){
  const el = $(field);
  if(field === "hdg"){
    let cur = el.value === "" ? Math.round((lastState?.telemetry?.hdg) || 0) : Number(el.value);
    cur = (cur + dir * 10 + 360) % 360;
    el.value = cur;
  } else if(field === "alt"){
    const step = aviationUnits ? 200 : 50;
    el.value = Math.max(0, Math.round((Number(el.value)||0) + dir * step));
  } else if(field === "ias"){
    const step = aviationUnits ? 5 : 2;
    el.value = Math.max(20, Math.round((Number(el.value)||0) + dir * step));
  }
  pushTargets();
}
function pushTargets(){ post("api/targets", uiToSiTargets()); }
function sendCmd(act){
  const body = Object.assign({action: act}, uiToSiTargets());
  if(act === "takeoff") body.hdg = null;
  if(act === "route") body.land_after = $("landAfter").checked;
  post("api/action", body);
}
async function makeCircuit(side){
  const r = await post("api/circuit", {side});
  if(r.ok){ $("landAfter").checked = true; }
}
function toggleAp(){ post("api/ap", {engaged: !(lastState && lastState.ap_engaged)}); }
function toggleRecord(){ post("api/record", {enabled: !(lastState && lastState.recording)}); }
function selectRunway(ref){ post("api/runway", {rwy: ref}); }
function applyConn(){
  post("api/connection", {transport: $("transport").value, host: $("host").value, port: Number($("port").value)});
  $("connBar").classList.remove("show");
}
function setZoom(km){ ndRangeKm = km; if(lastState) drawND(lastState); }
function toggleCenter(){
  ndCenterPlane = !ndCenterPlane;
  if(ndCenterPlane){ panN = 0; panE = 0; }
  $("btnCenter").textContent = ndCenterPlane ? "Центр: Самолёт" : "Центр: Свободный";
  if(lastState) drawND(lastState);
}
function popWp(){
  if(!lastState || !lastState.route || !lastState.route.length) return;
  const next = lastState.route.slice(0, -1);
  post("api/route", {route: next});
}
function clearWp(){ post("api/route", {route: []}); }

function fillRwyOptions(selId, list, includeAuto, keepVal){
  const sel = $(selId);
  const cur = keepVal !== undefined ? keepVal : sel.value;
  let html = includeAuto ? `<option value="AUTO">Авто (ближайшая ВПП)</option>` : `<option value="">— Выберите полосу —</option>`;
  html += list.map(x => {
    const d = x.dist_km !== null && x.dist_km !== undefined ? ` (${x.dist_km} км)` : "";
    return `<option value="${x.ref}">${x.ref} · ${x.airport}${d} · ${x.length_m}м</option>`;
  }).join("");
  sel.innerHTML = html;
  if(cur && [...sel.options].some(o => o.value === cur)) sel.value = cur;
}

function filterSelect(selId, q, includeAuto){
  clearTimeout(filterTimers[selId]);
  filterTimers[selId] = setTimeout(async () => {
    const r = await fetch("api/runways?q=" + encodeURIComponent((q || "").trim()));
    const list = await r.json();
    fillRwyOptions(selId, list, includeAuto);
    if(!includeAuto && list.length && (q || "").trim().length >= 2){
      $(selId).value = list[0].ref;
    }
  }, 180);
}

async function planFlight(startNow){
  const ref = $("destSelect").value;
  if(!ref){ showErr("Выберите полосу назначения из списка"); return; }
  const si = uiToSiTargets();
  const r = await post("api/flight", {dest: ref, alt: si.alt, ias: si.ias, start: startNow});
  if(r.ok){
    $("landAfter").checked = true;
    if(r.dist_km > ndRangeKm){ ndRangeKm = Math.min(300, Math.max(15, Math.ceil(r.dist_km * 1.3))); }
  }
}

// Горячая клавиша Esc = выключить AP
window.addEventListener("keydown", e => {
  if(e.key === "Escape" && lastState && lastState.ap_engaged){
    post("api/ap", {engaged: false});
  }
});

// Масштабирование карты колёсиком мыши (1..300 км)
$("ndCanvas").addEventListener("wheel", e => {
  e.preventDefault();
  const factor = e.deltaY < 0 ? 0.84 : 1.19;
  ndRangeKm = Math.max(1.0, Math.min(300.0, +(ndRangeKm * factor).toFixed(2)));
  if(lastState) drawND(lastState);
}, {passive: false});

// Перетаскивание карты (pan) и клик для добавления точки маршрута
$("ndCanvas").addEventListener("mousedown", e => {
  if(e.button !== 0 || !ndTransform) return;
  dragState = {x0: e.clientX, y0: e.clientY, startN: ndTransform.centerN, startE: ndTransform.centerE, moved: false};
  $("ndCanvas").classList.add("dragging");
});
window.addEventListener("mousemove", e => {
  if(!dragState || !ndTransform) return;
  const dx = e.clientX - dragState.x0, dy = e.clientY - dragState.y0;
  if(!dragState.moved && Math.hypot(dx, dy) > 5){
    dragState.moved = true;
    ndCenterPlane = false;
    $("btnCenter").textContent = "Центр: Свободный";
  }
  if(dragState.moved){
    const rect = $("ndCanvas").getBoundingClientRect();
    const dprX = $("ndCanvas").width / rect.width;
    const dprY = $("ndCanvas").height / rect.height;
    panE = dragState.startE - (dx * dprX) / ndTransform.scale;
    panN = dragState.startN + (dy * dprY) / ndTransform.scale;
    if(lastState) drawND(lastState);
  }
});
window.addEventListener("mouseup", e => {
  if(!dragState) return;
  const wasMoved = dragState.moved;
  dragState = null;
  $("ndCanvas").classList.remove("dragging");
  if(!wasMoved && ndTransform && e.target === $("ndCanvas")){
    const rect = $("ndCanvas").getBoundingClientRect();
    const px = (e.clientX - rect.left) * ($("ndCanvas").width / rect.width);
    const py = (e.clientY - rect.top) * ($("ndCanvas").height / rect.height);
    const {cx, cy, scale, centerN, centerE} = ndTransform;
    post("api/waypoint", {n: centerN - (py - cy) / scale, e: centerE + (px - cx) / scale});
  }
});

function setBar(bId, vId, val, isThr){
  if(val===undefined||val===null||!Number.isFinite(Number(val))){ $(vId).textContent="—"; $(bId).style.width="0%"; return; }
  const x = Number(val);
  $(vId).textContent = isThr ? (x*100).toFixed(0)+"%" : x.toFixed(2);
  const pct = isThr ? Math.max(0, Math.min(100, x*100)) : Math.max(0, Math.min(100, (x+1)*50));
  $(bId).style.width = pct.toFixed(0) + "%";
}

function drawND(s){
  const cv = $("ndCanvas");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = cv.clientWidth || 500, h = cv.clientHeight || 340;
  if(cv.width !== Math.round(w*dpr) || cv.height !== Math.round(h*dpr)){
    cv.width = Math.round(w*dpr); cv.height = Math.round(h*dpr);
  }
  const ctx = cv.getContext("2d");
  ctx.clearRect(0,0,cv.width,cv.height);
  const W = cv.width, H = cv.height, cx = W/2, cy = H/2;
  const rangeM = ndRangeKm * 1000;
  const scale = (Math.min(W, H) * 0.44) / rangeM;
  const t = s.telemetry || {};
  const planeN = t.n_pos || 0, planeE = t.e_pos || 0;
  const centerN = (ndCenterPlane && s.connected) ? planeN : panN;
  const centerE = (ndCenterPlane && s.connected) ? planeE : panE;
  ndTransform = {cx, cy, scale, centerN, centerE};
  const toXY = (n, e) => [cx + (e - centerE) * scale, cy - (n - centerN) * scale];

  // Кольца дальности
  ctx.strokeStyle = "#16212f"; ctx.lineWidth = 1*dpr;
  ctx.font = `${10*dpr}px ui-monospace,monospace`; ctx.fillStyle = "#526680";
  for(const frac of [0.33, 0.66, 1.0]){
    const r = Math.min(W,H)*0.44*frac;
    ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI*2); ctx.stroke();
    ctx.fillText((ndRangeKm*frac).toFixed(1)+" км", cx + 4*dpr, cy - r + 11*dpr);
  }
  // Ось захода (10 км до порога)
  const [ax0, ay0] = toXY(-10000, 0), [ax1, ay1] = toXY(0, 0);
  ctx.save(); ctx.setLineDash([5*dpr, 5*dpr]); ctx.strokeStyle = "rgba(56,189,248,.45)";
  ctx.beginPath(); ctx.moveTo(ax0, ay0); ctx.lineTo(ax1, ay1); ctx.stroke(); ctx.restore();

  // Полоса ВПП (от порога 0 до длины полосы)
  const rLen = (s.runway && s.runway.length_m) ? s.runway.length_m : 2500;
  const [rx0, ry0] = toXY(0, 0), [rx1, ry1] = toXY(rLen, 0);
  ctx.strokeStyle = "#e2e8f0"; ctx.lineWidth = Math.max(4*dpr, 45*scale);
  ctx.beginPath(); ctx.moveTo(rx0, ry0); ctx.lineTo(rx1, ry1); ctx.stroke();
  ctx.fillStyle = "#38bdf8"; ctx.fillText(s.runway ? s.runway.ref : "RWY", rx0 + 6*dpr, ry0 + 4*dpr);

  // Реальное положение огней PAPI слева от ВПП у TDZ во время посадки
  if(s.landing_active && t.papi_pos && t.papi_lights){
    const [pN, pE] = t.papi_pos;
    for(let i = 0; i < 4; i++){
      const [lx, ly] = toXY(pN, pE - (3 - i) * 14);
      ctx.fillStyle = t.papi_lights[i] === "W" ? "#ffffff" : "#ef4444";
      ctx.beginPath(); ctx.arc(lx, ly, 2.8*dpr, 0, Math.PI*2); ctx.fill();
    }
  }

  // Точка входа в створ (GATE)
  if(s.gate_local){
    const [gx, gy] = toXY(s.gate_local[0], s.gate_local[1]);
    ctx.strokeStyle = "#22c55e"; ctx.lineWidth = 1.5*dpr;
    ctx.beginPath(); ctx.arc(gx, gy, 5*dpr, 0, Math.PI*2); ctx.stroke();
    ctx.fillStyle = "#22c55e"; ctx.fillText("GATE", gx + 7*dpr, gy + 3*dpr);
  }

  // След полёта (trail)
  if(s.trail && s.trail.length > 1){
    ctx.strokeStyle = "rgba(167,139,250,.55)"; ctx.lineWidth = 1.5*dpr;
    ctx.beginPath();
    s.trail.forEach((pt, idx) => {
      const [px, py] = toXY(pt[0], pt[1]);
      if(idx===0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
  }

  // Точки маршрута (waypoints)
  if(s.route_local && s.route_local.length){
    ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 1.6*dpr;
    ctx.beginPath();
    if(s.connected){ const [px, py] = toXY(planeN, planeE); ctx.moveTo(px, py); }
    s.route_local.forEach((pt, i) => {
      const [wx, wy] = toXY(pt[0], pt[1]);
      if(i===0 && !s.connected) ctx.moveTo(wx, wy); else ctx.lineTo(wx, wy);
    });
    ctx.stroke();
    s.route_local.forEach((pt, i) => {
      const [wx, wy] = toXY(pt[0], pt[1]);
      const isAct = (i === 0 && s.ap_engaged);
      ctx.fillStyle = isAct ? "#22c55e" : "#f59e0b";
      ctx.beginPath(); ctx.arc(wx, wy, (isAct ? 5.5 : 4)*dpr, 0, Math.PI*2); ctx.fill();
      if(isAct){
        ctx.strokeStyle = "rgba(34,197,94,.6)"; ctx.lineWidth = 1.5*dpr;
        ctx.beginPath(); ctx.arc(wx, wy, 9*dpr, 0, Math.PI*2); ctx.stroke();
      }
      ctx.fillText(isAct && s.active_leg ? "→ " + s.active_leg.label : "WP"+(i+1), wx + 7*dpr, wy - 4*dpr);
    });
  }

  // Самолёт (в системе ВПП: вверх = курс ВПП)
  if(s.connected){
    const [px, py] = toXY(planeN, planeE);
    const rwyHdg = s.runway ? s.runway.hdg_mag : 0;
    const relRad = ((t.hdg || 0) - rwyHdg) * Math.PI / 180;
    ctx.save(); ctx.translate(px, py); ctx.rotate(relRad);
    // Вектор курса
    ctx.strokeStyle = "rgba(56,189,248,.6)"; ctx.lineWidth = 1.2*dpr;
    ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(0, -34*dpr); ctx.stroke();
    // Силуэт
    ctx.fillStyle = s.ap_engaged ? "#22c55e" : "#f59e0b";
    ctx.beginPath();
    ctx.moveTo(0, -10*dpr); ctx.lineTo(8*dpr, 7*dpr); ctx.lineTo(0, 3*dpr); ctx.lineTo(-8*dpr, 7*dpr);
    ctx.closePath(); ctx.fill();
    ctx.restore();
  }
}

function drawILS(s){
  const cv = $("ilsCanvas");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = cv.clientWidth || 200, h = cv.clientHeight || 180;
  if(cv.width !== Math.round(w*dpr) || cv.height !== Math.round(h*dpr)){
    cv.width = Math.round(w*dpr); cv.height = Math.round(h*dpr);
  }
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height, cx = W/2, cy = H/2;
  ctx.clearRect(0,0,W,H);
  const t = s.telemetry || {};
  const phi = (t.phi || 0) * Math.PI / 180;
  const theta = (t.theta || 0);

  // Авиагоризонт (небо/земля)
  ctx.save(); ctx.translate(cx, cy); ctx.rotate(-phi);
  const pitchPx = Math.max(-40, Math.min(40, theta * 2.2)) * dpr;
  ctx.fillStyle = "#102840"; ctx.fillRect(-W, -H + pitchPx, W*2, H);
  ctx.fillStyle = "#2b1d12"; ctx.fillRect(-W, pitchPx, W*2, H);
  ctx.strokeStyle = "#94a3b8"; ctx.lineWidth = 1.5*dpr;
  ctx.beginPath(); ctx.moveTo(-W, pitchPx); ctx.lineTo(W, pitchPx); ctx.stroke();
  ctx.restore();

  // Центральная птичка самолёта
  ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 2.2*dpr;
  ctx.beginPath(); ctx.moveTo(cx-22*dpr, cy); ctx.lineTo(cx-7*dpr, cy); ctx.lineTo(cx, cy+5*dpr);
  ctx.lineTo(cx+7*dpr, cy); ctx.lineTo(cx+22*dpr, cy); ctx.stroke();

  // Графический крест CDI / ILS (планки отклонения LOC и GS на заходе)
  const loc = Math.max(-2, Math.min(2, t.loc_dot || 0));
  const gs = Math.max(-2, Math.min(2, t.gs_dot || 0));
  const showCross = s.landing_active || (t.dist_thr !== undefined && t.dist_thr > -500 && t.dist_thr < 12000);
  if(showCross){
    const cdiX = cx - (loc / 2) * (W * 0.36);
    const cdiY = cy + (gs / 2) * (H * 0.36);
    ctx.save();
    ctx.strokeStyle = (Math.abs(loc) < 0.8 && Math.abs(gs) < 0.8) ? "rgba(34,197,94,.9)" : "rgba(232,121,249,.88)";
    ctx.lineWidth = 2*dpr;
    ctx.beginPath(); ctx.moveTo(cdiX, cy - H*0.36); ctx.lineTo(cdiX, cy + H*0.36); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx - W*0.36, cdiY); ctx.lineTo(cx + W*0.36, cdiY); ctx.stroke();
    ctx.restore();
  }

  // Шкалы LOC (снизу) и GS (справа)
  ctx.strokeStyle = "rgba(226,232,240,.35)"; ctx.lineWidth = 1*dpr;
  ctx.beginPath(); ctx.moveTo(cx-50*dpr, H-14*dpr); ctx.lineTo(cx+50*dpr, H-14*dpr); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(W-14*dpr, cy-50*dpr); ctx.lineTo(W-14*dpr, cy+50*dpr); ctx.stroke();

  // Ромб LOC (если самолёт правее оси, e>0 -> loc>0 -> ось слева)
  const lx = cx - (loc / 2) * 48 * dpr;
  ctx.fillStyle = Math.abs(loc) < 0.8 ? "#22c55e" : "#f59e0b";
  ctx.beginPath(); ctx.arc(lx, H-14*dpr, 4.5*dpr, 0, Math.PI*2); ctx.fill();

  // Ромб GS (если выше глиссады, gs>0 -> глиссада ниже)
  const gy = cy + (gs / 2) * 48 * dpr;
  ctx.fillStyle = Math.abs(gs) < 0.8 ? "#22c55e" : "#f59e0b";
  ctx.beginPath(); ctx.arc(W-14*dpr, gy, 4.5*dpr, 0, Math.PI*2); ctx.fill();
}

function drawVNAV(s){
  const cv = $("vnavCanvas");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = cv.clientWidth || 500, h = cv.clientHeight || 112;
  if(cv.width !== Math.round(w*dpr) || cv.height !== Math.round(h*dpr)){
    cv.width = Math.round(w*dpr); cv.height = Math.round(h*dpr);
  }
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const pts = s.vnav || [];
  ctx.font = `${10*dpr}px ui-monospace,monospace`;
  if(pts.length < 2){
    ctx.fillStyle = "#526680";
    ctx.fillText("VNAV — вертикальный профиль активен на маршруте и заходе", 12*dpr, H/2);
    return;
  }
  const padL = 48*dpr, padR = 22*dpr, padT = 14*dpr, padB = 20*dpr;
  const maxD = Math.max(2.0, pts[pts.length - 1].dist_km);
  const elevBase = (s.runway && s.runway.elev_m) ? s.runway.elev_m : 0;
  let minH = elevBase;
  let maxH = elevBase + 400;
  pts.forEach(p => { if(p.alt_m < minH) minH = p.alt_m; if(p.alt_m > maxH) maxH = p.alt_m; });
  maxH = Math.ceil((maxH + 120) / 100) * 100;
  minH = Math.max(0, Math.floor((minH - 50) / 50) * 50);

  const toX = d => padL + (d / maxD) * (W - padL - padR);
  const toY = alt => H - padB - ((alt - minH) / Math.max(50, maxH - minH)) * (H - padT - padB);

  // Сетка высот
  ctx.strokeStyle = "#16212f"; ctx.lineWidth = 1*dpr; ctx.fillStyle = "#64748b";
  for(const frac of [0, 0.5, 1]){
    const alt = minH + frac * (maxH - minH);
    const y = toY(alt);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    const txt = aviationUnits ? `${Math.round(alt*M2FT)}ft` : `${Math.round(alt)}м`;
    ctx.fillText(txt, 4*dpr, y + 3*dpr);
  }
  // Уровень порога ВПП
  const yRwy = toY(elevBase);
  ctx.fillStyle = "rgba(43,29,18,.55)";
  ctx.fillRect(padL, yRwy, W - padL - padR, H - padB - yRwy);

  // Линия целевого профиля маршрута
  ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 1.8*dpr;
  ctx.beginPath();
  pts.forEach((p, i) => {
    const x = toX(p.dist_km), y = toY(p.alt_m);
    if(i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Вектор текущей траектории (по текущему vz / ias)
  const t = s.telemetry || {};
  if(t.vz !== undefined && t.ias !== undefined && t.ias > 15){
    const slope = t.vz / t.ias; // м/м
    const projD = Math.min(maxD, Math.max(3.0, maxD * 0.28));
    const projH = Math.max(minH, Math.min(maxH, pts[0].alt_m + slope * projD * 1000));
    ctx.save(); ctx.setLineDash([4*dpr, 4*dpr]); ctx.strokeStyle = "#22c55e"; ctx.lineWidth = 1.5*dpr;
    ctx.beginPath(); ctx.moveTo(toX(0), toY(pts[0].alt_m)); ctx.lineTo(toX(projD), toY(projH)); ctx.stroke();
    ctx.restore();
  }

  // Точки и подписи
  pts.forEach((p, i) => {
    const x = toX(p.dist_km), y = toY(p.alt_m);
    ctx.fillStyle = i === 0 ? "#22c55e" : (p.label === "GATE" ? "#38bdf8" : (p.label === "RWY" ? "#e2e8f0" : "#f59e0b"));
    ctx.beginPath(); ctx.arc(x, y, (i === 0 ? 4.2 : 3.2)*dpr, 0, Math.PI*2); ctx.fill();
    if(i > 0){
      ctx.fillStyle = "#94a3b8";
      ctx.fillText(p.label, Math.min(W - padR - 24*dpr, x - 8*dpr), H - 5*dpr);
    }
  });
}

function render(s){
  lastState = s;
  // Статусы в шапке
  $("connPill").textContent = s.connected ? `X-Plane LIVE (${(s.connection?.channel||"").toUpperCase()})` : "X-Plane: нет связи";
  $("connPill").className = "pill " + (s.connected ? "ok" : "bad");
  $("btnApMaster").textContent = s.ap_engaged ? "AP MASTER: ON" : "AP MASTER: OFF";
  $("btnApMaster").className = s.ap_engaged ? "ok" : "bad";
  $("phasePill").textContent = s.phase || "STANDBY";
  $("phasePill").className = "pill " + (s.ap_engaged ? "ac" : "warn");
  if(s.active_leg){
    $("legPill").style.display = "inline-block";
    $("legPill").textContent = `→ ${s.active_leg.label} · ${s.active_leg.dist_km} км · ${s.active_leg.eta_min} мин`;
  } else {
    $("legPill").style.display = "none";
  }
  $("elapsed").textContent = s.ap_engaged ? `${s.elapsed}s` : "";

  $("btnRec").textContent = s.recording ? "● REC ON" : "● REC";
  $("btnRec").className = "sm " + (s.recording ? "bad" : "sec");

  $("modelsTag").textContent = (s.missing_models && s.missing_models.length) ? "нет моделей!" : (s.models_ready ? "3 модели OK" : "готовы");
  $("modelsTag").className = "pill " + ((s.missing_models && s.missing_models.length) ? "bad" : "ok");
  if(s.alert) showErr(s.alert);

  // Подсветка активной кнопки режима
  const mapAct = {takeoff:"actTakeoff", fly:"actFly", land:"actLand", route:"actRoute", go_around:"actGA"};
  Object.values(mapAct).forEach(id => $(id).classList.remove("active"));
  if(s.ap_engaged && mapAct[s.action]) $(mapAct[s.action]).classList.add("active");
  $("wpCount").textContent = (s.route || []).length;

  // Полоса ВПП
  if(s.runway){
    $("rwyTitle").textContent = `${s.runway.ref} · ${s.runway.airport}` + (s.runway.auto ? " (авто)" : "");
    $("rwySub").textContent = `Курс ${s.runway.hdg_mag}°M · Порог ${s.runway.elev_m}м · Длина ${s.runway.length_m}м`;
  } else {
    $("rwyTitle").textContent = "—";
    $("rwySub").textContent = "—";
  }
  if(s.dest_runway){
    $("destBox").style.display = "block";
    $("destTitle").textContent = `→ ${s.dest_runway.ref} · ${s.dest_runway.airport}`;
    const eta = s.dest_runway.eta_min !== null && s.dest_runway.eta_min !== undefined ? ` · ETA ${s.dest_runway.eta_min} мин` : "";
    $("destSub").textContent = (s.dest_runway.dist_km !== null ? `${s.dest_runway.dist_km} км${eta} · ` : "") + `Порог ${s.dest_runway.elev_m}м`;
  } else {
    $("destBox").style.display = "none";
  }
  const near = s.nearby_runways || [];
  const curRef = s.runway ? s.runway.ref : "";
  const nearKey = curRef + "|" + near.map(r => r.ref).join(",");
  if(nearKey !== lastNearbyKey && !$("rwySearch").value.trim()){
    lastNearbyKey = nearKey;
    fillRwyOptions("rwySelect", near, true, (s.runway && !s.runway.auto) ? curRef : "AUTO");
  }
  if(!destLoadedOnce && s.connected && !$("destSearch").value.trim()){
    destLoadedOnce = true;
    filterSelect("destSelect", "", false);
  }

  // Приборы
  const t = s.telemetry || {};
  const at = s.active_targets || {};
  if(t.h !== undefined){
    $("kAlt").textContent = aviationUnits ? `${fmt(t.h_ft,0)} ft` : `${fmt(t.h,1)} м`;
    const tgtAlt = at.alt !== undefined ? (aviationUnits ? ` · цель ${fmt(at.alt*M2FT,0)} ft` : ` · цель ${fmt(at.alt,0)} м`) : "";
    $("kAltSub").textContent = (aviationUnits ? `${fmt(t.h,0)} м` : `${fmt(t.h_ft,0)} ft`) + tgtAlt;
  } else { $("kAlt").textContent = "—"; $("kAltSub").textContent = "—"; }

  if(t.ias !== undefined){
    $("kSpd").textContent = aviationUnits ? `${fmt(t.ias_kt,0)} kt` : `${fmt(t.ias,1)} м/с`;
    const tgtIas = at.ias !== undefined ? (aviationUnits ? ` · цель ${fmt(at.ias*MS2KT,0)} kt` : ` · цель ${fmt(at.ias,1)}`) : "";
    $("kSpdSub").textContent = (aviationUnits ? `${fmt(t.ias,1)} м/с` : `${fmt(t.ias_kt,0)} kt`) + tgtIas;
  } else { $("kSpd").textContent = "—"; $("kSpdSub").textContent = "—"; }

  $("kHdg").textContent = t.hdg !== undefined ? `${fmt(t.hdg,0)}°` : "—";
  $("kHdgSub").textContent = at.hdg !== undefined ? `цель ${fmt(at.hdg,0)}°` : "—";
  $("kPhi").textContent = t.phi !== undefined ? `${fmt(t.phi,1)}°` : "—";
  $("kTheta").textContent = `тангаж ${t.theta !== undefined ? fmt(t.theta,1)+"°" : "—"}`;
  $("kVz").textContent = t.vz !== undefined ? (aviationUnits ? `${fmt(t.vz_fpm,0)} fpm` : `${fmt(t.vz,2)} м/с`) : "—";
  $("kAgl").textContent = t.agl !== undefined ? (aviationUnits ? `AGL ${fmt(t.agl_ft,0)} ft` : `AGL ${fmt(t.agl,1)} м`) : "AGL —";
  $("kThr").textContent = t.thr !== undefined ? `${fmt(t.thr*100,0)}%` : "—";
  $("kBrake").textContent = `тормоз ${t.brake !== undefined ? fmt(t.brake*100,0)+"%" : "—"}`;

  // PAPI под авиагоризонтом во время посадки
  const papiBox = $("papiBox");
  if(s.landing_active && t.papi_lights){
    papiBox.classList.add("show");
    $("papiAng").textContent = t.papi_angle !== null ? `${fmt(t.papi_angle,2)}°` : "—";
    for(let i = 0; i < 4; i++){
      $("papi"+i).className = "papi-lamp " + (t.papi_lights[i] || "");
    }
    if(t.papi_pos){
      $("papiPos").textContent = `слева ${Math.abs(t.papi_pos[1]).toFixed(0)} м · +${t.papi_pos[0].toFixed(0)} м от торца`;
    }
  } else {
    papiBox.classList.remove("show");
  }

  const fmtOff = m => Math.abs(m) >= 1000 ? `${m>=0?'+':''}${(m/1000).toFixed(1)} км` : `${m>=0?'+':''}${fmt(m,1)} м`;
  $("kDist").textContent = t.dist_thr !== undefined ? `${(t.dist_thr/1000).toFixed(2)} км` : "—";
  $("kLat").textContent = t.e_pos !== undefined ? `ось ${fmtOff(t.e_pos)} (LOC ${fmt(t.loc_dot,2)})` : "ось —";
  $("kGs").textContent = t.gs_err !== undefined ? `глиссада ${fmtOff(t.gs_err)}` : "глиссада —";

  setBar("bAil", "vAil", t.ail, false);
  setBar("bElev", "vElev", t.elev, false);
  setBar("bRud", "vRud", t.rud, false);
  setBar("bThr", "vThr", t.thr, true);

  const logLines = s.log || [];
  const logKey = logLines.length + ":" + (logLines[logLines.length - 1] || "");
  if(logKey !== lastLogKey){
    lastLogKey = logKey;
    $("log").textContent = logLines.join("\\n");
  }
  drawND(s);
  drawVNAV(s);
  drawILS(s);
}

// SSE-поток телеметрии (~8 Гц) с автопереподключением
function connectStream(){
  const es = new EventSource("api/stream");
  es.onmessage = e => { try{ render(JSON.parse(e.data)); } catch(_){} };
  es.onerror = () => { es.close(); setTimeout(connectStream, 1500); };
}
fetch("api/status").then(r=>r.json()).then(render).catch(()=>{});
connectStream();
</script></body></html>
"""
