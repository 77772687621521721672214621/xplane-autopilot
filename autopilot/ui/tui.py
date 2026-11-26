"""
tui.py
======
Консольный интерфейс на стандартной библиотеке curses для запуска и контроля обучения.
См. `?` внутри UI или docs/MANUAL.md.

Вкладки:  1 Dashboard   2 Config   3 Curriculum   4 Eval   5 Runs   6 Logs   7 Agent
"""

from __future__ import annotations

import argparse
import curses
import locale
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..rl.config import PARAMS, STAGES, LIVE_PARAMS, defaults, parse_value
from .runctl import RunManager

TABS = ("Dashboard", "Config", "Curriculum", "Eval", "Runs", "Logs", "Agent")
NUM_STAGES = len(STAGES)

HELP_LINES = [
    "GLOBAL",
    "  Tab / Shift-Tab, 1-7   switch tab            ?  this help          q  quit",
    "  s  start training (Config values)            p  pause / resume",
    "  x  graceful stop (via control file)          X  stop via SIGTERM (also graceful: saves)",
    "  K  KILL -9 the trainer (asks to confirm; no checkpoint is written)",
    "  e  evaluate now        c  save checkpoint now",
    "  [  /  ]  curriculum stage down / up (live if running, else start stage)",
    "  a  toggle auto-curriculum",
    "LISTS   Up/Down or k/j  move     PgUp/PgDn  page     Home/End  jump",
    "CONFIG  Enter  edit value (Enter accept, Esc cancel)   Space  toggle bool",
    "        d  reset to default     * marks values that apply live",
    "CURRICULUM  Enter  jump to stage (live if running)",
    "RUNS    Enter  attach to run    R  resume run    N  new run name",
    "LOGS    f  follow on/off        Up/Down  scroll",
    "",
    "Training keeps running if you quit the UI (choose 'detach').",
    "Press any key to close this help.",
]

SPARK_UNI = "▁▂▃▄▅▆▇█"
SPARK_ASCII = " .:-=+*#"


def fmt_num(x: float) -> str:
    x = float(x)
    for unit, div in (("B", 1e9), ("M", 1e6), ("k", 1e3)):
        if abs(x) >= div:
            return f"{x / div:.2f}{unit}"
    return f"{x:.0f}"


def fmt_time(sec: float) -> str:
    sec = int(max(0, sec))
    return f"{sec // 3600:d}h{(sec % 3600) // 60:02d}m{sec % 60:02d}s"


def sparkline(values: List[float], width: int, unicode_ok: bool) -> str:
    if not values or width <= 0:
        return ""
    chars = SPARK_UNI if unicode_ok else SPARK_ASCII
    n = len(values)
    if n > width:  # усредняем значения по корзинам ширины экрана
        step = n / width
        values = [sum(values[int(i * step):max(int(i * step) + 1, int((i + 1) * step))]) /
                  max(1, len(values[int(i * step):max(int(i * step) + 1, int((i + 1) * step))]))
                  for i in range(width)]
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1.0
    return "".join(chars[min(len(chars) - 1, int((v - lo) / span * (len(chars) - 1) + 0.5))] for v in values)


class App:
    def __init__(self, stdscr, runs: RunManager) -> None:
        self.scr = stdscr
        self.runs = runs
        self.cfg: Dict[str, Any] = defaults()
        self.tab = 0
        self.sel = {"Config": 0, "Curriculum": 0, "Runs": 0}
        self.edit: Optional[Dict[str, Any]] = None       # {"param": Param, "buf": str}
        self.modal: Optional[str] = None                 # "help" | "quit" | "kill"
        self.flash_msg = ""
        self.flash_until = 0.0
        self.follow = True
        self.log_scroll = 0
        self.unicode_ok = "utf" in (locale.getpreferredencoding(False) or "").lower()
        self.run_list: List = []
        self._run_list_t = 0.0
        self.quit = False

        try:
            curses.curs_set(0)
        except curses.error:
            pass
        self.scr.keypad(True)
        self.scr.timeout(200)
        self.colors = {}
        if curses.has_colors():
            curses.start_color()
            try:
                curses.use_default_colors()
                bg = -1
            except curses.error:
                bg = curses.COLOR_BLACK
            for i, (fg, b) in enumerate(
                [(curses.COLOR_BLACK, curses.COLOR_CYAN), (curses.COLOR_GREEN, bg), (curses.COLOR_YELLOW, bg),
                 (curses.COLOR_RED, bg), (curses.COLOR_CYAN, bg), (curses.COLOR_WHITE, curses.COLOR_BLUE)], start=1):
                curses.init_pair(i, fg, b)
            self.colors = {"hdr": curses.color_pair(1), "ok": curses.color_pair(2), "warn": curses.color_pair(3),
                           "bad": curses.color_pair(4), "acc": curses.color_pair(5), "sel": curses.color_pair(6)}

    # Вспомогательные методы отрисовки
    def attr(self, name: str, extra: int = 0) -> int:
        return self.colors.get(name, 0) | extra

    def put(self, y: int, x: int, text: str, attr: int = 0) -> None:
        h, w = self.scr.getmaxyx()
        if y < 0 or y >= h or x >= w:
            return
        try:
            self.scr.addstr(y, x, text[: max(0, w - x - (1 if y == h - 1 else 0))], attr)
        except curses.error:
            pass

    def flash(self, msg: str, secs: float = 4.0) -> None:
        self.flash_msg, self.flash_until = msg, time.time() + secs

    def running(self) -> bool:
        return self.runs.is_running()

    def state_attr(self, state: str) -> int:
        return self.attr({"running": "ok", "paused": "warn", "starting": "warn", "finished": "acc",
                          "stopped": "acc", "error": "bad", "dead": "bad", "crashed": "bad"}.get(state, ""),
                         curses.A_BOLD)

    # Действия пользователя
    def action_start(self, resume: bool = False) -> None:
        if self.running():
            self.flash("A trainer is already running for this run (p pause, x stop).")
            return
        vals = dict(self.cfg)
        if resume:
            if not self.runs.selected:
                self.flash("Select a run first (Runs tab).")
                return
            vals["resume"], vals["run_name"] = "auto", self.runs.selected
        elif not vals.get("run_name"):
            vals["run_name"] = self.runs.new_run_name()
        elif (self.runs.runs_dir / vals["run_name"] / "checkpoints" / "latest.pt").exists():
            self.flash(f"Run '{vals['run_name']}' already has checkpoints: change run_name, or resume it from the Runs tab (R).")
            return
        try:
            name = self.runs.launch(vals)
            self.flash(f"Started run '{name}'.")
            self.tab = 0
        except Exception as exc:  # noqa: BLE001
            self.flash(f"Launch failed: {exc}")

    def send(self, cmd: Dict[str, Any], ok_msg: str = "") -> None:
        if not self.running():
            self.flash("No running trainer.")
            return
        self.runs.send(cmd)
        if ok_msg:
            self.flash(ok_msg)

    def action_pause(self) -> None:
        if self.runs.state() == "paused":
            self.send({"cmd": "resume"}, "Resume sent.")
        else:
            self.send({"cmd": "pause"}, "Pause sent (takes effect after the current update).")

    def current_stage(self) -> int:
        st = self.runs.data.status.get("stage")
        return int(st) if st and self.running() else int(self.cfg["start_stage"])

    def set_stage(self, stage: int) -> None:
        stage = max(1, min(NUM_STAGES, stage))
        if self.running():
            self.send({"cmd": "stage", "value": stage}, f"Stage {stage} requested.")
        else:
            self.cfg["start_stage"] = stage
            self.flash(f"Start stage set to {stage} (applies on next launch).")

    def toggle_auto(self) -> None:
        v = not bool(self.runs.data.status.get("auto_curriculum", self.cfg["auto_curriculum"]))
        self.cfg["auto_curriculum"] = v
        if self.running():
            self.send({"cmd": "set", "name": "auto_curriculum", "value": v}, f"auto-curriculum {'ON' if v else 'OFF'}")
        else:
            self.flash(f"auto-curriculum {'ON' if v else 'OFF'} (next launch)")

    def apply_param(self, p, value: Any) -> None:
        self.cfg[p.name] = value
        if self.running() and p.name in LIVE_PARAMS:
            self.runs.send({"cmd": "set", "name": p.name, "value": value})
            self.flash(f"{p.name} = {value} (sent live)")
        else:
            self.flash(f"{p.name} = {value}" + ("" if not self.running() else " (applies on next launch)"))

    # Обработка нажатий клавиш
    def handle_key(self, ch: int) -> None:
        if self.modal == "help":
            self.modal = None
            return
        if self.modal == "kill":
            if 0 <= ch < 256 and chr(ch) == "y":
                self.runs.kill()
                self.flash("SIGKILL sent (no checkpoint written; resume from latest.pt).")
            self.modal = None
            return
        if self.modal == "quit":
            c = chr(ch).lower() if 0 <= ch < 256 else ""
            if c == "d":
                self.quit = True
            elif c == "s":
                self.runs.send({"cmd": "stop"})
                self.quit = True
            elif c in ("c", "\x1b"):
                self.modal = None
            return
        if self.edit is not None:
            self.handle_edit_key(ch)
            return

        c = chr(ch) if 0 <= ch < 256 else ""
        if ch in (9,):  # Tab
            self.tab = (self.tab + 1) % len(TABS)
        elif ch == curses.KEY_BTAB:
            self.tab = (self.tab - 1) % len(TABS)
        elif c in "1234567" and c:
            self.tab = int(c) - 1
        elif c == "?":
            self.modal = "help"
        elif c == "q":
            if self.running():
                self.modal = "quit"
            else:
                self.quit = True
        elif c == "s":
            self.action_start()
        elif c == "p":
            self.action_pause()
        elif c == "x":
            self.send({"cmd": "stop"}, "Graceful stop requested (finishes current update, saves latest.pt).")
        elif c == "X":
            self.runs.terminate()
            self.flash("SIGTERM sent: the trainer finishes the update, saves latest.pt and exits.")
        elif c == "K":
            if self.running():
                self.modal = "kill"
            else:
                self.flash("No running trainer.")
        elif c == "e":
            self.send({"cmd": "eval"}, "Evaluation requested.")
        elif c == "c":
            self.send({"cmd": "save"}, "Checkpoint requested.")
        elif c == "[":
            self.set_stage(self.current_stage() - 1)
        elif c == "]":
            self.set_stage(self.current_stage() + 1)
        elif c == "a":
            self.toggle_auto()
        else:
            getattr(self, f"keys_{TABS[self.tab].lower()}")(ch, c)

    def move(self, key: str, ch: int, n: int, page: int = 10) -> None:
        i = self.sel[key]
        if ch in (curses.KEY_UP, ord("k")):
            i -= 1
        elif ch in (curses.KEY_DOWN, ord("j")):
            i += 1
        elif ch == curses.KEY_PPAGE:
            i -= page
        elif ch == curses.KEY_NPAGE:
            i += page
        elif ch == curses.KEY_HOME:
            i = 0
        elif ch == curses.KEY_END:
            i = n - 1
        self.sel[key] = max(0, min(max(0, n - 1), i))

    def keys_dashboard(self, ch: int, c: str) -> None:
        pass

    def keys_config(self, ch: int, c: str) -> None:
        self.move("Config", ch, len(PARAMS))
        p = PARAMS[self.sel["Config"]]
        if ch in (10, 13, curses.KEY_ENTER):
            if p.type is bool:
                self.apply_param(p, not bool(self.cfg[p.name]))
            else:
                self.edit = {"param": p, "buf": str(self.cfg[p.name]), "fresh": True}
        elif c == " " and p.type is bool:
            self.apply_param(p, not bool(self.cfg[p.name]))
        elif c == "d":
            self.apply_param(p, p.default)

    def handle_edit_key(self, ch: int) -> None:
        e = self.edit
        assert e is not None
        if ch == 27:
            self.edit = None
        elif ch in (10, 13, curses.KEY_ENTER):
            try:
                self.apply_param(e["param"], parse_value(e["param"], e["buf"]))
                self.edit = None
            except ValueError as exc:
                self.flash(f"Invalid value: {exc}")
        elif ch in (curses.KEY_BACKSPACE, 127, 8):
            e["buf"], e["fresh"] = e["buf"][:-1], False
        elif ch == 21:  # Ctrl-U
            e["buf"] = ""
        elif 32 <= ch < 127:
            # Первый нажатый символ заменяет старое значение целиком
            e["buf"] = chr(ch) if e.get("fresh") else e["buf"] + chr(ch)
            e["fresh"] = False

    def keys_curriculum(self, ch: int, c: str) -> None:
        self.move("Curriculum", ch, NUM_STAGES)
        if ch in (10, 13, curses.KEY_ENTER):
            self.set_stage(self.sel["Curriculum"] + 1)

    def keys_eval(self, ch: int, c: str) -> None:
        pass

    def keys_runs(self, ch: int, c: str) -> None:
        self.refresh_run_list(force=True)
        self.move("Runs", ch, len(self.run_list))
        if ch in (10, 13, curses.KEY_ENTER) and self.run_list:
            name = self.run_list[self.sel["Runs"]].name
            self.runs.select(name)
            self.tab = 0
            self.flash(f"Attached to '{name}'.")
        elif c == "R" and self.run_list:
            name = self.run_list[self.sel["Runs"]].name
            self.runs.select(name)
            self.action_start(resume=True)
        elif c == "N":
            self.runs.select(None)
            self.cfg["run_name"] = ""
            self.flash("New run: a timestamped name will be used on start (or set run_name in Config).")

    def keys_logs(self, ch: int, c: str) -> None:
        if c == "f":
            self.follow = not self.follow
        elif ch in (curses.KEY_UP, ord("k")):
            self.follow, self.log_scroll = False, self.log_scroll + 1
        elif ch in (curses.KEY_DOWN, ord("j")):
            self.log_scroll = max(0, self.log_scroll - 1)
        elif ch == curses.KEY_PPAGE:
            self.follow, self.log_scroll = False, self.log_scroll + 15
        elif ch == curses.KEY_NPAGE:
            self.log_scroll = max(0, self.log_scroll - 15)
        elif ch == curses.KEY_END:
            self.follow, self.log_scroll = True, 0

    def refresh_run_list(self, force: bool = False) -> None:
        if force or time.time() - self._run_list_t > 1.5:
            self.run_list = self.runs.list_runs()
            self._run_list_t = time.time()

    # Отрисовка экрана и вкладок
    def draw(self) -> None:
        self.scr.erase()
        h, w = self.scr.getmaxyx()
        if h < 20 or w < 72:
            self.put(0, 0, f"Terminal too small ({w}x{h}); need at least 72x20.", self.attr("bad"))
            self.put(1, 0, "Resize, or press q to quit.")
            self.scr.refresh()
            return

        # Панель вкладок
        self.put(0, 0, " " * w, self.attr("hdr"))
        x = 1
        for i, name in enumerate(TABS):
            label = f" {i + 1} {name} "
            self.put(0, x, label, self.attr("sel", curses.A_BOLD) if i == self.tab else self.attr("hdr"))
            x += len(label) + 1

        # Строка статуса
        state = self.runs.state()
        st = self.runs.data.status
        self.put(1, 1, "Run: ", curses.A_DIM)
        self.put(1, 6, self.runs.selected or "(none - press s to start a new run)", curses.A_BOLD)
        sx = 6 + len(self.runs.selected or "(none - press s to start a new run)") + 3
        self.put(1, sx, state.upper(), self.state_attr(state))
        if st:
            self.put(1, sx + len(state) + 2, f"step {fmt_num(st.get('step', 0))}/{fmt_num(st.get('total', 0))}"
                                             f"  stage {st.get('stage', '?')}/{NUM_STAGES}")

        body_top, body_h = 3, h - 5
        getattr(self, f"draw_{TABS[self.tab].lower()}")(body_top, body_h, w)

        # Нижняя подсказка
        self.put(h - 2, 0, "─" * w if self.unicode_ok else "-" * w, curses.A_DIM)
        if self.flash_msg and time.time() < self.flash_until:
            self.put(h - 1, 1, self.flash_msg, self.attr("warn", curses.A_BOLD))
        else:
            self.put(h - 1, 1, "s start  p pause  x stop  e eval  c save  [ ] stage  a auto  Tab/1-7 tabs  ? help  q quit",
                     curses.A_DIM)

        if self.edit is not None:
            self.draw_edit(h, w)
        if self.modal == "help":
            self.draw_box(HELP_LINES, "Help")
        elif self.modal == "kill":
            self.draw_box(["Send SIGKILL to the trainer?", "", "  The current update and unsaved progress are lost.",
                           "  y  yes, kill it      any other key  cancel"], "Kill")
        elif self.modal == "quit":
            self.draw_box(["A trainer is running.", "",
                           "  d  detach (leave it running, quit the UI)",
                           "  s  stop it gracefully and quit",
                           "  c  cancel"], "Quit")
        self.scr.refresh()

    def draw_box(self, lines: List[str], title: str) -> None:
        h, w = self.scr.getmaxyx()
        bw = min(w - 4, max(len(l) for l in lines) + 4)
        bh = min(h - 2, len(lines) + 2)
        y0, x0 = (h - bh) // 2, (w - bw) // 2
        for r in range(bh):
            self.put(y0 + r, x0, " " * bw, self.attr("sel"))
        self.put(y0, x0 + 2, f" {title} ", self.attr("sel", curses.A_BOLD | curses.A_REVERSE))
        for i, l in enumerate(lines[: bh - 2]):
            self.put(y0 + 1 + i, x0 + 2, l[: bw - 4], self.attr("sel"))

    def draw_edit(self, h: int, w: int) -> None:
        e = self.edit
        assert e is not None
        p = e["param"]
        self.put(h - 3, 0, " " * w, self.attr("sel"))
        self.put(h - 3, 1, f"{p.name} = {e['buf']}_", self.attr("sel", curses.A_BOLD))
        self.put(h - 2, 0, " " * w, self.attr("sel"))
        self.put(h - 2, 1, f"{p.help}   [Enter accept / Esc cancel / Ctrl-U clear]", self.attr("sel"))

    # Вкладка Dashboard
    def draw_dashboard(self, top: int, hgt: int, w: int) -> None:
        d = self.runs.data
        st = d.status
        last = d.train[-1] if d.train else None
        y = top
        if not self.runs.selected:
            self.put(y, 1, "No run selected.  Press s to start training with the Config tab values,")
            self.put(y + 1, 1, "or open the Runs tab (5) to attach to / resume an existing run.")
            return
        total = max(1, int(st.get("total", self.cfg["total_timesteps"])))
        step = int(st.get("step", 0))
        frac = min(1.0, step / total)
        bar_w = max(10, min(40, w - 50))
        fill = int(frac * bar_w)
        bar = ("█" * fill + "░" * (bar_w - fill)) if self.unicode_ok else ("#" * fill + "." * (bar_w - fill))
        sps = float(st.get("sps", 0) or 0)
        eta = (total - step) / sps if sps > 0 else 0
        self.put(y, 1, f"Progress [{bar}] {frac * 100:5.1f}%   {fmt_num(step)} / {fmt_num(total)}")
        self.put(y + 1, 1, f"Speed    {fmt_num(sps)} steps/s   elapsed {fmt_time(st.get('elapsed', 0))}   "
                           f"ETA {fmt_time(eta) if sps > 0 else '-'}   device {st.get('device', '-')}   envs {st.get('num_envs', '-')}")
        stage = int(st.get("stage", 1))
        in_stage = step - int(st.get("stage_start_step", 0))
        auto = "ON" if st.get("auto_curriculum", self.cfg["auto_curriculum"]) else "OFF"
        self.put(y + 2, 1, f"Stage    {stage}/{NUM_STAGES} {STAGES[stage - 1][0]}   auto-curriculum {auto}   "
                           f"steps in stage {fmt_num(in_stage)} (min {fmt_num(self.cfg['min_stage_steps'])})")
        y += 4
        self.put(y, 1, "Training metrics (last update, aggregated over all minibatches)", self.attr("acc", curses.A_BOLD))
        if last:
            rows = [
                ("episode return", last.get("ep_return"), "{:.1f}"), ("episode length", last.get("ep_length"), "{:.0f}"),
                ("success rate", last.get("success"), "{:.2f}"), ("policy loss", last.get("pg_loss"), "{:.4f}"),
                ("value loss", last.get("value_loss"), "{:.4f}"), ("entropy", last.get("entropy"), "{:.3f}"),
                ("approx KL", last.get("approx_kl"), "{:.4f}"), ("clip fraction", last.get("clipfrac"), "{:.3f}"),
                ("explained var", last.get("explained_var"), "{:.3f}"), ("learning rate", last.get("lr"), "{:.2e}"),
                ("grad norm", last.get("grad_norm"), "{:.3f}"), ("optimizer steps", last.get("optimizer_updates"), "{:.0f}"),
            ]
            for i, (name, val, fmt) in enumerate(rows):
                col, row = (i % 2) * 38, y + 1 + i // 2
                self.put(row, 1 + col, f"{name:<16}{fmt.format(val) if val is not None else '-':>10}")
            y += 7
            terms = last.get("reward_terms") or {}
            if terms:
                self.put(y, 1, "reward/step  " + "  ".join(f"{k} {v:+.2f}" for k, v in terms.items()), curses.A_DIM)
            if last.get("kl_early_stop"):
                self.put(y, max(1, w - 24), "KL early stop (last update)", self.attr("warn"))
            y += 1
            ret = [r["ep_return"] for r in d.train if r.get("ep_return") is not None]
            self.put(y, 1, "Return history", self.attr("acc", curses.A_BOLD))
            self.put(y + 1, 1, sparkline(ret[-400:], w - 4, self.unicode_ok), self.attr("ok"))
            if ret:
                self.put(y + 2, 1, f"min {min(ret[-400:]):.1f}   max {max(ret[-400:]):.1f}   last {ret[-1]:.1f}", curses.A_DIM)
            y += 4
        else:
            self.put(y + 1, 1, "waiting for the first update (the first update includes CUDA warm-up)...", curses.A_DIM)
            y += 3
        if d.evals and y < top + hgt - 3:
            ev = d.evals[-1]
            self.put(y, 1, f"Last eval @ {fmt_num(ev['step'])}: score {ev['score']:.3f}   " +
                     "  ".join(f"s{k}:{v['success']:.2f}" for k, v in sorted(ev["results"].items())), self.attr("acc"))
            y += 2
        self.put(y, 1, "Recent events", self.attr("acc", curses.A_BOLD))
        n_ev = max(0, top + hgt - y - 1)
        for i, ev in enumerate((d.events[-n_ev:] if n_ev else [])[::-1]):
            self.put(y + 1 + i, 3, f"{time.strftime('%H:%M:%S', time.localtime(ev.get('time', 0)))}  {ev.get('msg', '')}")

    # Вкладка Config
    def draw_config(self, top: int, hgt: int, w: int) -> None:
        self.put(top, 1, "Parameters for the next launch   (* = also editable while running)", self.attr("acc", curses.A_BOLD))
        rows = []
        last_group = None
        for i, p in enumerate(PARAMS):
            if p.group != last_group:
                rows.append((None, p.group))
                last_group = p.group
            rows.append((i, p))
        sel_row = next(r for r, (i, _) in enumerate(rows) if i == self.sel["Config"])
        view = hgt - 1
        start = max(0, min(sel_row - view // 2, len(rows) - view))
        for r, (i, item) in enumerate(rows[start:start + view]):
            y = top + 1 + r
            if i is None:
                self.put(y, 1, f"── {item} ──", self.attr("acc"))
                continue
            p = item
            v = self.cfg[p.name]
            vs = ("on" if v else "off") if p.type is bool else (f"{v:g}" if p.type is float else str(v))
            if p.type is str and v == "":
                vs = "(empty)"
            line = f" {'*' if p.live else ' '} {p.name:<18}{vs:>14}   {p.help}"
            changed = v != p.default
            attr = self.attr("sel", curses.A_BOLD) if i == self.sel["Config"] else (self.attr("warn") if changed else 0)
            self.put(y, 1, line.ljust(w - 2) if i == self.sel["Config"] else line, attr)

    # Вкладка Curriculum
    def draw_curriculum(self, top: int, hgt: int, w: int) -> None:
        cur = self.current_stage()
        self.put(top, 1, "Curriculum stages  (Enter = jump to stage; [ ] = prev/next; a = auto-advance)", self.attr("acc", curses.A_BOLD))
        ev = self.runs.data.evals[-1] if self.runs.data.evals else None
        for i, (name, desc) in enumerate(STAGES):
            y = top + 2 + i * 3
            mark = "▶" if self.unicode_ok else ">"
            res = ev["results"].get(str(i + 1)) if ev else None
            succ = f"eval success {res['success'] * 100:5.1f}%" if res else "not evaluated yet"
            is_sel = i == self.sel["Curriculum"]
            head = f" {mark if i + 1 == cur else ' '} Stage {i + 1}: {name:<18} {succ}"
            self.put(y, 1, head.ljust(w - 2) if is_sel else head,
                     self.attr("sel", curses.A_BOLD) if is_sel else (self.attr("ok", curses.A_BOLD) if i + 1 == cur else 0))
            self.put(y + 1, 6, desc, curses.A_DIM)
        y = top + 2 + NUM_STAGES * 3
        self.put(y, 1, f"auto-curriculum: advance when stage suite success >= {self.cfg['advance_success']:g} "
                       f"and >= {fmt_num(self.cfg['min_stage_steps'])} steps in the stage.", curses.A_DIM)
        self.put(y + 1, 1, f"mixed-task replay: {self.cfg['mix_current'] * 100:.0f}% of episodes use the current stage, "
                           f"the rest sample stages 1..current uniformly.", curses.A_DIM)

    # Вкладка Eval
    def draw_eval(self, top: int, hgt: int, w: int) -> None:
        evs = self.runs.data.evals
        self.put(top, 1, "Evaluation on fixed goal suites (deterministic policy, held-out goals).   e = evaluate now",
                 self.attr("acc", curses.A_BOLD))
        if not evs:
            self.put(top + 2, 1, "No evaluation yet. It runs every eval_interval updates, or press e while training.")
            return
        ev = evs[-1]
        self.put(top + 2, 1, f"@ step {fmt_num(ev['step'])} (update {ev['update']}), score {ev['score']:.3f}")
        self.put(top + 3, 1, f"{'stage':<20}{'success':>9}{'survive':>9}{'|alt| m':>10}{'|spd| m/s':>11}{'|hdg| deg':>11}", curses.A_BOLD)
        for i, (k, v) in enumerate(sorted(ev["results"].items(), key=lambda kv: int(kv[0]))):
            name = STAGES[int(k) - 1][0]
            a = self.attr("ok") if v["success"] >= self.cfg["advance_success"] else (
                self.attr("warn") if v["success"] >= 0.5 else self.attr("bad"))
            self.put(top + 4 + i, 1, f"{k + ' ' + name:<20}{v['success']:>9.2f}{v['survival']:>9.2f}"
                                     f"{v['alt_err_m']:>10.1f}{v['spd_err_ms']:>11.2f}{v['hdg_err_deg']:>11.1f}", a)
        y = top + 6 + len(ev["results"])
        self.put(y, 1, "Score history (mean success over stages <= current)", self.attr("acc", curses.A_BOLD))
        self.put(y + 1, 1, sparkline([e["score"] for e in evs][-200:], w - 4, self.unicode_ok), self.attr("ok"))
        self.put(y + 2, 1, "  ".join(f"{e['score']:.2f}" for e in evs[-10:]), curses.A_DIM)

    # Вкладка Runs
    def draw_runs(self, top: int, hgt: int, w: int) -> None:
        self.refresh_run_list()
        self.put(top, 1, f"Runs in {self.runs.runs_dir}   (Enter attach, R resume, N new)", self.attr("acc", curses.A_BOLD))
        self.put(top + 1, 1, f"{'name':<32}{'state':<10}{'step':>10}{'stage':>7}   modified", curses.A_BOLD)
        if not self.run_list:
            self.put(top + 3, 1, "No runs yet. Press s to start one.")
            return
        view = hgt - 3
        i0 = max(0, min(self.sel["Runs"] - view // 2, len(self.run_list) - view))
        for r, run in enumerate(self.run_list[i0:i0 + view]):
            idx = i0 + r
            line = f"{run.name:<32}{run.state:<10}{fmt_num(run.step):>10}{run.stage:>7}   {time.strftime('%Y-%m-%d %H:%M', time.localtime(run.mtime))}"
            if idx == self.sel["Runs"]:
                self.put(top + 2 + r, 1, line.ljust(w - 2), self.attr("sel", curses.A_BOLD))
            else:
                a = curses.A_BOLD if run.name == self.runs.selected else 0
                self.put(top + 2 + r, 1, line, a | (self.attr("ok") if run.state in ("running", "paused") else 0))

    # Вкладка Agent
    def keys_agent(self, ch: int, c: str) -> None:
        pass

    def draw_agent(self, top: int, hgt: int, w: int) -> None:
        self.put(top, 1, "LLM supervisor audit log (runs/<name>/agent.jsonl) - start it with: python -m autopilot agent --run <name> [--apply]",
                 self.attr("acc", curses.A_BOLD))
        d = self.runs.run_dir()
        rows = []
        try:
            lines = (d / "agent.jsonl").read_text().splitlines()[-(hgt - 2):] if d else []
        except OSError:
            lines = []
        if not lines:
            self.put(top + 2, 1, "No agent activity for this run yet. Humans keep full control: all keys still work while an agent runs.")
            return
        import json as _json
        for line in lines:
            try:
                r = _json.loads(line)
            except ValueError:
                continue
            t = time.strftime("%H:%M:%S", time.localtime(r.get("time", 0)))
            if r.get("tool") in ("get_status", "get_trend", "list_checkpoints"):
                continue
            if r.get("tool") == "llm_decision":
                rows.append((f"{t}  [{r.get('mode')}] {r.get('reasoning', '')}", "acc"))
            elif r.get("ok"):
                rows.append((f"{t}  {r['tool']} {r.get('args', {})} -> {r.get('result')}" + ("" if r.get("applied") else "  (not applied)"), "ok"))
            else:
                rows.append((f"{t}  {r.get('tool')} {r.get('args', {})} REJECTED: {r.get('error')}", "bad"))
        for i, (text, col) in enumerate(rows[-(hgt - 2):]):
            self.put(top + 1 + i, 1, text, self.attr(col))

    # Вкладка Logs
    def draw_logs(self, top: int, hgt: int, w: int) -> None:
        lines = self.runs.tail_log(2000)
        view = hgt - 1
        if self.follow:
            self.log_scroll = 0
        self.log_scroll = min(self.log_scroll, max(0, len(lines) - view))
        end = len(lines) - self.log_scroll
        shown = lines[max(0, end - view):end]
        self.put(top, 1, f"train.log  ({'following' if self.follow else 'scrolled; f to follow'})   Up/Down PgUp/PgDn End",
                 self.attr("acc", curses.A_BOLD))
        for i, l in enumerate(shown):
            self.put(top + 1 + i, 1, l.replace("\t", "    "), self.attr("bad") if "Error" in l or "Traceback" in l else 0)


def _loop(stdscr, runs: RunManager) -> None:
    app = App(stdscr, runs)
    latest = runs.list_runs()
    if latest and latest[0].state in ("running", "paused"):
        runs.select(latest[0].name)               # автоматически цепляемся к живому прогону
    while not app.quit:
        runs.refresh()
        app.draw()
        ch = stdscr.getch()
        if ch == -1:
            continue
        if ch == curses.KEY_RESIZE:
            continue
        app.handle_key(ch)


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="autopilot tui", description="Консольный TUI-интерфейс обучения.")
    ap.add_argument("--runs-dir", default=None, help="каталог с прогонами (по умолчанию: <project>/runs)")
    args = ap.parse_args(argv)
    locale.setlocale(locale.LC_ALL, "")
    runs = RunManager(Path(args.runs_dir) if args.runs_dir else None)
    curses.wrapper(_loop, runs)


if __name__ == "__main__":
    main()
