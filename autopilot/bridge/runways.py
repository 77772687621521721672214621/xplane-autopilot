"""
runways.py
==========
Справочник ВПП из X-Plane (`apt.dat`): координаты торцов, курс, высота, размеры.

Зачем: ручной ввод курса и высоты полосы — источник ошибок. В живом тесте
2026-12-25 стояла `--rwy-elev 0` (полоса на 220 м), маршрут считал задатчик
высоты 60 м MSL — ниже земли — и самолёт спикировал в поле в километре от оси.
X-Plane уже знает всё про полосы:

    <X-Plane>/Resources/default scenery/default apt dat/Earth nav data/apt.dat
    <X-Plane>/Custom Data/apt.dat          (пользовательские/навигационные данные)

`apt.dat` — 384 МБ, поэтому парсим один раз и кладём компактный индекс в
`artifacts/runways_index.json.gz` (ключ кэша — пути+mtime+размер файлов).

Форматы координат. Наружу отдаём то, что нужно миссии:
    * `lat`/`lon` — порог ВПП (уже с учётом displaced threshold из `apt.dat`);
    * `hdg_true_deg` — направление ЗАХОДА (от порога вглубь полосы), истинный курс;
    * магнитный курс = истинный + склонение, а склонение берём из самого X-Plane:
      `decl = mag_psi − psi` (там +14.5° на Урале, т.е. «магнитный = истинный + decl»);
    * `elev_m` — высота аэродрома (MSL) из заголовка `1` (высота в футах).
"""

from __future__ import annotations

import gzip
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

M_PER_DEG_LAT = 111_320.0
FT_TO_M = 0.3048
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_NAME = "runways_index.json.gz"
#: Кэш в памяти процесса: чтобы не распаковывать 3 МБ gzip/JSON (70k+ полос) на каждый запрос.
_MEM_CACHE: dict[Tuple[object, ...], List["RunwayEnd"]] = {}


@dataclass(frozen=True)
class RunwayEnd:
    """Порог одного конца ВПП (направление захода)."""

    icao: str
    airport: str
    designator: str          # "26R", "08L", "27"
    lat: float               # порог ВПП (WGS84), с учётом displaced threshold
    lon: float
    hdg_true_deg: float      # направление захода, ° истинный
    length_m: float
    width_m: float
    elev_m: float            # высота аэродрома, м MSL
    surface: int = 0

    @property
    def ref(self) -> str:
        return f"{self.icao}/{self.designator}"


@dataclass(frozen=True)
class RunwayFrame:
    """Локальная система координат ВПП: n — вдоль оси захода (растёт к ВПП и за ней),
    e — поперёк (вправо по полёту). Совпадает с соглашением миссии (`n_pos`, `e_pos`)."""

    lat0: float
    lon0: float
    hdg_true_deg: float

    @classmethod
    def from_runway(cls, rwy: RunwayEnd) -> "RunwayFrame":
        return cls(lat0=float(rwy.lat), lon0=float(rwy.lon), hdg_true_deg=float(rwy.hdg_true_deg))

    @classmethod
    def from_anchor(cls, lat: float, lon: float, hdg_true_deg: float) -> "RunwayFrame":
        return cls(lat0=float(lat), lon0=float(lon), hdg_true_deg=float(hdg_true_deg))

    def to_local(self, lat: float, lon: float) -> Tuple[float, float]:
        d_n = (float(lat) - self.lat0) * M_PER_DEG_LAT
        d_e = (float(lon) - self.lon0) * M_PER_DEG_LAT * math.cos(math.radians(self.lat0))
        h = math.radians(self.hdg_true_deg)
        return (d_e * math.sin(h) + d_n * math.cos(h), d_e * math.cos(h) - d_n * math.sin(h))

    def to_latlon(self, n: float, e: float) -> Tuple[float, float]:
        h = math.radians(self.hdg_true_deg)
        d_n = n * math.cos(h) - e * math.sin(h)
        d_e = n * math.sin(h) + e * math.cos(h)
        coslat = max(1e-6, math.cos(math.radians(self.lat0)))
        return (self.lat0 + d_n / M_PER_DEG_LAT, self.lon0 + d_e / (M_PER_DEG_LAT * coslat))


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Расстояние по земле (плоская аппроксимация: на 60 км ошибка < 30 см)."""
    d_n = (float(lat2) - float(lat1)) * M_PER_DEG_LAT
    d_e = (float(lon2) - float(lon1)) * M_PER_DEG_LAT * math.cos(math.radians(0.5 * (float(lat1) + float(lat2))))
    return math.hypot(d_n, d_e)


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Начальный истинный пеленг точки 1 -> точки 2, ° [0..360)."""
    d_n = (float(lat2) - float(lat1)) * M_PER_DEG_LAT
    d_e = (float(lon2) - float(lon1)) * M_PER_DEG_LAT * math.cos(math.radians(0.5 * (float(lat1) + float(lat2))))
    return math.degrees(math.atan2(d_e, d_n)) % 360.0


def offset_latlon(lat: float, lon: float, bearing: float, dist_m: float) -> Tuple[float, float]:
    """Точка на расстоянии `dist_m` по пеленгу `bearing` (истинный, °)."""
    b = math.radians(float(bearing))
    d_n = float(dist_m) * math.cos(b)
    d_e = float(dist_m) * math.sin(b)
    coslat = max(1e-6, math.cos(math.radians(float(lat))))
    return (float(lat) + d_n / M_PER_DEG_LAT, float(lon) + d_e / (M_PER_DEG_LAT * coslat))


def gate_latlon(rwy: RunwayEnd, gate_m: float) -> Tuple[float, float]:
    """Точка входа в створ: `gate_m` метров от порога НАЗАД по оси (против захода)."""
    return offset_latlon(rwy.lat, rwy.lon, rwy.hdg_true_deg + 180.0, float(gate_m))


def parse_apt_dat(path: Path) -> List[RunwayEnd]:
    """Потоковый разбор `apt.dat` (формат 1100): только заголовки `1` и полосы `100`."""
    out: List[RunwayEnd] = []
    elev_m = 0.0
    icao = ""
    airport = ""
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            if line.startswith("1 "):
                parts = line.split()
                if len(parts) >= 5:
                    try:
                        elev_m = float(parts[1]) * FT_TO_M
                    except ValueError:
                        elev_m = 0.0
                    icao = parts[4].strip()
                    airport = " ".join(parts[5:]).strip()
                continue
            if not line.startswith("100 "):
                continue
            t = line.split()
            if len(t) < 26:
                continue
            try:
                width = float(t[1])
                surface = int(float(t[2]))
                e1, e2 = t[8:17], t[17:26]
                lat1, lon1, disp1 = float(e1[1]), float(e1[2]), float(e1[3])
                lat2, lon2, disp2 = float(e2[1]), float(e2[2]), float(e2[3])
            except ValueError:
                continue
            length = distance_m(lat1, lon1, lat2, lon2)
            if length < 100.0:                        # вертодромы/площадки пропускаем
                continue
            # Заход на конец 1 идёт ПО полосе к концу 2 (и наоборот): курс захода на
            # конец = пеленг от него вглубь ВПП. Проверка: USSS 08L (западный конец)
            # получает 90.2°, 26R (восточный) — 270.2°.
            hdg_e1 = bearing_deg(lat1, lon1, lat2, lon2)
            ends = (
                (e1[0], lat1, lon1, disp1, hdg_e1),
                (e2[0], lat2, lon2, disp2, (hdg_e1 + 180.0) % 360.0),
            )
            for designator, lat, lon, disp, hdg in ends:
                thr_lat, thr_lon = offset_latlon(lat, lon, hdg, disp) if disp > 0.0 else (lat, lon)
                out.append(RunwayEnd(icao=icao, airport=airport, designator=str(designator),
                                     lat=thr_lat, lon=thr_lon, hdg_true_deg=hdg,
                                     length_m=length, width_m=width, elev_m=elev_m, surface=surface))
    return out


def xplane_install_dir() -> Optional[Path]:
    """Каталог X-Plane 11: переменная окружения, тогда `~/.x-plane/x-plane_install_11.txt`, тогда Steam."""
    for var in ("XPLANE_DIR", "XPLANE_HOME"):
        val = os.environ.get(var)
        if val and Path(val).is_dir():
            return Path(val)
    pref = Path.home() / ".x-plane" / "x-plane_install_11.txt"
    try:
        for line in pref.read_text(errors="replace").splitlines():
            p = Path(line.strip())
            if line.strip() and p.is_dir():
                return p
    except OSError:
        pass
    steam = Path.home() / ".local/share/Steam/steamapps/common/X-Plane 11"
    if steam.is_dir():
        return steam
    return None


def apt_dat_files(xplane: Optional[Path] = None) -> List[Path]:
    """Файлы `apt.dat` в порядке приоритета: пользовательский, затем штатный."""
    root = Path(xplane) if xplane is not None else xplane_install_dir()
    if root is None:
        return []
    cands = [
        root / "Custom Data" / "apt.dat",
        root / "Resources" / "default scenery" / "default apt dat" / "Earth nav data" / "apt.dat",
    ]
    return [p for p in cands if p.is_file()]


def cache_path(cache_dir: Optional[Path] = None) -> Path:
    base = Path(cache_dir) if cache_dir is not None else PROJECT_ROOT / "artifacts"
    return base / CACHE_NAME


def _row(r: RunwayEnd) -> List[object]:
    return [r.icao, r.airport, r.designator, r.lat, r.lon, r.hdg_true_deg,
            r.length_m, r.width_m, r.elev_m, r.surface]


def _unrow(row: Sequence[object]) -> RunwayEnd:
    return RunwayEnd(icao=str(row[0]), airport=str(row[1]), designator=str(row[2]),
                     lat=float(row[3]), lon=float(row[4]), hdg_true_deg=float(row[5]),
                     length_m=float(row[6]), width_m=float(row[7]), elev_m=float(row[8]),
                     surface=int(row[9]) if len(row) > 9 else 0)


def load_runways(cache_dir: Optional[Path] = None, xplane: Optional[Path] = None,
                 use_cache: bool = True) -> List[RunwayEnd]:
    """Все концы ВПП из `apt.dat` (с кэшем в RAM и в `artifacts/runways_index.json.gz`)."""
    files = apt_dat_files(xplane)
    if not files:
        return []
    stamp = [[str(p), round(p.stat().st_mtime, 3), int(p.stat().st_size)] for p in files]
    mem_key = tuple((row[0], row[1], row[2]) for row in stamp)
    if use_cache and mem_key in _MEM_CACHE:
        return _MEM_CACHE[mem_key]
    cp = cache_path(cache_dir)
    if use_cache and cp.is_file():
        try:
            with gzip.open(cp, "rt", encoding="utf-8") as fh:
                data = json.load(fh)
            if data.get("files") == stamp:
                rwys = [_unrow(r) for r in data.get("runways", [])]
                _MEM_CACHE[mem_key] = rwys
                return rwys
        except (OSError, ValueError):
            pass
    rwys: List[RunwayEnd] = []
    for p in files:
        rwys.extend(parse_apt_dat(p))
    try:
        cp.parent.mkdir(parents=True, exist_ok=True)
        tmp = cp.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as fh:
            json.dump({"files": stamp, "runways": [_row(r) for r in rwys]}, fh, ensure_ascii=False)
        tmp.replace(cp)
    except OSError:
        pass
    if use_cache:
        _MEM_CACHE[mem_key] = rwys
    return rwys


def runways_near(rwys: Iterable[RunwayEnd], lat: float, lon: float,
                 radius_km: float = 60.0) -> List[Tuple[float, RunwayEnd]]:
    """Концы ВПП в радиусе, отсортированные по расстоянию до порога (с быстрым bbox-фильтром)."""
    lat_f, lon_f = float(lat), float(lon)
    rad_m = float(radius_km) * 1000.0
    d_lat = rad_m / M_PER_DEG_LAT
    d_lon = d_lat / max(0.05, math.cos(math.radians(lat_f)))
    out: List[Tuple[float, RunwayEnd]] = []
    for r in rwys:
        if abs(r.lat - lat_f) > d_lat or abs(r.lon - lon_f) > d_lon:
            continue
        d = distance_m(lat_f, lon_f, r.lat, r.lon)
        if d <= rad_m:
            out.append((d, r))
    out.sort(key=lambda x: x[0])
    return out


def search_runways(query: str, rwys: Optional[Sequence[RunwayEnd]] = None,
                   limit: int = 20, cache_dir: Optional[Path] = None) -> List[RunwayEnd]:
    """Поиск ВПП по ICAO, названию аэропорта или обозначению полосы (напр. 'USSS', '26R', 'Balandino')."""
    q = str(query or "").strip().upper()
    if not q:
        return []
    pool = load_runways(cache_dir) if rwys is None else rwys
    parts = [p for p in q.replace("/", " ").split() if p]
    exact: List[RunwayEnd] = []
    partial: List[RunwayEnd] = []
    for r in pool:
        ref = f"{r.icao}/{r.designator}".upper()
        hay = f"{r.icao} {r.designator} {r.airport}".upper()
        if ref == q or r.icao.upper() == q:
            exact.append(r)
        elif all(p in hay for p in parts):
            partial.append(r)
        if len(exact) >= limit:
            break
    return (exact + partial)[:limit]


def nearest_runway(lat: float, lon: float, rwys: Optional[Sequence[RunwayEnd]] = None,
                   radius_km: float = 8.0, cache_dir: Optional[Path] = None) -> Optional[RunwayEnd]:
    """Ближайший порог ВПП (для взлёта: самолёт стоит на пороге своей полосы)."""
    pool = list(load_runways(cache_dir)) if rwys is None else list(rwys)
    near = runways_near(pool, lat, lon, radius_km)
    return near[0][1] if near else None


def approach_end(lat: float, lon: float, rwys: Optional[Sequence[RunwayEnd]] = None,
                 gate_m: float = 5500.0, radius_km: float = 80.0,
                 cache_dir: Optional[Path] = None) -> Optional[RunwayEnd]:
    """Конец ВПП, к точке входа которого самолёту ближе всего («поиск полосы» из воздуха)."""
    pool = list(load_runways(cache_dir)) if rwys is None else list(rwys)
    best: Optional[Tuple[float, RunwayEnd]] = None
    for _d, r in runways_near(pool, lat, lon, radius_km):
        glat, glon = gate_latlon(r, gate_m)
        d_gate = distance_m(lat, lon, glat, glon)
        if best is None or d_gate < best[0]:
            best = (d_gate, r)
    return best[1] if best else None


def find_runway(ref: str, rwys: Optional[Sequence[RunwayEnd]] = None,
                cache_dir: Optional[Path] = None) -> Optional[RunwayEnd]:
    """Полоса по ссылке `ICAO/НОМЕР` (например `USSS/26R`; допускается `USSS 26R`, `USSS/26`)."""
    text = str(ref or "").strip().upper().replace(" ", "/").replace("_", "/")
    if "/" not in text:
        return None
    icao, _, end = text.partition("/")
    if not icao or not end:
        return None
    pool = list(load_runways(cache_dir)) if rwys is None else list(rwys)
    exact = [r for r in pool if r.icao.upper() == icao and r.designator.upper() == end]
    if exact:
        return exact[0]
    prefix = [r for r in pool if r.icao.upper() == icao and r.designator.upper().startswith(end)]
    return prefix[0] if len(prefix) == 1 else None
