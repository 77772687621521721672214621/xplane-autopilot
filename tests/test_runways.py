"""tests/test_runways.py — справочник ВПП из X-Plane (`apt.dat`) и система координат ВПП.

Проверяем разбор формата 1100 (курс захода, displaced threshold, высота), поиск полосы
(по ссылке ICAO/НОМЕР, ближайший порог на земле, «поиск полосы» в воздухе по точке входа
в створ) и пересчёт координат WGS84 -> (n, e) в системе ВПП.
"""

from __future__ import annotations

import gzip
import json
import os
import tempfile
import unittest
from pathlib import Path

from autopilot.bridge import runways as rw

# Два аэродрома: USSS (две полосы, у 26R смещённый порог 250 м) и TEST (простая полоса 09/27).
APT_FIXTURE = """I
1100 test fixture

1    767 0 0 USSS Koltsovo
1302 city Sverdlovsk
100 45.00 1 0 0.25 0 2 0 08L  56.74481813  060.77791201    0    0 3 1 0 0 26R  56.74471668  060.82721001  250    0 3 1 0 0
100 53.00 2 0 0.50 0 2 0 08R  56.74225329  060.77955863    0    0 3 1 0 0 26L  56.74028504  060.82908139  325    0 3 1 0 0
1    100 0 0 TEST Test Field
100 30.00 1 0 0.25 0 2 0 09  50.00000000  030.00000000    0    0 3 1 0 0 27  50.00000000  030.05000000    0    0 3 1 0 0
"""


def _write_xplane(tmp: Path) -> Path:
    """Создаёт минимальный каталог X-Plane с одним `apt.dat`."""
    root = tmp / "X-Plane 11"
    apt = root / "Resources" / "default scenery" / "default apt dat" / "Earth nav data" / "apt.dat"
    apt.parent.mkdir(parents=True, exist_ok=True)
    apt.write_text(APT_FIXTURE, encoding="utf-8")
    return root


class ParseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = _write_xplane(Path(self.tmp.name))
        self.rwys = rw.load_runways(cache_dir=Path(self.tmp.name) / "cache", xplane=self.root)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_two_ends_per_runway_with_landing_heading(self):
        r08 = rw.find_runway("USSS/08L", self.rwys)
        r26 = rw.find_runway("USSS/26R", self.rwys)
        self.assertIsNotNone(r08)
        self.assertIsNotNone(r26)
        # заход на 08L идёт на восток (90°), на 26R — на запад (270°)
        self.assertAlmostEqual(r08.hdg_true_deg, 90.2, places=1)
        self.assertAlmostEqual(r26.hdg_true_deg, 270.2, places=1)
        self.assertAlmostEqual(r08.length_m, 3009.0, delta=30.0)
        self.assertAlmostEqual(r08.elev_m, 767 * 0.3048, places=3)
        self.assertAlmostEqual(r08.width_m, 45.0, places=3)
        self.assertEqual(r08.airport, "Koltsovo")
        self.assertEqual(r08.ref, "USSS/08L")

    def test_displaced_threshold_moves_threshold_into_runway(self):
        r26 = rw.find_runway("USSS/26R", self.rwys)
        # 26R: конец полосы на 60.827210, порог смещён на 250 м ВГЛУБЬ (на запад)
        self.assertLess(r26.lon, 60.827210)
        self.assertAlmostEqual(rw.distance_m(r26.lat, r26.lon, r26.lat, 60.827210), 250.0, delta=15.0)
        r08 = rw.find_runway("USSS/08L", self.rwys)
        self.assertAlmostEqual(r08.lon, 60.77791201, places=6)      # смещения нет

    def test_find_runway_by_prefix_and_ambiguity(self):
        self.assertEqual(rw.find_runway("TEST/27", self.rwys).designator, "27")
        self.assertEqual(rw.find_runway("test 09", self.rwys).designator, "09")
        self.assertIsNone(rw.find_runway("USSS/26", self.rwys))      # 26L и 26R — неоднозначно
        self.assertIsNone(rw.find_runway("26R", self.rwys))          # без ICAO не ищем
        self.assertIsNone(rw.find_runway("USSS/99", self.rwys))

    def test_cache_roundtrip(self):
        cache = Path(self.tmp.name) / "cache"
        self.assertTrue((cache / rw.CACHE_NAME).is_file())
        again = rw.load_runways(cache_dir=cache, xplane=self.root)
        self.assertEqual(len(again), len(self.rwys))
        self.assertEqual(again[0], self.rwys[0])
        with gzip.open(cache / rw.CACHE_NAME, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
        self.assertEqual(len(data["files"]), 1)
        self.assertEqual(len(data["runways"]), len(self.rwys))

    def test_xplane_dir_from_env(self):
        old = os.environ.get("XPLANE_DIR")
        os.environ["XPLANE_DIR"] = str(self.root)
        try:
            self.assertEqual(rw.xplane_install_dir(), self.root)
            self.assertEqual(len(rw.apt_dat_files()), 1)
        finally:
            if old is None:
                os.environ.pop("XPLANE_DIR", None)
            else:
                os.environ["XPLANE_DIR"] = old


class SearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = _write_xplane(Path(self.tmp.name))
        self.rwys = rw.load_runways(cache_dir=Path(self.tmp.name) / "cache", xplane=root)
        self.r26 = rw.find_runway("USSS/26R", self.rwys)
        self.frame = rw.RunwayFrame.from_runway(self.r26)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_frame_gate_is_5500_before_threshold(self):
        glat, glon = rw.gate_latlon(self.r26, 5500.0)
        n, e = self.frame.to_local(glat, glon)
        self.assertAlmostEqual(n, -5500.0, delta=0.5)
        self.assertAlmostEqual(e, 0.0, delta=0.5)
        lat, lon = self.frame.to_latlon(-5500.0, 0.0)
        self.assertAlmostEqual(lat, glat, places=5)
        self.assertAlmostEqual(lon, glon, places=5)

    def test_frame_right_side_is_positive_e(self):
        n, e = self.frame.to_local(*self.frame.to_latlon(-3000.0, 120.0))
        self.assertAlmostEqual(n, -3000.0, delta=0.5)
        self.assertAlmostEqual(e, 120.0, delta=0.5)
        # точка правее оси по полёту: на заходе 26R (курс 270°) право = север
        lat, lon = self.frame.to_latlon(-3000.0, 120.0)
        self.assertGreater(lat, self.frame.to_latlon(-3000.0, 0.0)[0])

    def test_nearest_runway_on_ground_is_threshold_under_plane(self):
        got = rw.nearest_runway(self.r26.lat, self.r26.lon, self.rwys, radius_km=8.0)
        self.assertEqual(got.ref, "USSS/26R")
        # самолёт в 40 км от аэродрома — полосы рядом нет
        self.assertIsNone(rw.nearest_runway(56.0, 60.0, self.rwys, radius_km=8.0))

    def test_approach_end_searches_by_gate_point(self):
        # самолёт на финале 26R в 4 км от торца: ближайшая точка входа — у 26R
        lat, lon = rw.offset_latlon(self.r26.lat, self.r26.lon, self.r26.hdg_true_deg + 180.0, 4000.0)
        self.assertEqual(rw.approach_end(lat, lon, self.rwys, gate_m=5500.0).ref, "USSS/26R")
        # самолёт в 15 км в стороне: какой-то из концов USSS, не TEST
        lat2, lon2 = rw.offset_latlon(self.r26.lat, self.r26.lon, 0.0, 15000.0)
        self.assertTrue(rw.approach_end(lat2, lon2, self.rwys, gate_m=5500.0).icao == "USSS")


if __name__ == "__main__":
    unittest.main()
