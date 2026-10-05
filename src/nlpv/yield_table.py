"""Specific yield (kWh/kWp/yr) and peak output (kW/kWp) per panel orientation, for Dutch climate.

Weather: PVGIS typical meteorological years (EU JRC, hourly) at 16 locations across the
Netherlands. Per location, mount (flush on a pitched roof vs open rack on a flat roof),
azimuth (0..355 by 5, clockwise from north = 3DBAG b3_azimut convention, 180 = south) and tilt
(0..70 by 2.5): plane-of-array irradiance (Hay-Davies), cell temperature (SAPM), PVWatts-style DC
power with -0.37 %/K and 14 % system losses. Stored: annual POA kWh/m², yield kWh/kWp, p99 and max
hourly output kW/kWp (peak injection per kWp), mean summer (May-Aug) hour of maximum output.

Lookup: `YieldTable(path).factors(x_rd, y_rd, azimuth, tilt, mount)` — inverse-distance weights over
the 3 nearest locations, bilinear in azimuth (periodic) and tilt. Building the table downloads the
PVGIS TMY series (EU JRC PVGIS API, one request per location) and needs `pip install nlpv[yield]`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

LOCATIONS = {  # name: (lat, lon)
    "groningen": (53.22, 6.57), "leeuwarden": (53.20, 5.80), "den_helder": (52.96, 4.76),
    "assen": (52.99, 6.56), "zwolle": (52.51, 6.09), "enschede": (52.22, 6.89),
    "lelystad": (52.52, 5.47), "haarlem": (52.38, 4.64), "den_haag": (52.08, 4.30),
    "utrecht": (52.09, 5.12), "arnhem": (51.98, 5.91), "rotterdam": (51.92, 4.48),
    "middelburg": (51.50, 3.61), "den_bosch": (51.69, 5.30), "eindhoven": (51.44, 5.48),
    "maastricht": (50.85, 5.69),
}
AZ = np.arange(0, 360, 5.0)
TILT = np.arange(0, 70.01, 2.5)
GAMMA = -0.0037
LOSSES = 0.14
MOUNTS = {"flush": "close_mount_glass_glass", "rack": "open_rack_glass_polymer"}


def _location_rows(name, lat, lon):
    import pvlib
    res = pvlib.iotools.get_pvgis_tmy(lat, lon, map_variables=True)
    w = res[0] if isinstance(res, tuple) else res
    w = w.copy()
    w.index = pd.date_range("2021-01-01", periods=len(w), freq="h", tz="UTC") + pd.Timedelta(minutes=30)
    sp = pvlib.solarposition.get_solarposition(w.index, lat, lon)
    dni_extra = pvlib.irradiance.get_extra_radiation(w.index)
    summer = w.index.month.isin([5, 6, 7, 8])
    hour_local = (w.index + pd.Timedelta(hours=1)).hour  # CET
    rows = []
    for mount, tmodel in MOUNTS.items():
        tp = pvlib.temperature.TEMPERATURE_MODEL_PARAMETERS["sapm"][tmodel]
        for tilt in TILT:
            for az in (AZ if tilt > 0 else [180.0]):
                poa = pvlib.irradiance.get_total_irradiance(tilt, az, sp.apparent_zenith, sp.azimuth, w.dni, w.ghi, w.dhi,
                                                            dni_extra=dni_extra, model="haydavies")["poa_global"].fillna(0).clip(lower=0)
                tc = pvlib.temperature.sapm_cell(poa, w.temp_air, w.wind_speed, **tp)
                p = (poa / 1000.0 * (1 + GAMMA * (tc - 25.0))).clip(lower=0) * (1 - LOSSES)  # kW per kWp
                prof = p[summer].groupby(hour_local[summer]).mean()
                azs = AZ if tilt == 0 else [az]
                for a in azs:
                    rows.append(dict(loc=name, lat=lat, lon=lon, mount=mount, azimuth=float(a), tilt=float(tilt),
                                     poa_kwh_m2=float(poa.sum() / 1000), yield_kwh_kwp=float(p.sum()),
                                     p99_kw_kwp=float(np.percentile(p, 99)), max_kw_kwp=float(p.max()),
                                     summer_peak_hour=int(prof.idxmax())))
    return rows


def build(out):
    rows = []
    for name, (lat, lon) in LOCATIONS.items():
        rows += _location_rows(name, lat, lon)
        print(name, flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out, index=False)
    return df


class YieldTable:
    COLS = ["poa_kwh_m2", "yield_kwh_kwp", "p99_kw_kwp", "max_kw_kwp"]

    def __init__(self, path):
        from pyproj import Transformer
        t = pd.read_parquet(path)
        self.locs = t[["loc", "lat", "lon"]].drop_duplicates("loc").reset_index(drop=True)
        tr = Transformer.from_crs(4326, 28992, always_xy=True)
        self.lx, self.ly = tr.transform(self.locs.lon.values, self.locs.lat.values)
        self.grid = {}
        for (loc, mount), g in t.groupby(["loc", "mount"]):
            arr = np.zeros((len(self.COLS), len(TILT), len(AZ)))
            g = g.set_index(["tilt", "azimuth"])
            for i, c in enumerate(self.COLS):
                arr[i] = g[c].unstack().reindex(index=TILT, columns=AZ).values
            self.grid[(loc, mount)] = arr

    def factors(self, x, y, azimuth, tilt, mount="flush"):
        """Vectorised: returns DataFrame with COLS for each input row (mount: 'flush' or 'rack')."""
        x, y, az, ti = (np.atleast_1d(np.asarray(v, float)) for v in (x, y, azimuth, tilt))
        mount = np.broadcast_to(np.atleast_1d(np.asarray(mount)), x.shape)
        d = np.hypot(x[:, None] - self.lx[None, :], y[:, None] - self.ly[None, :])
        near = np.argsort(d, 1)[:, :3]
        wts = 1.0 / np.maximum(np.take_along_axis(d, near, 1), 1000.0) ** 2
        wts /= wts.sum(1, keepdims=True)
        ti = np.clip(np.nan_to_num(ti), TILT[0], TILT[-1])
        az = np.mod(np.nan_to_num(az, nan=180.0), 360.0)
        t0 = np.clip(np.searchsorted(TILT, ti, side="right") - 1, 0, len(TILT) - 2)
        ft = (ti - TILT[t0]) / (TILT[t0 + 1] - TILT[t0])
        a0 = (az // 5).astype(int) % len(AZ)
        a1 = (a0 + 1) % len(AZ)
        fa = (az - AZ[a0]) / 5.0
        out = np.zeros((len(x), len(self.COLS)))
        for k in range(3):
            li = near[:, k]
            for m in ("flush", "rack"):
                sel = mount == m
                for loc_i in np.unique(li[sel]):
                    s = sel & (li == loc_i)
                    G = self.grid[(self.locs.loc[loc_i, "loc"], m)]
                    v = ((1 - ft[s]) * ((1 - fa[s]) * G[:, t0[s], a0[s]] + fa[s] * G[:, t0[s], a1[s]])
                         + ft[s] * ((1 - fa[s]) * G[:, t0[s] + 1, a0[s]] + fa[s] * G[:, t0[s] + 1, a1[s]]))
                    out[s] += wts[s, k][:, None] * v.T
        return pd.DataFrame(out, columns=self.COLS)


def sanity(path):
    """Print yields for a few orientations at De Bilt (RD 140000, 456000)."""
    yt = YieldTable(path)
    x, y = 140000.0, 456000.0
    for az, ti, m in ((180, 35, "flush"), (180, 10, "rack"), (90, 10, "rack"), (270, 10, "rack"), (90, 45, "flush"),
                      (0, 45, "flush"), (0, 0, "rack")):
        f = yt.factors([x], [y], [az], [ti], [m]).iloc[0]
        print(f"az {az:3d} tilt {ti:2d} {m:5s}: POA {f.poa_kwh_m2:6.0f} kWh/m2  yield {f.yield_kwh_kwp:5.0f} kWh/kWp  "
              f"p99 {f.p99_kw_kwp:.2f} kW/kWp")
