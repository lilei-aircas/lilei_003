"""轨道传播与坐标/太阳矢量。

策略(见方案):
    目标与观测星都用 SGP4 在 **TEME** 系传播, 距离/相对速度/角速度/遮挡等几何量
    全部在 TEME(准惯性系)内计算; 仅把**太阳矢量**由 GCRS 转入 TEME, 保证光照角
    计算与卫星位置同处一个参考系。TEME 相对 GCRS 的进动差(< ~0.5°)远小于光照角
    阈值, 对结论无影响。

返回单位: 位置 km, 速度 km/s, 时间 astropy.time.Time。
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Tuple

import numpy as np
from astropy import units as u
from astropy.coordinates import GCRS, TEME, CartesianRepresentation, get_sun
from astropy.time import Time
from sgp4.api import WGS72, Satrec

from .io_loaders import TLE, ClassicalOrbit

# WGS72 引力常数(与 sgp4 whichconst=WGS72 保持一致)
_MU_WGS72 = 398600.8          # km^3 / s^2
_JD_1949_12_31 = 2433281.5    # sgp4 epoch 基准


# --------------------------------------------------------------------------- #
# 时间网格
# --------------------------------------------------------------------------- #
def make_time_grid(start: datetime, end: datetime, step_s: float) -> Time:
    """生成 [start, end] 的等间隔 astropy Time 数组(含端点)。"""
    total_s = (end - start).total_seconds()
    n = int(np.floor(total_s / step_s)) + 1
    offsets = np.arange(n) * step_s
    base = Time(start, scale="utc")
    return base + offsets * u.s


def times_around(center: Time, half_width_s: float, step_s: float) -> Time:
    """围绕 center 生成细网格(用于近距离细化)。"""
    n = int(np.floor(half_width_s / step_s))
    offsets = np.arange(-n, n + 1) * step_s
    return center + offsets * u.s


# --------------------------------------------------------------------------- #
# Satrec 构造
# --------------------------------------------------------------------------- #
def build_target_satrec(tle: TLE) -> Satrec:
    """由 TLE 构造目标 Satrec。"""
    return Satrec.twoline2rv(tle.line1, tle.line2)


def build_observer_satrec(coe: ClassicalOrbit) -> Satrec:
    """由经典轨道根数(平根数)构造观测星 Satrec(SGP4, 含 J2 长期项)。"""
    epoch_jd = Time(coe.epoch, scale="utc").jd
    epoch_days = epoch_jd - _JD_1949_12_31

    # 平均运动 n (rad/min): n = sqrt(mu / a^3)
    n_rad_s = np.sqrt(_MU_WGS72 / coe.sma_km**3)
    no_kozai = n_rad_s * 60.0

    # e=0 时 argp / M 退化, 取 0; 真近点角=平近点角(圆轨道)
    deg2rad = np.pi / 180.0
    sat = Satrec()
    sat.sgp4init(
        WGS72,            # whichconst
        "i",              # opsmode (improved)
        99999,            # satnum (占位)
        epoch_days,       # epoch (days since 1949-12-31 0h UT)
        0.0,              # bstar
        0.0,              # ndot
        0.0,              # nddot
        coe.ecc,          # ecco
        coe.argp_deg * deg2rad,   # argpo
        coe.inc_deg * deg2rad,    # inclo
        coe.ta_deg * deg2rad,     # mo (圆轨道: M=ν)
        no_kozai,         # no_kozai (rad/min)
        coe.raan_deg * deg2rad,   # nodeo
    )
    return sat


# --------------------------------------------------------------------------- #
# 传播
# --------------------------------------------------------------------------- #
def propagate(sat: Satrec, times: Time) -> Tuple[np.ndarray, np.ndarray]:
    """SGP4 向量化传播, 返回 (r, v) 于 TEME, 形状 (N,3), 单位 km / km/s。

    会剔除 SGP4 误差码非零的点(以 NaN 填充)。
    """
    jd = np.atleast_1d(times.jd1)
    fr = np.atleast_1d(times.jd2)
    err, r, v = sat.sgp4_array(jd, fr)
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    bad = np.asarray(err) != 0
    if np.any(bad):
        r[bad] = np.nan
        v[bad] = np.nan
    return r, v


def sun_position_teme(times: Time) -> np.ndarray:
    """太阳地心位置矢量(TEME, km), 形状 (N,3)。"""
    sun_gcrs = get_sun(times)  # GCRS 表观位置(SkyCoord)
    # get_sun 返回的距离为日地距离, 直接取笛卡尔后转入 TEME
    sun_gcrs = GCRS(sun_gcrs.cartesian, obstime=times)
    sun_teme = sun_gcrs.transform_to(TEME(obstime=times))
    xyz = sun_teme.cartesian.xyz.to(u.km).value  # 形状 (3,N)
    return np.atleast_2d(xyz.T)


# --------------------------------------------------------------------------- #
# 便捷: 估算轨道高度(用于合理性打印)
# --------------------------------------------------------------------------- #
def mean_altitude_km(r: np.ndarray, earth_radius_km: float = 6378.137) -> float:
    """平均地心距 - 地球半径。"""
    return float(np.nanmean(np.linalg.norm(r, axis=1)) - earth_radius_km)
