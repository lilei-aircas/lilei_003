"""主分析流程: 粗扫 -> 近距离细化 -> 约束评估 -> 窗口提取 -> 全局最近距离。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import List, Optional

import numpy as np
from astropy import units as u
from astropy.time import Time
from scipy.optimize import minimize_scalar

from . import constraints as C
from . import propagation as P
from .geometry import EARTH_RADIUS_KM
from .io_loaders import (
    CameraParameters,
    ClassicalOrbit,
    TargetModel,
    TLE,
)


# --------------------------------------------------------------------------- #
# 结果容器
# --------------------------------------------------------------------------- #
@dataclass
class AnalysisResult:
    params: dict
    diagnostics: dict
    global_closest: dict
    approaches: List[dict] = field(default_factory=list)   # 所有 < max 的接近事件
    windows: List[dict] = field(default_factory=list)      # 满足全部约束的可见窗口

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# 辅助
# --------------------------------------------------------------------------- #
def _iso(t: Time) -> str:
    return t.utc.isot + "Z"


def _refine_closest(sat_t, sat_o, t_center: Time, half_s: float):
    """在 t_center ± half_s 内求最近距离时刻(有界一维优化)。"""

    def f(dt):
        tt = t_center + float(dt) * u.s
        rt, _ = P.propagate(sat_t, tt)
        ro, _ = P.propagate(sat_o, tt)
        return float(np.linalg.norm(rt[0] - ro[0]))

    res = minimize_scalar(f, bounds=(-half_s, half_s), method="bounded",
                          options={"xatol": 1e-3})
    return t_center + float(res.x) * u.s, float(res.fun)


def _geometry_at(sat_t, sat_o, t: Time) -> dict:
    """单时刻的几何/光照量(用于报告最近点)。"""
    from . import geometry as geo

    rt, vt = P.propagate(sat_t, t)
    ro, vo = P.propagate(sat_o, t)
    r_sun = P.sun_position_teme(t)
    rel, v_rel = geo.relative_state(ro[0], vo[0], rt[0], vt[0])
    d = float(np.linalg.norm(rel))
    return {
        "time_utc": _iso(t),
        "distance_km": d,
        "phase_deg": float(geo.phase_angle_deg(ro, rt, r_sun)[0]),
        "sun_exclusion_deg": float(geo.sun_exclusion_deg(ro, rt, r_sun)[0]),
        "target_sunlit": bool(geo.target_sunlit(rt, r_sun)[0]),
        "los_rate_dps": float(geo.los_rate_dps(rel[None, :], v_rel[None, :])[0]),
        "rel_speed_kms": float(np.linalg.norm(v_rel)),
    }


def _window_stats(idx0, idx1, times: Time, cr: C.ConstraintResult,
                  sat_t, sat_o, gimbal_limited: bool) -> dict:
    """从约束结果切片中汇总单个窗口的统计量。"""
    sl = slice(idx0, idx1 + 1)
    d = cr.distance_km[sl]
    t0, t1 = times[idx0], times[idx1]
    dur = (t1 - t0).to(u.s).value
    j_min = int(np.argmin(d))
    # 窗内最近点(细网格已 0.1s, 直接取样本最小, 不越界精化)
    r2 = lambda x: round(float(x), 3)
    return {
        "start_utc": _iso(t0),
        "end_utc": _iso(t1),
        "duration_s": r2(dur),
        "min_distance_km": r2(d[j_min]),
        "min_distance_time_utc": _iso(times[idx0 + j_min]),
        "max_distance_km": r2(np.max(d)),
        "distance_start_km": r2(d[0]),
        "distance_end_km": r2(d[-1]),
        "phase_deg_min": r2(np.min(cr.phase_deg[sl])),
        "phase_deg_max": r2(np.max(cr.phase_deg[sl])),
        "illum_frac_min": r2(np.min(cr.illum_frac[sl])),
        "illum_frac_max": r2(np.max(cr.illum_frac[sl])),
        "sun_exclusion_deg_min": r2(np.min(cr.sun_excl_deg[sl])),
        "los_rate_dps_max": r2(np.max(cr.los_rate_dps[sl])),
        "los_accel_dps2_max": r2(np.max(cr.los_accel_dps2[sl])),
        "ang_size_urad_min": r2(np.min(cr.ang_size_urad[sl])),
        "ang_size_urad_max": r2(np.max(cr.ang_size_urad[sl])),
        "smear_pixels_max": r2(np.max(cr.smear_pixels[sl])),
        "gimbal_limited": bool(gimbal_limited),
    }


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def analyze(tle: TLE,
            coe: ClassicalOrbit,
            camera: CameraParameters,
            model: TargetModel,
            start: datetime,
            end: datetime,
            coarse_step_s: float,
            fine_step_s: float,
            thresholds: C.Thresholds,
            pad_s: float = 8.0,
            verbose: bool = True) -> AnalysisResult:

    sat_t = P.build_target_satrec(tle)
    sat_o = P.build_observer_satrec(coe)

    # --- 1. 粗扫(仅算距离) ---
    t_coarse = P.make_time_grid(start, end, coarse_step_s)
    rt, _ = P.propagate(sat_t, t_coarse)
    ro, _ = P.propagate(sat_o, t_coarse)
    d_coarse = np.linalg.norm(rt - ro, axis=1)

    diagnostics = {
        "target_mean_alt_km": P.mean_altitude_km(rt),
        "observer_mean_alt_km": P.mean_altitude_km(ro),
        "coarse_samples": int(t_coarse.size),
        "coarse_min_distance_km": float(np.nanmin(d_coarse)),
        "char_size_km": model.longest_km,
    }
    if verbose:
        print(f"[diag] 目标平均高度  ≈ {diagnostics['target_mean_alt_km']:.1f} km")
        print(f"[diag] 观测星平均高度 ≈ {diagnostics['observer_mean_alt_km']:.1f} km")
        print(f"[diag] 粗扫最近距离   ≈ {diagnostics['coarse_min_distance_km']:.1f} km "
              f"({t_coarse.size} 采样点, 步长 {coarse_step_s}s)")
        print(f"[diag] 目标特征尺寸   ≈ {model.longest_km*1000:.1f} m")

    # --- 2. 全局最近接近(精化) ---
    g_idx = int(np.nanargmin(d_coarse))
    gt, gd = _refine_closest(sat_t, sat_o, t_coarse[g_idx], coarse_step_s)
    global_closest = _geometry_at(sat_t, sat_o, gt)
    global_closest["distance_km"] = gd  # 用精化值覆盖

    # --- 3. 候选接近区间(d <= max_distance) ---
    below = d_coarse <= thresholds.max_distance_km
    runs = C.boolean_runs(below)

    approaches: List[dict] = []
    windows: List[dict] = []

    for run in runs:
        # 扩展边界并构造细网格
        i0 = max(run.i0 - 1, 0)
        i1 = min(run.i1 + 1, t_coarse.size - 1)
        t_a = t_coarse[i0] - pad_s * u.s
        t_b = t_coarse[i1] + pad_s * u.s
        n_fine = int(np.floor(((t_b - t_a).to(u.s).value) / fine_step_s)) + 1
        t_fine = t_a + np.arange(n_fine) * fine_step_s * u.s

        rtf, vtf = P.propagate(sat_t, t_fine)
        rof, vof = P.propagate(sat_o, t_fine)
        r_sun = P.sun_position_teme(t_fine)

        cr = C.evaluate(rof, vof, rtf, vtf, r_sun, camera, model,
                        thresholds, fine_step_s)

        # 该接近事件的最近点(精化)
        jmin = int(np.argmin(cr.distance_km))
        t_close, d_close = _refine_closest(sat_t, sat_o, t_fine[jmin], 2.0)
        approaches.append({
            "closest_time_utc": _iso(t_close),
            "closest_distance_km": float(d_close),
            "within_range_duration_s": float(np.count_nonzero(
                cr.masks["range_ok"]) * fine_step_s),
            **{k: float(np.min(getattr(cr, a)[cr.masks["range_ok"]]))
               if cr.masks["range_ok"].any() else float("nan")
               for k, a in [("min_phase_deg", "phase_deg"),
                            ("min_sun_excl_deg", "sun_excl_deg")]},
        })

        # 该事件是否"受转台限制": 其它约束均满足、仅转台不满足的点存在
        others = np.ones_like(cr.visible)
        for name, m in cr.masks.items():
            if name in ("gimbal_rate_ok", "gimbal_accel_ok"):
                continue
            others &= np.nan_to_num(m, nan=False).astype(bool)
        gimbal_block = others & ~(cr.masks["gimbal_rate_ok"]
                                  & cr.masks["gimbal_accel_ok"])
        gimbal_limited = bool(np.any(gimbal_block))

        # 提取可见窗口
        for w in C.boolean_runs(cr.visible):
            windows.append(_window_stats(w.i0, w.i1, t_fine, cr,
                                         sat_t, sat_o, gimbal_limited))

    # 按时间排序
    windows.sort(key=lambda d: d["start_utc"])
    approaches.sort(key=lambda d: d["closest_time_utc"])

    params = {
        "start_utc": start.isoformat(),
        "end_utc": end.isoformat(),
        "coarse_step_s": coarse_step_s,
        "fine_step_s": fine_step_s,
        "thresholds": {k: getattr(thresholds, k)
                       for k in vars(thresholds)},
        "camera": {
            "max_distance_km": camera.max_distance_km,
            "min_distance_km": camera.min_distance_km,
            "fov_deg": [camera.fov_h_deg, camera.fov_v_deg],
            "ifov_urad": camera.spatial_resolution_urad,
            "exposure_ms": camera.exposure_ms,
            "gimbal_speed_dps": camera.gimbal_speed_dps,
            "gimbal_accel_dps2": camera.gimbal_accel_dps2,
        },
    }

    return AnalysisResult(params=params, diagnostics=diagnostics,
                          global_closest=global_closest,
                          approaches=approaches, windows=windows)
