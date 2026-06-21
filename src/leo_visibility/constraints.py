"""可见性约束的施加与窗口合并。

把所有几何/光照/相机约束逐时刻求布尔, 再"按位与"得到总可见性, 最后把连续
可见的时间点合并为窗口。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from . import geometry as geo
from .geometry import EARTH_RADIUS_KM
from .io_loaders import CameraParameters, TargetModel


# --------------------------------------------------------------------------- #
# 阈值集中配置
# --------------------------------------------------------------------------- #
@dataclass
class Thresholds:
    min_distance_km: float = 1.0
    max_distance_km: float = 60.0
    atmosphere_h_km: float = 80.0        # 地球遮挡判据的大气消光高度余量
    phase_max_deg: float = 120.0         # 相位角上限(超过则受照面过少)
    sun_exclusion_min_deg: float = 30.0  # 视轴-太阳最小夹角(避杂散光)
    min_pixels: float = 3.0              # 目标至少跨越的像元数(可分辨)
    require_full_frame: bool = True      # 是否要求整星入框(θ ≤ FOV)
    enforce_gimbal_rate: bool = True     # 转台角速度硬约束
    enforce_gimbal_accel: bool = True    # 转台角加速度硬约束
    enforce_smear: bool = False          # 曝光拖影是否作为硬约束(默认仅信息)
    smear_max_pixels: float = 1.0

    @classmethod
    def from_camera(cls, cam: CameraParameters, **overrides) -> "Thresholds":
        th = cls(min_distance_km=cam.min_distance_km,
                 max_distance_km=cam.max_distance_km)
        for k, v in overrides.items():
            if v is not None and hasattr(th, k):
                setattr(th, k, v)
        return th


@dataclass
class ConstraintResult:
    """逐时刻约束评估结果(各字段为 (N,) 数组)。"""

    visible: np.ndarray
    masks: Dict[str, np.ndarray]
    distance_km: np.ndarray
    phase_deg: np.ndarray
    illum_frac: np.ndarray
    sun_excl_deg: np.ndarray
    los_rate_dps: np.ndarray
    los_accel_dps2: np.ndarray
    ang_size_urad: np.ndarray
    smear_pixels: np.ndarray


@dataclass
class Window:
    i0: int
    i1: int                      # 含端点 [i0, i1]
    extra: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# 评估
# --------------------------------------------------------------------------- #
def evaluate(r_o, v_o, r_t, v_t, r_sun,
             camera: CameraParameters,
             model: TargetModel,
             th: Thresholds,
             dt_s: float) -> ConstraintResult:
    """对一段(等间隔)时间序列施加全部约束。"""
    rel, v_rel = geo.relative_state(r_o, v_o, r_t, v_t)
    d = geo.distance(r_o, r_t)

    # --- 几何/距离 ---
    range_ok = (d >= th.min_distance_km) & (d <= th.max_distance_km)
    block_r = EARTH_RADIUS_KM + th.atmosphere_h_km
    not_occulted = ~geo.earth_occulted(r_o, r_t, block_r)

    # --- 光照 ---
    sunlit = geo.target_sunlit(r_t, r_sun)
    phase = geo.phase_angle_deg(r_o, r_t, r_sun)
    phase_ok = phase <= th.phase_max_deg
    sun_excl = geo.sun_exclusion_deg(r_o, r_t, r_sun)
    sun_excl_ok = sun_excl >= th.sun_exclusion_min_deg
    illum = geo.illuminated_fraction(phase)

    # --- 相机物理 ---
    ifov_rad = camera.spatial_resolution_urad * 1e-6
    fov_rad = min(camera.fov_h_deg, camera.fov_v_deg) * np.pi / 180.0
    theta = geo.angular_size_rad(model.longest_km, d)         # rad
    resolvable = theta >= th.min_pixels * ifov_rad
    if th.require_full_frame:
        in_frame = theta <= fov_rad
    else:
        in_frame = np.ones_like(d, dtype=bool)

    rate = geo.los_rate_dps(rel, v_rel)
    accel = geo.los_accel_dps2(rel, v_rel, dt_s)
    gimbal_rate_ok = (rate <= camera.gimbal_speed_dps) if th.enforce_gimbal_rate \
        else np.ones_like(d, dtype=bool)
    gimbal_accel_ok = (accel <= camera.gimbal_accel_dps2) if th.enforce_gimbal_accel \
        else np.ones_like(d, dtype=bool)

    # 曝光拖影(假设转台理想补偿 LOS 速率, 此处给出未补偿情形的拖影像元数, 供参考)
    exp_s = camera.exposure_ms * 1e-3
    smear_pixels = np.radians(rate) * exp_s / ifov_rad
    smear_ok = (smear_pixels <= th.smear_max_pixels) if th.enforce_smear \
        else np.ones_like(d, dtype=bool)

    masks = {
        "range_ok": range_ok,
        "not_occulted": not_occulted,
        "sunlit": sunlit,
        "phase_ok": phase_ok,
        "sun_exclusion_ok": sun_excl_ok,
        "resolvable": resolvable,
        "in_frame": in_frame,
        "gimbal_rate_ok": gimbal_rate_ok,
        "gimbal_accel_ok": gimbal_accel_ok,
        "smear_ok": smear_ok,
    }
    visible = np.ones_like(d, dtype=bool)
    for m in masks.values():
        visible &= np.nan_to_num(m, nan=False).astype(bool)

    return ConstraintResult(
        visible=visible,
        masks=masks,
        distance_km=d,
        phase_deg=phase,
        illum_frac=illum,
        sun_excl_deg=sun_excl,
        los_rate_dps=rate,
        los_accel_dps2=accel,
        ang_size_urad=theta * 1e6,
        smear_pixels=smear_pixels,
    )


# --------------------------------------------------------------------------- #
# 连续区间 / 窗口
# --------------------------------------------------------------------------- #
def boolean_runs(mask: np.ndarray) -> List[Window]:
    """把布尔数组中连续 True 的段提取为 [i0, i1] 区间列表(含端点)。"""
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0 or not mask.any():
        return []
    idx = np.flatnonzero(mask)
    splits = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate(([idx[0]], idx[splits + 1]))
    ends = np.concatenate((idx[splits], [idx[-1]]))
    return [Window(int(s), int(e)) for s, e in zip(starts, ends)]
