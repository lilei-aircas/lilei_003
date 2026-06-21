"""几何与光照量(全部在 TEME 内, 向量化处理 (N,3) 数组)。"""

from __future__ import annotations

import numpy as np

EARTH_RADIUS_KM = 6378.137


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return v / n


def relative_state(r_o, v_o, r_t, v_t):
    """目标相对观测星的位置/速度矢量。"""
    return r_t - r_o, v_t - v_o


def distance(r_o, r_t) -> np.ndarray:
    """观测星-目标距离 (km)。"""
    return np.linalg.norm(r_t - r_o, axis=-1)


def earth_occulted(r_o, r_t, block_radius_km: float) -> np.ndarray:
    """判断观测星->目标连线是否被地球(+大气)遮挡。

    当连线段到地心的最近点落在段内, 且该最近距离 < block_radius 时遮挡。
    返回布尔数组(True = 被遮挡)。
    """
    d = r_t - r_o
    seg_len2 = np.sum(d * d, axis=-1)
    seg_len2 = np.where(seg_len2 == 0, np.nan, seg_len2)
    # 投影参数 t in [0,1] 对应最近点
    t = -np.sum(r_o * d, axis=-1) / seg_len2
    t_clamped = np.clip(t, 0.0, 1.0)
    closest = r_o + t_clamped[..., None] * d
    miss = np.linalg.norm(closest, axis=-1)
    # 仅当最近点严格在段内才可能被地球挡住
    inside = (t > 0.0) & (t < 1.0)
    return inside & (miss < block_radius_km)


def target_sunlit(r_t, r_sun, earth_radius_km: float = EARTH_RADIUS_KM) -> np.ndarray:
    """目标是否被太阳照射(圆柱本影近似)。返回布尔数组(True = 受晒)。"""
    s_hat = _unit(r_sun)
    proj = np.sum(r_t * s_hat, axis=-1)            # 目标在日地方向上的投影
    perp = np.sqrt(np.maximum(np.sum(r_t * r_t, axis=-1) - proj**2, 0.0))
    in_shadow = (proj < 0.0) & (perp < earth_radius_km)
    return ~in_shadow


def phase_angle_deg(r_o, r_t, r_sun) -> np.ndarray:
    """相位角(在目标处, 观测方向与太阳方向夹角), 单位 deg。

    0° = 满相(太阳在观测者背后), 180° = 逆光(目标背对观测者)。
    """
    to_obs = _unit(r_o - r_t)
    to_sun = _unit(r_sun - r_t)
    c = np.clip(np.sum(to_obs * to_sun, axis=-1), -1.0, 1.0)
    return np.degrees(np.arccos(c))


def illuminated_fraction(phase_deg: np.ndarray) -> np.ndarray:
    """朗伯球受照可见比例 = (1 + cos α) / 2。"""
    return (1.0 + np.cos(np.radians(phase_deg))) / 2.0


def sun_exclusion_deg(r_o, r_t, r_sun) -> np.ndarray:
    """相机视轴(指向目标)与太阳方向(自观测星)夹角, 单位 deg。

    数值越小表示越接近顺光太阳方向, 杂散光风险越高。
    """
    boresight = _unit(r_t - r_o)
    to_sun = _unit(r_sun - r_o)
    c = np.clip(np.sum(boresight * to_sun, axis=-1), -1.0, 1.0)
    return np.degrees(np.arccos(c))


def los_rate_vector(rel, v_rel) -> np.ndarray:
    """视线角速度矢量 ω = (rel × v_rel) / |rel|^2, 单位 rad/s, 形状 (N,3)。"""
    cross = np.cross(rel, v_rel)
    d2 = np.sum(rel * rel, axis=-1, keepdims=True)
    d2 = np.where(d2 == 0, np.nan, d2)
    return cross / d2


def los_rate_dps(rel, v_rel) -> np.ndarray:
    """视线角速度大小, 单位 deg/s。"""
    return np.degrees(np.linalg.norm(los_rate_vector(rel, v_rel), axis=-1))


def los_accel_dps2(rel, v_rel, dt_s: float) -> np.ndarray:
    """视线角加速度大小(数值微分 ω 矢量), 单位 deg/s^2。

    需等间隔时间网格, dt_s 为步长。
    """
    omega = los_rate_vector(rel, v_rel)  # rad/s, (N,3)
    if omega.shape[0] < 2:
        return np.zeros(omega.shape[0])
    domega = np.gradient(omega, dt_s, axis=0)  # rad/s^2
    return np.degrees(np.linalg.norm(domega, axis=-1))


def angular_size_rad(char_len_km: float, d_km: np.ndarray) -> np.ndarray:
    """目标张角 θ = L / d, 单位 rad。"""
    return char_len_km / d_km
