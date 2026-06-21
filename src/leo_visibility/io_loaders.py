"""输入文件解析: TLE、卫星经典轨道根数 XML、相机参数 XML、GLB 三维模型。

所有解析结果用简单的 dataclass 承载, 单位统一为:
    长度 km, 角度 deg, 时间 UTC (datetime, tz-aware)。
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import numpy as np


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
@dataclass
class TLE:
    """两行根数。"""

    name: str
    line1: str
    line2: str


@dataclass
class ClassicalOrbit:
    """经典(开普勒)轨道根数, 参考系 ICRF(≈GCRS)。"""

    name: str
    epoch: datetime          # tz-aware UTC
    sma_km: float            # 半长轴
    ecc: float               # 偏心率
    inc_deg: float           # 倾角
    argp_deg: float          # 近地点幅角
    raan_deg: float          # 升交点赤经
    ta_deg: float            # 真近点角
    frame: str = "ICRF"


@dataclass
class CameraParameters:
    """可见光相机参数(数值已去除 ≤/≥ 符号)。"""

    imaging_mode: str
    max_distance_km: float
    min_distance_km: float
    fov_h_deg: float
    fov_v_deg: float
    frame_rate_fps: float
    spatial_resolution_urad: float    # IFOV (角分辨率)
    quantization_bit: int
    exposure_ms: float
    gimbal_speed_dps: float           # 转台跟踪角速度上限
    gimbal_accel_dps2: float          # 转台跟踪角加速度上限
    raw: dict = field(default_factory=dict)


@dataclass
class TargetModel:
    """目标几何尺寸(由 GLB 模型导出, 单位 km)。"""

    extents_km: np.ndarray   # 三轴包围盒尺寸
    longest_km: float        # 最长边 -> 特征尺寸
    diagonal_km: float       # 包围盒对角线
    source: str = ""


# --------------------------------------------------------------------------- #
# 工具函数
# --------------------------------------------------------------------------- #
def _to_float(text: Optional[str]) -> float:
    """提取字符串中的数值, 容忍 ≤ / ≥ / 空白等符号。"""
    if text is None:
        raise ValueError("空数值字段")
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
    if not m:
        raise ValueError(f"无法从 '{text}' 解析数值")
    return float(m.group(0))


def _parse_iso_utc(text: str) -> datetime:
    """解析 ISO8601 时间为 tz-aware UTC datetime。"""
    t = text.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(t)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


# --------------------------------------------------------------------------- #
# 解析器
# --------------------------------------------------------------------------- #
def load_tle(path: str) -> TLE:
    """读取 TLE 文件(可含名称行)。"""
    with open(path, "r", encoding="utf-8") as fh:
        lines = [ln.rstrip("\n") for ln in fh if ln.strip()]
    if len(lines) >= 3 and lines[1].startswith("1") and lines[2].startswith("2"):
        return TLE(name=lines[0].strip(), line1=lines[1], line2=lines[2])
    if len(lines) >= 2 and lines[0].startswith("1") and lines[1].startswith("2"):
        return TLE(name="TARGET", line1=lines[0], line2=lines[1])
    raise ValueError(f"无法识别的 TLE 文件格式: {path}")


def load_satellite_xml(path: str) -> ClassicalOrbit:
    """读取观测航天器经典轨道根数 XML。"""
    root = ET.parse(path).getroot()

    name = root.findtext(".//Satellite/Name", default="OBSERVER").strip()
    epoch_txt = root.findtext(".//Satellite/OrbitEpoch")
    if epoch_txt is None:
        epoch_txt = root.findtext(".//Header/Created")
    epoch = _parse_iso_utc(epoch_txt)

    coe = root.find(".//ClassicalOrbitElements")
    if coe is None:
        raise ValueError("XML 中未找到 ClassicalOrbitElements")

    frame = root.findtext(".//Header/CoordinateSystem", default="ICRF").strip()

    return ClassicalOrbit(
        name=name,
        epoch=epoch,
        sma_km=_to_float(coe.findtext("SemiMajorAxis")),
        ecc=_to_float(coe.findtext("Eccentricity")),
        inc_deg=_to_float(coe.findtext("Inclination")),
        argp_deg=_to_float(coe.findtext("ArgOfPerigee")),
        raan_deg=_to_float(coe.findtext("RAAN")),
        ta_deg=_to_float(coe.findtext("TrueAnomaly")),
        frame=frame,
    )


def load_camera_xml(path: str) -> CameraParameters:
    """读取相机参数 XML(自动处理 ≤/≥ 与单位标签)。"""
    root = ET.parse(path).getroot()

    def txt(tag: str) -> Optional[str]:
        return root.findtext(f".//{tag}")

    fov = root.find(".//FieldOfView")
    fov_h = _to_float(fov.findtext("Horizontal")) if fov is not None else 0.0
    fov_v = _to_float(fov.findtext("Vertical")) if fov is not None else fov_h

    gimbal = root.find(".//Gimbal")
    g_speed = _to_float(gimbal.findtext("TrackingSpeed")) if gimbal is not None else 0.0
    g_accel = _to_float(gimbal.findtext("TrackingAcceleration")) if gimbal is not None else 0.0

    raw = {child.tag: (child.text or "").strip() for child in root.iter()}

    return CameraParameters(
        imaging_mode=(txt("ImagingMode") or "").strip(),
        max_distance_km=_to_float(txt("MaxImagingDistance")),
        min_distance_km=_to_float(txt("MinImagingDistance")),
        fov_h_deg=fov_h,
        fov_v_deg=fov_v,
        frame_rate_fps=_to_float(txt("FrameRate")),
        spatial_resolution_urad=_to_float(txt("SpatialResolution")),
        quantization_bit=int(_to_float(txt("Quantization"))),
        exposure_ms=_to_float(txt("ExposureTime")),
        gimbal_speed_dps=g_speed,
        gimbal_accel_dps2=g_accel,
        raw=raw,
    )


def load_target_model(path: str, model_scale_to_km: float = 1.0e-6) -> TargetModel:
    """读取 GLB 模型并导出尺寸。

    Parameters
    ----------
    model_scale_to_km : float
        模型单位 -> km 的换算系数。GLB 数值约 11051(毫米量级),
        默认按 **毫米** 处理: 1 mm = 1e-6 km。
    """
    import trimesh  # 延迟导入, 仅在需要时加载

    obj = trimesh.load(path, force="scene")
    # scene / mesh 均提供 extents
    if hasattr(obj, "extents") and obj.extents is not None:
        extents = np.asarray(obj.extents, dtype=float)
    else:  # 退化情形: 合并所有几何体
        extents = np.asarray(obj.bounding_box.extents, dtype=float)

    extents_km = extents * model_scale_to_km
    return TargetModel(
        extents_km=extents_km,
        longest_km=float(np.max(extents_km)),
        diagonal_km=float(np.linalg.norm(extents_km)),
        source=path,
    )
