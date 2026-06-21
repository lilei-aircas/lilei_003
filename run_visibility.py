#!/usr/bin/env python3
"""LEO 观测航天器对 LEO 目标的可见光成像可见性分析 —— 命令行入口。

默认读取 data/ 与 config/ 下的输入文件, 在 outputs/ 下生成:
    visibility_windows.csv     可见性时间窗口(每行一个窗口)
    closest_approaches.csv     所有 < 最大成像距离 的接近事件最近点
    visibility_result.json     完整结果(参数 + 全局最近距离 + 窗口/接近)

用法示例:
    python run_visibility.py
    python run_visibility.py --start 2026-06-19T00:00:00 --end 2026-06-23T00:00:00 \
        --coarse-step 1 --fine-step 0.1
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime, timezone

from src.leo_visibility import analysis, constraints
from src.leo_visibility.io_loaders import (
    load_camera_xml,
    load_satellite_xml,
    load_target_model,
    load_tle,
)

ROOT = os.path.dirname(os.path.abspath(__file__))


def _p(*parts) -> str:
    return os.path.join(ROOT, *parts)


def _parse_dt(s: str) -> datetime:
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="LEO->LEO 光学成像可见性分析")
    # 输入
    ap.add_argument("--tle", default=_p("data/target_orbit/target_orbit_001.tle"))
    ap.add_argument("--satellite", default=_p("data/satellite_orbit/LW01_orbit_001.xml"))
    ap.add_argument("--camera", default=_p("config/CameraParameters_v0.1.xml"))
    ap.add_argument("--model", default=_p("data/model/AcrimSAT_B.glb"))
    ap.add_argument("--model-scale", type=float, default=1.0e-6,
                    help="模型单位->km 系数(默认按毫米 1e-6)")
    # 时间
    ap.add_argument("--start", type=_parse_dt, default=_parse_dt("2026-06-19T00:00:00Z"))
    ap.add_argument("--end", type=_parse_dt, default=_parse_dt("2026-06-23T00:00:00Z"))
    ap.add_argument("--coarse-step", type=float, default=1.0, help="粗扫步长 s")
    ap.add_argument("--fine-step", type=float, default=0.1, help="细化步长 s")
    # 阈值覆盖
    ap.add_argument("--phase-max", type=float, default=None, help="相位角上限 deg")
    ap.add_argument("--sun-exclusion", type=float, default=None, help="太阳规避角 deg")
    ap.add_argument("--min-pixels", type=float, default=None, help="可分辨最小像元数")
    ap.add_argument("--atmosphere-h", type=float, default=None, help="遮挡大气高度 km")
    ap.add_argument("--no-full-frame", action="store_true", help="不要求整星入框")
    ap.add_argument("--no-gimbal-rate", action="store_true", help="关闭转台角速度约束")
    ap.add_argument("--no-gimbal-accel", action="store_true", help="关闭转台角加速度约束")
    ap.add_argument("--enforce-smear", action="store_true", help="启用拖影硬约束")
    # 输出
    ap.add_argument("--outdir", default=_p("outputs"))
    return ap


def _print_report(res: analysis.AnalysisResult) -> None:
    gc = res.global_closest
    print("\n================ 全局最近接近 ================")
    print(f"  时刻 : {gc['time_utc']}")
    print(f"  距离 : {gc['distance_km']:.3f} km")
    print(f"  相对速度 : {gc['rel_speed_kms']:.3f} km/s")
    print(f"  相位角 : {gc['phase_deg']:.1f}° | 目标受晒: {gc['target_sunlit']}")

    print("\n================ 接近事件 (< 最大成像距离) ================")
    if not res.approaches:
        print("  在分析时段内无任何 < 最大成像距离 的接近事件。")
    for i, a in enumerate(res.approaches, 1):
        print(f"  #{i} 最近 {a['closest_distance_km']:.2f} km @ "
              f"{a['closest_time_utc']}  (在距离门内 {a['within_range_duration_s']:.1f}s)")

    print("\n================ 光学成像可见性窗口 ================")
    if not res.windows:
        print("  在分析时段内无满足全部约束的可见窗口。")
        print("  (可放宽阈值或扩大时间范围: --phase-max / --sun-exclusion / --start/--end)")
        return
    hdr = (f"{'#':>2}  {'起(UTC)':<24}{'止(UTC)':<24}{'时长s':>7}"
           f"{'最近km':>9}{'相位°':>8}{'角速度°/s':>11}{'转台限':>7}")
    print(hdr)
    print("-" * len(hdr))
    for i, w in enumerate(res.windows, 1):
        print(f"{i:>2}  {w['start_utc']:<24}{w['end_utc']:<24}"
              f"{w['duration_s']:>7.1f}{w['min_distance_km']:>9.2f}"
              f"{w['phase_deg_min']:>8.0f}{w['los_rate_dps_max']:>11.2f}"
              f"{('是' if w['gimbal_limited'] else '否'):>7}")


def _write_outputs(res: analysis.AnalysisResult, outdir: str) -> None:
    os.makedirs(outdir, exist_ok=True)

    # JSON 全量
    with open(os.path.join(outdir, "visibility_result.json"), "w", encoding="utf-8") as fh:
        json.dump(res.to_dict(), fh, ensure_ascii=False, indent=2)

    # 窗口 CSV
    win_path = os.path.join(outdir, "visibility_windows.csv")
    with open(win_path, "w", newline="", encoding="utf-8-sig") as fh:
        if res.windows:
            w = csv.DictWriter(fh, fieldnames=list(res.windows[0].keys()))
            w.writeheader()
            w.writerows(res.windows)
        else:
            fh.write("# 无可见窗口\n")

    # 接近事件 CSV
    appr_path = os.path.join(outdir, "closest_approaches.csv")
    with open(appr_path, "w", newline="", encoding="utf-8-sig") as fh:
        if res.approaches:
            w = csv.DictWriter(fh, fieldnames=list(res.approaches[0].keys()))
            w.writeheader()
            w.writerows(res.approaches)
        else:
            fh.write("# 无接近事件\n")

    print(f"\n[输出] {win_path}")
    print(f"[输出] {appr_path}")
    print(f"[输出] {os.path.join(outdir, 'visibility_result.json')}")


def main() -> None:
    args = build_argparser().parse_args()

    tle = load_tle(args.tle)
    coe = load_satellite_xml(args.satellite)
    camera = load_camera_xml(args.camera)
    model = load_target_model(args.model, model_scale_to_km=args.model_scale)

    th = constraints.Thresholds.from_camera(
        camera,
        phase_max_deg=args.phase_max,
        sun_exclusion_min_deg=args.sun_exclusion,
        min_pixels=args.min_pixels,
        atmosphere_h_km=args.atmosphere_h,
        require_full_frame=(False if args.no_full_frame else None),
        enforce_gimbal_rate=(False if args.no_gimbal_rate else None),
        enforce_gimbal_accel=(False if args.no_gimbal_accel else None),
        enforce_smear=(True if args.enforce_smear else None),
    )

    print(f"目标   : {tle.name}")
    print(f"观测星 : {coe.name}  (a={coe.sma_km} km, i={coe.inc_deg}°, frame={coe.frame})")
    print(f"相机   : 成像距离 {camera.min_distance_km}-{camera.max_distance_km} km, "
          f"FOV {camera.fov_h_deg}°, IFOV {camera.spatial_resolution_urad} μrad, "
          f"转台 {camera.gimbal_speed_dps}°/s")
    print(f"时段   : {args.start.isoformat()} -> {args.end.isoformat()}  "
          f"(粗扫 {args.coarse_step}s / 细化 {args.fine_step}s)\n")

    res = analysis.analyze(
        tle, coe, camera, model,
        start=args.start, end=args.end,
        coarse_step_s=args.coarse_step, fine_step_s=args.fine_step,
        thresholds=th, verbose=True,
    )

    _print_report(res)
    _write_outputs(res, args.outdir)


if __name__ == "__main__":
    main()
