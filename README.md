# LEO→LEO 可见光成像可见性分析

对一颗低轨观测航天器（LW01）使用可见光相机对低轨目标（STARLINK‑5472）在相机
最大成像距离内的**可见性**进行分析，综合考虑：轨道约束、空间距离约束、观测窗口
几何（地球遮挡）、相机物理约束（FOV / 角分辨率 / 转台跟踪 / 曝光拖影）、太阳光照
（目标受晒、相位角、太阳规避）。

## 输入
| 类型 | 路径 |
|------|------|
| 目标三维模型 | `data/model/AcrimSAT_B.glb` |
| 目标轨道 TLE | `data/target_orbit/target_orbit_001.tle` |
| 观测星轨道根数 | `data/satellite_orbit/LW01_orbit_001.xml` |
| 相机参数 | `config/CameraParameters_v0.1.xml` |

## 输出（写入 `outputs/`）
- `visibility_windows.csv` —— 光学成像可见性时间窗口（起止、时长、最近距离、
  相位角、峰值角速度/角加速度、目标张角、是否受转台限制等）
- `closest_approaches.csv` —— 所有 < 最大成像距离的接近事件最近点
- `visibility_result.json` —— 完整结果（运行参数、阈值、全局最近距离、窗口/接近）

## 运行
```bash
pip install -r requirements.txt
python run_visibility.py                       # 默认 2026-06-19 ~ 2026-06-23
python run_visibility.py --start 2026-06-19T00:00:00 --end 2026-06-23T00:00:00 \
    --coarse-step 1 --fine-step 0.1
```

常用可调参数：`--phase-max`（相位角上限，默认120°）、`--sun-exclusion`（太阳规避角，
默认30°）、`--min-pixels`（可分辨最小像元数，默认3）、`--model-scale`（模型单位→km，
默认按毫米 `1e-6`）、`--no-full-frame`、`--no-gimbal-rate` 等。

## 方法要点
- **传播与坐标系**：目标与观测星均用 SGP4 在 TEME 系传播（观测星由经典根数经
  `sgp4init` 构造，含 J2 长期项），距离/相对速度/角速度/遮挡等在 TEME 内计算；
  太阳矢量由 GCRS 转入 TEME 后参与光照角计算（参考系一致）。
- **关键物理**：异面 LEO 相对速度可达数 km/s 至十余 km/s，60 km 球穿越仅约
  10 s 量级，故采用 **1 s 粗扫 + 0.1 s 近距离细化 + 一维优化** 求真实最近点，
  避免漏检。
- **转台限制的真实效应**：在最近点附近视线角速度激增（可超过 8°/s），窗口常被
  拆分为接近前/后两段，输出中以 `gimbal_limited` 标记。

## 代码结构
```
src/leo_visibility/
  io_loaders.py   输入解析（TLE / 卫星XML / 相机XML / GLB 尺寸）
  propagation.py  SGP4 传播 + TEME↔GCRS + 太阳矢量
  geometry.py     距离 / 遮挡 / 地影 / 相位角 / 视线角速度
  constraints.py  约束施加与窗口合并
  analysis.py     主流程
run_visibility.py CLI 入口
```
