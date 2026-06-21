"""LEO -> LEO 可见光成像可见性分析包。

模块划分:
    io_loaders   读取 TLE / 卫星根数 XML / 相机参数 XML / GLB 模型尺寸
    propagation  SGP4 传播 + TEME->GCRS 坐标转换 + 太阳矢量
    geometry     距离 / 地球遮挡 / 地影 / 相位角 / LOS 角速度等几何量
    constraints  可见性约束与窗口合并
    analysis     主流程: 粗扫 -> 近距离细化 -> 提取窗口 -> 全局最近距离
"""

__all__ = [
    "io_loaders",
    "propagation",
    "geometry",
    "constraints",
    "analysis",
]
