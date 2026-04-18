#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全景图片 3DoF 查看器（Python MVP）

依赖：
    pip install numpy opencv-python

运行：
    将图片放到本脚本同级目录，并命名为 test1.jpg / test1.png 等
    然后直接运行：
    python panorama_viewer_mvp.py

设计目标：
1. 只依赖 numpy + opencv-python
2. 核心数学与全景映射自己实现，不依赖现成全景/3D库
3. 代码结构尽量接近以后可迁移到 C++ 的写法

支持：
- 标准等距柱状投影（equirectangular）全景图
- 鼠标左键拖拽：控制 yaw / pitch
- 鼠标滚轮：调节 FOV（若当前 OpenCV 后端支持）
- 键盘 [ / ] 或 - / =：调节 FOV
- 键盘 Z / X：调节 roll
- 键盘 R：重置视角
- ESC / Q：退出

核心原理：
- 输出窗口中的每个像素 -> 相机坐标系中的一条观察射线
- 用 yaw / pitch / roll 旋转该射线
- 将旋转后的方向映射回 equirectangular 全景图坐标
- 对全景图做双线性采样，得到当前帧
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


# =========================
# 常量配置
# =========================

DEFAULT_VIEW_W = 960
DEFAULT_VIEW_H = 540
DEFAULT_IMAGE_BASENAME = "test1"

DEFAULT_FOV_DEG = 90.0
MIN_FOV_DEG = 30.0
MAX_FOV_DEG = 120.0

DEFAULT_MOUSE_SENSITIVITY = 0.0045  # 每个鼠标像素对应的弧度变化量
DEFAULT_ROLL_STEP_DEG = 2.0
DEFAULT_FOV_STEP_DEG = 3.0
INTERACTION_RENDER_SCALE = 0.6
INTERACTION_IDLE_SECONDS = 0.12

PITCH_EPS_RAD = math.radians(1.0)  # 避免看向正上/正下时的极限不稳定


# =========================
# 数据结构
# =========================

@dataclass
class PanoramaImage:
    data_bgr: np.ndarray
    data_bgr_wrap_x: np.ndarray
    width: int
    height: int
    channels: int
    projection: str = "equirectangular"


@dataclass
class CameraState:
    yaw: float = 0.0    # radians
    pitch: float = 0.0  # radians
    roll: float = 0.0   # radians
    fov_deg: float = DEFAULT_FOV_DEG


@dataclass
class Viewport:
    width: int
    height: int


@dataclass
class InteractionState:
    dragging: bool = False
    last_mouse_x: int = 0
    last_mouse_y: int = 0
    mouse_sensitivity: float = DEFAULT_MOUSE_SENSITIVITY


class ViewerApp:
    """
    保存运行时状态，避免大量全局变量。
    """

    def __init__(self, pano: PanoramaImage, viewport: Viewport, window_name: str = "Panorama Viewer MVP"):
        self.pano = pano
        self.viewport = viewport
        self.preview_viewport = build_preview_viewport(viewport)
        self.window_name = window_name

        self.camera = CameraState()
        self.interaction = InteractionState()

        # 按输出尺寸和 FOV 缓存基础射线，交互降分辨率时也可复用。
        self.base_rays_cache: dict[tuple[int, int, float], np.ndarray] = {}

        # 当前渲染帧
        self.current_frame: Optional[np.ndarray] = None
        self.frame_dirty: bool = True
        self.last_render_used_preview: bool = False

        # 交互状态和耗时统计
        self.last_interaction_time = 0.0
        self.last_render_time_ms = 0.0

    def mark_view_dirty(self) -> None:
        self.frame_dirty = True

    def mark_rays_dirty(self) -> None:
        self.base_rays_cache.clear()
        self.frame_dirty = True


# =========================
# 工具函数
# =========================

def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def build_preview_viewport(viewport: Viewport) -> Viewport:
    width = max(64, int(round(viewport.width * INTERACTION_RENDER_SCALE)))
    height = max(64, int(round(viewport.height * INTERACTION_RENDER_SCALE)))
    return Viewport(width=width, height=height)


def touch_interaction(app: ViewerApp) -> None:
    app.last_interaction_time = time.perf_counter()
    app.mark_view_dirty()


def use_preview_render(app: ViewerApp) -> bool:
    if app.interaction.dragging:
        return True

    if app.last_interaction_time <= 0.0:
        return False

    return (time.perf_counter() - app.last_interaction_time) < INTERACTION_IDLE_SECONDS


def resolve_default_image_path(basename: str = DEFAULT_IMAGE_BASENAME) -> Path:
    """
    从脚本同级目录查找固定文件名的图片，支持常见扩展名。
    """
    script_dir = Path(__file__).resolve().parent
    candidates = [
        script_dir / f"{basename}.jpg",
        script_dir / f"{basename}.jpeg",
        script_dir / f"{basename}.png",
        script_dir / f"{basename}.bmp",
        script_dir / f"{basename}.tif",
        script_dir / f"{basename}.tiff",
        script_dir / basename,
    ]

    for path in candidates:
        if path.is_file():
            return path

    tried = "\n".join(f"  - {p}" for p in candidates)
    raise FileNotFoundError(
        f"脚本同级目录下未找到固定图片文件名 {basename}。\n"
        f"已尝试以下路径：\n{tried}"
    )


def load_panorama(path: str) -> PanoramaImage:
    """
    读取图片并统一为 BGR uint8 格式（OpenCV 显示更直接）。
    """
    # Windows 下 cv2.imread 对中文路径兼容性不稳定，这里改为
    # 先按字节读取，再交给 OpenCV 解码。
    image_bytes = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取图片: {path}")

    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("当前脚本仅支持 3 通道彩色图像。")

    h, w, c = img.shape

    # 给一个温和提示：标准等距柱状图通常宽高比接近 2:1
    aspect = w / float(h)
    if abs(aspect - 2.0) > 0.2:
        print(
            f"[警告] 输入图宽高比为 {aspect:.3f}，不太像标准 2:1 等距柱状全景图。\n"
            f"       程序仍会按 equirectangular 处理，若画面异常，可能是输入投影模型不匹配。",
            file=sys.stderr,
        )

    return PanoramaImage(
        data_bgr=img,
        data_bgr_wrap_x=np.concatenate([img, img[:, :1, :]], axis=1),
        width=w,
        height=h,
        channels=c,
        projection="equirectangular",
    )


# =========================
# 核心几何：相机射线
# =========================

def build_rotation_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """
    构造旋转矩阵：
        R = Ry(yaw) * Rx(pitch) * Rz(roll)

    坐标约定：
        +X 向右
        +Y 向上
        +Z 向前

    相机默认朝向 +Z。
    """
    cy = math.cos(yaw)
    sy = math.sin(yaw)

    cp = math.cos(pitch)
    sp = math.sin(pitch)

    cr = math.cos(roll)
    sr = math.sin(roll)

    ry = np.array([
        [ cy, 0.0,  sy],
        [0.0, 1.0, 0.0],
        [-sy, 0.0,  cy],
    ], dtype=np.float32)

    rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0,  cp, -sp],
        [0.0,  sp,  cp],
    ], dtype=np.float32)

    rz = np.array([
        [ cr, -sr, 0.0],
        [ sr,  cr, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)

    return ry @ rx @ rz


def generate_camera_rays(viewport: Viewport, fov_deg: float) -> np.ndarray:
    """
    为输出窗口中的每个像素生成相机坐标系中的单位射线方向。

    返回：
        rays_cam: shape = (H, W, 3), dtype=float32
    """
    w = viewport.width
    h = viewport.height
    aspect = w / float(h)

    fov_x = math.radians(fov_deg)
    t = math.tan(fov_x * 0.5)

    # 像素中心采样
    xs = (2.0 * (np.arange(w, dtype=np.float32) + 0.5) / w) - 1.0
    ys = 1.0 - (2.0 * (np.arange(h, dtype=np.float32) + 0.5) / h)

    # 网格坐标，ij indexing -> shape (H, W)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")

    # 针孔模型：z=1 的成像平面
    # 注意这里按水平 FOV 定义，竖直方向由 aspect 推出
    dx = xx * t
    dy = yy * (t / aspect)
    dz = np.ones_like(dx, dtype=np.float32)

    rays = np.stack([dx, dy, dz], axis=-1)  # (H, W, 3)

    # 归一化
    norm = np.linalg.norm(rays, axis=-1, keepdims=True)
    rays /= norm
    return rays.astype(np.float32)


def rotate_rays(rays_cam: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """
    将相机坐标系射线旋转到世界坐标系。

    rays_cam: (H, W, 3)
    rotation: (3, 3)

    返回：
        rays_world: (H, W, 3)
    """
    # 对最后一维做矩阵乘法
    # world_dir = R * cam_dir
    rays_world = rays_cam @ rotation.T
    return rays_world.astype(np.float32)


# =========================
# 核心几何：方向 -> 等距柱状图坐标
# =========================

def direction_to_equirect_uv(
    dirs_world: np.ndarray,
    pano_width: int,
    pano_height: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    将单位方向向量映射到等距柱状全景图坐标。

    输入：
        dirs_world[..., 0] = x
        dirs_world[..., 1] = y
        dirs_world[..., 2] = z

    球面角定义：
        longitude = atan2(x, z)  in (-pi, pi]
        latitude  = asin(y)      in [-pi/2, pi/2]

    图像坐标：
        u = (longitude / (2*pi) + 0.5) * W
        v = (0.5 - latitude / pi) * H

    注意：
    - u 水平环绕
    - v 垂直夹紧
    """
    x = dirs_world[..., 0]
    y = dirs_world[..., 1]
    z = dirs_world[..., 2]

    # 防止浮点误差导致 asin 输入越界
    y = np.clip(y, -1.0, 1.0)

    longitude = np.arctan2(x, z)          # (-pi, pi]
    latitude = np.arcsin(y)               # [-pi/2, pi/2]

    u = (longitude / (2.0 * np.pi) + 0.5) * pano_width
    v = (0.5 - latitude / np.pi) * pano_height

    # 水平 wrap；垂直 clamp
    u = np.mod(u, pano_width).astype(np.float32)
    v = np.clip(v, 0.0, pano_height - 1.0).astype(np.float32)
    return u, v


# =========================
# 核心采样：手写双线性采样
# =========================

def bilinear_sample_bgr(image_bgr: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    对全景图做双线性采样。

    image_bgr: (H, W, 3), uint8
    u, v:      (H_out, W_out), float32

    返回：
        sampled: (H_out, W_out, 3), uint8

    处理规则：
    - 水平方向 u 采用环绕
    - 垂直方向 v 采用夹紧
    """
    h, w, _ = image_bgr.shape

    u0 = np.floor(u).astype(np.int32)
    v0 = np.floor(v).astype(np.int32)

    u1 = (u0 + 1) % w
    v1 = np.clip(v0 + 1, 0, h - 1)

    # u0 也做 wrap，防守式处理
    u0 = np.mod(u0, w)
    v0 = np.clip(v0, 0, h - 1)

    # 插值系数
    a = (u - u0).astype(np.float32)
    b = (v - v0).astype(np.float32)

    a = a[..., None]  # (H_out, W_out, 1)
    b = b[..., None]

    # 四邻域颜色，转 float32 方便插值
    c00 = image_bgr[v0, u0].astype(np.float32)
    c10 = image_bgr[v0, u1].astype(np.float32)
    c01 = image_bgr[v1, u0].astype(np.float32)
    c11 = image_bgr[v1, u1].astype(np.float32)

    # 双线性插值
    c0 = c00 * (1.0 - a) + c10 * a
    c1 = c01 * (1.0 - a) + c11 * a
    c = c0 * (1.0 - b) + c1 * b

    return np.clip(c, 0.0, 255.0).astype(np.uint8)


# =========================
# 渲染
# =========================

def get_base_rays(app: ViewerApp, viewport: Viewport) -> np.ndarray:
    key = (viewport.width, viewport.height, round(app.camera.fov_deg, 4))
    rays = app.base_rays_cache.get(key)
    if rays is None:
        rays = generate_camera_rays(viewport, app.camera.fov_deg)
        app.base_rays_cache[key] = rays
    return rays


def render_frame(app: ViewerApp, use_preview: bool) -> np.ndarray:
    """
    渲染当前相机视角的一帧。
    """
    t0 = time.perf_counter()
    render_viewport = app.preview_viewport if use_preview else app.viewport

    rays_cam = get_base_rays(app, render_viewport)
    rotation = build_rotation_matrix(
        yaw=app.camera.yaw,
        pitch=app.camera.pitch,
        roll=app.camera.roll,
    )

    dirs_world = rotate_rays(rays_cam, rotation)
    u, v = direction_to_equirect_uv(dirs_world, app.pano.width, app.pano.height)
    frame = cv2.remap(
        app.pano.data_bgr_wrap_x,
        u,
        v,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    if use_preview and (
        render_viewport.width != app.viewport.width
        or render_viewport.height != app.viewport.height
    ):
        frame = cv2.resize(
            frame,
            (app.viewport.width, app.viewport.height),
            interpolation=cv2.INTER_LINEAR,
        )

    t1 = time.perf_counter()
    app.last_render_time_ms = (t1 - t0) * 1000.0
    return frame


# =========================
# 交互
# =========================

def reset_camera(app: ViewerApp) -> None:
    app.camera.yaw = 0.0
    app.camera.pitch = 0.0
    app.camera.roll = 0.0
    app.camera.fov_deg = DEFAULT_FOV_DEG
    app.mark_rays_dirty()
    touch_interaction(app)


def change_fov(app: ViewerApp, delta_deg: float) -> None:
    new_fov = clamp(app.camera.fov_deg + delta_deg, MIN_FOV_DEG, MAX_FOV_DEG)
    if abs(new_fov - app.camera.fov_deg) > 1e-6:
        app.camera.fov_deg = new_fov
        app.mark_rays_dirty()
        touch_interaction(app)


def change_roll(app: ViewerApp, delta_deg: float) -> None:
    app.camera.roll += math.radians(delta_deg)
    touch_interaction(app)


def on_mouse(event, x, y, flags, userdata):
    app: ViewerApp = userdata

    if event == cv2.EVENT_LBUTTONDOWN:
        app.interaction.dragging = True
        app.interaction.last_mouse_x = x
        app.interaction.last_mouse_y = y
        return

    if event == cv2.EVENT_MOUSEMOVE and app.interaction.dragging:
        dx = x - app.interaction.last_mouse_x
        dy = y - app.interaction.last_mouse_y

        app.interaction.last_mouse_x = x
        app.interaction.last_mouse_y = y

        if dx == 0 and dy == 0:
            return

        s = app.interaction.mouse_sensitivity

        # 左右拖动 -> yaw
        # 上下拖动 -> pitch
        app.camera.yaw += dx * s
        app.camera.pitch += dy * s

        # 限制 pitch，避免正上/正下的极限问题
        pitch_limit = (math.pi * 0.5) - PITCH_EPS_RAD
        app.camera.pitch = clamp(app.camera.pitch, -pitch_limit, pitch_limit)

        touch_interaction(app)
        return

    if event == cv2.EVENT_LBUTTONUP:
        app.interaction.dragging = False
        return

    # 鼠标滚轮缩放（OpenCV 支持依赖具体后端）
    if hasattr(cv2, "EVENT_MOUSEWHEEL") and event == cv2.EVENT_MOUSEWHEEL:
        delta = 0
        if hasattr(cv2, "getMouseWheelDelta"):
            try:
                delta = cv2.getMouseWheelDelta(flags)
            except Exception:
                delta = 0
        else:
            # 有些后端没有 getMouseWheelDelta，退化处理
            delta = 120 if flags > 0 else -120

        if delta != 0:
            # 往前滚 -> 缩小 FOV -> 更“拉近”
            steps = 1 if delta > 0 else -1
            change_fov(app, -steps * DEFAULT_FOV_STEP_DEG)
        return


def handle_keyboard(app: ViewerApp, key: int) -> bool:
    """
    返回值：
        True  -> 继续运行
        False -> 退出
    """
    if key == -1:
        return True

    # OpenCV waitKeyEx 返回平台相关值，这里主要处理常见 ASCII 键
    low = key & 0xFF

    if low in (27, ord('q'), ord('Q')):  # ESC or Q
        return False

    if low in (ord('r'), ord('R')):
        reset_camera(app)
        return True

    if low in (ord('z'), ord('Z')):
        change_roll(app, -DEFAULT_ROLL_STEP_DEG)
        return True

    if low in (ord('x'), ord('X')):
        change_roll(app, DEFAULT_ROLL_STEP_DEG)
        return True

    # FOV 调整：兼容几组常见键
    if low in (ord('['), ord('-'), ord('_')):
        change_fov(app, DEFAULT_FOV_STEP_DEG)
        return True

    if low in (ord(']'), ord('='), ord('+')):
        change_fov(app, -DEFAULT_FOV_STEP_DEG)
        return True

    # 可选 WASD 微调视角
    step = math.radians(2.0)
    pitch_limit = (math.pi * 0.5) - PITCH_EPS_RAD

    if low in (ord('a'), ord('A')):
        app.camera.yaw -= step
        touch_interaction(app)
        return True

    if low in (ord('d'), ord('D')):
        app.camera.yaw += step
        touch_interaction(app)
        return True

    if low in (ord('w'), ord('W')):
        app.camera.pitch = clamp(app.camera.pitch - step, -pitch_limit, pitch_limit)
        touch_interaction(app)
        return True

    if low in (ord('s'), ord('S')):
        app.camera.pitch = clamp(app.camera.pitch + step, -pitch_limit, pitch_limit)
        touch_interaction(app)
        return True

    return True


# =========================
# 主程序
# =========================

def main() -> int:
    image_path = resolve_default_image_path()
    pano = load_panorama(str(image_path))
    viewport = Viewport(width=DEFAULT_VIEW_W, height=DEFAULT_VIEW_H)

    app = ViewerApp(pano, viewport)
    app.camera.fov_deg = clamp(float(DEFAULT_FOV_DEG), MIN_FOV_DEG, MAX_FOV_DEG)

    cv2.namedWindow(app.window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(app.window_name, viewport.width, viewport.height)
    cv2.setMouseCallback(app.window_name, on_mouse, app)

    running = True
    while running:
        preview_mode = use_preview_render(app)
        if app.current_frame is None or app.last_render_used_preview != preview_mode:
            app.frame_dirty = True

        # 仅在需要时重渲染，避免空转浪费 CPU
        if app.frame_dirty or app.current_frame is None:
            app.current_frame = render_frame(app, preview_mode)
            app.frame_dirty = False
            app.last_render_used_preview = preview_mode

        cv2.imshow(app.window_name, app.current_frame)

        # waitKeyEx(1) 允许较灵敏的交互
        key = cv2.waitKeyEx(1)
        running = handle_keyboard(app, key)

        # 如果用户手动关闭窗口，也退出
        visible = cv2.getWindowProperty(app.window_name, cv2.WND_PROP_VISIBLE)
        if visible < 1:
            running = False

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
