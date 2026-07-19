# IMHFNet 车辆检测界面 - Streamlit App
# 基于 Illumination-Aware Multimodal Hierarchical Fusion Network (TGRS 2026)

import sys
import os
from pathlib import Path

# 添加项目根目录到 Python 路径
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import streamlit as st
import cv2
import numpy as np
import torch
import time

# ---------- 会话状态初始化 ----------
if "model_loaded" not in st.session_state:
    st.session_state.model_loaded = False
if "model" not in st.session_state:
    st.session_state.model = None
if "stride" not in st.session_state:
    st.session_state.stride = 32
if "names" not in st.session_state:
    st.session_state.names = []
if "device" not in st.session_state:
    st.session_state.device = torch.device("cpu")


# ---------- 缓存模型加载（内部不使用 st.*） ----------
@st.cache_resource
def _load_model_cached(weights_path):
    """加载 IMHFNet 模型（纯函数，不调用 st.*）"""
    from models.common import DetectMultiBackend
    from utils.torch_utils import select_device

    device = select_device("0" if torch.cuda.is_available() else "cpu")

    if weights_path and os.path.isfile(weights_path):
        model = DetectMultiBackend(weights_path, device=device)
        stride = int(model.stride.max())
        names = model.names
        if device.type != "cpu":
            model.model.half()
        else:
            model.model.float()
        return model, stride, names, device, True
    else:
        return None, 32, [], device, False


# ---------- 预处理 ----------
def preprocess_image(img_rgb, img_ir, imgsz=640, stride=32):
    from utils.augmentations import letterbox

    im0_rgb = img_rgb.copy()
    im0_ir = img_ir.copy()

    # Letterbox resize
    img_rgb_resized, ratio, (dw, dh) = letterbox(img_rgb, imgsz, stride=stride, auto=True, scaleup=False)
    img_ir_resized, _, _ = letterbox(img_ir, imgsz, stride=stride, auto=True, scaleup=False)

    # BGR -> RGB, HWC -> CHW
    img_rgb_resized = img_rgb_resized[:, :, ::-1].transpose(2, 0, 1)
    img_rgb_resized = np.ascontiguousarray(img_rgb_resized)

    img_ir_resized = img_ir_resized[:, :, ::-1].transpose(2, 0, 1)
    img_ir_resized = np.ascontiguousarray(img_ir_resized)

    im_rgb_tensor = torch.from_numpy(img_rgb_resized).float() / 255.0
    im_ir_tensor = torch.from_numpy(img_ir_resized).float() / 255.0

    if len(im_rgb_tensor.shape) == 3:
        im_rgb_tensor = im_rgb_tensor[None]
        im_ir_tensor = im_ir_tensor[None]

    return im_rgb_tensor, im_ir_tensor, im0_rgb, im0_ir, ratio, (dw, dh)


# ---------- 推理 ----------
def run_inference(model, im_rgb, im_ir, device, conf_thres=0.25, iou_thres=0.45):
    from utils.general import non_max_suppression_obb
    from utils.rboxs_utils import rbox2poly

    im_rgb = im_rgb.to(device)
    im_ir = im_ir.to(device)

    if device.type != "cpu":
        im_rgb = im_rgb.half() if hasattr(model.model, "half") else im_rgb.float()
        im_ir = im_ir.half() if hasattr(model.model, "half") else im_ir.float()

    with torch.no_grad():
        pred = model(im_ir, im_rgb, augment=False, visualize=False)

    pred = non_max_suppression_obb(pred, conf_thres, iou_thres, max_det=1000)
    return pred


# ---------- 多边形转轴对齐框 ----------
def poly_to_axis_aligned_bbox(poly):
    xs = poly[0::2]
    ys = poly[1::2]
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


# ---------- 画检测结果 ----------
def draw_detections(im0, det, names, imgsz, conf_thres=0.25):
    from utils.rboxs_utils import rbox2poly

    im_draw = im0.copy()
    count = 0
    details = []
    h, w = im0.shape[:2]
    scale_x = w / imgsz
    scale_y = h / imgsz

    if det is not None and len(det):
        pred_poly = rbox2poly(det[:, :5])

        for i in range(len(pred_poly)):
            poly = pred_poly[i].cpu().numpy().copy()
            poly[0::2] *= w / max(poly[0::2].max(), 1)
            poly[1::2] *= h / max(poly[1::2].max(), 1)

            # 更可靠的缩放: 使用 scale_coords 方式
            poly[0::2] *= scale_x
            poly[1::2] *= scale_y

            conf = det[i, 5].item()
            cls_id = int(det[i, 6].item())

            if conf < conf_thres:
                continue

            cls_name = names[cls_id] if cls_id < len(names) else f"class_{cls_id}"
            x1, y1, x2, y2 = poly_to_axis_aligned_bbox(poly)

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w - 1, x2)
            y2 = min(h - 1, y2)

            if (x2 - x1) < 5 or (y2 - y1) < 5:
                continue

            color = (0, 255, 0)
            cv2.rectangle(im_draw, (x1, y1), (x2, y2), color, 2)

            label = f"{cls_name} {conf:.2f}"
            (label_w, label_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(im_draw, (x1, y1 - label_h - baseline - 2), (x1 + label_w, y1), color, -1)
            cv2.putText(im_draw, label, (x1, y1 - baseline - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

            count += 1
            details.append({"class": cls_name, "confidence": f"{conf:.2f}", "bbox": (x1, y1, x2, y2)})

    return im_draw, count, details


# ========== Streamlit 页面 ==========
st.set_page_config(page_title="IMHFNet 车辆检测", page_icon="🚗", layout="wide")

st.title("🚗 IMHFNet 车辆检测系统")
st.markdown("RGB-红外双模态车辆检测 · TGRS 2026")

# ========== 侧边栏 ==========
with st.sidebar:
    st.header("⚙️ 配置")
    weights_path = st.text_input(
        "模型权重路径",
        value="",
        placeholder="例如: runs/train/exp/weights/best.pt",
        help="训练好的 .pt 文件路径。留空可先体验界面框架。",
    )

    conf_thres = st.slider("置信度阈值", 0.05, 0.95, 0.25, 0.05)
    iou_thres = st.slider("IOU 阈值", 0.1, 0.9, 0.45, 0.05)
    imgsz = st.selectbox("输入图像尺寸", [416, 512, 640], index=2)

    if st.button("📥 加载模型", type="primary", use_container_width=True):
        with st.spinner("正在加载模型..."):
            model, stride, names, device, ok = _load_model_cached(weights_path if weights_path else None)
            st.session_state.model = model
            st.session_state.stride = stride
            st.session_state.names = names
            st.session_state.device = device
            st.session_state.model_loaded = ok

    if st.session_state.model_loaded:
        st.success(f"✅ 模型已加载: {os.path.basename(weights_path) if weights_path else 'unknown'}")
    else:
        st.info("💡 未加载模型，请填入权重路径后点击「加载模型」")

    st.caption("需要先训练得到 weights/best.pt")

# ========== 主界面: 上传图片 ==========
col1, col2 = st.columns(2)

with col1:
    st.subheader("📷 RGB 图像")
    rgb_file = st.file_uploader("上传 RGB 图像", type=["jpg", "jpeg", "png"], key="rgb")
    if rgb_file:
        rgb_bytes = np.frombuffer(rgb_file.getvalue(), np.uint8)
        st.session_state.rgb_img = cv2.imdecode(rgb_bytes, cv2.IMREAD_COLOR)
        st.image(cv2.cvtColor(st.session_state.rgb_img, cv2.COLOR_BGR2RGB), use_container_width=True)

with col2:
    st.subheader("🌙 IR 图像")
    ir_file = st.file_uploader("上传 IR 图像（与 RGB 配对）", type=["jpg", "jpeg", "png"], key="ir")
    if ir_file:
        ir_bytes = np.frombuffer(ir_file.getvalue(), np.uint8)
        st.session_state.ir_img = cv2.imdecode(ir_bytes, cv2.IMREAD_COLOR)
        st.image(cv2.cvtColor(st.session_state.ir_img, cv2.COLOR_BGR2RGB), use_container_width=True)

# ========== 检测 ==========
st.divider()

has_images = ("rgb_img" in st.session_state) and ("ir_img" in st.session_state)
has_model = st.session_state.model_loaded

if has_images:
    if st.button("🔍 开始检测", type="primary", use_container_width=True, disabled=not has_model):
        model = st.session_state.model
        device = st.session_state.device
        stride = st.session_state.stride
        names = st.session_state.names

        with st.spinner("🔄 推理中..."):
            im_rgb_t, im_ir_t, im0_rgb, im0_ir, ratio, pad = preprocess_image(
                st.session_state.rgb_img, st.session_state.ir_img, imgsz=imgsz, stride=stride
            )

            t0 = time.time()
            pred = run_inference(model, im_rgb_t, im_ir_t, device, conf_thres, iou_thres)
            t_cost = time.time() - t0

            rgb_result, rgb_cnt, rgb_details = draw_detections(im0_rgb, pred[0], names, imgsz, conf_thres)
            ir_result, ir_cnt, ir_details = draw_detections(im0_ir, pred[0], names, imgsz, conf_thres)

        st.success(f"✅ 完成！耗时 {t_cost:.2f}s，RGB 检测 {rgb_cnt} 个，IR 检测 {ir_cnt} 个")

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader(f"📷 RGB ({rgb_cnt})")
            st.image(cv2.cvtColor(rgb_result, cv2.COLOR_BGR2RGB), use_container_width=True)
        with col_b:
            st.subheader(f"🌙 IR ({ir_cnt})")
            st.image(cv2.cvtColor(ir_result, cv2.COLOR_BGR2RGB), use_container_width=True)

        if rgb_details:
            st.subheader("📋 详情")
            st.table([{"#": i + 1, "类别": d["class"], "置信度": d["confidence"],
                       "位置": f"({d['bbox'][0]},{d['bbox'][1]})→({d['bbox'][2]},{d['bbox'][3]})"}
                      for i, d in enumerate(rgb_details)])

    if not has_model:
        st.info("👆 请先在侧边栏加载模型后再检测")
else:
    st.info("👆 请在两侧上传配对的 RGB 和 IR 图片")

# ========== 底部说明 ==========
with st.expander("ℹ️ 系统说明"):
    st.markdown("""
    **IMHFNet** — Illumination-Aware Multimodal Hierarchical Fusion Network (TGRS 2026)

    1. 同时输入 RGB + IR 图像 → 模型自动判断光照
    2. 白天以 RGB 为主，夜间以 IR 为主，恶劣光照自适应融合
    3. 在融合特征图上检测车辆 → 绘制轴对齐矩形框

    **前提**: 需要已训练好的 `best.pt` 权重文件
    **数据集**: DroneVehicle、RGBT-Tiny 等 RGB-IR 配对数据集
    """)

st.caption("基于 IMHFNet (TGRS 2026) · DroneShip 项目")
