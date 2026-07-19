# Reimplementation of IMHFNet: Illumination-Aware Multimodal Hierarchical Fusion Network for RGB-Infrared Object Detection

**Paper source**: Lu T, Lu J, Fu W, et al. Illumination-Aware Multimodal Hierarchical Fusion Network for RGB-Infrared Object Detection[J]. IEEE Transactions on Geoscience and Remote Sensing, 2025, 63: 5010014.

---

## Overview
This repository presents a PyTorch reimplementation of the IMHFNet framework proposed by Lu et al. The original work introduces an illumination-aware dual-stream architecture (IAM, ISFF, IDFF) to adaptively fuse RGB and thermal infrared features for robust object detection under varying lighting conditions.

We migrate the original implementation from the **DroneShip** dataset (maritime vessels) to the **DroneVehicle** dataset (urban vehicles) and conduct full-cycle training and evaluation.

---

## Key Differences from the Original Paper

| Aspect | Original Paper | This Reimplementation |
| :--- | :--- | :--- |
| **Target Dataset** | DroneShip (9 ship categories) | DroneVehicle (5 vehicle categories: car, SUV, truck, bus, van) |
| **Hardware** | NVIDIA RTX 3090 (24GB) | RTX 4070 (Laptop) + RTX 2070 (Desktop) |
| **Training Batch Size** | 16 | 8 (limited by GPU memory) |
| **Input Resolution** | 640 × 640 | 512 × 512 |
| **Optimizer** | Adam | SGD (momentum=0.843) |
| **Data Preprocessing** | Full raw images | Cropped white borders (to reduce background noise and stabilize convergence) |
| **Engineering Adaptation** | N/A | Fixed hard-coded server paths, implemented pure Python NMS fallback for Windows compatibility, and updated deprecated `np.int` API calls. |

> **Note**: The border cropping pre-processing effectively reduces the large invalid blank areas in DroneVehicle samples, which alleviates training oscillation. However, it inevitably discards some small targets near the image periphery, partially impacting the fine-grained localization performance.

---

## Performance Comparison

We evaluated the reimplemented model on the DroneVehicle validation set. The comparison of mean Average Precision (mAP@0.5) is as follows:

| Method | mAP@0.5 | mAP@0.5:0.95 | Remarks                                                            |
| :--- | :--- | :--- |:-------------------------------------------------------------------|
| **IMHFNet (Original Paper)** | **78.1%** | — | Reported results on full-resolution DroneVehicle (batch=16, Adam). |
| **IMHFNet (Ours)** | **69.75%** | **25.00%** | Trained with constrained resources (batch=16, 512×512, SGD).       |

**Analysis of the Performance Gap:**

The observed mAP degradation (approximately 8.35 percentage points) is primarily attributed to the following factors:
1. **Reduced Model Capacity**: The halved batch size and smaller input resolution limit the effectiveness of batch normalization statistics and reduce the spatial granularity of feature maps, particularly detrimental to small vehicle detection.
2. **Optimizer Divergence**: The use of SGD with cosine annealing, as opposed to the original Adam optimizer, yields a different convergence trajectory under the same number of training epochs.
3. **Preprocessing Trade-offs**: While cropping white borders eliminates noisy backgrounds and stabilizes loss curves, it also removes contextual edge information and small-scale objects, which are critical for the final mAP.

**Validation of Core Mechanism**:
Despite the hardware-induced performance gap, 
our systematic ablation studies confirm that the incorporation of **IAM**, **ISFF**, and **IDFF** modules yields consistent and progressive improvements over the baseline dual-stream architecture (see Table 4-3 in the accompanying report). 
This successfully verifies the core effectiveness of the illumination-aware hierarchical fusion strategy proposed in the original paper.

---

## Custom Interactive Visualization System

In addition to the model reimplementation, we **independently design and develop** an interactive dual-modal vehicle detection system, which is not part of the original paper. This system provides an intuitive interface for model inference and result visualization, significantly lowering the usage barrier for researchers and practitioners.

![GUI Interface](visualization interface.png)

### System Architecture

The system adopts a **client-server architecture** with a Streamlit-powered frontend and a PyTorch-based inference backend. The workflow consists of four stages:

1. **Model Loading**: Users specify the trained weight path (`.pt` file) via the sidebar. The system loads the model onto the available device (GPU优先) and caches it for subsequent inference.

2. **Dual-Modal Input**: A side-by-side layout enables simultaneous upload of paired RGB and infrared images. Both images are decoded and previewed in real time.

3. **Parameter Tuning**: Three adjustable parameters are provided——**confidence threshold** (0.05–0.95), **IoU threshold** for NMS (0.10–0.90), and **input image size** (416/512/640)——allowing users to adapt detection sensitivity to specific scenarios.

4. **Inference & Visualization**: Upon clicking the detection button, the model performs forward propagation on both modalities. Detected vehicles are overlaid with bounding boxes, class labels, and confidence scores. The interface also reports **inference latency** and **total vehicle count**, with detailed results displayed in a structured table.

### Key Features

| Feature | Description |
| :--- | :--- |
| **Dual-Modal Synchronous Inference** | Processes paired RGB-IR inputs with synchronized preprocessing and unified prediction output. |
| **Real-Time Parameter Adjustment** | Thresholds and input size can be modified without restarting the system. |
| **Complete Result Logging** | Displays per-image inference time, total vehicle count, and detailed bounding box information. |
| **Session State Caching** | Loaded models are cached via `st.session_state` to avoid redundant loading across interactions. |

### Technical Stack

| Component | Technology             |
| :--- |:-----------------------|
| Frontend Framework | Streamlit 1.51.0       |
| Inference Engine | PyTorch 2.12.1+cu130   |
| Image Processing | OpenCV, PIL            |
| Data Handling | NumPy, Pandas          |

### Performance

Single inference on an RTX 2070 (8GB) with 512×512 input completes within **0.8–1.0 seconds**, which is sufficient for interactive demonstration purposes.

> **Note**: This visualization system is a **custom development** specifically designed for this reimplementation project. It is not part of the original IMHFNet codebase and aims to provide a user-friendly interface for qualitative analysis under various lighting conditions.


