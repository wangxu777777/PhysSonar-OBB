# PhysSonar-OBB: Physics-Guided Sonar Object Detection

This repository contains the official implementation of the paper **"Physics-Guided Sonar Object Detection via Acoustic Shadow-Aware Attention and Frequency-Contrast Enhancement"**. We propose an oriented object detection framework tailored for sonar imaging, which addresses challenges such as low contrast, speckle noise, and the underutilization of acoustic shadow information.  

## 📊 Project Highlights

- **Physics-Driven Modules**: Introduces **FCJE** (Frequency-Contrast Joint Enhancement) for adaptive feature restoration and **ASAM** (Acoustic Shadow Aware Module) for geometric structural modeling.  
- **Oriented Detection**: Utilizes an oriented bounding box (OBB) regression strategy to accurately capture arbitrarily oriented and elongated underwater objects.  
- **State-of-the-Art Performance**: Achieves consistent state-of-the-art results across four public sonar datasets (UATD, SIMD, SCTD, and MDFLS).  
- **Real-Time Efficiency**: Maintains a high inference speed (98 FPS) while significantly enhancing feature discriminability.  

## 🛠️ Project Structure

Plaintext

```
.
├── configs/             # Configuration files for training and inference
├── models/
│   ├── modules/
│   │   ├── fcje.py      # Frequency-Contrast Joint Enhancement module
│   │   └── asam.py      # Acoustic Shadow Aware Module
│   └── yolo_obb.py      # Backbone and OBB detection head architecture
├── data/                # Data processing and dataset utility scripts
├── utils/               # Utilities for evaluation and training
├── train.py             # Entry point for model training
└── val.py               # Entry point for model inference and validation
```

## 🚀 Setup & Usage

### Environment Setup

Bash

```
git clone https://github.com/wangxu777777/PhysSonar-OBB
cd PhysSonar-OBB
pip install -r requirements.txt
```

### Training

We disable Mosaic augmentation to preserve the spatial continuity of acoustic shadows.  

Bash

```
python train.py --cfg configs/physsonar_obb.yaml --data data/sonar.yaml --epochs 600 --device 0
```

### Inference

Bash

```
python val.py --weights weights/best.pt --data data/sonar.yaml --task val
```

## 📈 Performance Summary

Our method demonstrates superior robustness across different acoustic modalities:  

| **Dataset** | **mAP50** | **Key Challenge Addressed**                   |
| ----------- | --------- | --------------------------------------------- |
| **UATD**    | 0.892     | Severe class imbalance and weak echo response |
| **SIMD**    | 0.801     | Strong speckle noise and low contrast         |
| **SCTD**    | 0.995     | Small-sample cross-modal benchmark            |
| **MDFLS**   | 0.886     | High-frequency reverberation and tiny debris  |

## 📝 Notes

- **Data Format**: This repository follows the OBB annotation format $(x, y, w, h, \theta)$.  
- **Physics Constraints**: The `Softplus` and `Clamp` operations in the FCJE module are critical for stabilizing the enhancement of sonar signals.  
- **Reproducibility**: Training was performed on Ubuntu 22.04 with PyTorch 2.1.0 and NVIDIA VGPU platforms.  

### Tips for your submission:

1. **Repository Link**: Ensure the URL matches your actual GitHub repository.
2. Consistency: This README reflects the technical contributions described in your manuscript.  
3. Visuals: If your GitHub allows, consider adding screenshots of your `Figure 3` qualitative results to this README to showcase the robustness of your model.  


hmad, Hema & China
</div>
