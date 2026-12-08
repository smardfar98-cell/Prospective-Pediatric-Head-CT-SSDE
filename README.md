# Automated Prospective Size-Specific Dosimetry in Pediatric Head CT

Official PyTorch implementation for the manuscript:
**"Automated Prospective Size-Specific Dosimetry in Pediatric Head CT Using Direct Deep Learning Regression on Lateral Localizer Radiographs"**

## Overview
This repository provides an automated, lightweight deep learning pipeline to predict volumetric mean water-equivalent diameter ($D_w$) and prospective size-specific dose estimates ($\text{SSDE}$) directly from 2D lateral CT localizer radiographs prior to helical acquisition, following **AAPM Task Group 220** and **AAPM Report 293** formalisms.

## Repository Structure
- `preprocess.py`: DICOM parsing, Otsu-based examination couch/cradle removal, voxel-level ground-truth $D_w$ calculation, and *Skull-Vertex Anchor* spatial alignment.
- `dataset.py`: PyTorch dataset loader, radiometric windowing (`[-1000, 2000]` HU), and data augmentation transforms.
- `model.py`: Modified single-channel ResNet-34 architecture for direct scalar $D_w$ regression.
- `train.py`: Training pipeline using L1 loss, Adam optimizer, and Cosine Annealing learning rate scheduling.
- `inference_and_gradcam.py`: AAPM Report 293 prospective $\text{SSDE}$ calculation, Grad-CAM visual interpretability module, and CPU inference latency benchmark.

## Expected Input Directory Format
```text
data/raw_dicom/
├── Patient_001/
│   ├── Series_01_Lateral_Scout/
│   └── Series_02_Axial_CT/
└── Patient_002/
    ├── Series_01_Lateral_Scout/
    └── Series_02_Axial_CT/
