# SRMA-Mamba: Liver Segmentation Model

Spatial Reverse Mamba Attention Network for Pathological Liver Segmentation in MRI Volumes

## Overview

This repository contains the SRMA-Mamba model for liver segmentation in MRI scans, along with analysis tools and evaluation scripts.

## Model Performance

- **Pixel Accuracy**: 99.09%
- **PSNR**: 29.64 dB
- **IoU**: 75%
- **SSIM**: 0.24

## Repository Structure

```
Model/
├── Chkpoints/              # Model checkpoints (not in git - too large)
├── SRMA-Mamba_results/     # Results folder (not in git - too large)
├── analyze_model.py        # Model analysis script
├── calculate_accuracy.py   # Accuracy calculation script
├── ACCURACY_REPORT.md      # Detailed accuracy report
├── MODEL_ANALYSIS_REPORT.md # Model analysis report
└── USER_INPUT_FORMAT.md    # Input format documentation
```

## Requirements

- Python 3.9+
- PyTorch (with CUDA support)
- MONAI
- NumPy, PIL, scipy

## Usage

See individual script documentation for usage instructions.

## Notes

- Model checkpoints and results are excluded from git (too large)
- See `.gitignore` for excluded files

