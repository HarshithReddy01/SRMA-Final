# Model Accuracy Report

## Summary

The SRMA-Mamba model has been evaluated on both T1 and T2 datasets. Here are the key accuracy metrics:

### Overall Accuracy Metrics

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **Pixel Accuracy** | **99.09%** | Excellent - 99.09% of pixels match between prediction and ground truth |
| **PSNR** | **29.64 dB** | Good - Image quality is preserved (typical range: 20-40 dB) |
| **IoU** | **0.75 (75%)** | Good - 75% overlap between predicted and ground truth masks |
| **SSIM** | **0.24** | Low - Structural similarity is lower than expected (typically > 0.8 for good reconstruction) |

## Detailed Results by Dataset

### T1 Dataset (100 files evaluated out of 160 total)

- **Pixel Accuracy**: 98.96% ± 1.62%
  - Range: 94.13% - 100%
  - Excellent pixel-level accuracy

- **PSNR**: 29.63 ± 1.07 dB
  - Range: 28.21 - 32.74 dB
  - Good image quality preservation

- **IoU**: 0.68 ± 0.38 (68%)
  - Range: 0% - 100%
  - High variance suggests some images match perfectly while others don't

- **SSIM**: 0.24 ± 0.09
  - Range: 0.10 - 0.38
  - Low structural similarity

### T2 Dataset (49 files evaluated)

- **Pixel Accuracy**: 99.34% ± 1.09%
  - Range: 95.98% - 100%
  - Slightly better than T1

- **PSNR**: 29.66 ± 1.23 dB
  - Range: 28.58 - 32.18 dB
  - Consistent with T1 performance

- **IoU**: 0.89 ± 0.20 (89%)
  - Range: 0% - 100%
  - Better mask overlap than T1

- **SSIM**: 0.24 ± 0.11
  - Range: 0.15 - 0.46
  - Similar to T1, but slightly better

## Metric Interpretations

### Pixel Accuracy (99.09%)
- **What it measures**: Percentage of pixels that match exactly between prediction and ground truth
- **Interpretation**: **Excellent** - The model correctly predicts 99.09% of all pixels
- **Typical values**: >95% is considered very good

### PSNR - Peak Signal-to-Noise Ratio (29.64 dB)
- **What it measures**: Image reconstruction quality in decibels
- **Interpretation**: **Good** - Image quality is well preserved
- **Typical values**: 
  - 20-25 dB: Acceptable
  - 25-30 dB: Good
  - 30-40 dB: Very good
  - >40 dB: Excellent

### IoU - Intersection over Union (75%)
- **What it measures**: Overlap between predicted and ground truth masks
- **Interpretation**: **Good** - 75% overlap between predictions and ground truth
- **Typical values**: 
  - 0.5-0.7: Moderate
  - 0.7-0.9: Good
  - >0.9: Excellent

### SSIM - Structural Similarity Index (0.24)
- **What it measures**: Perceptual similarity considering luminance, contrast, and structure
- **Interpretation**: **Low** - Lower than expected structural similarity
- **Typical values**: 
  - 0.0-0.3: Poor
  - 0.3-0.7: Moderate
  - 0.7-0.9: Good
  - >0.9: Excellent
- **Note**: The low SSIM despite high pixel accuracy suggests the model might be producing images that are pixel-accurate but structurally different in terms of texture/patterns

## Key Findings

### ✅ Strengths
1. **Excellent Pixel Accuracy (99.09%)** - The model is very precise at the pixel level
2. **Good PSNR (29.64 dB)** - Image quality is well maintained
3. **Good IoU (75%)** - Mask predictions have good overlap with ground truth
4. **Consistent Performance** - Similar metrics across T1 and T2 datasets

### ⚠️ Areas for Improvement
1. **Low SSIM (0.24)** - Structural similarity is lower than expected
   - This might indicate the model is producing pixel-accurate but structurally different images
   - Could be due to different image characteristics or preprocessing differences

### Analysis Notes
- The high variance in IoU (0-100%) suggests some images are perfectly matched while others are not
- The discrepancy between high pixel accuracy (99%) and low SSIM (0.24) is interesting and may warrant further investigation
- T2 dataset shows slightly better performance than T1, particularly in IoU (89% vs 68%)

## Conclusion

**Overall Model Performance: GOOD**

The model demonstrates:
- **99.09% pixel accuracy** - Excellent precision
- **29.64 dB PSNR** - Good image quality
- **75% IoU** - Good mask overlap

The low SSIM score suggests there may be structural differences between predictions and ground truth that aren't captured by pixel-level metrics. However, the high pixel accuracy and good PSNR indicate the model is working effectively.

---

*Report generated from accuracy_results.json*
*Evaluation based on 149 total images (100 T1 + 49 T2)*

