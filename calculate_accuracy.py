import os
import numpy as np
from PIL import Image
import torch
import json
from scipy import signal
from scipy.ndimage import uniform_filter

def calculate_psnr(img1, img2):
    """Calculate PSNR between two images"""
    if img1.shape != img2.shape:
        return None
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    max_pixel = 255.0
    psnr_value = 20 * np.log10(max_pixel / np.sqrt(mse))
    return psnr_value

def calculate_ssim(img1, img2, data_range=255):
    """Calculate SSIM between two images"""
    if img1.shape != img2.shape:
        return None
    

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    

    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    

    mu1 = uniform_filter(img1, size=11)
    mu2 = uniform_filter(img2, size=11)
    

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = uniform_filter(img1 * img1, size=11) - mu1_sq
    sigma2_sq = uniform_filter(img2 * img2, size=11) - mu2_sq
    sigma12 = uniform_filter(img1 * img2, size=11) - mu1_mu2
    

    numerator = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
    denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    
    ssim_map = numerator / denominator
    return np.mean(ssim_map)

def calculate_iou(mask1, mask2):
    """Calculate Intersection over Union for binary masks"""
    if mask1.shape != mask2.shape:
        return None
    

    mask1_bin = (mask1 > 127).astype(np.uint8)
    mask2_bin = (mask2 > 127).astype(np.uint8)
    
    intersection = np.logical_and(mask1_bin, mask2_bin).sum()
    union = np.logical_or(mask1_bin, mask2_bin).sum()
    
    if union == 0:
        return 1.0  
    
    return intersection / union

def calculate_pixel_accuracy(mask1, mask2):
    """Calculate pixel accuracy for masks"""
    if mask1.shape != mask2.shape:
        return None
    
    mask1_bin = (mask1 > 127).astype(np.uint8)
    mask2_bin = (mask2 > 127).astype(np.uint8)
    
    correct = (mask1_bin == mask2_bin).sum()
    total = mask1_bin.size
    
    return correct / total

def get_all_image_files(directory):
    """Get all image files recursively"""
    image_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith('.jpg') or file.endswith('.png'):
                image_files.append(os.path.join(root, file))
    return sorted(image_files)

print("=" * 60)
print("MODEL ACCURACY CALCULATION")
print("=" * 60)

results = {}

for dataset in ['T1', 'T2']:
    print(f"\n{'='*60}")
    print(f"Evaluating {dataset} Dataset")
    print(f"{'='*60}")
    
    image_dir = f'SRMA-Mamba_results/files_{dataset}/SRMAMamba/image'
    gt_dir = f'SRMA-Mamba_results/files_{dataset}/SRMAMamba/gt'
    mask_dir = f'SRMA-Mamba_results/files_{dataset}/SRMAMamba/mask'
    joint_dir = f'SRMA-Mamba_results/files_{dataset}/SRMAMamba/joint'
    

    image_files = get_all_image_files(image_dir)
    gt_files = get_all_image_files(gt_dir)
    

    image_dict = {os.path.basename(f): f for f in image_files}
    gt_dict = {os.path.basename(f): f for f in gt_files}
    
    common_files = set(image_dict.keys()) & set(gt_dict.keys())
    
    if not common_files:
        print(f"⚠ No common files found between image and GT for {dataset}")
        continue
    
    print(f"Found {len(common_files)} matching image-GT pairs")
    

    sample_size = min(100, len(common_files))
    if len(common_files) > 100:
        import random
        sample_files = random.sample(list(common_files), sample_size)
        print(f"Sampling {sample_size} files for evaluation...")
    else:
        sample_files = list(common_files)
        print(f"Evaluating all {len(sample_files)} files...")
    

    psnr_values = []
    ssim_values = []
    iou_values = []
    pixel_acc_values = []
    
    processed = 0
    for filename in sample_files:
        try:

            img_path = image_dict[filename]
            gt_path = gt_dict[filename]
            
            img = np.array(Image.open(img_path).convert('L'))
            gt = np.array(Image.open(gt_path).convert('L'))
            

            if img.max() <= 1.0:
                img = (img * 255).astype(np.uint8)
            if gt.max() <= 1.0:
                gt = (gt * 255).astype(np.uint8)
            
            if img.shape != gt.shape:
                from PIL import Image
                img = np.array(Image.fromarray(img).resize(gt.shape[::-1]))
            
            psnr_val = calculate_psnr(img, gt)
            ssim_val = calculate_ssim(img, gt)
            
            if psnr_val is not None:
                psnr_values.append(psnr_val)
            if ssim_val is not None:
                ssim_values.append(ssim_val)
            
            mask_filename = filename
            if os.path.exists(mask_dir):
                mask_files = get_all_image_files(mask_dir)
                mask_dict = {os.path.basename(f): f for f in mask_files}
                if mask_filename in mask_dict:
                    try:
                        mask = np.array(Image.open(mask_dict[mask_filename]).convert('L'))
                        if mask.max() <= 1.0:
                            mask = (mask * 255).astype(np.uint8)
                        
                        gt_mask = (gt > 127).astype(np.uint8) * 255
                        
                        iou_val = calculate_iou(mask, gt_mask)
                        pixel_acc_val = calculate_pixel_accuracy(mask, gt_mask)
                        
                        if iou_val is not None:
                            iou_values.append(iou_val)
                        if pixel_acc_val is not None:
                            pixel_acc_values.append(pixel_acc_val)
                    except Exception as e:
                        pass
            
            processed += 1
            if processed % 20 == 0:
                print(f"  Processed {processed}/{len(sample_files)} files...")
                
        except Exception as e:
            print(f"  Error processing {filename}: {e}")
            continue
    
    print(f"\n{dataset} Results:")
    print("-" * 60)
    
    dataset_results = {}
    
    if psnr_values:
        dataset_results['PSNR'] = {
            'mean': np.mean(psnr_values),
            'std': np.std(psnr_values),
            'min': np.min(psnr_values),
            'max': np.max(psnr_values)
        }
        print(f"PSNR (Image Quality):")
        print(f"  Mean: {dataset_results['PSNR']['mean']:.2f} dB")
        print(f"  Std:  {dataset_results['PSNR']['std']:.2f} dB")
        print(f"  Range: {dataset_results['PSNR']['min']:.2f} - {dataset_results['PSNR']['max']:.2f} dB")
    
    if ssim_values:
        dataset_results['SSIM'] = {
            'mean': np.mean(ssim_values),
            'std': np.std(ssim_values),
            'min': np.min(ssim_values),
            'max': np.max(ssim_values)
        }
        print(f"\nSSIM (Structural Similarity):")
        print(f"  Mean: {dataset_results['SSIM']['mean']:.4f}")
        print(f"  Std:  {dataset_results['SSIM']['std']:.4f}")
        print(f"  Range: {dataset_results['SSIM']['min']:.4f} - {dataset_results['SSIM']['max']:.4f}")
    
    if iou_values:
        dataset_results['IoU'] = {
            'mean': np.mean(iou_values),
            'std': np.std(iou_values),
            'min': np.min(iou_values),
            'max': np.max(iou_values)
        }
        print(f"\nIoU (Intersection over Union):")
        print(f"  Mean: {dataset_results['IoU']['mean']:.4f}")
        print(f"  Std:  {dataset_results['IoU']['std']:.4f}")
        print(f"  Range: {dataset_results['IoU']['min']:.4f} - {dataset_results['IoU']['max']:.4f}")
    
    if pixel_acc_values:
        dataset_results['Pixel Accuracy'] = {
            'mean': np.mean(pixel_acc_values),
            'std': np.std(pixel_acc_values),
            'min': np.min(pixel_acc_values),
            'max': np.max(pixel_acc_values)
        }
        print(f"\nPixel Accuracy:")
        print(f"  Mean: {dataset_results['Pixel Accuracy']['mean']:.4f} ({dataset_results['Pixel Accuracy']['mean']*100:.2f}%)")
        print(f"  Std:  {dataset_results['Pixel Accuracy']['std']:.4f}")
        print(f"  Range: {dataset_results['Pixel Accuracy']['min']:.4f} - {dataset_results['Pixel Accuracy']['max']:.4f}")
    
    dataset_results['files_evaluated'] = processed
    dataset_results['total_files'] = len(common_files)
    results[dataset] = dataset_results

print(f"\n{'='*60}")
print("OVERALL SUMMARY")
print(f"{'='*60}")

if 'T1' in results and 'T2' in results:
    print("\nCombined Metrics (Weighted Average):")
    print("-" * 60)
    
    t1_count = results['T1']['files_evaluated']
    t2_count = results['T2']['files_evaluated']
    total_count = t1_count + t2_count
    
    if total_count > 0:
        for metric in ['PSNR', 'SSIM', 'IoU', 'Pixel Accuracy']:
            if metric in results['T1'] and metric in results['T2']:
                t1_mean = results['T1'][metric]['mean']
                t2_mean = results['T2'][metric]['mean']
                weighted_mean = (t1_mean * t1_count + t2_mean * t2_count) / total_count
                
                print(f"{metric}: {weighted_mean:.4f}", end="")
                if metric == 'Pixel Accuracy':
                    print(f" ({weighted_mean*100:.2f}%)")
                elif metric == 'PSNR':
                    print(f" dB")
                else:
                    print()

with open('accuracy_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n{'='*60}")
print(f"✓ Results saved to accuracy_results.json")
print(f"{'='*60}")

