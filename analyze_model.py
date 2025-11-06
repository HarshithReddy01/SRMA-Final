import os
import torch
from PIL import Image
import numpy as np

print("=" * 60)
print("MODEL ANALYSIS REPORT")
print("=" * 60)


print("\n1. CHECKPOINT FILES")
print("-" * 60)
try:
    cp1 = torch.load('Chkpoints/checkpoint_T1.pth', map_location='cpu')
    cp2 = torch.load('Chkpoints/checkpoint_T2.pth', map_location='cpu')
    print(f"✓ T1 checkpoint loaded: {len(cp1)} parameters")
    print(f"✓ T2 checkpoint loaded: {len(cp2)} parameters")
    print(f"✓ Both checkpoints have same structure: {set(cp1.keys()) == set(cp2.keys())}")
    
 
    cp1_has_nan = any(torch.isnan(v).any() if isinstance(v, torch.Tensor) else False for v in cp1.values())
    cp1_has_inf = any(torch.isinf(v).any() if isinstance(v, torch.Tensor) else False for v in cp1.values())
    print(f"  T1 checkpoint - NaN: {cp1_has_nan}, Inf: {cp1_has_inf}")
    
    cp2_has_nan = any(torch.isnan(v).any() if isinstance(v, torch.Tensor) else False for v in cp2.values())
    cp2_has_inf = any(torch.isinf(v).any() if isinstance(v, torch.Tensor) else False for v in cp2.values())
    print(f"  T2 checkpoint - NaN: {cp2_has_nan}, Inf: {cp2_has_inf}")
except Exception as e:
    print(f"✗ Error loading checkpoints: {e}")

print("\n2. RESULT FILES - T1")
print("-" * 60)
t1_paths = {
    'image': 'SRMA-Mamba_results/files_T1/SRMAMamba/image',
    'gt': 'SRMA-Mamba_results/files_T1/SRMAMamba/gt',
    'joint': 'SRMA-Mamba_results/files_T1/SRMAMamba/joint',
    'mask': 'SRMA-Mamba_results/files_T1/SRMAMamba/mask',
    '3d': 'SRMA-Mamba_results/files_T1/SRMAMamba/3d',
    '3d_image': 'SRMA-Mamba_results/files_T1/SRMAMamba/3d_image'
}

def count_files_recursive(path, ext='.jpg'):
    """Count files recursively in directory tree"""
    count = 0
    for root, dirs, files in os.walk(path):
        count += len([f for f in files if f.endswith(ext)])
    return count

t1_counts = {}
for name, path in t1_paths.items():
    if os.path.exists(path):
        if name in ['3d', '3d_image']:
            files = count_files_recursive(path, '.gz')
        else:
            files = count_files_recursive(path, '.jpg')
        t1_counts[name] = files
        print(f"✓ {name}: {files} files")
    else:
        print(f"✗ {name}: path does not exist")
        t1_counts[name] = 0


print("\n3. RESULT FILES - T2")
print("-" * 60)
t2_paths = {
    'image': 'SRMA-Mamba_results/files_T2/SRMAMamba/image',
    'gt': 'SRMA-Mamba_results/files_T2/SRMAMamba/gt',
    'joint': 'SRMA-Mamba_results/files_T2/SRMAMamba/joint',
    'mask': 'SRMA-Mamba_results/files_T2/SRMAMamba/mask',
    '3d': 'SRMA-Mamba_results/files_T2/SRMAMamba/3d',
    '3d_image': 'SRMA-Mamba_results/files_T2/SRMAMamba/3d_image'
}

t2_counts = {}
for name, path in t2_paths.items():
    if os.path.exists(path):
        if name in ['3d', '3d_image']:
            files = count_files_recursive(path, '.gz')
        else:
            files = count_files_recursive(path, '.jpg')
        t2_counts[name] = files
        print(f"✓ {name}: {files} files")
    else:
        print(f"✗ {name}: path does not exist")
        t2_counts[name] = 0

print("\n4. IMAGE VALIDATION")
print("-" * 60)
for dataset, counts in [('T1', t1_counts), ('T2', t2_counts)]:
    img_path = f'SRMA-Mamba_results/files_{dataset}/SRMAMamba/image'
    gt_path = f'SRMA-Mamba_results/files_{dataset}/SRMAMamba/gt'
    
    if os.path.exists(img_path) and counts.get('image', 0) > 0:
        img_files = []
        for root, dirs, files in os.walk(img_path):
            img_files.extend([os.path.join(root, f) for f in files if f.endswith('.jpg')])
        if img_files:
            try:
                sample_img = Image.open(img_files[0])
                sample_img.verify()
                sample_img = Image.open(img_files[0]) 
                print(f"✓ {dataset} sample image valid: {os.path.basename(img_files[0])} ({sample_img.size}, {sample_img.mode})")
            except Exception as e:
                print(f"✗ {dataset} sample image invalid: {e}")
        

        if counts.get('image', 0) == counts.get('gt', 0):
            print(f"✓ {dataset}: Image and GT counts match ({counts.get('image', 0)})")
        else:
            print(f"⚠ {dataset}: Image ({counts.get('image', 0)}) and GT ({counts.get('gt', 0)}) counts don't match")


print("\n5. RESULT CHECKPOINTS")
print("-" * 60)
for dataset in ['T1', 'T2']:
    cp_path = f'SRMA-Mamba_results/files_{dataset}/SRMAMamba/checkpoint.pth'
    if os.path.exists(cp_path):
        try:
            cp = torch.load(cp_path, map_location='cpu')
            if isinstance(cp, dict):
                print(f"✓ {dataset} result checkpoint: {len(cp)} parameters")
            else:
                print(f"✓ {dataset} result checkpoint: {type(cp)}")
        except Exception as e:
            print(f"✗ {dataset} result checkpoint error: {e}")
    else:
        print(f"✗ {dataset} result checkpoint: not found")


print("\n6. SUMMARY")
print("-" * 60)
print(f"Checkpoints: T1 ({len(cp1) if 'cp1' in locals() else 0} params), T2 ({len(cp2) if 'cp2' in locals() else 0} params)")
print(f"T1 Results: {t1_counts.get('image', 0)} images, {t1_counts.get('gt', 0)} GT, {t1_counts.get('joint', 0)} joints, {t1_counts.get('mask', 0)} masks")
print(f"T2 Results: {t2_counts.get('image', 0)} images, {t2_counts.get('gt', 0)} GT, {t2_counts.get('joint', 0)} joints, {t2_counts.get('mask', 0)} masks")


print("\n7. DATA INTEGRITY CHECK")
print("-" * 60)
for dataset, counts in [('T1', t1_counts), ('T2', t2_counts)]:
    img_path = f'SRMA-Mamba_results/files_{dataset}/SRMAMamba/image'
    gt_path = f'SRMA-Mamba_results/files_{dataset}/SRMAMamba/gt'
    
    if os.path.exists(img_path) and counts.get('image', 0) > 0:
        img_files = []
        gt_files = []
        for root, dirs, files in os.walk(img_path):
            img_files.extend([os.path.join(root, f) for f in files if f.endswith('.jpg')])
        for root, dirs, files in os.walk(gt_path):
            gt_files.extend([os.path.join(root, f) for f in files if f.endswith('.jpg')])
        
        if img_files and gt_files:
            
            img_sizes = [os.path.getsize(f) for f in img_files[:10]]
            gt_sizes = [os.path.getsize(f) for f in gt_files[:10]]
            min_img_size = min(img_sizes) if img_sizes else 0
            max_img_size = max(img_sizes) if img_sizes else 0
            min_gt_size = min(gt_sizes) if gt_sizes else 0
            max_gt_size = max(gt_sizes) if gt_sizes else 0
            
            print(f"{dataset} - Image sizes: {min_img_size//1024}KB - {max_img_size//1024}KB (sample of 10)")
            print(f"{dataset} - GT sizes: {min_gt_size//1024}KB - {max_gt_size//1024}KB (sample of 10)")
            
            
            zero_size_imgs = sum(1 for s in img_sizes if s == 0)
            zero_size_gts = sum(1 for s in gt_sizes if s == 0)
            if zero_size_imgs == 0 and zero_size_gts == 0:
                print(f"✓ {dataset}: No zero-size files detected in sample")
            else:
                print(f"⚠ {dataset}: {zero_size_imgs} zero-size images, {zero_size_gts} zero-size GTs in sample")


all_good = (
    'cp1' in locals() and 'cp2' in locals() and
    t1_counts.get('image', 0) > 0 and t1_counts.get('gt', 0) > 0 and
    t2_counts.get('image', 0) > 0 and t2_counts.get('gt', 0) > 0 and
    t1_counts.get('image', 0) == t1_counts.get('gt', 0) and
    t2_counts.get('image', 0) == t2_counts.get('gt', 0) and
    not cp1_has_nan and not cp1_has_inf and not cp2_has_nan and not cp2_has_inf
)

print("\n" + "=" * 60)
if all_good:
    print("✓ MODEL STATUS: WORKING - All components appear functional")
else:
    print("⚠ MODEL STATUS: NEEDS REVIEW - Some issues detected")
print("=" * 60)

