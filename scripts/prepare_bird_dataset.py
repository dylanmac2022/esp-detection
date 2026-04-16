"""
Download and prepare COCO bird detection dataset in YOLO format.

Extracts all images containing birds (COCO category ID 15) from COCO 2017,
converts annotations to YOLO format, and organizes into:
    datasets/coco_bird/images/{train,val}/
    datasets/coco_bird/labels/{train,val}/

Also copies sample images into deploy/bird_calib/ for quantization calibration.

Usage:
    pip install pycocotools requests
    python scripts/prepare_bird_dataset.py
"""

import os
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATASET_DIR = PROJECT_ROOT / "datasets" / "coco_bird"
CALIB_DIR = PROJECT_ROOT / "deploy" / "bird_calib"

COCO_BIRD_CATEGORY_ID = 15  # COCO category "bird"

COCO_ANNOTATIONS = {
    "train": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
    "images_train": "http://images.cocodataset.org/zips/train2017.zip",
    "images_val": "http://images.cocodataset.org/zips/val2017.zip",
}

def download_file(url, dest):
    """Download a file with progress."""
    if dest.exists():
        print(f"  Already exists: {dest.name}")
        return
    print(f"  Downloading {url} ...")
    urllib.request.urlretrieve(url, str(dest))
    print(f"  Saved to {dest}")

def extract_zip(zip_path, extract_to):
    """Extract zip if not already extracted."""
    print(f"  Extracting {zip_path.name} ...")
    with zipfile.ZipFile(str(zip_path), 'r') as zf:
        zf.extractall(str(extract_to))

def convert_coco_to_yolo(coco_json_path, images_src_dir, images_dst_dir, labels_dst_dir, max_images=None):
    """
    Convert COCO annotations to YOLO format for bird class only.
    Returns the number of images processed.
    """
    images_dst_dir.mkdir(parents=True, exist_ok=True)
    labels_dst_dir.mkdir(parents=True, exist_ok=True)

    with open(coco_json_path, 'r') as f:
        coco = json.load(f)

    # Build image ID -> image info map
    id_to_img = {img['id']: img for img in coco['images']}

    # Collect bird annotations grouped by image
    bird_anns = {}
    for ann in coco['annotations']:
        if ann['category_id'] == COCO_BIRD_CATEGORY_ID and not ann.get('iscrowd', 0):
            img_id = ann['image_id']
            if img_id not in bird_anns:
                bird_anns[img_id] = []
            bird_anns[img_id].append(ann)

    print(f"  Found {len(bird_anns)} images with bird annotations")

    count = 0
    for img_id, anns in bird_anns.items():
        if max_images and count >= max_images:
            break

        img_info = id_to_img[img_id]
        img_w = img_info['width']
        img_h = img_info['height']
        filename = img_info['file_name']

        src_path = images_src_dir / filename
        if not src_path.exists():
            continue

        # Copy image
        dst_img = images_dst_dir / filename
        if not dst_img.exists():
            shutil.copy2(str(src_path), str(dst_img))

        # Write YOLO label
        label_name = Path(filename).stem + '.txt'
        label_path = labels_dst_dir / label_name
        with open(label_path, 'w') as lf:
            for ann in anns:
                x, y, w, h = ann['bbox']  # COCO format: x,y,w,h (top-left)
                # Convert to YOLO format: cx, cy, w, h (normalized)
                cx = (x + w / 2) / img_w
                cy = (y + h / 2) / img_h
                nw = w / img_w
                nh = h / img_h
                # Clamp to [0, 1]
                cx = max(0, min(1, cx))
                cy = max(0, min(1, cy))
                nw = max(0, min(1, nw))
                nh = max(0, min(1, nh))
                lf.write(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

        count += 1

    print(f"  Processed {count} bird images")
    return count

def main():
    tmp_dir = PROJECT_ROOT / "tmp_coco"
    tmp_dir.mkdir(exist_ok=True)

    # Step 1: Download COCO annotations
    print("Step 1: Downloading COCO 2017 annotations...")
    ann_zip = tmp_dir / "annotations_trainval2017.zip"
    download_file(COCO_ANNOTATIONS["train"], ann_zip)

    ann_dir = tmp_dir / "annotations"
    if not ann_dir.exists():
        extract_zip(ann_zip, tmp_dir)

    # Step 2: Download COCO images (train and val)
    print("\nStep 2: Downloading COCO 2017 images...")
    print("  NOTE: COCO images are large (~18GB train, ~1GB val).")
    print("  If you prefer a smaller dataset, press Ctrl+C and use the Roboflow alternative below.")
    print("  Alternative: Download a bird detection dataset from Roboflow in YOLO format")
    print("    https://universe.roboflow.com/search?q=bird+detection&t=dataset&p=1")
    print()

    train_zip = tmp_dir / "train2017.zip"
    val_zip = tmp_dir / "val2017.zip"
    download_file(COCO_ANNOTATIONS["images_val"], val_zip)  # Val first (smaller)

    val_img_dir = tmp_dir / "val2017"
    if not val_img_dir.exists():
        extract_zip(val_zip, tmp_dir)

    # For training, we can use val set images initially or download full train set
    # Let's check if train images exist
    train_img_dir = tmp_dir / "train2017"
    if not train_img_dir.exists():
        print("\n  Train images not found. Downloading (this is ~18GB)...")
        print("  You can skip this and use val images for both train/val as a quick start.")
        try:
            download_file(COCO_ANNOTATIONS["images_train"], train_zip)
            extract_zip(train_zip, tmp_dir)
        except KeyboardInterrupt:
            print("\n  Skipped train download. Using val images for both splits.")
            train_img_dir = val_img_dir

    # Step 3: Convert to YOLO format
    print("\nStep 3: Converting annotations to YOLO format...")

    train_ann = ann_dir / "instances_train2017.json"
    val_ann = ann_dir / "instances_val2017.json"

    if train_img_dir.exists() and train_ann.exists():
        print("  Processing training split...")
        convert_coco_to_yolo(
            train_ann, train_img_dir,
            DATASET_DIR / "images" / "train",
            DATASET_DIR / "labels" / "train",
        )

    if val_img_dir.exists() and val_ann.exists():
        print("  Processing validation split...")
        n_val = convert_coco_to_yolo(
            val_ann, val_img_dir,
            DATASET_DIR / "images" / "val",
            DATASET_DIR / "labels" / "val",
        )

    # Step 4: Prepare calibration images
    print("\nStep 4: Preparing calibration images for quantization...")
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    val_imgs = sorted((DATASET_DIR / "images" / "val").glob("*.jpg"))
    calib_count = min(20, len(val_imgs))
    for i in range(calib_count):
        src = val_imgs[i]
        dst = CALIB_DIR / src.name
        if not dst.exists():
            shutil.copy2(str(src), str(dst))
    print(f"  Copied {calib_count} calibration images to {CALIB_DIR}")

    # Step 5: Copy a test image
    if val_imgs:
        test_img = PROJECT_ROOT / "deploy" / "bird_test.jpg"
        if not test_img.exists():
            shutil.copy2(str(val_imgs[0]), str(test_img))
            print(f"\nTest image saved to {test_img}")

    print("\n✓ Bird dataset preparation complete!")
    print(f"  Dataset: {DATASET_DIR}")
    print(f"  Calibration: {CALIB_DIR}")
    print(f"\nNext step: Train the model with:")
    print(f"  python espdet_run.py --class_name bird --pretrained_path None \\")
    print(f"    --dataset cfg/datasets/coco_bird.yaml --size 224 224 \\")
    print(f"    --target esp32p4 --calib_data deploy/bird_calib \\")
    print(f"    --espdl espdet_pico_224_224_bird.espdl --img deploy/bird_test.jpg")

if __name__ == "__main__":
    main()
