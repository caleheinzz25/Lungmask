"""
Lung Mask & Pneumonia Ground Truth Generator (GPU-Accelerated)
==============================================================
Uses torchxrayvision's pretrained U-Net model for high-quality lung
segmentation on chest X-rays, with GPU acceleration.

Usage:
    uv run python generate_masks.py [OPTIONS]

Options:
    --data-dir      Path to RSNA dataset directory
    --output-dir    Path to output directory  
    --limit         Process only N images
    --batch-size    GPU batch size (default: 16)
    --skip-lung     Skip lung mask generation
    --skip-gt       Skip ground truth generation
    --pneumonia-only Process only pneumonia-positive images
    --visualize     Generate overlay visualizations
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import torch
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


# ──────────────────────────────────────────────────────────────
# DICOM Reading
# ──────────────────────────────────────────────────────────────

def read_dicom_image(dcm_path: str) -> np.ndarray:
    """Read a DICOM file and return the pixel array as uint8."""
    ds = pydicom.dcmread(dcm_path)
    pixel_array = ds.pixel_array.astype(np.float32)

    # Handle photometric interpretation (some CXR are inverted)
    if hasattr(ds, "PhotometricInterpretation"):
        if ds.PhotometricInterpretation == "MONOCHROME1":
            pixel_array = pixel_array.max() - pixel_array

    # Apply DICOM windowing if available
    if hasattr(ds, "WindowCenter") and hasattr(ds, "WindowWidth"):
        wc = ds.WindowCenter
        ww = ds.WindowWidth
        if isinstance(wc, pydicom.multival.MultiValue):
            wc = float(wc[0])
        else:
            wc = float(wc)
        if isinstance(ww, pydicom.multival.MultiValue):
            ww = float(ww[0])
        else:
            ww = float(ww)
        img_min = wc - ww / 2
        img_max = wc + ww / 2
        pixel_array = np.clip(pixel_array, img_min, img_max)

    # Normalize to 0-255
    pmin, pmax = pixel_array.min(), pixel_array.max()
    if pmax > pmin:
        pixel_array = (pixel_array - pmin) / (pmax - pmin) * 255.0
    else:
        pixel_array = np.zeros_like(pixel_array)

    return pixel_array.astype(np.uint8)


# ──────────────────────────────────────────────────────────────
# Deep Learning Lung Segmentation (torchxrayvision)
# ──────────────────────────────────────────────────────────────

class LungSegmentationModel:
    """GPU-accelerated lung segmentation using torchxrayvision's pretrained U-Net."""

    def __init__(self, device: str = "cuda"):
        import torchxrayvision as xrv

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        print(f"  Loading torchxrayvision segmentation model on {self.device}...")

        # Load the pretrained segmentation model
        self.model = xrv.baseline_models.chestx_det.PSPNet()
        self.model = self.model.to(self.device)
        self.model.eval()

        # The model targets include lung regions
        # Find the indices for left and right lung
        self.target_names = self.model.targets
        self.left_lung_idx = self.target_names.index("Left Lung") if "Left Lung" in self.target_names else None
        self.right_lung_idx = self.target_names.index("Right Lung") if "Right Lung" in self.target_names else None

        if self.left_lung_idx is None or self.right_lung_idx is None:
            print(f"  WARNING: Lung indices not found. Available targets: {self.target_names}")
            # Try alternative names
            for i, name in enumerate(self.target_names):
                print(f"    [{i}] {name}")

        print(f"  Model loaded. Left Lung idx={self.left_lung_idx}, Right Lung idx={self.right_lung_idx}")
        print(f"  Available segmentation targets: {self.target_names}")

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """Preprocess a uint8 grayscale image for the model."""
        import torchxrayvision as xrv

        # torchxrayvision expects images normalized to [-1024, 1024]
        img = image.astype(np.float32)
        img = xrv.datasets.normalize(img, 255)  # normalize to [-1024, 1024]

        # Ensure correct shape: (1, H, W) 
        if img.ndim == 2:
            img = img[None, ...]

        # Resize to 512x512 (model expects this)
        transform = transforms.Compose([
            xrv.datasets.XRayCenterCrop(),
            xrv.datasets.XRayResizer(512),
        ])
        img = transform(img)

        return torch.from_numpy(img).unsqueeze(0)  # (1, 1, 512, 512)

    @torch.no_grad()
    def predict(self, image: np.ndarray) -> np.ndarray:
        """Generate a lung mask from a uint8 grayscale image.
        
        Returns:
            Binary mask (uint8, 0 or 255) at the original image resolution.
        """
        original_h, original_w = image.shape[:2]

        # Preprocess
        tensor = self.preprocess(image).to(self.device)

        # Inference
        pred = self.model(tensor)  # (1, num_targets, H, W)

        # Apply sigmoid to get probabilities
        pred = torch.sigmoid(pred)
        pred = pred.cpu().numpy()[0]  # (num_targets, H, W)

        # Combine left and right lung masks
        lung_mask = np.zeros(pred.shape[1:], dtype=np.float32)
        if self.left_lung_idx is not None:
            lung_mask = np.maximum(lung_mask, pred[self.left_lung_idx])
        if self.right_lung_idx is not None:
            lung_mask = np.maximum(lung_mask, pred[self.right_lung_idx])

        # Threshold
        binary_mask = (lung_mask > 0.5).astype(np.uint8) * 255

        # Resize back to original dimensions
        mask_pil = Image.fromarray(binary_mask, mode="L")
        mask_pil = mask_pil.resize((original_w, original_h), Image.NEAREST)

        return np.array(mask_pil)

    @torch.no_grad()
    def predict_batch(self, images: list[np.ndarray]) -> list[np.ndarray]:
        """Process a batch of images for better GPU utilization."""
        original_shapes = [(img.shape[0], img.shape[1]) for img in images]

        # Preprocess all images
        tensors = [self.preprocess(img) for img in images]
        batch = torch.cat(tensors, dim=0).to(self.device)  # (B, 1, 512, 512)

        # Inference
        pred = self.model(batch)
        pred = torch.sigmoid(pred).cpu().numpy()  # (B, num_targets, H, W)

        results = []
        for i in range(len(images)):
            lung_mask = np.zeros(pred.shape[2:], dtype=np.float32)
            if self.left_lung_idx is not None:
                lung_mask = np.maximum(lung_mask, pred[i, self.left_lung_idx])
            if self.right_lung_idx is not None:
                lung_mask = np.maximum(lung_mask, pred[i, self.right_lung_idx])

            binary_mask = (lung_mask > 0.5).astype(np.uint8) * 255
            mask_pil = Image.fromarray(binary_mask, mode="L")
            mask_pil = mask_pil.resize(
                (original_shapes[i][1], original_shapes[i][0]), Image.NEAREST
            )
            results.append(np.array(mask_pil))

        return results


# ──────────────────────────────────────────────────────────────
# Pneumonia Ground Truth
# ──────────────────────────────────────────────────────────────

def generate_pneumonia_ground_truth(
    labels_df: pd.DataFrame, patient_id: str, image_shape: tuple
) -> np.ndarray:
    """Generate pneumonia ground truth mask from bounding box annotations."""
    h, w = image_shape
    mask = np.zeros((h, w), dtype=np.uint8)

    patient_rows = labels_df[labels_df["patientId"] == patient_id]

    for _, row in patient_rows.iterrows():
        if row["Target"] == 1:
            x = int(row["x"])
            y = int(row["y"])
            bw = int(row["width"])
            bh = int(row["height"])
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(w, x + bw)
            y2 = min(h, y + bh)
            mask[y1:y2, x1:x2] = 255

    return mask


# ──────────────────────────────────────────────────────────────
# Utilities
# ──────────────────────────────────────────────────────────────

def save_mask(mask: np.ndarray, output_path: str):
    """Save a binary mask as a PNG file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    img = Image.fromarray(mask, mode="L")
    img.save(output_path)


def create_visualization(
    image: np.ndarray,
    lung_mask: np.ndarray | None,
    gt_mask: np.ndarray | None,
    combined_mask: np.ndarray | None,
    output_path: str,
    patient_id: str,
):
    """Create a side-by-side visualization with overlays."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("Original", image, None, None)]
    if lung_mask is not None:
        panels.append(("Lung Mask (DL)", image, lung_mask, "Reds"))
    if gt_mask is not None:
        panels.append(("Pneumonia GT", image, gt_mask, "Blues"))
    if combined_mask is not None and combined_mask.max() > 0:
        panels.append(("Combined (Lung ∩ GT)", image, combined_mask, "Greens"))

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 5.5))
    if n == 1:
        axes = [axes]

    for ax, (title, base_img, overlay, cmap) in zip(axes, panels):
        ax.imshow(base_img, cmap="gray")
        if overlay is not None:
            ax.imshow(overlay, cmap=cmap, alpha=0.35, vmin=0, vmax=255)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")

    fig.suptitle(patient_id, fontsize=9, color="gray")
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ──────────────────────────────────────────────────────────────
# Main Processing
# ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate lung masks and pneumonia ground truth from RSNA DICOM dataset (GPU-accelerated)"
    )
    parser.add_argument("--data-dir", type=str, default="data/rsna-pneumonia-detection-challenge")
    parser.add_argument("--output-dir", type=str, default="data/lung_masks")
    parser.add_argument("--limit", type=int, default=None, help="Process only N images")
    parser.add_argument("--batch-size", type=int, default=8, help="GPU batch size (default: 8)")
    parser.add_argument("--skip-lung", action="store_true", help="Skip lung mask generation")
    parser.add_argument("--skip-gt", action="store_true", help="Skip ground truth generation")
    parser.add_argument("--pneumonia-only", action="store_true", help="Only pneumonia-positive images")
    parser.add_argument("--visualize", action="store_true", help="Generate visualizations")
    parser.add_argument("--visualize-count", type=int, default=30, help="Number of visualizations")

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    images_dir = data_dir / "stage_2_train_images"
    labels_path = data_dir / "stage_2_train_labels.csv"

    # Validate
    if not images_dir.exists():
        print(f"ERROR: Images directory not found: {images_dir}")
        sys.exit(1)
    if not labels_path.exists():
        print(f"ERROR: Labels file not found: {labels_path}")
        sys.exit(1)

    # Create output dirs
    for subdir in ["lung_segmentation", "pneumonia_ground_truth", "combined", "visualizations"]:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)

    # System info
    print("=" * 60)
    print("Lung Mask & Pneumonia Ground Truth Generator")
    print("=" * 60)
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("  GPU: Not available (using CPU)")
    print()

    # Load labels
    print("Loading labels...")
    labels_df = pd.read_csv(labels_path)
    pneumonia_ids = set(labels_df[labels_df["Target"] == 1]["patientId"].unique())
    print(f"  Total label rows: {len(labels_df)}")
    print(f"  Unique patients: {labels_df['patientId'].nunique()}")
    print(f"  Pneumonia-positive: {len(pneumonia_ids)}")

    # Get DICOM files
    all_dcm_files = sorted(images_dir.glob("*.dcm"))
    print(f"  Total DICOM files: {len(all_dcm_files)}")

    if args.pneumonia_only:
        all_dcm_files = [f for f in all_dcm_files if f.stem in pneumonia_ids]
        print(f"  Filtered to pneumonia-positive: {len(all_dcm_files)}")

    if args.limit is not None:
        all_dcm_files = all_dcm_files[:args.limit]
        print(f"  Limited to: {len(all_dcm_files)} images")

    # Filter out already-processed (resume support)
    files_to_process = []
    for f in all_dcm_files:
        pid = f.stem
        lung_exists = (output_dir / "lung_segmentation" / f"{pid}.png").exists() or args.skip_lung
        gt_exists = (output_dir / "pneumonia_ground_truth" / f"{pid}.png").exists() or args.skip_gt
        if not (lung_exists and gt_exists):
            files_to_process.append(f)

    already_done = len(all_dcm_files) - len(files_to_process)
    if already_done > 0:
        print(f"  Already processed: {already_done} (skipping)")
    print(f"  To process: {len(files_to_process)}")

    # Initialize lung segmentation model
    seg_model = None
    if not args.skip_lung:
        print("\nInitializing lung segmentation model...")
        seg_model = LungSegmentationModel(device="cuda")
        print()

    # Process in batches
    print(f"Processing {len(files_to_process)} images (batch_size={args.batch_size})...")
    print(f"  Lung segmentation: {'SKIP' if args.skip_lung else 'torchxrayvision PSPNet (GPU)'}")
    print(f"  Ground truth: {'SKIP' if args.skip_gt else 'bounding-box masks'}")
    print(f"  Output: {output_dir}")
    print()

    errors = []
    vis_count = 0
    batch_images = []
    batch_paths = []
    batch_pids = []

    def flush_lung_batch():
        """Process accumulated batch through the segmentation model."""
        nonlocal vis_count
        if not batch_images or seg_model is None:
            return

        try:
            masks = seg_model.predict_batch(batch_images)
        except Exception as e:
            # Fall back to single image processing
            masks = []
            for img in batch_images:
                try:
                    masks.append(seg_model.predict(img))
                except Exception as e2:
                    masks.append(np.zeros_like(img, dtype=np.uint8))
                    errors.append((batch_pids[len(masks) - 1], str(e2)))

        for i, (pid, dcm_path, img, lung_mask) in enumerate(
            zip(batch_pids, batch_paths, batch_images, masks)
        ):
            # Save lung mask
            lung_out = output_dir / "lung_segmentation" / f"{pid}.png"
            if not lung_out.exists():
                save_mask(lung_mask, str(lung_out))

            # Generate and save GT mask
            gt_mask = None
            if not args.skip_gt:
                gt_out = output_dir / "pneumonia_ground_truth" / f"{pid}.png"
                if not gt_out.exists():
                    gt_mask = generate_pneumonia_ground_truth(labels_df, pid, img.shape[:2])
                    save_mask(gt_mask, str(gt_out))
                else:
                    gt_mask = np.array(Image.open(gt_out))

            # Combined mask
            if not args.skip_gt:
                combined_out = output_dir / "combined" / f"{pid}.png"
                if not combined_out.exists():
                    if gt_mask is None:
                        gt_path = output_dir / "pneumonia_ground_truth" / f"{pid}.png"
                        if gt_path.exists():
                            gt_mask = np.array(Image.open(gt_path))
                    if gt_mask is not None:
                        combined = ((lung_mask > 0) & (gt_mask > 0)).astype(np.uint8) * 255
                        save_mask(combined, str(combined_out))

            # Visualization
            if args.visualize and vis_count < args.visualize_count:
                vis_out = output_dir / "visualizations" / f"{pid}.png"
                if not vis_out.exists():
                    combined_mask = None
                    if gt_mask is not None and lung_mask is not None:
                        combined_mask = ((lung_mask > 0) & (gt_mask > 0)).astype(np.uint8) * 255
                    create_visualization(
                        img, lung_mask, gt_mask, combined_mask, str(vis_out), pid
                    )
                    vis_count += 1

    pbar = tqdm(files_to_process, desc="Generating masks")
    for dcm_path in pbar:
        pid = dcm_path.stem

        try:
            image = read_dicom_image(str(dcm_path))

            if not args.skip_lung:
                # Accumulate batch
                batch_images.append(image)
                batch_paths.append(dcm_path)
                batch_pids.append(pid)

                if len(batch_images) >= args.batch_size:
                    flush_lung_batch()
                    batch_images.clear()
                    batch_paths.clear()
                    batch_pids.clear()
            else:
                # Just generate GT
                if not args.skip_gt:
                    gt_out = output_dir / "pneumonia_ground_truth" / f"{pid}.png"
                    if not gt_out.exists():
                        gt_mask = generate_pneumonia_ground_truth(
                            labels_df, pid, image.shape[:2]
                        )
                        save_mask(gt_mask, str(gt_out))

        except Exception as e:
            errors.append((pid, str(e)))
            if len(errors) <= 5:
                tqdm.write(f"  ERROR {pid}: {e}")

    # Flush remaining batch
    if batch_images:
        flush_lung_batch()

    pbar.close()

    # Summary
    print(f"\n{'=' * 60}")
    print("DONE!")
    print(f"  Processed: {len(files_to_process)} images")
    print(f"  Errors: {len(errors)}")
    if not args.skip_lung:
        lung_count = len(list((output_dir / "lung_segmentation").glob("*.png")))
        print(f"  Lung masks saved: {lung_count}")
    if not args.skip_gt:
        gt_count = len(list((output_dir / "pneumonia_ground_truth").glob("*.png")))
        print(f"  Pneumonia GT masks saved: {gt_count}")
        combined_count = len(list((output_dir / "combined").glob("*.png")))
        print(f"  Combined masks saved: {combined_count}")
    if args.visualize:
        vis_count_actual = len(list((output_dir / "visualizations").glob("*.png")))
        print(f"  Visualizations saved: {vis_count_actual}")
    print(f"  Output: {output_dir}")

    if errors:
        print(f"\nErrors:")
        for pid, err in errors[:10]:
            print(f"  {pid}: {err}")
        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more")


if __name__ == "__main__":
    main()
