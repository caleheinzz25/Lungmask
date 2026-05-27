# Lung Mask & Pneumonia Ground Truth Generator

A GPU-accelerated pipeline to generate precise **lung segmentation masks** and **pneumonia ground truth masks** from the [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge) DICOM dataset.

This project utilizes the state-of-the-art `PSPNet` deep learning model from the `torchxrayvision` library, specifically pretrained on chest X-rays, to accurately segment lung boundaries while excluding non-lung tissue such as the diaphragm, clavicles, and heart.

## Features

- **GPU Acceleration**: Built-in support for CUDA/GPU inference for fast processing.
- **Batched Inference**: Processes images in batches to maximize VRAM utilization and throughput.
- **Deep Learning Segmentation**: Leverages `torchxrayvision` for high-quality lung boundary detection.
- **Semantic Ground Truth**: Generates combined masks representing the exact intersection of lung tissue and pneumonia bounding boxes.
- **Robust DICOM Handling**: Automatically handles windowing and photometric interpretations (e.g., `MONOCHROME1` inversion).
- **Visualization**: Generates side-by-side overlays for spot-checking segmentation quality.
- **Resume Support**: Automatically skips previously processed images, allowing the pipeline to be stopped and resumed at any time.

## Requirements

The project uses `uv` for lightning-fast dependency management.

- Python 3.12+
- NVIDIA GPU with CUDA support (e.g., RTX 3070 Mobile, 8GB VRAM)
- ~32GB RAM recommended
- [uv](https://github.com/astral-sh/uv) package manager

## Installation

1. Ensure `uv` is installed on your system.
2. Clone this repository.
3. Install the dependencies:

```bash
uv sync
```

## Dataset Structure

Ensure the RSNA dataset is located in the `data/rsna-pneumonia-detection-challenge` directory. The structure should look like this:

```
data/
└── rsna-pneumonia-detection-challenge/
    ├── stage_2_train_images/
    │   ├── 0004cfab-14fd-4e49-80ba-63a80b6bddd6.dcm
    │   └── ... (26,684 files)
    ├── stage_2_train_labels.csv
    └── stage_2_detailed_class_info.csv
```

## Usage

You can run the pipeline using `uv run`. By default, it will process all 26,684 images and utilize your GPU.

```bash
# Run the full pipeline
uv run python generate_masks.py

# Process only pneumonia-positive images (to save time)
uv run python generate_masks.py --pneumonia-only

# Generate sample overlay visualizations (saves to data/lung_masks/visualizations)
uv run python generate_masks.py --visualize --visualize-count 30

# Adjust batch size depending on your available VRAM (Default: 8)
uv run python generate_masks.py --batch-size 16
```

### Full Options

```text
--data-dir        Path to RSNA dataset directory (default: data/rsna-pneumonia-detection-challenge)
--output-dir      Path to output directory (default: data/lung_masks)
--limit           Process only N images (useful for testing)
--batch-size      GPU batch size (default: 8)
--skip-lung       Skip lung mask generation
--skip-gt         Skip ground truth generation
--pneumonia-only  Process only pneumonia-positive images
--visualize       Generate visualization overlay images
--visualize-count Number of visualizations to generate (default: 30)
```

## Output Structure

The generated masks will be saved as 8-bit `.png` files (0 for background, 255 for target) in the following structure:

```
data/lung_masks/
├── lung_segmentation/          # Deep learning binary lung masks
├── pneumonia_ground_truth/     # Binary pneumonia masks from bounding boxes
├── combined/                   # Intersection of lung masks and pneumonia bounding boxes
└── visualizations/             # Side-by-side overlay images (if --visualize is passed)
```

## Acknowledgements

- [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge) for the dataset.
- [torchxrayvision](https://github.com/mlmed/torchxrayvision) for the pretrained `PSPNet` chest X-ray segmentation model.
