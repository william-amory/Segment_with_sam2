# SegmentWithSAM2

This is a small tool and Marimo notebook to segment image with SAM2.

---

## Usage

### :large_blue_circle: In command line

```
uv run python SegmentWithSAM2.py  [-h] -i INPUT_DIR -o OUTPUT_DIR [--mask_in_rgb] [--post_process] [--class_seg CLASS_SEG]
```

```
options:
  -h, --help            show this help message and exit
  -i INPUT_DIR, --input_dir INPUT_DIR
                        Input directory of images to segments
  -o OUTPUT_DIR, --output_dir OUTPUT_DIR
                        Output directory of segmentation
  --mask_in_rgb         segmentation masks store in rgb file
  --post_process        Add post processing after segmentation prediction (opening -> closing).
  --class_seg CLASS_SEG
                        Classes to segments (default: ['nuc', 'cyto'])
```

Example of usage:   `uv run SegmentWithSAM2.py -i ./PATCHS/GREY/ -o ./PATCHS/MASK/ --mask_in_rgb --class_seg nuclei,cytoplasm`

### :large_blue_circle: With Marimo notebook

```
uv run marimo edit app_marimo_sam2.py
```

Or to use it as an app:   `uv run marimo run app_marimo_sam2.py`

---

## Installation

> [!IMPORTANT]
> Ensure you have [UV](https://docs.astral.sh/uv/) installed (using the command:  `uv --version` ) and the Git version control software. If not, install [UV](https://docs.astral.sh/uv/getting-started/installation/) and/or [Git](https://git-scm.com/install/).

> [!IMPORTANT]
> You need to have Segment Anything Model 2 (SAM2) installed. If not, proceed with the installation of [SAM2](https://github.com/facebookresearch/sam2).
> Or check [github.com/facebookresearch/sam2](https://github.com/facebookresearch/sam2) for the installation.
> 
> ```
> git clone https://github.com/facebookresearch/sam2.git && cd sam2
> cd checkpoints && \
> ./download_ckpts.sh && \
> cd ..
> ```


1. Clone this repository :octocat:

```
git clone .....
```

2. Install the UV environment

```
uv sync
```

---

2025 - :octopus:
