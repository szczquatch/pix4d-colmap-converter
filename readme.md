# Pix4D to COLMAP / Nerfstudio Camera Converter

Python utility for converting Pix4D camera calibration and external pose exports into COLMAP / Nerfstudio-compatible camera parameters while preserving real-world scale.

This tool was developed for drone-based agricultural field reconstruction workflows where multiple crop sections must maintain consistent metric scale across separate reconstructions.

## Features

- Converts Pix4D camera intrinsics and extrinsics
- Parses `.cam` calibration exports
- Parses external camera parameter exports
- Converts Omega-Phi-Kappa rotations into rotation matrices
- Preserves real-world scale
- Generates Nerfstudio-compatible `transforms.json`
- Useful for Gaussian Splatting and Structure-from-Motion pipelines

## Use Cases

- Agricultural drone imagery
- Field phenotyping
- Crop canopy reconstruction
- Gaussian Splatting
- COLMAP interoperability
- Nerfstudio workflows
- Multi-section field reconstruction

## Example Workflow

Pix4D Export → Python Conversion → COLMAP / Nerfstudio → Gaussian Splatting

python pix4d2colmap.py \
  --cam data/calibrated_internal_camera_parameters.cam \
  --ext data/calibrated_external_camera_parameters.txt \
  --output output_field_01
  
## Installation

```bash
git clone https://github.com/YOUR_USERNAME/pix4d-colmap-converter.git
cd pix4d-colmap-converter
pip install -r requirements.txt
