import argparse
import json
import os
from math import radians, cos, sin
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


# ------------------------------------------------------
# Rotation Conversion
# ------------------------------------------------------
def opk_to_rotation_matrix(omega_deg, phi_deg, kappa_deg):
    """
    Convert Omega-Phi-Kappa angles to a 3x3 rotation matrix.

    Rotation order:
        Omega (X-axis)
        Phi   (Y-axis)
        Kappa (Z-axis)
    """

    omega = radians(omega_deg)
    phi = radians(phi_deg)
    kappa = radians(kappa_deg)

    R_omega = np.array([
        [1, 0, 0],
        [0, cos(omega), -sin(omega)],
        [0, sin(omega), cos(omega)]
    ])

    R_phi = np.array([
        [cos(phi), 0, sin(phi)],
        [0, 1, 0],
        [-sin(phi), 0, cos(phi)]
    ])

    R_kappa = np.array([
        [cos(kappa), -sin(kappa), 0],
        [sin(kappa), cos(kappa), 0],
        [0, 0, 1]
    ])

    return R_omega @ R_phi @ R_kappa


# ------------------------------------------------------
# Parse Pix4D Camera File
# ------------------------------------------------------
def parse_pix4d_cam_file(cam_path):
    """
    Extract camera intrinsics from Pix4D .cam export.
    """

    focal_mm = None
    x_off_px = None
    y_off_px = None
    img_width_px = None
    img_height_px = None
    sensor_width_mm = None

    in_pixel_block = False

    with open(cam_path, 'r') as f:
        for line in f:
            line = line.strip()

            if line.startswith('FOCAL'):
                focal_mm = float(line.split()[1])

            elif line.startswith('#Image size'):
                dims = line.split()[2].split('x')
                img_width_px = float(dims[0])
                img_height_px = float(dims[1])

            elif 'sensor width of' in line:
                try:
                    sw_block = line.split('sensor width of')[1].split('mm')[0].strip()
                    sensor_width_mm = float(sw_block.split('x')[0])
                except Exception:
                    pass

            elif 'Principal Point Offset xpoff ypoff in pixel' in line:
                in_pixel_block = True

            elif in_pixel_block and line.startswith('XPOFF'):
                x_off_px = float(line.split()[1])

            elif in_pixel_block and line.startswith('YPOFF'):
                y_off_px = float(line.split()[1])
                in_pixel_block = False

    required_fields = [
        focal_mm,
        x_off_px,
        y_off_px,
        img_width_px,
        img_height_px,
        sensor_width_mm
    ]

    if not all(v is not None for v in required_fields):
        raise ValueError("Missing camera calibration fields in .cam file.")

    # Convert focal length from mm to pixels
    focal_px = focal_mm * (img_width_px / sensor_width_mm)

    return {
        'fl_x': focal_px,
        'fl_y': focal_px,
        'cx': img_width_px / 2 + x_off_px,
        'cy': img_height_px / 2 + y_off_px,
        'k1': 0,
        'k2': 0,
        'p1': 0,
        'p2': 0,
        'w': int(img_width_px),
        'h': int(img_height_px),
        'camera_model': 'OPENCV'
    }


# ------------------------------------------------------
# Load External Camera Poses
# ------------------------------------------------------
def load_external_poses(txt_path):
    """
    Parse Pix4D external camera parameter export.
    """

    df = pd.read_csv(txt_path, delim_whitespace=True)
    poses = {}

    for _, row in df.iterrows():
        image_name = row['imageName']

        translation = np.array([
            row['X'],
            row['Y'],
            row['Z']
        ])

        rotation = opk_to_rotation_matrix(
            row['Omega'],
            row['Phi'],
            row['Kappa']
        )

        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = translation

        poses[image_name] = transform

    return poses


# ------------------------------------------------------
# Coordinate Conversion
# ------------------------------------------------------
def convert_to_nerfstudio_coords(transform):
    """
    Convert Pix4D coordinates to Nerfstudio/OpenGL coordinates.

    Pix4D:
        Z forward
        Y down

    Nerfstudio/OpenGL:
        Z backward
        Y up
    """

    flip = np.diag([1, -1, -1])

    rotation_new = flip @ transform[:3, :3]
    translation_new = flip @ transform[:3, 3]

    converted = np.eye(4)
    converted[:3, :3] = rotation_new
    converted[:3, 3] = translation_new

    return converted


# ------------------------------------------------------
# Create transforms.json
# ------------------------------------------------------
def create_transforms_json(output_dir, poses_dict, intrinsics):
    """
    Build Nerfstudio-compatible transforms.json file.
    """

    output = {
        'camera_model': intrinsics['camera_model'],
        'fl_x': intrinsics['fl_x'],
        'fl_y': intrinsics['fl_y'],
        'cx': intrinsics['cx'],
        'cy': intrinsics['cy'],
        'k1': intrinsics['k1'],
        'k2': intrinsics['k2'],
        'p1': intrinsics['p1'],
        'p2': intrinsics['p2'],
        'w': intrinsics['w'],
        'h': intrinsics['h'],
        'frames': []
    }

    for image_name, transform_world in tqdm(
        poses_dict.items(),
        desc='Processing frames'
    ):

        transform_opengl = convert_to_nerfstudio_coords(transform_world)

        entry = {
            'file_path': f'./images/{image_name}',
            'transform_matrix': transform_opengl.tolist()
        }

        output['frames'].append(entry)

    output_path = os.path.join(output_dir, 'transforms.json')

    with open(output_path, 'w') as f:
        json.dump(output, f, indent=4)

    print(f'✅ Saved transforms file: {output_path}')

    return output_path


# ------------------------------------------------------
# Main
# ------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description='Convert Pix4D camera exports into Nerfstudio/COLMAP transforms.'
    )

    parser.add_argument(
        '--cam',
        required=True,
        help='Path to Pix4D internal camera .cam file'
    )

    parser.add_argument(
        '--ext',
        required=True,
        help='Path to Pix4D external camera parameter .txt file'
    )

    parser.add_argument(
        '--output',
        required=True,
        help='Output directory'
    )

    args = parser.parse_args()

    os.makedirs(os.path.join(args.output, 'images'), exist_ok=True)

    print('\nParsing camera intrinsics...')
    intrinsics = parse_pix4d_cam_file(args.cam)

    print('Loading external camera poses...')
    poses = load_external_poses(args.ext)

    print('Creating transforms.json...')
    create_transforms_json(args.output, poses, intrinsics)

    print('\n✅ Conversion complete.')


if __name__ == '__main__':
    main()
