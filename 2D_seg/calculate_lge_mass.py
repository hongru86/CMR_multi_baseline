import numpy as np
import nibabel as nib
import pandas as pd
from pathlib import Path
import argparse

# Medical parameter definitions
# LGE related parameters
LGE_LABEL3_ID = 3     # Label 3 in the LGE mask
LGE_TISSUE_DENSITY = 1.05  # LGE tissue density, assuming the same as myocardium density

def calculate_label3_mass(lge_sa_mask_path):
    """
    Calculate the mass of label 3 in the LGE SA mask file.
    
    Args:
        lge_sa_mask_path: Path to the LGE segmentation mask file (str)
    
    Returns:
        float: Mass of label 3 (grams), None if failed
    """
    try:
        # Load LGE segmentation data
        lge_img = nib.load(lge_sa_mask_path)
        lge_data = np.round(lge_img.get_fdata()).astype(np.int16)
        
        # Get spacing information
        spacing = lge_img.header.get_zooms()[:3]  # (x, y, z)
        
        # Calculate total pixels of label 3
        label3_pixels = np.sum(lge_data == LGE_LABEL3_ID)
        label3_volume_ml = label3_pixels * spacing[0] * spacing[1] * spacing[2] / 1000.0  # Convert to ml
        label3_mass_g = label3_volume_ml * LGE_TISSUE_DENSITY  # Calculate mass (g)
        
        return label3_mass_g
        
    except Exception:
        return None

def calculate_lge_sa_metrics(lge_sa_mask_path):
    """
    Calculate mass of label 3 in the LGE SA mask file.
    
    Args:
        lge_sa_mask_path: Path to the LGE segmentation mask file (str)
    
    Returns:
        float: LGE SA label 3 mass (grams), None if failed
    """
    try:
        result = {}
        result['LGE_SA_Label3_Mass'] = calculate_label3_mass(lge_sa_mask_path)
        result['Scar_Quality'] = result['LGE_SA_Label3_Mass']
        return result
    except Exception:
        return None


def process_nii_folder(input_dir):
    """
    Batch process all .nii.gz files in a directory and calculate scar quality for each file.

    Args:
        input_dir: Directory containing .nii.gz files

    Returns:
        pd.DataFrame: Calculation results for each file
    """
    input_path = Path(input_dir)
    nii_files = sorted(input_path.glob("*.nii.gz"))

    rows = []
    for nii_file in nii_files:
        metrics = calculate_lge_sa_metrics(str(nii_file))
        scar_quality = None if metrics is None else metrics.get('Scar_Quality')
        rows.append(
            {
                'file_name': nii_file.name,
                'file_path': str(nii_file),
                'scar_quality': scar_quality,
                'LGE_SA_Label3_Mass': None if metrics is None else metrics.get('LGE_SA_Label3_Mass'),
            }
        )

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Batch calculate scar quality (label 3 mass) for LGE segmentation masks")
    parser.add_argument(
        "--input_dir",
        type=str,
        default="./LGE_MULTI_test/SAX_TR/anno",
        help="Input directory containing .nii.gz files",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="lge_mass_test.csv",
        help="Output CSV path",
    )
    args = parser.parse_args()

    result_df = process_nii_folder(args.input_dir)
    result_df.to_csv(args.output_csv, index=False)

    print(f"Processing completed for {len(result_df)} files.")
    print(f"Results saved to: {args.output_csv}")
    print(result_df.head())

if __name__ == "__main__":
    main()

    