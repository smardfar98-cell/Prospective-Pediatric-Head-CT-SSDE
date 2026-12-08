import os
import argparse
import pydicom
import numpy as np
import pandas as pd
import cv2
from scipy import ndimage


class PediatricHeadCTProcessor:
    """
    Automated pipeline for ground-truth water-equivalent diameter (Dw) extraction
    (AAPM TG-220 / Report 293) and Skull-Vertex Anchor spatial alignment on lateral scouts.
    """
    def __init__(self, base_dir: str, output_dir: str):
        self.base_dir = base_dir
        self.output_dir = output_dir
        self.npy_dir = os.path.join(self.output_dir, 'Cropped_Scouts_NPY')
        os.makedirs(self.npy_dir, exist_ok=True)
        self.results = []

    @staticmethod
    def parse_age_years(age_str) -> float:
        if not age_str or str(age_str).strip() == 'Unknown':
            return -1.0
        s = str(age_str).strip().upper()
        try:
            val = float(s[:-1])
            unit = s[-1]
            if unit == 'Y':
                return val
            elif unit == 'M':
                return val / 12.0
            elif unit == 'D':
                return val / 365.0
            return val
        except ValueError:
            return -1.0

    @staticmethod
    def get_dicom_files(folder_path: str) -> list:
        files = []
        for f in os.listdir(folder_path):
            full_path = os.path.join(folder_path, f)
            if os.path.isfile(full_path):
                try:
                    pydicom.dcmread(full_path, stop_before_pixels=True)
                    files.append(full_path)
                except Exception:
                    continue
        return files

    @staticmethod
    def segment_cranial_mask(hu_image: np.ndarray) -> np.ndarray:
        """Removes scanner table/head-holder via Otsu thresholding and largest connected component."""
        clipped_hu = np.clip(hu_image, -1000, 3000)
        norm_img = cv2.normalize(clipped_hu, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        _, thresh = cv2.threshold(norm_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(thresh, connectivity=8)
        if num_labels <= 1:
            return np.zeros_like(thresh, dtype=bool)

        areas = stats[1:, cv2.CC_STAT_AREA]
        largest_label = 1 + np.argmax(areas)
        body_mask = (labels == largest_label)
        return ndimage.binary_fill_holes(body_mask)

    @staticmethod
    def calculate_dw(mean_hu: float, area_cm2: float) -> float:
        if area_cm2 <= 0:
            return 0.0
        return float(2.0 * np.sqrt(((mean_hu / 1000.0) + 1.0) * (area_cm2 / np.pi)))

    def process_patient(self, patient_id: str) -> dict:
        patient_path = os.path.join(self.base_dir, patient_id)
        subdirs = [d for d in os.listdir(patient_path) if os.path.isdir(os.path.join(patient_path, d))]

        if len(subdirs) != 2:
            return {"Patient": patient_id, "Status": "Excluded: Invalid folder structure"}

        files_dir1 = self.get_dicom_files(os.path.join(patient_path, subdirs[0]))
        files_dir2 = self.get_dicom_files(os.path.join(patient_path, subdirs[1]))

        if len(files_dir1) < len(files_dir2):
            scout_files, axial_files = files_dir1, files_dir2
        else:
            scout_files, axial_files = files_dir2, files_dir1

        if not scout_files or not axial_files:
            return {"Patient": patient_id, "Status": "Excluded: Missing DICOM series"}

        scout_ds = pydicom.dcmread(scout_files[0])
        raw_age = getattr(scout_ds, 'PatientAge', 'Unknown')
        gender = getattr(scout_ds, 'PatientSex', 'Unknown')
        age_years = self.parse_age_years(raw_age)

        # Criterion 1: Exclude patients > 18 years old
        if age_years > 18.0:
            return {"Patient": patient_id, "Age": raw_age, "Status": "Excluded: Age > 18"}

        axial_datasets = []
        for f in axial_files:
            try:
                axial_datasets.append(pydicom.dcmread(f))
            except Exception:
                pass

        # Sort axial slices inferior-to-superior along Z-axis
        axial_datasets.sort(key=lambda x: float(x.ImagePositionPatient[2]))

        scout_pixel_spacing_y = float(scout_ds.PixelSpacing[0])
        scout_img = scout_ds.pixel_array
        s_intercept = float(getattr(scout_ds, 'RescaleIntercept', 0.0))
        s_slope = float(getattr(scout_ds, 'RescaleSlope', 1.0))
        scout_hu = scout_img * s_slope + s_intercept

        # Skull-Vertex Anchor localization on lateral scout
        scout_body_mask = self.segment_cranial_mask(scout_hu)
        if not np.any(scout_body_mask):
            return {"Patient": patient_id, "Status": "Excluded: Scout segmentation failed"}

        y_indices = np.where(np.any(scout_body_mask, axis=1))[0]
        x_indices = np.where(np.any(scout_body_mask, axis=0))[0]
        scout_vertex_y = y_indices[0]
        tissue_y_max = y_indices[-1]
        tissue_x_min, tissue_x_max = x_indices[0], x_indices[-1]
        actual_tissue_height = tissue_y_max - scout_vertex_y

        valid_dw_list = []
        axial_scout_rows = []
        total_metal_pixels = 0

        z_positions = [float(ds.ImagePositionPatient[2]) for ds in axial_datasets]
        top_axial_z = max(z_positions)

        for ds in axial_datasets:
            axial_z = float(ds.ImagePositionPatient[2])
            z_distance_from_top = abs(top_axial_z - axial_z)
            scout_row_idx = int(scout_vertex_y + (z_distance_from_top / scout_pixel_spacing_y))

            if scout_vertex_y <= scout_row_idx <= tissue_y_max:
                axial_scout_rows.append(scout_row_idx)
                hu_image = ds.pixel_array * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
                body_mask = self.segment_cranial_mask(hu_image)

                total_metal_pixels += int(np.sum((hu_image > 2500) & body_mask))

                pixel_spacing = ds.PixelSpacing
                pixel_area_cm2 = (float(pixel_spacing[0]) * float(pixel_spacing[1])) / 100.0
                aroi_cm2 = np.sum(body_mask) * pixel_area_cm2

                if aroi_cm2 > 15.0:
                    mean_hu = float(np.mean(hu_image[body_mask]))
                    valid_dw_list.append(self.calculate_dw(mean_hu, aroi_cm2))

        if not valid_dw_list:
            return {"Patient": patient_id, "Status": "Excluded: No valid tissue slices"}

        row_start = min(axial_scout_rows)
        row_end = max(axial_scout_rows)
        rect_height = row_end - row_start

        mean_dw = float(np.mean(valid_dw_list))
        central_dw = float(valid_dw_list[len(valid_dw_list) // 2])

        # Automated quality control criteria
        status = "Clean"
        if total_metal_pixels > 50:
            status = "Excluded: Severe Metal Artifact"
        elif rect_height < (actual_tissue_height * 0.80):
            status = "Excluded: Severe Truncation"

        cropped_hu = scout_hu[row_start:row_end, tissue_x_min:tissue_x_max].astype(np.float32)
        np.save(os.path.join(self.npy_dir, f"{patient_id}.npy"), cropped_hu)

        return {
            "Patient": patient_id,
            "Age": raw_age,
            "Gender": gender,
            "Total Axial Slices": len(axial_datasets),
            "Valid Overlapping Slices": len(valid_dw_list),
            "Mean Dw (cm)": round(mean_dw, 4),
            "Central Slice Dw (cm)": round(central_dw, 4),
            "Metal Pixels Count": total_metal_pixels,
            "Status": status,
        }

    def run(self):
        patients = sorted([d for d in os.listdir(self.base_dir) if os.path.isdir(os.path.join(self.base_dir, d))])
        for idx, patient in enumerate(patients, 1):
            print(f"[{idx}/{len(patients)}] Processing {patient}...")
            self.results.append(self.process_patient(patient))

        df = pd.DataFrame(self.results)
        excel_path = os.path.join(self.output_dir, 'Dataset_Metadata.xlsx')
        df.to_excel(excel_path, index=False)
        print(f"Preprocessing complete. Summary saved to: {excel_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess pediatric head CT DICOMs and extract Dw.")
    parser.add_argument("--dicom_dir", type=str, default="./data/raw_dicom", help="Path to root DICOM directory")
    parser.add_argument("--output_dir", type=str, default="./outputs", help="Path to save processed NPY and metadata")
    args = parser.parse_args()

    processor = PediatricHeadCTProcessor(args.dicom_dir, args.output_dir)
    processor.run()
