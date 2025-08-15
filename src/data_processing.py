# data_processing.py
import csv
import os
import random
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from config import CONFIG

def set_seed(seed: int) -> None:
    """Fixed random seed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class DataProcessor:
    """DataProcessor for multi-label classification."""
    def __init__(self,
                 train_input=CONFIG["train_csv"],
                 train_output=CONFIG["train_cleaned_csv"],
                 test_input=CONFIG["test_csv"],
                 test_output=CONFIG["test_cleaned_csv"],
                 data_folder=CONFIG["data_dir"],
                 train_cols=3,
                 test_cols=2):
        self.train_input = train_input
        self.train_output = train_output
        self.test_input = test_input
        self.test_output = test_output
        self.data_folder = data_folder
        self.train_cols = train_cols
        self.test_cols = test_cols
        self.problematic_lines = CONFIG["problematic_lines"]

    def validate_file(self, file_path: str) -> bool:
        """Check if file exists and if its end with csv"""
        if not os.path.exists(file_path):
            print(f"Error: File not found: {file_path}")
            return False
        if not file_path.endswith(".csv"):
            print(f"Error: File is not a CSV: {file_path}")
            return False
        return True

    def read_csv_file(self, file_path: str):
        """Read CSV"""
        with open(file_path, "r", newline="", encoding="utf-8") as file:
            reader = csv.reader(file, quoting=csv.QUOTE_ALL, escapechar="\\")
            header = next(reader)
            rows = [row for row in reader]
        print(f"Read {len(rows)} rows from {file_path}")
        return header, rows

    def clean_row(self, row: list, line_num: int, expected_cols: int, is_train: bool):
        """Clean single row"""
        if line_num in self.problematic_lines or len(row) > expected_cols:
            if is_train:
                image_id, labels, *caption_parts = row
                labels = " ".join(label.strip() for label in labels.split(",") if label.strip())
                cleaned_row = [image_id, labels, ",".join(caption_parts)]
            else:
                image_id, *caption_parts = row
                cleaned_row = [image_id, ",".join(caption_parts)]
            return cleaned_row, f"Fixed field count (was {len(row)})"

        if len(row) < expected_cols:
            return row, f"Wrong field count ({len(row)})"
        if not row[0].endswith(".jpg"):
            return row, "Invalid jpg_id"

        if is_train:
            labels = " ".join(label.strip() for label in row[1].split(",") if label.strip())
            row[1] = labels
            if not labels.strip():
                return row, "Empty labels"
        elif not row[1].strip():
            return row, "Empty caption"

        return row, ""

    def clean_csv_data(self, header: list, rows: list, expected_cols: int, is_train: bool):
        """Batch cleaning"""
        cleaned_rows = []
        problematic_rows = []
        if not is_train:
            header = [col for col in header if col != "Labels"]
            expected_cols = 2

        for i, row in enumerate(rows, 2):
            if not is_train and len(row) > 2:
                row = [row[0], ",".join(row[1:])]
            cleaned_row, reason = self.clean_row(row, i, expected_cols, is_train)
            if reason:
                problematic_rows.append((i, row, reason))
                if "Fixed" in reason:
                    cleaned_rows.append(cleaned_row)
            else:
                cleaned_rows.append(cleaned_row)

        print(f"Problematic rows found: {len(problematic_rows)}")
        for line_num, row, reason in problematic_rows:
            print(f"Line {line_num}: {row} | Reason: {reason}")

        return cleaned_rows, problematic_rows

    def write_csv_file(self, file_path: str, header: list, rows: list) -> None:
        """Write CSV"""
        with open(file_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, quoting=csv.QUOTE_ALL, escapechar="\\")
            writer.writerow(header)
            writer.writerows(rows)
        print(f"Cleaned data written to {file_path}")

    def check_file_shape(self, file_path: str):
        """CSV shape"""
        df = pd.read_csv(file_path, quoting=csv.QUOTE_ALL, escapechar="\\", encoding="utf-8")
        print(f"{file_path} shape: {df.shape[0]} rows, {df.shape[1]} columns")
        print(f"Columns: {df.columns.tolist()}")
        return df.shape[0], df.shape[1]

    def process_csv(self, input_file: str, output_file: str, expected_cols: int, is_train: bool):
        """Process single CSV"""
        if not self.validate_file(input_file):
            return
        header, rows = self.read_csv_file(input_file)
        cleaned_rows, _ = self.clean_csv_data(header, rows, expected_cols, is_train)
        self.write_csv_file(output_file, header, cleaned_rows)
        self.check_file_shape(output_file)

    def load_csv_data(self, csv_file: str, has_labels: bool = True):
        """Load data from csv file"""
        data = []
        with open(csv_file, newline="", encoding="utf-8") as file:
            reader = csv.reader(file)
            next(reader)
            for row in reader:
                if has_labels and len(row) >= 3:
                    data.append({"image_id": row[0], "labels": row[1], "caption": row[2]})
                elif not has_labels and len(row) >= 2:
                    data.append({"image_id": row[0], "labels": None, "caption": row[1]})
        return data

    def match_images_to_ids(self):
        """Match images to ids"""
        if not os.path.exists(self.data_folder):
            print(f"Error: {self.data_folder} folder not found")
            return []
        if not self.validate_file(self.train_output) or not self.validate_file(self.test_output):
            return []

        train_data = self.load_csv_data(self.train_output, has_labels=True)
        test_data = self.load_csv_data(self.test_output, has_labels=False)
        all_data = train_data + test_data
        print(f"Loaded {len(train_data)} train rows, {len(test_data)} test rows")

        matched_images = []
        for entry in all_data:
            image_path = os.path.join(self.data_folder, entry["image_id"])
            if os.path.exists(image_path):
                matched_images.append({**entry, "image_path": image_path})
            else:
                print(f"Warning: Image {image_path} not found")

        print(f"Matched {len(matched_images)} images")
        return matched_images

    def display_label_distribution(self, matched_images: list):
        """Draw label distribution"""
        train_images = [entry for entry in matched_images if entry["labels"] is not None]
        if not train_images:
            print("No training images with labels found")
            return

        label_counts = Counter()
        for entry in train_images:
            if entry["labels"]:
                labels = [int(label) for label in entry["labels"].split() if label.strip()]
                label_counts.update(labels)

        valid_labels = [i for i in range(1, 20) if i != 12]
        counts = [label_counts.get(label, 0) for label in valid_labels]

        plt.figure(figsize=(10, 6))
        plt.bar(valid_labels, counts, color="seagreen")
        plt.xlabel("Label")
        plt.ylabel("Frequency")
        plt.title("Label Distribution for Training Data")
        plt.xticks(valid_labels)
        plt.grid(axis="y", linestyle="--", alpha=0.7)
        plt.savefig(CONFIG["label_distribution_plot"])
        plt.close()
        print(f"Saved label distribution to {CONFIG['label_distribution_plot']}")

    def process_and_visualize(self):
        """Perform data processing + visualization"""
        print("Processing train CSV...")
        self.process_csv(self.train_input, self.train_output, self.train_cols, is_train=True)
        print("Processing test CSV...")
        self.process_csv(self.test_input, self.test_output, self.test_cols, is_train=False)
        print("\nMatching images...")
        matched_images = self.match_images_to_ids()
        print("\nDisplaying label distribution...")
        self.display_label_distribution(matched_images)

if __name__ == "__main__":
    os.makedirs("output", exist_ok=True)
    set_seed(CONFIG["seed"])
    processor = DataProcessor()
    processor.process_and_visualize()
