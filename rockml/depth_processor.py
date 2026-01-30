import numpy as np
import pandas as pd
import argparse
from pathlib import Path


class DepthProcessor():

    def __init__(
            self,
            depth_file_path,
            labels_file_path,
            output_dir_path="rockml/data/processed/"
    ):
        self.depth_file_path = Path(depth_file_path).resolve()
        self.labels_file_path = Path(labels_file_path).resolve()
        self.output_dir_path = Path(output_dir_path).resolve()

        base_depth = self.depth_file_path.stem
        base_label = self.labels_file_path.stem
        self.output_name_depths = base_depth + "_aligned.npy"
        self.output_name_labels = base_label + "_aligned.csv"

        if not self.depth_file_path.exists():
            raise FileNotFoundError(
                f"File not found: {self.depth_file_path}")

        if not self.labels_file_path.exists():
            raise FileNotFoundError(
                f"File not found: {self.labels_file_path}"
            )

    def apply_depth_shifts(self, depth_core, shifts):
        depth_aligned = depth_core.copy()
        for top, base, shift in shifts:
            mask = (depth_core >= top) & (depth_core <= base)
            depth_aligned[mask] += shift

        return depth_aligned

    def apply_depth_shifts_labels(self, labels_df, shifts):
        labels_aligned = labels_df.copy()
        print(labels_aligned["DEPTH"])
        for top, base, shift in shifts:
            mask = (labels_aligned["DEPTH"] >= top) & (
                labels_aligned["DEPTH"] <= base)
            affected = mask.sum()

            labels_aligned.loc[mask, "DEPTH"] += shift
            if affected == 0:
                print(
                    f"{self.labels_file_path} | {top}-{base} m | shift {shift} m | no data in range")
            else:
                print(
                    f"{self.labels_file_path} | {top}-{base} m | shift {shift} m | rows shifted: {affected}")
        return labels_aligned

    def input_shift_rules(self):
        shifts = []
        print("Enter depth shift rules (press Enter without input to finish):")

        while True:
            top = input("  Top depth (m): ")
            if top == "":
                break

            base = input("  Base depth (m): ")
            shift = input("  Shift value (m, + or -): ")

            try:
                top = float(top)
                base = float(base)
                shift = float(shift)
            except ValueError:
                print(" Invalid input, please enter numbers.")
                continue

            shifts.append((top, base, shift))
            print(f"Added rule: [{top}, {base}] -> shift {shift} m\n")

        return shifts

    def align_depth_file(self):
        depth_core = np.load(self.depth_file_path)
        try:
            labels_df = pd.read_csv(self.labels_file_path)
        except Exception as e:
            print(f" {self.labels_file_path}: failed to read ({e})")

        if "DEPTH" not in labels_df.columns:
            print(f"{self.labels_file_path}: missing DEPTH column")

        print(f"\nLoaded depth file: {self.depth_file_path}")
        print(f"\nLoaded csv file: {self.labels_file_path}")

        shifts = self.input_shift_rules()

        if len(shifts) == 0:
            print(" No shifts entered. Depth unchanged.")
            depth_aligned = depth_core
            labels_aligned = labels_df
        else:
            depth_aligned = self.apply_depth_shifts(depth_core, shifts)
            labels_aligned = self.apply_depth_shifts_labels(labels_df, shifts)

        self.output_dir_path.mkdir(parents=True, exist_ok=True)

        output_path_depths = self.output_dir_path.joinpath(
            self.output_name_depths)
        output_path_labels = self.output_dir_path.joinpath(
            self.output_name_labels)
        np.save(output_path_depths, depth_aligned)
        labels_aligned.to_csv(output_path_labels, index=False)

        print(
            f"Aligned depth saved to:\n./{output_path_depths}\n./{output_path_labels}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Depth alignment tool")

    parser.add_argument(
        "--input", required=True, help="Path to input depth.npy"
    )
    parser.add_argument(
        "--output_dir", required=True, help="Directory to save aligned depth"
    )
    parser.add_argument(
        "--output_name", default=None, help="Optional output filename"
    )

    args = parser.parse_args()

    dp = DepthProcessor(
        depth_file_path=args.input,
        output_dir_path=args.output_dir,
        output_name=args.output_name
    )

    dp.align_depth_file()
