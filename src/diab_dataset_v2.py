import os

import numpy as np
import openml
import pandas as pd


def get_diab_dataset(file_name="diabetes_data_2.csv"):
    if os.path.exists(file_name):
        print(f"Dataset '{file_name}' already exists. Skipping download.")
        return

    print("Downloading dataset (ID 43483) from OpenML...")
    dataset = openml.datasets.get_dataset(43483)

    X_real, y_real, categorical_indicator, attribute_names = dataset.get_data(
        dataset_format="dataframe", target=dataset.default_target_attribute
    )

    if y_real is not None:
        y_df = pd.DataFrame(y_real, columns=[dataset.default_target_attribute])
        df_real = pd.concat([X_real, y_df], axis=1)
    else:
        df_real = X_real

    df_real.to_csv(file_name, index=False)
    print(f"Success! The dataset has been saved as '{file_name}'")


def validate_downloaded_dataset(file_path="diabetes_data_2.csv"):
    df_real = pd.read_csv(file_path)

    print(f"\n--- Auditing Biological Rules for: {file_path} ---")
    print(f"Total patients in dataset: {len(df_real)}")

    mask_rule_1 = (df_real["SkinThickness"] == 0) & (df_real["BMI"] > 15)
    mask_rule_2 = (df_real["Glucose"] == 0) & (df_real["Age"] > 0)
    mask_rule_3 = (df_real["Insulin"] == 0) & (df_real["Glucose"] > 0)
    mask_rule_4 = (df_real["BloodPressure"] == 0) & (df_real["Age"] > 0)

    print(f"Rule 1 Violations (Skin=0, BMI>15): {mask_rule_1.sum()}")
    print(f"Rule 2 Violations (Glucose=0, Alive): {mask_rule_2.sum()}")
    print(f"Rule 3 Violations (Insulin=0, Glucose>0): {mask_rule_3.sum()}")
    print(f"Rule 4 Violations (BP=0, Alive): {mask_rule_4.sum()}")

    total_violations_mask = mask_rule_1 | mask_rule_2 | mask_rule_3 | mask_rule_4
    total_corrupted_patients = df_real[total_violations_mask]
    contamination_rate = len(total_corrupted_patients) / len(df_real)

    print(f"Total Corrupted Patients: {len(total_corrupted_patients)}")
    print(f"Overall Contamination Rate: {contamination_rate:.2%}")

    if len(total_corrupted_patients) > 0 and len(total_corrupted_patients) < len(
        df_real
    ):
        print("\nSample of corrupted records found:")
        print(
            total_corrupted_patients[
                ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
            ].head()
        )

    return total_violations_mask


def generate_realistic_impossible_dataset(
    input_file="diabetes_data_2.csv", output_file="diabetes_impossible_2.csv"
):
    df_real = pd.read_csv(input_file)
    impossible_records = []

    rules = [1, 2, 3, 4]

    for row in df_real.to_dict("records"):
        # Shuffle rules to avoid heavily biasing towards Rule 1
        np.random.shuffle(rules)

        for rule in rules:
            if rule == 1:
                # Rule 1: Skin=0 & BMI>15
                if row["SkinThickness"] == 0 or row["BMI"] > 15:
                    if row["SkinThickness"] == 0:
                        if row["BMI"] <= 15:
                            row["BMI"] = np.random.uniform(15.1, 50.0)
                    else:
                        row["SkinThickness"] = 0
                    break
            elif rule == 2:
                # Rule 2: Glucose=0 & Age>0
                if row["Glucose"] == 0 or row["Age"] > 0:
                    if row["Glucose"] == 0:
                        if row["Age"] <= 0:
                            row["Age"] = np.random.randint(21, 80)
                    else:
                        row["Glucose"] = 0
                    break
            elif rule == 3:
                # Rule 3: Insulin=0 & Glucose>0
                if row["Insulin"] == 0 or row["Glucose"] > 0:
                    if row["Insulin"] == 0:
                        if row["Glucose"] <= 0:
                            row["Glucose"] = np.random.randint(70, 200)
                    else:
                        row["Insulin"] = 0
                    break
            elif rule == 4:
                # Rule 4: BloodPressure=0 & Age>0
                if row["BloodPressure"] == 0 or row["Age"] > 0:
                    if row["BloodPressure"] == 0:
                        if row["Age"] <= 0:
                            row["Age"] = np.random.randint(21, 80)
                    else:
                        row["BloodPressure"] = 0
                    break

        impossible_records.append(row)

    df_impossible = pd.DataFrame(impossible_records)
    df_impossible.to_csv(output_file, index=False)

    print(
        f"\nSuccessfully generated {len(df_impossible)} realistic impossible patients!"
    )
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    get_diab_dataset()

    validate_downloaded_dataset()

    generate_realistic_impossible_dataset()

    validate_downloaded_dataset(file_path="diabetes_impossible_2.csv")
