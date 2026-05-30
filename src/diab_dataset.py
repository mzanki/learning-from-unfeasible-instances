import os

import numpy as np
import openml
import pandas as pd


def get_diab_dataset(file_name="diabetes_data.csv"):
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


def validate_downloaded_dataset(file_path="diabetes_data.csv"):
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


def generate_impossible_dataset(output_file="diabetes_impossible.csv"):
    n_samples_per_rule = 500
    impossible_records = []

    def generate_base_patient():
        return {
            "Pregnancies": np.random.randint(0, 10),
            "Glucose": np.random.randint(70, 180),
            "BloodPressure": np.random.randint(60, 120),
            "SkinThickness": np.random.randint(10, 50),
            "Insulin": np.random.randint(15, 200),
            "BMI": np.random.uniform(18.5, 45.0),
            "DiabetesPedigreeFunction": np.random.uniform(0.1, 1.5),
            "Age": np.random.randint(21, 80),
            "Outcome": np.random.choice(["1", "0"]),
        }

    for _ in range(n_samples_per_rule):
        patient = generate_base_patient()
        patient["BMI"] = np.random.uniform(16.0, 50.0)
        patient["SkinThickness"] = 0
        patient["Rule_Broken"] = "Rule 1: BMI>15 & Skin=0"
        impossible_records.append(patient)

    for _ in range(n_samples_per_rule):
        patient = generate_base_patient()
        patient["Glucose"] = 0
        patient["Age"] = np.random.randint(21, 80)
        patient["Rule_Broken"] = "Rule 2: Glucose=0 & Alive"
        impossible_records.append(patient)

    for _ in range(n_samples_per_rule):
        patient = generate_base_patient()
        patient["Insulin"] = 0
        patient["Glucose"] = np.random.randint(70, 200)
        patient["Rule_Broken"] = "Rule 3: Insulin=0 & Glucose>0"
        impossible_records.append(patient)

    for _ in range(n_samples_per_rule):
        patient = generate_base_patient()
        patient["BloodPressure"] = 0
        patient["Age"] = np.random.randint(21, 80)
        patient["Rule_Broken"] = "Rule 4: BP=0 & Alive"
        impossible_records.append(patient)

    df_impossible = pd.DataFrame(impossible_records)
    df_export = df_impossible.drop(columns=["Rule_Broken"])
    df_export.to_csv(output_file, index=False)

    print(f"\nSuccessfully generated {len(df_export)} impossible patients!")
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    get_diab_dataset()

    validate_downloaded_dataset()

    generate_impossible_dataset()

    validate_downloaded_dataset(file_path="diabetes_impossible.csv")
