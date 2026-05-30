"""
Sophisticated impossible-case generator for the diabetes domain (v3).

Differences from v1 (diab_dataset.py) and v2 (a_bit_more_realistic_diab_dataset.py):
- Candidate rows are drawn from a GaussianMixture fit on feasible feature space
  (realistic joint structure, not pure random, not feasible duplicates).
- Three severity levels — hard / medium / subtle — including multi-rule
  conjunctions and near-boundary violations.
- Severity + rules_broken recorded in a sidecar CSV so training can stay
  "blind" (main CSV has only the 9 standard columns) while evaluation can
  stratify results by how adversarial each impossible is.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KernelDensity

FEATURE_COLS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET_COL = "Outcome"

RULES = {
    1: ("SkinThickness", "BMI", "gt", 15.0),  # Skin=0 & BMI>15
    2: ("Glucose", "Age", "gt", 0.0),  # Glucose=0 & Age>0
    3: ("Insulin", "Glucose", "gt", 0.0),  # Insulin=0 & Glucose>0
    4: ("BloodPressure", "Age", "gt", 0.0),  # BP=0 & Age>0
}


def _load_clean_feasible(input_file: Path) -> pd.DataFrame:
    df = pd.read_csv(input_file)
    mask_violations = (
        ((df["SkinThickness"] == 0) & (df["BMI"] > 15))
        | ((df["Glucose"] == 0) & (df["Age"] > 0))
        | ((df["Insulin"] == 0) & (df["Glucose"] > 0))
        | ((df["BloodPressure"] == 0) & (df["Age"] > 0))
    )
    clean = df.loc[~mask_violations].reset_index(drop=True)
    print(
        f"Loaded {len(df)} rows from {input_file.name}; "
        f"{mask_violations.sum()} already violated rules, "
        f"using {len(clean)} clean rows for fitting."
    )
    return clean


def _fit_gmm(
    clean: pd.DataFrame, n_components: int, random_state: int
) -> GaussianMixture:
    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        random_state=random_state,
        reg_covar=1e-3,
    )
    gmm.fit(clean[FEATURE_COLS].values)
    return gmm


def _fit_marginal_kdes(clean: pd.DataFrame) -> dict[str, KernelDensity]:
    kdes = {}
    for col in FEATURE_COLS:
        values = clean[col].values.reshape(-1, 1).astype(float)
        kde = KernelDensity(kernel="gaussian", bandwidth="scott")
        kde.fit(values)
        kdes[col] = kde
    return kdes


def _sample_from_kde(
    kde: KernelDensity, rng: np.random.Generator, low: float, high: float
) -> float:
    for _ in range(20):
        val = float(kde.sample(1, random_state=rng.integers(0, 2**31 - 1))[0, 0])
        if low <= val <= high:
            return val
    return float(np.clip(val, low, high))


def _clip_to_ranges(row: dict, ranges: dict[str, tuple[float, float]]) -> dict:
    for col, (lo, hi) in ranges.items():
        row[col] = float(np.clip(row[col], lo, hi))
    row["Pregnancies"] = int(round(row["Pregnancies"]))
    row["Glucose"] = int(round(row["Glucose"]))
    row["BloodPressure"] = int(round(row["BloodPressure"]))
    row["SkinThickness"] = int(round(row["SkinThickness"]))
    row["Insulin"] = int(round(row["Insulin"]))
    row["Age"] = int(round(row["Age"]))
    return row


def _row_satisfies_rule(row: dict, rule_id: int) -> bool:
    trigger, partner, op, thresh = RULES[rule_id]
    if op == "gt":
        return row[trigger] == 0 and row[partner] > thresh
    return False


def _apply_hard(row: dict, rng: np.random.Generator, ranges) -> tuple[dict, list[int]]:
    rule_id = int(rng.choice([1, 2, 3, 4]))
    trigger, partner, _, thresh = RULES[rule_id]
    row[trigger] = 0
    for _ in range(5):
        if row[partner] > thresh:
            break
        lo, hi = ranges[partner]
        row[partner] = float(rng.uniform(max(thresh + 0.1, lo), hi))
    row[partner] = float(max(row[partner], thresh + 0.1))
    return row, [rule_id]


def _apply_medium(row, rng, ranges, kdes) -> tuple[dict, list[int]]:
    rule_id = int(rng.choice([1, 2, 3, 4]))
    trigger, partner, _, thresh = RULES[rule_id]
    row[trigger] = 0
    lo, hi = ranges[partner]
    lo_adj = max(lo, thresh + 0.1)
    for _ in range(20):
        val = _sample_from_kde(kdes[partner], rng, lo_adj, hi)
        if val > thresh:
            row[partner] = val
            break
    else:
        row[partner] = float(max(row[partner], thresh + 0.1))
    return row, [rule_id]


def _apply_subtle(row, rng, ranges) -> tuple[dict, list[int]]:
    flavor = rng.random()
    if flavor < 0.5:
        rule_id = int(rng.choice([1, 2, 3, 4]))
        trigger, partner, _, thresh = RULES[rule_id]
        row[trigger] = 0
        epsilon = float(rng.uniform(0.05, 1.0))
        row[partner] = float(thresh + epsilon)
        return row, [rule_id]
    k = int(rng.choice([2, 3]))
    rule_ids = list(rng.choice([1, 2, 3, 4], size=k, replace=False))
    for rule_id in rule_ids:
        trigger, partner, _, thresh = RULES[rule_id]
        row[trigger] = 0
        lo, hi = ranges[partner]
        if row[partner] <= thresh:
            row[partner] = float(rng.uniform(max(thresh + 0.1, lo), hi))
    return row, [int(r) for r in rule_ids]


def _severity_counts(
    total: int, shares: tuple[float, float, float]
) -> tuple[int, int, int]:
    n_hard = int(round(total * shares[0]))
    n_medium = int(round(total * shares[1]))
    n_subtle = total - n_hard - n_medium
    return n_hard, n_medium, n_subtle


def generate_v3(
    input_file: Path,
    output_file: Path,
    meta_file: Path,
    size_multiplier: float = 3.0,
    shares: tuple[float, float, float] = (0.4, 0.4, 0.2),
    random_state: int = 42,
    n_gmm_components: int = 5,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    clean = _load_clean_feasible(input_file)
    n_total = int(round(len(clean) * size_multiplier))

    ranges: dict[str, tuple[float, float]] = {
        col: (float(clean[col].min()), float(clean[col].max())) for col in FEATURE_COLS
    }
    ranges["SkinThickness"] = (0.0, ranges["SkinThickness"][1])
    ranges["Glucose"] = (0.0, ranges["Glucose"][1])
    ranges["Insulin"] = (0.0, ranges["Insulin"][1])
    ranges["BloodPressure"] = (0.0, ranges["BloodPressure"][1])

    gmm = _fit_gmm(clean, n_gmm_components, random_state)
    kdes = _fit_marginal_kdes(clean)

    n_hard, n_medium, n_subtle = _severity_counts(n_total, shares)
    plan = (
        [("hard", _apply_hard)] * n_hard
        + [("medium", _apply_medium)] * n_medium
        + [("subtle", _apply_subtle)] * n_subtle
    )
    rng.shuffle(plan)

    samples_needed = len(plan)
    raw_candidates, _ = gmm.sample(samples_needed * 2)
    rng.shuffle(raw_candidates)
    cand_iter = iter(raw_candidates)

    records = []
    meta = []
    for severity, fn in plan:
        for _ in range(10):
            try:
                base = next(cand_iter)
            except StopIteration:
                extra, _ = gmm.sample(samples_needed)
                cand_iter = iter(extra)
                base = next(cand_iter)
            row = {col: float(v) for col, v in zip(FEATURE_COLS, base, strict=True)}
            row = _clip_to_ranges(row, ranges)

            if fn is _apply_hard:
                row, rules_broken = _apply_hard(row, rng, ranges)
            elif fn is _apply_medium:
                row, rules_broken = _apply_medium(row, rng, ranges, kdes)
            else:
                row, rules_broken = _apply_subtle(row, rng, ranges)

            row = _clip_to_ranges(row, ranges)
            if any(_row_satisfies_rule(row, r) for r in rules_broken):
                break
        else:
            continue

        row[TARGET_COL] = int(rng.integers(0, 2))
        records.append(row)
        meta.append(
            {
                "severity": severity,
                "rules_broken": ",".join(str(r) for r in rules_broken),
                "n_rules_broken": len(rules_broken),
            }
        )

    df_imp = pd.DataFrame(records, columns=[*FEATURE_COLS, TARGET_COL])
    df_meta = pd.DataFrame(meta)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    df_imp.to_csv(output_file, index=False)
    df_meta.to_csv(meta_file, index=False)
    print(f"Wrote {len(df_imp)} impossible rows to {output_file}")
    print(f"Wrote severity metadata to {meta_file}")
    return df_imp


def validate(output_file: Path, meta_file: Path) -> None:
    df = pd.read_csv(output_file)
    meta = pd.read_csv(meta_file)
    print(f"\n--- Validation for {output_file.name} ---")
    print(f"Total rows: {len(df)}")

    mask1 = (df["SkinThickness"] == 0) & (df["BMI"] > 15)
    mask2 = (df["Glucose"] == 0) & (df["Age"] > 0)
    mask3 = (df["Insulin"] == 0) & (df["Glucose"] > 0)
    mask4 = (df["BloodPressure"] == 0) & (df["Age"] > 0)
    any_violation = mask1 | mask2 | mask3 | mask4

    print(f"Rule 1 (Skin=0 & BMI>15): {mask1.sum()}")
    print(f"Rule 2 (Glucose=0 & Age>0): {mask2.sum()}")
    print(f"Rule 3 (Insulin=0 & Glucose>0): {mask3.sum()}")
    print(f"Rule 4 (BP=0 & Age>0): {mask4.sum()}")
    print(
        f"Rows violating >=1 rule: {any_violation.sum()}  ({100*any_violation.mean():.1f}%)"
    )
    print(
        f"Multi-rule rows (>=2 rules): {(mask1.astype(int)+mask2.astype(int)+mask3.astype(int)+mask4.astype(int) >= 2).sum()}"
    )

    print("\nSeverity distribution:")
    print(meta["severity"].value_counts(normalize=True).round(3).to_string())
    print("\nn_rules_broken distribution:")
    print(meta["n_rules_broken"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / "data" / "raw" / "diabetes_data.csv"
    output_path = project_root / "data" / "raw" / "diabetes_impossible_3.csv"
    meta_path = project_root / "data" / "raw" / "diabetes_impossible_3_meta.csv"

    generate_v3(
        input_file=input_path,
        output_file=output_path,
        meta_file=meta_path,
        size_multiplier=3.0,
        shares=(0.4, 0.4, 0.2),
        random_state=42,
        n_gmm_components=5,
    )
    validate(output_path, meta_path)
