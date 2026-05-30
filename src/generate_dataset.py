from pathlib import Path

from circle_env import CircleUpperLowerEnv
from utils import save_to_csv


def main():
    RAW_DATA_PATH = Path("data/raw")
    RAW_DATA_PATH.mkdir(parents=True, exist_ok=True)

    N_TRAIN = 5000
    N_IMPOSSIBLE = 1000

    env = CircleUpperLowerEnv(seed=123)
    print(f"Initialized Environment: {env.get_metadata()['domain']}")

    print("Generating valid training data...")
    train_data = env.generate_valid_samples(N_TRAIN)
    save_to_csv(train_data, RAW_DATA_PATH, "train_valid")

    print("Generating impossible probe data...")
    imp_data = env.generate_impossible_probes(N_IMPOSSIBLE)
    save_to_csv(imp_data, RAW_DATA_PATH, "train_impossible")


if __name__ == "__main__":
    main()
