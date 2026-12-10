from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data_loader import load_data
from src.model import train

OUT = Path(__file__).resolve().parent / "outputs"


def main():
    OUT.mkdir(exist_ok=True)
    model, board, results = train(load_data())
    board.to_csv(OUT / "leaderboard.csv", index=False)
    results.to_csv(OUT / "results.csv", index=False)
    joblib.dump(model, OUT / "best_model.pkl")
    board.set_index("model").iloc[:, 1:3].plot.bar(rot=15, figsize=(8, 4))
    plt.tight_layout()
    plt.savefig(OUT / "model_comparison.png")
    plt.close()
    results[["actual", "predicted"]].plot.hist(alpha=0.5, figsize=(8, 4))
    plt.tight_layout()
    plt.savefig(OUT / "actual_vs_predicted.png")
    plt.close()
    print(board.to_string(index=False))


if __name__ == "__main__":
    main()
