import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")         
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from sklearn.model_selection import train_test_split
from sklearn.preprocessing    import StandardScaler
from sklearn.metrics          import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    ConfusionMatrixDisplay,
)

from pyod.models.auto_encoder import AutoEncoder

warnings.filterwarnings("ignore")  

DATASET_PATH    = "creditcard.csv" 
CONTAMINATION   = 0.01          
RANDOM_STATE    = 42
TEST_SIZE       = 0.20

HIDDEN_NEURON_LIST      = [64, 32]     

HIDDEN_ACTIVATION_NAME  = "relu"        
OPTIMIZER_NAME          = "adam"       
LEARNING_RATE           = 0.005         
EPOCH_NUM               = 30           
BATCH_SIZE              = 256          
DROPOUT_RATE            = 0.2           
BATCH_NORM              = True          
OPTIMIZER_PARAMS        = {"weight_decay": 1e-5}  
PREPROCESSING           = True         

OUTPUT_DIR = "outputs"                  #

def ensure_dir(path: str) -> None:
    # Creates a directory if it does not already exist.
    os.makedirs(path, exist_ok=True)


def save_fig(filename: str) -> None:
    # Saves the current Matplotlib figure and close it.
    dest = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(dest, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {dest}")


def load_data(path: str) -> pd.DataFrame:

    print("\n[1/6] Loading dataset ...")
    df = pd.read_csv(path)
    print(f"  Rows : {len(df):,}")
    print(f"  Cols : {df.shape[1]}")
    print(f"  Fraud: {df['Class'].sum():,}  "
          f"({df['Class'].mean() * 100:.4f} %)")
    return df


def preprocess(df: pd.DataFrame):
    print("\n[2/6] Pre-processing ...")

    scaler = StandardScaler()
    df["scaled_amount"] = scaler.fit_transform(df[["Amount"]])
    df["scaled_time"]   = scaler.fit_transform(df[["Time"]])

    # Drops originals and target; keep all V features + scaled cols
    feature_cols = (
        [c for c in df.columns if c.startswith("V")]
        + ["scaled_amount", "scaled_time"]
    )
    X = df[feature_cols].values
    y = df["Class"].values

    print(f"  Feature dimensions : {X.shape}")
    return X, y


def split_data(X: np.ndarray, y: np.ndarray):
    print("\n[3/6] Splitting data (80 % train / 20 % test) ...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size    = TEST_SIZE,
        stratify     = y,
        random_state = RANDOM_STATE,
    )
    print(f"  Train : {X_train.shape[0]:,} samples")
    print(f"  Test  : {X_test.shape[0]:,} samples")
    return X_train, X_test, y_train, y_test


def build_and_train_model(X_train: np.ndarray) -> AutoEncoder:
    print("\n[4/6] Building & training AutoEncoder ...")

    model = AutoEncoder(
        contamination          = CONTAMINATION,
        preprocessing          = PREPROCESSING,
        hidden_neuron_list     = HIDDEN_NEURON_LIST,    
        hidden_activation_name = HIDDEN_ACTIVATION_NAME, 
        optimizer_name         = OPTIMIZER_NAME,          
        optimizer_params       = OPTIMIZER_PARAMS,       
        lr                     = LEARNING_RATE,          
        epoch_num              = EPOCH_NUM,               
        batch_size             = BATCH_SIZE,             
        dropout_rate           = DROPOUT_RATE,            
        batch_norm             = BATCH_NORM,              
        random_state           = RANDOM_STATE,
        verbose                = 1,
    )

    model.fit(X_train)
    print("  Training complete.")
    return model

def evaluate(model: AutoEncoder,
             X_test: np.ndarray,
             y_test: np.ndarray) -> dict:
   
    print("\n[5/6] Evaluating model ...")

    scores = model.decision_function(X_test)   
    y_pred = model.predict(X_test)             

    # ROC-AUC uses continuous scores for a threshold-independent view
    auc = roc_auc_score(y_test, scores)

    print(f"\n  ROC-AUC Score : {auc:.4f}")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=["Legitimate", "Fraud"]))

    return {"scores": scores, "y_pred": y_pred, "auc": auc}

def plot_class_distribution(y: np.ndarray) -> None:
    # Bar chart of class imbalance in the full dataset.
    labels  = ["Legitimate", "Fraud"]
    counts  = [np.sum(y == 0), np.sum(y == 1)]
    colours = ["#2E86AB", "#E84855"]

    plt.figure(figsize=(6, 4))
    bars = plt.bar(labels, counts, color=colours, edgecolor="white", width=0.5)
    plt.title("Class Distribution (Full Dataset)", fontsize=14, fontweight="bold")
    plt.ylabel("Transaction Count")
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + max(counts) * 0.01,
                 f"{count:,}", ha="center", va="bottom", fontsize=11)
    plt.tight_layout()
    save_fig("class_distribution.png")


def plot_reconstruction_error(scores: np.ndarray,
                              y_test: np.ndarray) -> None:

    plt.figure(figsize=(9, 5))
    bins = np.linspace(scores.min(), np.percentile(scores, 99.5), 80)

    plt.hist(scores[y_test == 0], bins=bins, alpha=0.6,
             color="#2E86AB", label="Legitimate")
    plt.hist(scores[y_test == 1], bins=bins, alpha=0.8,
             color="#E84855", label="Fraud")

    plt.title("Reconstruction Error Distribution", fontsize=14, fontweight="bold")
    plt.xlabel("Anomaly Score (Reconstruction Error)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    save_fig("reconstruction_error.png")


def plot_confusion_matrix(y_test: np.ndarray,
                          y_pred: np.ndarray) -> None:
    cm  = confusion_matrix(y_test, y_pred)
    cmd = ConfusionMatrixDisplay(
        confusion_matrix = cm,
        display_labels   = ["Legitimate", "Fraud"],
    )
    fig, ax = plt.subplots(figsize=(6, 5))
    cmd.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    save_fig("confusion_matrix.png")


def plot_score_scatter(scores: np.ndarray,
                       y_test: np.ndarray) -> None:
    idx  = np.arange(len(scores))
    cols = np.where(y_test == 1, "#E84855", "#2E86AB")

    plt.figure(figsize=(12, 4))
    plt.scatter(idx, scores, c=cols, s=3, alpha=0.5)

    legitimate_patch = mpatches.Patch(color="#2E86AB", label="Legitimate")
    fraud_patch      = mpatches.Patch(color="#E84855", label="Fraud")
    plt.legend(handles=[legitimate_patch, fraud_patch])

    plt.title("Anomaly Scores per Test Sample", fontsize=14, fontweight="bold")
    plt.xlabel("Sample Index")
    plt.ylabel("Anomaly Score")
    plt.tight_layout()
    save_fig("score_scatter.png")


def main():
    print("=" * 60)
    print("  Fraud Detection — PyOD AutoEncoder")
    print("=" * 60)

    ensure_dir(OUTPUT_DIR)

    # --- Data pipeline ---
    df = load_data(DATASET_PATH)
    X, y  = preprocess(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # --- Training ---
    model   = build_and_train_model(X_train)

    # --- Evaluation ---
    results = evaluate(model, X_test, y_test)

    # --- Plots ---
    print("\n[6/6] Generating visualisations ...")
    plot_class_distribution(y)
    plot_reconstruction_error(results["scores"], y_test)
    plot_confusion_matrix(y_test, results["y_pred"])
    plot_score_scatter(results["scores"], y_test)

    print("\n" + "=" * 60)
    print(f"  Done!  ROC-AUC = {results['auc']:.4f}")
    print(f"  Plots saved to: ./{OUTPUT_DIR}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
