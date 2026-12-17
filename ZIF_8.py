import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

from baybe import Campaign
from baybe import active_settings
from baybe.parameters import NumericalDiscreteParameter
from baybe.parameters import CategoricalParameter
from baybe.searchspace import SearchSpace
from baybe.targets import NumericalTarget 
from baybe.recommenders import BotorchRecommender, RandomRecommender, TwoPhaseMetaRecommender
from baybe.objectives import ParetoObjective

# 1 — SETTINGS 
# =============================================================================
BATCH_SIZE         = 9      # how many experiments per round
SWITCH_AFTER       = 9      # Number of MEASUREMENTS (not rounds) before Bayesian BO takes over (9 = 1 round of 9)
RANDOM_SEED        = 2103     # Global BayBE RNG seed for reproducible recommendations
BASE_DIR          = "/Users/kayabdulhakeem/ZIF_8"   # change if your folder differs
CHECKPOINT_FILE   = os.path.join(BASE_DIR, "ZIF_8_checkpoint.json")
MEASUREMENTS_FILE = os.path.join(BASE_DIR, "ZIF_8_measurements.csv")
CONVERGENCE_ROUNDS = 3      # rounds with no new Pareto points to trigger stop
CONVERGENCE_DELTA  = 0      # minimum new Pareto points to count as progress


def apply_global_seed() -> None:
    """Apply one global seed so BayBE RNG behaviour is deterministic per run."""
    active_settings.random_seed = RANDOM_SEED

# 2. # STEP 2 — BUILD THE CAMPAIGN
#           Parameters -> Targets -> Objective -> Recommender -> Campaign
def build_campaign() -> Campaign:
     # 2a. Parameters
    parameters = [
        CategoricalParameter(
            name="Salt",
            values=["Acetate", "Nitrate", "Chloride"],
        ),
        NumericalDiscreteParameter(
            name="Ratio",
            values=list(np.round(np.linspace(1, 5, 9 ),2)),
            tolerance=0.01,
        ),
        NumericalDiscreteParameter(
            name="Concentration",
            values=list(np.round(np.linspace(0.05, 0.15, 11 ),2)),
            tolerance=0.001,
        ),
            ]
    # 2b. Targets — no bounds or transformation needed for ParetoObjective
    targets = [
        NumericalTarget(name="RME",  minimize=False),
        NumericalTarget(name="SI", minimize=True),
    ]
 
    # 2c. Objective — Pareto, no weights required
    objective = ParetoObjective(targets=targets)
 
    # 2d. Recommender — space-filling first, then Bayesian BO
    recommender = TwoPhaseMetaRecommender(
        initial_recommender=RandomRecommender(),
        recommender=BotorchRecommender(),
        switch_after=SWITCH_AFTER,)
    # 2e. Campaign
    return Campaign(
        searchspace=SearchSpace.from_product(parameters=parameters),
        objective=objective,
        recommender=recommender,
    )
# =============================================================================
# PARETO RANKING- assigns a rank to each point based on how many others dominate it (rank 1 = non-dominated)
# =============================================================================
def compute_pareto_rank(df: pd.DataFrame) -> pd.Series:
    # Ranks experiments by dominance — Rank 1 experiments are the best trade-offs
    # where no other experiment is better on all targets simultaneously.
    rme, si = df["RME"].values, df["SI"].values
    ranks, remaining, current_rank = np.zeros(len(df), dtype=int), list(range(len(df))), 1

    while remaining:
        front = [
            i for i in remaining
            if not any(
                rme[j]  >= rme[i]  and si[j] <= si[i] and
                (rme[j] >  rme[i]  or  si[j] <  si[i])
                for j in remaining if i != j
            )
        ]
        for i in front:
            ranks[i] = current_rank
        remaining    = [i for i in remaining if i not in front]
        current_rank += 1

    return pd.Series(ranks, index=df.index)
 
 
# =============================================================================
# CONVERGENCE- checks if the Pareto front has stabilized over the last few rounds (no new points added)
# =============================================================================
def check_convergence(history: pd.DataFrame) -> tuple:
    rounds = sorted(history["Round"].unique())
    if len(rounds) < CONVERGENCE_ROUNDS + 1:
        return False, f"Need {CONVERGENCE_ROUNDS + 1 - len(rounds)} more round(s) before assessment."
 
    counts = [(history[history["Round"] <= r]["Pareto_Rank"] == 1).sum() for r in rounds]
    growth = counts[-1] - counts[-CONVERGENCE_ROUNDS - 1]
    if growth <= CONVERGENCE_DELTA:
        return True, f"Pareto front stable over last {CONVERGENCE_ROUNDS} rounds ({counts[-CONVERGENCE_ROUNDS-1]} → {counts[-1]} points)."
    return False, f"Still growing — {growth} new Pareto point(s) over last {CONVERGENCE_ROUNDS} rounds."
 
 
# =============================================================================
# CHECKPOINT- saves the campaign state and measurement history to resume later if needed
# =============================================================================
def save_checkpoint(campaign: Campaign, history: pd.DataFrame) -> None:
    with open(CHECKPOINT_FILE, "w") as f:
        f.write(campaign.to_json())
    history.to_csv(MEASUREMENTS_FILE, index=False)
 
 
def load_checkpoint() -> tuple:
    # The campaign JSON already contains all measurements, so they must NOT be
    # re-added here (doing so duplicates every data point in the GP model).
    with open(CHECKPOINT_FILE, "r") as f:
        campaign = Campaign.from_json(f.read())
    print(f"  {len(campaign.measurements)} measurements restored from checkpoint.")
    if os.path.exists(MEASUREMENTS_FILE):
        history = pd.read_csv(MEASUREMENTS_FILE)
        print(f"  {len(history)} history rows restored from {MEASUREMENTS_FILE}")
    else:
        history = pd.DataFrame()
        print("  Warning: measurements file not found — history will be empty.")
    return campaign, history
 
 
# =============================================================================
# PLOT- visualizes the Pareto front and progress over rounds, highlighting Pareto points
# =============================================================================
def save_plot(history: pd.DataFrame, round_num: int) -> str:
    if len(history) < 2:
        return ""
 
    pareto     = history[history["Pareto_Rank"] == 1]
    non_pareto = history[history["Pareto_Rank"] >  1]
    fig        = plt.figure(figsize=(16, 10))
    fig.suptitle(f"ZIF_8 BayBE Progress — Round {round_num}", fontsize=13, fontweight="bold")
    gs         = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)  # top row: 3 panels; bottom row: 2 objectives
 
    # Panel 1 — RME vs SI Pareto front
    ax = fig.add_subplot(gs[0, 0])
    if len(non_pareto):
        ax.scatter(non_pareto["RME"], non_pareto["SI"],
                   c="lightgrey", s=60, edgecolors="k", lw=0.4, label="Non-Pareto")
    ax.scatter(pareto["RME"], pareto["SI"],
               c="red", s=120, marker="*", edgecolors="k", lw=0.5,
               label=f"Pareto ({len(pareto)})")
    ax.set_xlabel("RME ↑"); ax.set_ylabel("SI ↓")
    ax.set_title("RME vs SI"); ax.legend(fontsize=8)

    # Panel 2 — Parameter space coloured by RME
    ax = fig.add_subplot(gs[0, 1])
    if len(non_pareto):
        ax.scatter(non_pareto["Ratio"], non_pareto["Concentration"],
                   c="lightgrey", s=60, edgecolors="k", lw=0.4, label="Non-Pareto")
    sc = ax.scatter(pareto["Ratio"], pareto["Concentration"],
                    c=pareto["RME"], cmap="viridis",
                    s=120, marker="*", edgecolors="k", lw=0.5, label="Pareto")
    plt.colorbar(sc, ax=ax, label="RME ↑")
    ax.set_xlabel("Ratio"); ax.set_ylabel("Concentration")
    ax.set_title("Parameter Space\n(colour = RME)"); ax.legend(fontsize=8)

    # Panel 3 — Pareto front growth
    ax = fig.add_subplot(gs[0, 2])
    rounds = sorted(history["Round"].unique())
    counts = [(history[history["Round"] <= r]["Pareto_Rank"] == 1).sum() for r in rounds]
    ax.plot(rounds, counts, marker="o", color="#4C72B0", lw=2)
    ax.fill_between(rounds, counts, alpha=0.15, color="#4C72B0")
    ax.set_xlabel("Round"); ax.set_ylabel("Pareto Points")
    ax.set_title("Pareto Front Growth\n(flat = converging)"); ax.grid(True, alpha=0.3)

    for i, (col, label, color) in enumerate([
        ("RME",  "RME ↑",   "#2ca02c"),
        ("SI",   "SI ↓",    "#9467bd"),
    ]):
        ax = fig.add_subplot(gs[1, i])
        m  = history.groupby("Round")[col].mean()
        s  = history.groupby("Round")[col].std().fillna(0)
        ax.scatter(pareto["Round"], pareto[col], c="red", s=80, marker="*", zorder=4, label="Pareto")
        ax.plot(m.index, m.values, marker="o", color=color, lw=2, label="Mean")
        ax.fill_between(m.index, m - s, m + s, alpha=0.2, color=color)
        ax.set_title(label); ax.set_xlabel("Round")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=7)
 
    path = os.path.join(BASE_DIR, f"ZIF_8_progress_round_{round_num:02d}.png")
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    return path
# =============================================================================
# LOAD RESULTS FROM CSV - allows users to input measurements via a CSV file instead of manual entry (optional)
# ============================================================================= 
def load_results_from_csv(filepath: str) -> pd.DataFrame:
    """Load measurements from CSV, skipping rows with blank target cells (failed experiments)."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"File not found: '{filepath}'\n"
            f"  Check the filename includes the .csv extension."
        )
    df       = pd.read_csv(filepath)
    # Drop stray index columns ("index" / "Unnamed: 0" from the saved recommendations CSV)
    df       = df.loc[:, ~(df.columns.str.startswith("Unnamed") | (df.columns == "index"))]
    required = ["Salt", "Ratio", "Concentration", "RME", "SI"]
    missing  = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")

    # Drop rows where any target is blank (failed experiments)
    targets  = ["RME", "SI"]
    df_clean = df.dropna(subset=targets).copy()
    n_failed = len(df) - len(df_clean)
    print(f"  {len(df_clean)} of {len(df)} experiments loaded "
          f"({n_failed} skipped — no result).")
    return df_clean
 
# =============================================================================
# DISPLAY FORMAT - scientific notation for very small values so they don't print as 0.000
# =============================================================================
def fmt_float(x: float) -> str:
    return f"{x:.3e}" if x != 0 and abs(x) < 0.001 else f"{x:.3f}"


# =============================================================================
# RECOMMENDATION SAVE / LOAD - saves recommendations to CSV and reloads on resume
# =============================================================================
def save_recommendations(candidates: pd.DataFrame, round_num: int) -> str:
    path = os.path.join(BASE_DIR, f"ZIF_8_round_{round_num}_experiments.csv")
    candidates.to_csv(path, index=True)
    return path


def load_recommendations(round_num: int) -> pd.DataFrame:
    path = os.path.join(BASE_DIR, f"ZIF_8_round_{round_num}_experiments.csv")
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0)
    return None


# =============================================================================
# MAIN LOOP- runs the campaign, handles user input, checks convergence, and saves progress
# =============================================================================
def main():
    # Apply a fixed global seed before any campaign/recommender interaction.
    apply_global_seed()

    # Ensure save folder exists and confirm location
    os.makedirs(BASE_DIR, exist_ok=True)
    print(f"\n  Files saving to: {BASE_DIR}")

    print("\n" + "=" * 58)
    print("  BayBE ZIF_8 Optimisation — Pareto Objective")
    print("=" * 58)
 
    if os.path.exists(CHECKPOINT_FILE):
        if input("\n  Checkpoint found. Resume? (y/n): ").strip().lower() == "y":
            campaign, history = load_checkpoint()

            # If measurements file is missing, reload from Round 1 results CSV
            if len(history) == 0:
                print("\n  No measurements found — reloading Round 1 results.")
                filepath = input("  Enter Round 1 results CSV filepath: ").strip()
                try:
                    round1 = load_results_from_csv(filepath)
                    round1["Round"] = 1
                    round1["Pareto_Rank"] = compute_pareto_rank(round1)
                    history = round1.copy()
                    # Only add to the campaign if the checkpoint doesn't already hold them
                    if len(campaign.measurements) == 0:
                        campaign.add_measurements(
                            round1.drop(columns=["Round", "Pareto_Rank"], errors="ignore")
                        )
                    save_checkpoint(campaign, history)
                    print(f"  {len(history)} measurements restored.")
                    round_num = 2
                except Exception as e:
                    print(f"  Error: {e}")
                    return
            else:
                round_num = int(history["Round"].max()) + 1
                print(f"  Resumed — {len(history)} measurements, Round {round_num}.")
        else:
            campaign, history, round_num = build_campaign(), pd.DataFrame(), 1
            print("\n  Starting fresh campaign.")
    else:
        campaign, history, round_num = build_campaign(), pd.DataFrame(), 1
        print("\n  Starting fresh campaign.")
 
    while True:
        print(f"\n{'=' * 58}\n  ROUND {round_num}\n{'=' * 58}")
 
        # Convergence check
        if len(history) > 0:
            converged, msg = check_convergence(history)
            print(f"\n  Convergence: {msg}")
            if converged:
                front = history[history["Pareto_Rank"] == 1].sort_values("RME", ascending=False)
                print(f"\n  Pareto front ({len(front)} points):\n")
                print(front[["Salt","Ratio","Concentration",
                              "RME","SI"]].to_string(index=False))
                if input("\n  Continue for more data? (y/n): ").strip().lower() != "y":
                    break
 
        # Recommendation
        candidates = load_recommendations(round_num)
        if candidates is not None:
            print(f"\n  Loaded existing recommendations for Round {round_num}\n")
            print(candidates[["Salt","Ratio","Concentration"]].to_string())
        else:
            print(f"\n  Requesting {BATCH_SIZE} experiments …\n")
            candidates = campaign.recommend(batch_size=BATCH_SIZE)
            path = save_recommendations(candidates, round_num)
            print(f"  Recommendations saved → {path}")
            print(candidates[["Salt","Ratio","Concentration"]].to_string())

        save_checkpoint(campaign, history)
        print(f"\n  Checkpoint saved → {CHECKPOINT_FILE}")
        input("\n  Press Enter to enter results …\n")
 
        # Measurement input
        filepath = input("  CSV filepath: ").strip()
        try:
            measured = load_results_from_csv(filepath)
            measured["Round"] = round_num
        except Exception as e:
            print(f"  Error loading CSV: {e}")
            continue
 
        # Analyse
        history = pd.concat([history, measured], ignore_index=True)
        history["Pareto_Rank"] = compute_pareto_rank(history)
        campaign.add_measurements(measured.drop(columns=["Round"], errors="ignore"))
 
        # Print results
        this_round = history[history["Round"] == round_num]
        n_used    = len(this_round)
        n_skipped = BATCH_SIZE - n_used
        print(f"\n  Results this round ({n_used} measured, {n_skipped} skipped):\n")
        print(this_round[["Salt","Ratio","Concentration",
                           "RME","SI","Pareto_Rank"]
                         ].to_string(index=False, float_format=fmt_float))
 
        front = history[history["Pareto_Rank"] == 1].sort_values("RME", ascending=False)
        print(f"\n  Current Pareto front ({len(front)} points):\n")
        print(front[["Salt","Ratio","Concentration",
                      "RME","SI","Round"]
                    ].to_string(index=False, float_format=fmt_float))
 
        # Save
        save_checkpoint(campaign, history)
        plot_path = save_plot(history, round_num)
        print(f"\n  Checkpoint  : {CHECKPOINT_FILE}")
        print(f"  Measurements: {MEASUREMENTS_FILE}")
        if plot_path:
            print(f"  Plot        : {plot_path}")
 
        if input("\n  Run another round? (y/n): ").strip().lower() != "y":
            print(f"\n  Paused after Round {round_num}. Resume anytime.\n")
            break
 
        round_num += 1
  
if __name__ == "__main__":
    main()