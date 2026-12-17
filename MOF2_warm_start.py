"""MOF2 BayBE optimisation — warm start.

Starts a new campaign from results you already have (e.g. the 36 results from
the first MOF2 campaign, with failed runs filled in), then recommends Round 1.

HOW TO RUN (from this folder):
    .venv/bin/python MOF2_warm_start.py

First run:
    1. It asks for the starting results CSV (Salt, Ratio, Concentration, RME, SI).
    2. It loads them, then recommends Round 1 and saves round_1_experiments.csv.
    3. Answer n to stop while you run the experiments.
Later runs:
    Answer y to resume, then y to enter that round's results CSV.
    It shows the results, then recommends the next round.

Plots: uncertainty_round_NN.png (model prediction + uncertainty map) after the
starting data (NN = 00) and after every round; progress_round_NN.png after every round.

Rows with a blank RME or SI are NOT given to the model: fill them in first.
All files are saved in this folder.
"""
import os
import shutil
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")

from baybe import Campaign, active_settings
from baybe.objectives import ParetoObjective
from baybe.parameters import CategoricalParameter, NumericalDiscreteParameter
from baybe.recommenders import BotorchRecommender, RandomRecommender, TwoPhaseMetaRecommender
from baybe.searchspace import SearchSpace
from baybe.targets import NumericalTarget

# =============================================================================
# SETTINGS
# =============================================================================
BATCH_SIZE         = 9      # experiments per round
SWITCH_AFTER       = 9      # measurements needed before Bayesian optimisation takes over
RANDOM_SEED        = 2103   # fixed seed: same data -> same recommendations
CONVERGENCE_ROUNDS = 3      # rounds with no new Pareto points before suggesting a stop
CONVERGENCE_DELTA  = 0      # new Pareto points needed to count as progress

BASE_DIR          = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_FILE   = os.path.join(BASE_DIR, "checkpoint.json")
MEASUREMENTS_FILE = os.path.join(BASE_DIR, "measurements.csv")

PARAM_COLS  = ["Salt", "Ratio", "Concentration"]
TARGET_COLS = ["RME", "SI"]
START_ROUND = 0             # the starting data is stored as "Round 0"


# =============================================================================
# CAMPAIGN  (same search space and objective as the original MOF2 script)
# =============================================================================
def build_campaign() -> Campaign:
    parameters = [
        CategoricalParameter(name="Salt", values=["Acetate", "Nitrate", "Chloride"]),
        NumericalDiscreteParameter(
            name="Ratio", values=list(np.round(np.linspace(0.5, 2.0, 16), 2)), tolerance=0.01),
        NumericalDiscreteParameter(
            name="Concentration", values=list(np.round(np.linspace(0.05, 0.15, 11), 2)), tolerance=0.001),
    ]
    targets = [
        NumericalTarget(name="RME", minimize=False),
        NumericalTarget(name="SI", minimize=True),
    ]
    return Campaign(
        searchspace=SearchSpace.from_product(parameters=parameters),
        objective=ParetoObjective(targets=targets),
        recommender=TwoPhaseMetaRecommender(
            initial_recommender=RandomRecommender(),
            recommender=BotorchRecommender(),
            switch_after=SWITCH_AFTER,
        ),
    )


# =============================================================================
# FILES
# =============================================================================
def clean_path(text: str) -> str:
    """Accept paths typed, pasted or dragged into the terminal (quotes, '\\ ')."""
    text = text.strip().strip("'\"").replace("\\ ", " ")
    path = os.path.expanduser(text)
    return path if os.path.isabs(path) else os.path.join(BASE_DIR, path)


def load_results_csv(filepath: str, campaign: Campaign) -> pd.DataFrame:
    """Read a results CSV, check it, and return only the rows with RME and SI."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    df = pd.read_csv(filepath).dropna(how="all")
    missing = [c for c in PARAM_COLS + TARGET_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")
    df = df[PARAM_COLS + TARGET_COLS].copy()
    df["Salt"] = df["Salt"].astype(str).str.strip()
    df["Ratio"] = pd.to_numeric(df["Ratio"]).round(2)
    df["Concentration"] = pd.to_numeric(df["Concentration"]).round(2)
    for t in TARGET_COLS:
        df[t] = pd.to_numeric(df[t], errors="coerce")

    # Every condition must be in the search space (catches typos).
    space = campaign.searchspace.discrete.exp_rep[PARAM_COLS].copy()
    space["Ratio"] = space["Ratio"].round(2)
    space["Concentration"] = space["Concentration"].round(2)
    check = df.merge(space.drop_duplicates(), on=PARAM_COLS, how="left", indicator=True)
    outside = check[check["_merge"] == "left_only"]
    if len(outside):
        raise ValueError("These rows are not in the search space (check spelling/values):\n"
                         + outside[PARAM_COLS].to_string(index=False))

    blank = df[df[TARGET_COLS].isna().any(axis=1)]
    clean = df.drop(blank.index)
    print(f"  {len(clean)} of {len(df)} rows have RME and SI.")
    if len(blank):
        print(f"  {len(blank)} row(s) still blank — NOT given to the model:")
        print("  " + blank[PARAM_COLS].to_string(index=False).replace("\n", "\n  "))
    if clean.empty:
        raise ValueError("No rows with results.")
    return clean


def save_checkpoint(campaign: Campaign, history: pd.DataFrame) -> None:
    with open(CHECKPOINT_FILE, "w") as f:
        f.write(campaign.to_json())
    history.to_csv(MEASUREMENTS_FILE, index=False)


def load_checkpoint() -> tuple:
    with open(CHECKPOINT_FILE) as f:
        campaign = Campaign.from_json(f.read())
    history = pd.read_csv(MEASUREMENTS_FILE)
    if len(history) != len(campaign.measurements):
        print(f"  Warning: checkpoint has {len(campaign.measurements)} measurements but "
              f"measurements.csv has {len(history)}. Check before continuing.")
    return campaign, history


def experiments_path(round_num: int) -> str:
    return os.path.join(BASE_DIR, f"round_{round_num}_experiments.csv")


def back_up_existing_files() -> None:
    """Move an old campaign aside instead of overwriting it."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = os.path.join(BASE_DIR, f"old_campaign_{stamp}")
    os.makedirs(backup)
    for name in os.listdir(BASE_DIR):
        generated = (name in ("checkpoint.json", "measurements.csv")
                     or (name.startswith("round_") and name.endswith("_experiments.csv"))
                     or name.startswith("progress_round_"))
        if generated:  # your own results CSVs stay where they are
            shutil.move(os.path.join(BASE_DIR, name), backup)
    print(f"  Previous campaign moved to {backup}")


# =============================================================================
# ANALYSIS
# =============================================================================
def compute_pareto_rank(df: pd.DataFrame) -> pd.Series:
    """Rank 1 = no other experiment has higher RME and lower SI at the same time."""
    rme, si = df["RME"].values, df["SI"].values
    ranks, remaining, rank = np.zeros(len(df), dtype=int), list(range(len(df))), 1
    while remaining:
        front = [i for i in remaining if not any(
            rme[j] >= rme[i] and si[j] <= si[i] and (rme[j] > rme[i] or si[j] < si[i])
            for j in remaining if j != i)]
        for i in front:
            ranks[i] = rank
        remaining = [i for i in remaining if i not in front]
        rank += 1
    return pd.Series(ranks, index=df.index)


def check_convergence(history: pd.DataFrame) -> tuple:
    rounds = sorted(r for r in history["Round"].unique() if r > START_ROUND)
    if len(rounds) < CONVERGENCE_ROUNDS:
        return False, f"Need {CONVERGENCE_ROUNDS - len(rounds)} more round(s) before assessment."
    counts = [(history[history["Round"] <= r]["Pareto_Rank"] == 1).sum()
              for r in [START_ROUND] + rounds]
    growth = counts[-1] - counts[-CONVERGENCE_ROUNDS - 1]
    if growth <= CONVERGENCE_DELTA:
        return True, (f"Pareto front stable over last {CONVERGENCE_ROUNDS} rounds "
                      f"({counts[-CONVERGENCE_ROUNDS - 1]} → {counts[-1]} points).")
    return False, f"Still growing — {growth} new Pareto point(s) over last {CONVERGENCE_ROUNDS} rounds."


def fmt(x: float) -> str:
    return f"{x:.3e}" if x != 0 and abs(x) < 0.001 else f"{x:.3f}"


def save_plot(history: pd.DataFrame, round_num: int) -> str:
    pareto = history[history["Pareto_Rank"] == 1]
    other = history[history["Pareto_Rank"] > 1]
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle(f"MOF2 warm start — after Round {round_num}  (Round 0 = starting data)",
                 fontsize=13, fontweight="bold")
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

    ax = fig.add_subplot(gs[0, 0])
    ax.scatter(other["RME"], other["SI"], c="lightgrey", s=60, edgecolors="k", lw=0.4, label="Non-Pareto")
    ax.scatter(pareto["RME"], pareto["SI"], c="red", s=120, marker="*", edgecolors="k", lw=0.5,
               label=f"Pareto ({len(pareto)})")
    ax.set_xlabel("RME ↑"); ax.set_ylabel("SI ↓"); ax.set_title("RME vs SI"); ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[0, 1])
    ax.scatter(other["Ratio"], other["Concentration"], c="lightgrey", s=60, edgecolors="k", lw=0.4,
               label="Non-Pareto")
    sc = ax.scatter(pareto["Ratio"], pareto["Concentration"], c=pareto["RME"], cmap="viridis",
                    s=120, marker="*", edgecolors="k", lw=0.5, label="Pareto")
    plt.colorbar(sc, ax=ax, label="RME ↑")
    ax.set_xlabel("Ratio"); ax.set_ylabel("Concentration")
    ax.set_title("Parameter space\n(colour = RME)"); ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[0, 2])
    rounds = sorted(history["Round"].unique())
    counts = [(history[history["Round"] <= r]["Pareto_Rank"] == 1).sum() for r in rounds]
    ax.plot(rounds, counts, marker="o", color="#4C72B0", lw=2)
    ax.fill_between(rounds, counts, alpha=0.15, color="#4C72B0")
    ax.set_xlabel("Round"); ax.set_ylabel("Pareto points")
    ax.set_title("Pareto front growth\n(flat = converging)"); ax.grid(True, alpha=0.3)

    for i, (col, label, color) in enumerate([("RME", "RME ↑", "#2ca02c"), ("SI", "SI ↓", "#9467bd")]):
        ax = fig.add_subplot(gs[1, i])
        m = history.groupby("Round")[col].mean()
        s = history.groupby("Round")[col].std().fillna(0)
        ax.scatter(pareto["Round"], pareto[col], c="red", s=80, marker="*", zorder=4, label="Pareto")
        ax.plot(m.index, m.values, marker="o", color=color, lw=2, label="Mean")
        ax.fill_between(m.index, m - s, m + s, alpha=0.2, color=color)
        ax.set_title(label); ax.set_xlabel("Round"); ax.grid(True, alpha=0.3); ax.legend(fontsize=7)

    path = os.path.join(BASE_DIR, f"progress_round_{round_num:02d}.png")
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    return path


SALTS = ["Acetate", "Nitrate", "Chloride"]
BLUES = LinearSegmentedColormap.from_list(   # prediction: light -> dark
    "blues", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
ORANGES = LinearSegmentedColormap.from_list(  # uncertainty: light -> dark
    "oranges", ["#fde5d6", "#fbc6a5", "#f8a271", "#f47230", "#d4581a", "#a84312", "#7a300c"])
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"


def save_uncertainty_plot(campaign: Campaign, history: pd.DataFrame, round_num: int) -> str:
    """Map of the model's prediction and uncertainty over the whole search space.

    Rows = salts; columns = predicted RME, RME uncertainty, predicted SI, SI
    uncertainty. Dots = measured experiments; diamonds = measured this round.
    """
    grid = campaign.searchspace.discrete.exp_rep[PARAM_COLS].copy()
    try:
        stats = campaign.posterior_stats(grid)
    except Exception as e:  # e.g. too few measurements for a model yet
        print(f"  Uncertainty plot skipped: {e}")
        return ""
    grid = pd.concat([grid.reset_index(drop=True), stats.reset_index(drop=True)], axis=1)
    ratios = np.sort(grid["Ratio"].unique())
    concs = np.sort(grid["Concentration"].unique())
    panels = [("RME_mean", "Predicted RME  (higher = better)", BLUES),
              ("RME_std", "RME uncertainty  (± 1 SD)", ORANGES),
              ("SI_mean", "Predicted SI  (lower = better)", BLUES),
              ("SI_std", "SI uncertainty  (± 1 SD)", ORANGES)]

    fig, axes = plt.subplots(len(SALTS), len(panels), figsize=(18, 12.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.855, bottom=0.135, hspace=0.10, wspace=0.07)
    label = "starting data" if round_num == START_ROUND else f"Round {round_num}"
    fig.suptitle(f"Model prediction and uncertainty — after {label}", fontsize=17,
                 fontweight="bold", color=INK, x=0.012, y=0.975, ha="left")
    fig.text(0.012, 0.938, f"Gaussian-process model trained on {len(history)} measurements. "
             "Each column uses one colour scale across all salts.",
             fontsize=11, color=INK_2, ha="left")

    for r, salt in enumerate(SALTS):
        sub = grid[grid["Salt"] == salt]
        done = history[history["Salt"] == salt]
        old, new = done[done["Round"] < round_num], done[done["Round"] == round_num]
        for c, (col, title, cmap) in enumerate(panels):
            ax = axes[r, c]
            z = (sub.pivot(index="Concentration", columns="Ratio", values=col)
                    .reindex(index=concs, columns=ratios).values)
            im = ax.imshow(z, origin="lower", aspect="auto", cmap=cmap,
                           vmin=grid[col].min(), vmax=grid[col].max(),
                           extent=[ratios[0] - 0.05, ratios[-1] + 0.05,
                                   concs[0] - 0.005, concs[-1] + 0.005])
            ax.scatter(old["Ratio"], old["Concentration"], s=46, c=INK,
                       edgecolors="white", linewidths=1.5, zorder=3)
            ax.scatter(new["Ratio"], new["Concentration"], s=90, marker="D", c="white",
                       edgecolors=INK, linewidths=1.6, zorder=4)
            if r == 0:
                ax.set_title(title, fontsize=12, color=INK, pad=8)
            if c == 0:
                ax.set_ylabel(f"{salt}\n\nConcentration", fontsize=11, color=INK)
            if r == len(SALTS) - 1:
                ax.set_xlabel("Ratio", fontsize=11, color=INK_2)
                box = ax.get_position()
                cb = fig.colorbar(im, cax=fig.add_axes([box.x0, 0.065, box.width, 0.013]),
                                  orientation="horizontal")
                cb.ax.tick_params(labelsize=9, colors=INK_2)
                cb.outline.set_edgecolor(GRID)
            ax.tick_params(colors=INK_2, labelsize=9)
            for s in ax.spines.values():
                s.set_color(GRID)

    handles = [Line2D([], [], marker="o", ls="", markersize=8, markerfacecolor=INK,
                      markeredgecolor="white", label="Measured earlier")]
    if round_num != START_ROUND:
        handles.append(Line2D([], [], marker="D", ls="", markersize=8, markerfacecolor="white",
                              markeredgecolor=INK, label=f"Measured in Round {round_num}"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 0.925),
               ncol=2, frameon=False, fontsize=10.5, labelcolor=INK)

    path = os.path.join(BASE_DIR, f"uncertainty_round_{round_num:02d}.png")
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)

    summary = grid.groupby("Salt")[["RME_mean", "RME_std", "SI_mean", "SI_std"]].mean().reindex(SALTS)
    print("\n  Model's average prediction and uncertainty by salt:\n")
    print("  " + summary.round(1).to_string().replace("\n", "\n  "))
    return path


def print_front(history: pd.DataFrame) -> None:
    front = history[history["Pareto_Rank"] == 1].sort_values("RME", ascending=False)
    print(f"\n  Current Pareto front ({len(front)} points):\n")
    print(front[PARAM_COLS + TARGET_COLS + ["Round"]].to_string(index=False, float_format=fmt))


# =============================================================================
# MAIN
# =============================================================================
def start_new_campaign() -> tuple:
    campaign = build_campaign()
    print("\n  New campaign. First, the starting data (e.g. the 36 results).")
    while True:
        try:
            data = load_results_csv(clean_path(input("  Starting results CSV filepath: ")), campaign)
            break
        except Exception as e:
            print(f"  Error: {e}\n  Try again.")
    campaign.add_measurements(data)
    history = data.assign(Round=START_ROUND)
    history["Pareto_Rank"] = compute_pareto_rank(history)
    save_checkpoint(campaign, history)
    print(f"  Loaded {len(history)} starting results as Round {START_ROUND}.")
    print_front(history)
    plot = save_uncertainty_plot(campaign, history, START_ROUND)
    if plot:
        print(f"\n  Saved: {os.path.basename(plot)}")
    return campaign, history


def main():
    active_settings.random_seed = RANDOM_SEED
    print("\n" + "=" * 58 + "\n  MOF2 BayBE optimisation — warm start\n" + "=" * 58)
    print(f"  Folder: {BASE_DIR}")

    if os.path.exists(CHECKPOINT_FILE):
        if input("\n  Campaign found. Resume? (y/n): ").strip().lower() == "y":
            campaign, history = load_checkpoint()
        else:
            if input("  Start over? The old campaign will be moved to a backup folder. (y/n): "
                     ).strip().lower() != "y":
                return
            back_up_existing_files()
            campaign, history = start_new_campaign()
    else:
        campaign, history = start_new_campaign()

    round_num = int(history["Round"].max()) + 1
    print(f"\n  {len(history)} measurements so far. Next: Round {round_num}.")

    while True:
        print(f"\n{'=' * 58}\n  ROUND {round_num}\n{'=' * 58}")

        if round_num > START_ROUND + 1:
            converged, msg = check_convergence(history)
            print(f"\n  Convergence: {msg}")
            if converged and input("  Continue for more data? (y/n): ").strip().lower() != "y":
                break

        path = experiments_path(round_num)
        if os.path.exists(path):
            candidates = pd.read_csv(path, index_col=0)
            print(f"\n  Round {round_num} experiments (already recommended):\n")
        else:
            print(f"\n  Requesting {BATCH_SIZE} experiments …")
            active_settings.random_seed = RANDOM_SEED  # same data -> same picks, plots or not
            candidates = campaign.recommend(batch_size=BATCH_SIZE)
            candidates.to_csv(path, index=True)
            print(f"  Saved → {path}\n")
        print(candidates[PARAM_COLS].to_string())

        if input("\n  Enter results for this round now? (y = yes, n = stop and come back later): "
                 ).strip().lower() != "y":
            print(f"\n  Paused. Round {round_num} experiments are saved in "
                  f"{os.path.basename(path)}. Run the script again and answer y to resume.\n")
            break
        try:
            measured = load_results_csv(clean_path(input("  Round results CSV filepath: ")), campaign)
        except Exception as e:
            print(f"  Error: {e}\n  Nothing was added. Run the script again to retry.")
            break

        campaign.add_measurements(measured)
        history = pd.concat([history, measured.assign(Round=round_num)], ignore_index=True)
        history["Pareto_Rank"] = compute_pareto_rank(history)
        save_checkpoint(campaign, history)

        this_round = history[history["Round"] == round_num]
        print(f"\n  Round {round_num} results:\n")
        print(this_round[PARAM_COLS + TARGET_COLS + ["Pareto_Rank"]].to_string(index=False, float_format=fmt))
        print_front(history)
        saved = ["checkpoint.json", "measurements.csv", os.path.basename(save_plot(history, round_num))]
        plot = save_uncertainty_plot(campaign, history, round_num)
        if plot:
            saved.append(os.path.basename(plot))
        print(f"\n  Saved: {', '.join(saved)}")

        if input("\n  Run another round? (y/n): ").strip().lower() != "y":
            print(f"\n  Paused after Round {round_num}. Run the script again to resume.\n")
            break
        round_num += 1


if __name__ == "__main__":
    main()
