import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load Excel file
df = pd.read_excel(
    "outputs/MADDPG_Comparison_Tasks_Seeds-2.xlsx"
)

# Plot style
sns.set_style("whitegrid")

# Colors
colors = [
    "#D6604D",  # MADDPG
    "#4C92C3",  # MAD4PG-RIS
    "#49B36D",  # NGTO
    "#D89A2F",  # Random
    "#9467BD"   # FCFS
]


def plot_metric(metric, ylabel, filename):

    plt.figure(figsize=(10, 6))

    ax = sns.barplot(
        data=df,
        x="# Tasks",
        y=metric,
        hue="Algorithm",
        palette=colors,
        errorbar="sd",                     # Standard deviation
        err_kws={
            "color": "black",
            "linewidth": 1.8
        },
        capsize=0.05
    )

    ax.set_xlabel(
        "Number of Tasks",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_ylabel(
        ylabel,
        fontsize=16,
        fontweight="bold"
    )

    ax.tick_params(axis='x', labelsize=14)
    ax.tick_params(axis='y', labelsize=14)

    plt.grid(
        axis='y',
        linestyle='--',
        alpha=0.5
    )

    plt.legend(
        title="Algorithm",
        bbox_to_anchor=(0.5, 1.02),
        loc='lower center',
        ncol=3,
        frameon=False,
        fontsize=12,
        title_fontsize=13
    )

    plt.tight_layout()

    plt.savefig(
        filename,
        dpi=600,
        bbox_inches='tight'
    )

    plt.show()


# ----------------------------------
# 1. Success Rate
# ----------------------------------

plot_metric(
    metric="Success Rate (%)",
    ylabel="Task Success Rate (%)",
    filename="Success_Rate.png"
)

# ----------------------------------
# 2. Average Delay
# ----------------------------------

plot_metric(
    metric="Avg Delay (s)",
    ylabel="Average Delay (s)",
    filename="Avg_Delay.png"
)

# ----------------------------------
# 3. Average Energy
# ----------------------------------

plot_metric(
    metric="Avg Energy (J)",
    ylabel="Average Energy (J)",
    filename="Avg_Energy.png"
)