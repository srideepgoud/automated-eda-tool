#report_generator.py
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from logger_config import logger

sns.set(style="whitegrid")


def generate_visuals(cleaned_csv, visual_plan_path="output/visual_plan.json", output_dir="output/plots"):
    """
    Generate visualizations based on the LLM-suggested visual plan.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Load cleaned dataset
    df = pd.read_csv(cleaned_csv)

    # Load LLM-suggested visual plan
    with open(visual_plan_path) as f:
        plan = json.load(f)

    plots = plan.get("plots", [])

    for plot in plots:
        plot_type = plot.get("type")
        columns = plot.get("columns", [])
        reason = plot.get("reason", "No reason provided.")

        try:
            if plot_type == "histogram" and len(columns) == 1:
                col = columns[0]
                if pd.api.types.is_numeric_dtype(df[col]):
                    plt.figure()
                    sns.histplot(df[col].dropna(), bins=20, kde=True, color="steelblue")
                    plt.title(f"{col} Distribution\n{reason}")
                    plt.xlabel(col)
                    plt.ylabel("Frequency")
                    plt.tight_layout()
                    plt.savefig(os.path.join(output_dir, f"{col}_histogram.png"))
                    plt.close()
                else:
                    logger.warning(f"Skipping histogram: '{col}' is not numeric.")

            elif plot_type == "bar" and len(columns) == 1:
                col = columns[0]
                if pd.api.types.is_object_dtype(df[col]) or df[col].dtype.name == "category":
                    plt.figure()
                    df[col].value_counts().plot(kind="bar", color="teal", alpha=0.8)
                    plt.title(f"{col} Count Distribution\n{reason}")
                    plt.xlabel(col)
                    plt.ylabel("Count")
                    plt.xticks(rotation=45)
                    plt.tight_layout()
                    plt.savefig(os.path.join(output_dir, f"{col}_bar.png"))
                    plt.close()
                else:
                    logger.warning(f"Skipping bar: '{col}' is not categorical.")

            elif plot_type == "bar" and len(columns) == 2:
                cat_col, num_col = columns
                if pd.api.types.is_object_dtype(df[cat_col]) and pd.api.types.is_numeric_dtype(df[num_col]):
                    plt.figure()
                    group = df.groupby(cat_col)[num_col].mean().sort_values()
                    group.plot(kind="bar", color="slateblue")
                    plt.title(f"Average {num_col} by {cat_col}\n{reason}")
                    plt.xlabel(cat_col)
                    plt.ylabel(f"Average {num_col}")
                    plt.xticks(rotation=45)
                    plt.tight_layout()
                    plt.savefig(os.path.join(output_dir, f"{cat_col}_{num_col}_bar_mean.png"))
                    plt.close()

            elif plot_type == "box" and len(columns) == 2:
                cat_col, num_col = columns
                if pd.api.types.is_object_dtype(df[cat_col]) and pd.api.types.is_numeric_dtype(df[num_col]):
                    plt.figure()
                    sns.boxplot(x=cat_col, y=num_col, data=df, palette="pastel")
                    plt.title(f"{num_col} Distribution by {cat_col}\n{reason}")
                    plt.xticks(rotation=45)
                    plt.tight_layout()
                    plt.savefig(os.path.join(output_dir, f"{cat_col}_{num_col}_boxplot.png"))
                    plt.close()

            elif plot_type == "scatter" and len(columns) == 2:
                x_col, y_col = columns
                if pd.api.types.is_numeric_dtype(df[x_col]) and pd.api.types.is_numeric_dtype(df[y_col]):
                    plt.figure()
                    sns.scatterplot(x=x_col, y=y_col, data=df, color="crimson", alpha=0.6)
                    plt.title(f"{y_col} vs {x_col}\n{reason}")
                    plt.xlabel(x_col)
                    plt.ylabel(y_col)
                    plt.tight_layout()
                    plt.savefig(os.path.join(output_dir, f"{x_col}_vs_{y_col}_scatter.png"))
                    plt.close()

            else:
                logger.warning(f"Skipping unknown or unsupported plot type: {plot_type} with columns {columns}")

            logger.info(f"Generated plot: {plot_type} | columns={columns} | reason={reason}")

        except Exception as e:
            logger.error(f"Error generating plot for {columns}: {e}", exc_info=True)

    logger.info(f"All plots saved to: {output_dir}")
