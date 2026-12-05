"""Speed vs accuracy by size class for the blog article (Russian labels).

    python bench/plot_size_classes.py --out ../voice-ai/web/public/blog/stt-2027/size-classes.png

Small = runs on a phone or a smart speaker (weights up to ~600 MB); large = a cloud API or
open weights that want a server-class GPU or a desktop with lots of memory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

from plot_dialogues import GRID, INK, INK_2, SURFACE, load, pick, style  # noqa: E402

SMALL = {
    "whispercpp-tiny": "Whisper tiny", "whispercpp-base": "Whisper base", "whispercpp-small": "Whisper small",
    "whispercpp-large-v3-turbo-q5": "Whisper turbo q5", "moonshine-tiny": "Moonshine tiny",
    "moonshine-base": "Moonshine base", "vosk-small": "Vosk small", "apple-speech": "Apple",
}
# Large engines worth naming on the chart; the rest stay unlabelled dots.
LARGE_LABELS = {
    "elevenlabs-scribe-v2": "Scribe v2", "elevenlabs-scribe-v3": "Scribe v3", "gemini-4-hydrogen": "Gemini 4 H",
    "mlx-whisper-large-v3-turbo": "Whisper turbo (MLX)", "parakeet-tdt-0.6b-v3-mlx": "Parakeet v3",
    "deepgram-nova-3": "Deepgram Nova-3", "assemblyai-stt-3.7": "AssemblyAI 3.7",
    "groq-whisper-large-v3-turbo": "Whisper turbo (Groq)",
}
LARGE_COLOR, SMALL_COLOR = "#2a78d6", "#8b5cf6"


def panel(ax: plt.Axes, cells: dict[str, dict], title: str) -> None:
    style(ax)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    for engine, row in cells.items():
        if row["wer_pct"] is None or row["latency_per_10s"] is None:
            continue
        small = engine in SMALL
        ax.scatter(row["latency_per_10s"], row["wer_pct"], s=70 if small else 55, marker="^" if small else "o",
                   color=SMALL_COLOR if small else LARGE_COLOR, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        label = SMALL.get(engine) or LARGE_LABELS.get(engine)
        if label:
            ax.annotate(label, (row["latency_per_10s"], row["wer_pct"]), xytext=(5, 3), textcoords="offset points",
                        fontsize=7.5, color=INK if small else INK_2)
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g} %"))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g} с"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title(title, fontsize=10.5, color=INK, loc="left", pad=8)
    ax.set_xlabel("секунд работы на 10 с аудио", color=INK_2, fontsize=8.5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = load()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True, facecolor=SURFACE)
    panel(axes[0], pick(rows, "real", "ru"), "Пьеса, русский")
    panel(axes[1], pick(rows, "real", "en"), "Пьеса, английский")
    axes[0].set_ylabel("доля ошибочных слов (WER), лог. шкала", color=INK_2, fontsize=8.5)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=LARGE_COLOR, markersize=8),
               plt.Line2D([], [], marker="^", linestyle="", color=SMALL_COLOR, markersize=9)]
    fig.legend(handles, ["большие: облако или тяжёлые веса", "маленькие: телефон, колонка"], loc="lower center",
               ncol=2, frameon=False, fontsize=9, labelcolor=INK_2)
    fig.suptitle("Скорость и точность по классам, лучше — внизу слева. Локальные — на Mac mini M4 Pro, облачные — на своих серверах",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(args.out, dpi=150, facecolor=SURFACE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
