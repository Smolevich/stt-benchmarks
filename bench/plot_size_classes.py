"""Speed vs accuracy by size class for the blog article, Russian or English labels.

    python bench/plot_size_classes.py --lang ru --out ../voice-ai/web/public/blog/stt-2027/size-classes.png
    python bench/plot_size_classes.py --lang en --out ../voice-ai/web/public/blog/stt-2027/size-classes-en.png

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
    "tinyasr-en-ru-uk": "TinyASR *",
}
# Large engines worth naming on the chart; the rest stay unlabelled dots.
LARGE_LABELS = {
    "elevenlabs-scribe-v2": "Scribe v2", "elevenlabs-scribe-v3": "Scribe v3", "gemini-4-hydrogen": "Gemini 4 H",
    "mlx-whisper-large-v3-turbo": "Whisper turbo (MLX)", "parakeet-tdt-0.6b-v3-mlx": "Parakeet v3",
    "deepgram-nova-3": "Deepgram Nova-3", "assemblyai-stt-3.7": "AssemblyAI 3.7",
    "groq-whisper-large-v3-turbo": "Whisper turbo (Groq)",
    "cohere-transcribe-2": "Cohere 2", "cohere-transcribe-2-nano": "Cohere 2 nano",
}
LARGE_COLOR, SMALL_COLOR = "#2a78d6", "#8b5cf6"
TEXT = {
    "ru": {
        "panels": ("Пьеса, русский", "Пьеса, английский"), "sec": "с", "x": "секунд работы на 10 с аудио",
        "y": "доля ошибочных слов (WER), лог. шкала",
        "legend": ("большие: облако или тяжёлые веса", "маленькие: телефон, колонка"),
        "title": "Скорость и точность по классам, лучше — внизу слева.\n"
                 "Локальные — на Mac mini M4 Pro, облачные — на своих серверах",
        "note": "* TinyASR измерен позже остальных (27.12.2026), на машине шли другие задачи.",
    },
    "en": {
        "panels": ("Play, Russian", "Play, English"), "sec": "s", "x": "seconds per 10 s of audio",
        "y": "word error rate (WER, log scale)",
        "legend": ("large: cloud or heavy weights", "small: phone, speaker"),
        "title": "Speed and accuracy by class, bottom-left is best.\n"
                 "Local models on a Mac mini M4 Pro, cloud models on their own servers",
        "note": "* TinyASR was timed later than the rest (27.12.2026), with other jobs running.",
    },
}
# Hand-placed label offsets (points, horizontal alignment) per panel: automatic placement left
# labels on top of points in the crowded corners. Unlisted labels go right of the point.
OFFSETS = {
    "ru": {
        "whispercpp-tiny": (-10, 4, "right"), "whispercpp-base": (-10, -2, "right"), "apple-speech": (10, 0, "left"),
        "vosk-small": (0, 12, "center"), "whispercpp-small": (10, 0, "left"),
        "groq-whisper-large-v3-turbo": (4, -18, "left"), "whispercpp-large-v3-turbo-q5": (10, 4, "left"),
        "parakeet-tdt-0.6b-v3-mlx": (10, -2, "left"), "assemblyai-stt-3.7": (10, 0, "left"),
        "deepgram-nova-3": (8, 8, "left"), "mlx-whisper-large-v3-turbo": (-10, -16, "right"),
        "elevenlabs-scribe-v2": (-8, -20, "right"), "elevenlabs-scribe-v3": (10, -14, "left"),
        "gemini-4-hydrogen": (-6, 16, "right"), "tinyasr-en-ru-uk": (-10, 0, "right"),
    },
    "en": {
        "whispercpp-tiny": (0, 12, "center"), "whispercpp-base": (10, 6, "left"), "moonshine-tiny": (10, -12, "left"),
        "vosk-small": (0, 16, "center"), "whispercpp-small": (10, -8, "left"), "moonshine-base": (-10, 0, "right"),
        "whispercpp-large-v3-turbo-q5": (10, 0, "left"), "apple-speech": (10, 0, "left"),
        "deepgram-nova-3": (10, 6, "left"), "groq-whisper-large-v3-turbo": (6, -18, "left"),
        "parakeet-tdt-0.6b-v3-mlx": (-10, 0, "right"), "mlx-whisper-large-v3-turbo": (0, 26, "center"),
        "elevenlabs-scribe-v3": (-10, -16, "right"), "elevenlabs-scribe-v2": (-10, -12, "right"),
        "gemini-4-hydrogen": (0, -22, "center"), "assemblyai-stt-3.7": (-10, 0, "right"),
        "cohere-transcribe-2": (-10, -16, "right"), "cohere-transcribe-2-nano": (-10, -14, "right"),
        "tinyasr-en-ru-uk": (10, 13, "left"),
    },
}
# The page shows the image about 700 px wide: these sizes keep labels near 11 px there.
FIG_SIZE, DPI, LABEL_PT, TICK_PT, AXIS_PT, TITLE_PT = (11, 8.4), 180, 12, 11, 12, 14


def panel(ax: plt.Axes, cells: dict[str, dict], title: str, text: dict, offsets: dict) -> None:
    style(ax)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    for engine, row in cells.items():
        if row["wer_pct"] is None or row["latency_per_10s"] is None:
            continue
        small = engine in SMALL
        x, y = row["latency_per_10s"], row["wer_pct"]
        ax.scatter(x, y, s=90 if small else 70, marker="^" if small else "o",
                   color=SMALL_COLOR if small else LARGE_COLOR, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        label = SMALL.get(engine) or LARGE_LABELS.get(engine)
        if label:
            dx, dy, ha = offsets.get(engine, (10, 0, "left"))
            ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                        fontsize=LABEL_PT, color=INK if small else INK_2, zorder=4,
                        arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 0.6, "shrinkA": 2, "shrinkB": 5})
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g} %"))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g} {text['sec']}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.tick_params(labelsize=TICK_PT)
    ax.set_title(title, fontsize=TITLE_PT - 1, color=INK, loc="left", pad=10)
    ax.set_xlabel(text["x"], color=INK_2, fontsize=AXIS_PT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lang", choices=sorted(TEXT), default="ru")
    args = parser.parse_args()
    text = TEXT[args.lang]
    rows = load()
    fig, axes = plt.subplots(1, 2, figsize=FIG_SIZE, sharey=True, facecolor=SURFACE)
    for ax, language, title in zip(axes, ("ru", "en"), text["panels"]):
        panel(ax, pick(rows, "real", language), title, text, OFFSETS[language])
    axes[0].set_ylabel(text["y"], color=INK_2, fontsize=AXIS_PT)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=LARGE_COLOR, markersize=10),
               plt.Line2D([], [], marker="^", linestyle="", color=SMALL_COLOR, markersize=11)]
    fig.legend(handles, list(text["legend"]), loc="lower center", ncol=2, frameon=False, fontsize=AXIS_PT,
               labelcolor=INK_2, bbox_to_anchor=(0.5, 0.025))
    fig.suptitle(text["title"], x=0.01, ha="left", fontsize=TITLE_PT, color=INK)
    fig.text(0.01, 0.008, text["note"], fontsize=TICK_PT - 1, color=INK_2)
    fig.tight_layout(rect=(0, 0.075, 1, 0.93))
    fig.savefig(args.out, dpi=DPI, facecolor=SURFACE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
