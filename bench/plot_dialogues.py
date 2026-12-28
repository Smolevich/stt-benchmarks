"""Figures for the 2027 dialogue bench, rendered from results/dialogues_2027/summary.csv.

    python bench/plot_dialogues.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

SUMMARY = Path("results/dialogues_2027/summary.csv")
OUT = Path("plots")
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
# Colour encodes how the engine is delivered, never its rank: three fixed slots.
KIND_COLOR = {"cloud": "#2a78d6", "llm": "#eb6834", "local": "#1baf7a"}
# Hand-placed label offsets (points) for the crowded corner of the scatter.
LABEL_OFFSET = {
    "elevenlabs-scribe-v2": (-8, -12, "right"), "elevenlabs-scribe-v3": (6, -12, "left"),
    "assemblyai-universal-2": (0, 9, "center"), "assemblyai-stt-3.7": (4, 8, "left"),
    "mlx-whisper-large-v3-turbo": (-8, -14, "right"), "gpt-audio-mini": (4, -16, "left"),
    "gemini-3.8-flash": (0, -15, "center"), "gemini-4-carbon": (6, 6, "left"),
    "fish-audio-asr": (-6, 8, "right"), "cohere-transcribe-2": (0, -24, "left"),
    "cohere-transcribe-2-nano": (-4, -14, "center"), "parakeet-tdt-0.6b-v3-mlx": (6, -12, "left"),
    "tinyasr-en-ru-uk": (-8, 4, "right"),
}
# Engines whose speed was measured under other conditions than the rest: starred on the speed chart.
TIMING_NOTE = {"tinyasr-en-ru-uk": "* TinyASR was timed later than the rest (27.12.2026), with other jobs running."}
KIND_LABEL = {"cloud": "Cloud STT API", "llm": "Multimodal LLM, prompted", "local": "Local (Mac mini M4 Pro)"}


def load() -> list[dict]:
    with SUMMARY.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ("wer_pct", "cpwer_pct", "der_pct", "latency_per_10s"):
            row[key] = float(row[key]) if row[key] not in ("", "None") else None
    return rows


def pick(rows: list[dict], data: str, language: str) -> dict[str, dict]:
    return {r["engine"]: r for r in rows if r["data"] == data and r["language"] == language}


def style(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def hbar_panel(ax: plt.Axes, order: list[str], cells: dict[str, dict], key: str, title: str,
               labels: dict[str, str], show_names: bool, flag: set[str] | None = None) -> None:
    style(ax)
    ys = range(len(order))
    for y, engine in zip(ys, order):
        row = cells.get(engine)
        if row is None or row[key] is None:
            ax.text(0.3, y, "n/a", va="center", fontsize=8, color=INK_2)
            continue
        value = row[key]
        ax.barh(y, value, height=0.62, color=KIND_COLOR[row["kind"]], edgecolor=SURFACE, linewidth=1)
        note = " ⚠ own TTS" if flag and engine in flag else ""
        ax.text(value, y, f" {value:.1f}%{note}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([labels[e] for e in order] if show_names else [], fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=10.5, color=INK, loc="left", pad=8)


def legend(fig: plt.Figure, kinds: set[str]) -> None:
    handles = [plt.Rectangle((0, 0), 1, 1, color=KIND_COLOR[k]) for k in KIND_COLOR if k in kinds]
    fig.legend(handles, [KIND_LABEL[k] for k in KIND_COLOR if k in kinds], loc="lower center",
               ncol=3, frameon=False, fontsize=9, labelcolor=INK_2)


def wer_figure(rows: list[dict]) -> None:
    real_ru, real_en, synth = pick(rows, "real", "ru"), pick(rows, "real", "en"), pick(rows, "synthetic", "all")
    real_all = pick(rows, "real", "all")
    order = sorted(real_all, key=lambda e: real_all[e]["wer_pct"])
    labels = {r["engine"]: r["label"] for r in rows}
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.42 * len(order) + 1.8), sharey=True, facecolor=SURFACE)
    hbar_panel(axes[0], order, real_ru, "wer_pct", "Real speech, Russian — WER", labels, True)
    hbar_panel(axes[1], order, real_en, "wer_pct", "Real speech, English — WER", labels, False)
    vendor = {e for e in order if e.startswith("elevenlabs")}
    hbar_panel(axes[2], order, synth, "wer_pct", "Synthetic dialogues, RU+EN — WER", labels, False, vendor)
    legend(fig, {r["kind"] for r in rows})
    fig.suptitle("Word error rate on dialogues (lower is better). Sorted by WER on real speech; each panel has its own scale.",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(OUT / "dialogues_wer.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def diarization_figure(rows: list[dict]) -> None:
    real, synth = pick(rows, "real", "all"), pick(rows, "synthetic", "all")
    engines = [e for e, r in real.items() if r["der_pct"] is not None]
    order = sorted(engines, key=lambda e: real[e]["cpwer_pct"])
    labels = {r["engine"]: r["label"] for r in rows}
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.42 * len(order) + 1.8), sharey=True, facecolor=SURFACE)
    hbar_panel(axes[0], order, real, "cpwer_pct", "Who said what — cpWER, real", labels, True)
    hbar_panel(axes[1], order, synth, "cpwer_pct", "Who said what — cpWER, synthetic", labels, False,
               {e for e in order if e.startswith("elevenlabs")})
    hbar_panel(axes[2], order, real, "der_pct", "When — DER, real (collar 0.25 s)", labels, False)
    for ax in axes:
        ax.set_xlim(0, min(105, ax.get_xlim()[1]))
    legend(fig, {real[e]["kind"] for e in order})
    fig.suptitle("Speaker attribution on dialogues (lower is better). Sorted by cpWER on real speech.",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(OUT / "dialogues_diarization.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def latency_figure(rows: list[dict]) -> None:
    real = pick(rows, "real", "all")
    fig, ax = plt.subplots(figsize=(10, 6), facecolor=SURFACE)
    style(ax)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    for engine, row in real.items():
        ax.scatter(row["latency_per_10s"], row["wer_pct"], s=70, color=KIND_COLOR[row["kind"]],
                   edgecolor=SURFACE, linewidth=2, zorder=3)
        dx, dy, align = LABEL_OFFSET.get(engine, (6, 4, "left"))
        star = " *" if engine in TIMING_NOTE else ""
        ax.annotate(row["label"].replace(" (prompted)", "") + star, (row["latency_per_10s"], row["wer_pct"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=8, color=INK_2, ha=align)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g} s"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Seconds of wall time per 10 s of audio (log scale)", color=INK_2, fontsize=9)
    ax.set_ylabel("WER on real speech, %", color=INK_2, fontsize=9)
    ax.set_title("Speed vs accuracy on real speech — bottom-left is best", loc="left", fontsize=12, color=INK)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=KIND_COLOR[k], markersize=8) for k in KIND_COLOR]
    ax.legend(handles, [KIND_LABEL[k] for k in KIND_COLOR], frameon=False, fontsize=9, labelcolor=INK_2)
    fig.text(0.01, 0.01, "\n".join(TIMING_NOTE.values()), fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "dialogues_latency_wer.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rows = load()
    wer_figure(rows)
    diarization_figure(rows)
    latency_figure(rows)


if __name__ == "__main__":
    main()
