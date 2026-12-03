"""Open a saved Construction Safety AI GraphML file in a local chart viewer."""

from collections import Counter
from io import BytesIO
from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from PIL import Image, ImageTk

from inference_graph import DETECTIONS, VISUAL_REASONING, read_report
from screening_report_graph import GEAR_OUTCOMES, gear_counts, render_result_charts


def open_viewer(initial_path=None):
    window = tk.Tk()
    window.title("Construction Safety AI · GraphML viewer")
    window.geometry("1000x700")
    toolbar = ttk.Frame(window, padding=12)
    toolbar.pack(fill="x")
    caption = ttk.Label(toolbar, text="Choose a GraphML file")
    caption.pack(side="right")
    content = ttk.Frame(window, padding=12)
    content.pack(fill="both", expand=True)

    def load(path):
        try:
            report = read_report(path)
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not open GraphML", str(error), parent=window)
            return
        for widget in content.winfo_children():
            widget.destroy()
        window.title(f"{path.name} · Construction Safety AI GraphML viewer")
        caption.configure(text=path.name)
        if path.name == VISUAL_REASONING:
            show_visual_charts(content, report)
        elif path.name == DETECTIONS:
            show_detection_charts(content, report)
        else:
            chart = Image.open(BytesIO(render_result_charts(report)))
            photo = ImageTk.PhotoImage(chart)
            view = ttk.Label(content, image=photo)
            view.image = photo
            view.pack()

    def choose():
        path = filedialog.askopenfilename(parent=window, filetypes=[("GraphML", "*.graphml")])
        if path:
            load(Path(path))

    ttk.Button(toolbar, text="Open GraphML", command=choose).pack(side="left")
    if initial_path:
        window.after_idle(lambda: load(initial_path))
    else:
        window.after_idle(choose)
    window.mainloop()


def show_detection_charts(content, report):
    scene = report.get("scene_graph") or {}
    objects = scene.get("nodes")
    if objects is None:
        objects = report.get("analysis_detections", report.get("detections")) or []
    counts = Counter(str(item.get("class_name") or "Unknown").replace("_", " ") for item in objects)
    figure = Figure(figsize=(9, max(4, len(counts) * 0.32)), layout="constrained")
    axis = figure.subplots()
    axis.set_title("Detected objects by class", loc="left")
    if counts:
        labels, values = zip(*counts.most_common())
        bars = axis.barh(labels, values, color="#376a9d")
        axis.bar_label(bars, padding=4)
        axis.set_xlim(0, max(values) * 1.2)
        axis.invert_yaxis()
        axis.set_xlabel("Detected objects")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    else:
        axis.text(0.5, 0.5, "No objects detected", ha="center", va="center", transform=axis.transAxes)
        axis.set_axis_off()
    canvas = FigureCanvasTkAgg(figure, master=content)
    canvas.draw()
    canvas.get_tk_widget().pack(fill="both", expand=True)


def show_visual_charts(content, report):
    analysis = report.get("analysis") or {}
    gear = gear_counts(analysis.get("worker_ppe") or [])
    pairs = analysis.get("machinery_assessments") or {}
    judgments = pairs.values() if isinstance(pairs, dict) else pairs
    counts = Counter(judgment["decision"].replace("_", " ").capitalize()
                     for judgment in judgments if isinstance(judgment, dict) and judgment.get("decision"))
    status = str(report.get("status") or "not recorded").replace("_", " ").capitalize()
    ttk.Label(content, text=f"{report.get('model_label') or 'Visual reasoning'} · {status}").pack(anchor="w")
    if not gear and not counts:
        ttk.Label(content, text="No chartable visual assessments were recorded.").pack(anchor="w")
        return
    figure = Figure(figsize=(9, 6), layout="constrained")
    axes = iter(figure.subplots(bool(gear) + bool(counts), 1, squeeze=False).flat)
    if gear:
        axis = next(axes)
        left = [0] * len(gear)
        for (_, label, color), values in zip(GEAR_OUTCOMES, zip(*gear.values())):
            bars = axis.barh(list(gear), values, left=left, label=label, color=color)
            axis.bar_label(bars, [str(value) if value else "" for value in values],
                           label_type="center", color="white")
            left = [offset + value for offset, value in zip(left, values)]
        axis.set_title("Visual protective gear checks", loc="left")
        axis.legend(loc="lower right")
    if counts:
        axis = next(axes)
        bars = axis.barh(list(counts), list(counts.values()), color="#65758c")
        axis.bar_label(bars, padding=4)
        axis.set_xlim(0, max(counts.values()) * 1.2)
        axis.set_title("Visual worker–machine assessments", loc="left")
    for axis in figure.axes:
        axis.invert_yaxis()
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    canvas = FigureCanvasTkAgg(figure, master=content)
    canvas.draw()
    canvas.get_tk_widget().pack(fill="both", expand=True)


if __name__ == "__main__":
    open_viewer(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
