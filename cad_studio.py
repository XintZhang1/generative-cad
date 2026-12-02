import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from cad_sequence import CATALOG
from evidence import ROOT
from sequence_runtime import SequenceService, accept


EXAMPLE = ROOT / "examples" / "flanged_sleeve.json"


def load_bytes(raw, suffix, home):
    archive = home / "originals"
    archive.mkdir(parents=True, exist_ok=True)
    (archive / sha256(raw).hexdigest()).write_bytes(raw)
    if suffix.lower() == ".gcad":
        from local_topology import load
        import io, zipfile

        load(io.BytesIO(raw))
        with zipfile.ZipFile(io.BytesIO(raw)) as stored:
            if "history.json" not in stored.namelist():
                raise ValueError("This geometry archive contains no editable history.")
            return json.loads(stored.read("history.json"))
    text = raw.decode("utf-8-sig")
    if suffix == ".py":
        from sequence_corpus import parse_program

        doc = parse_program(text)
    else:
        doc = json.loads(text)
    if not isinstance(doc, dict):
        doc = {"dialect": "external", "history": doc}
    return doc


def studio(window, path=None):
    import tkinter as tk
    from tkinter import filedialog, ttk
    from tkinter.scrolledtext import ScrolledText
    from PIL import Image, ImageTk

    window.title("通用 CAD 序列")
    window.geometry("960x660")
    top = ttk.Frame(window, padding=10)
    top.pack(fill="x")
    mode = tk.StringVar(value="local")
    ttk.Label(top, text="推断模式").pack(side="left")
    ttk.Combobox(
        top,
        textvariable=mode,
        values=["local", "assist", "teacher"],
        state="readonly",
        width=9,
    ).pack(side="left", padx=5)
    pane = ttk.Panedwindow(window, orient="horizontal")
    pane.pack(expand=True, fill="both", padx=10)
    editor = ScrolledText(pane, wrap="none", width=55)
    right = ttk.Frame(pane, padding=8)
    pane.add(editor, weight=3)
    pane.add(right, weight=2)
    picture = ttk.Label(right)
    picture.pack()
    results = tk.Listbox(right, height=5)
    results.pack(fill="x", pady=10)
    note = tk.StringVar(value="就绪")
    ttk.Label(window, textvariable=note, wraplength=910, padding=10).pack(fill="x")
    pool = ThreadPoolExecutor(max_workers=1)
    service = SequenceService()
    state = {}

    def replace(doc):
        editor.delete("1.0", "end")
        editor.insert("1.0", json.dumps(doc, indent=2, ensure_ascii=False))

    def open_path(p):
        if p:
            try:
                p = Path(p)
                replace(load_bytes(p.read_bytes(), p.suffix, service.evidence.home))
            except (ValueError, OSError) as exc:
                note.set(str(exc))

    def submit():
        text = editor.get("1.0", "end-1c")
        results.delete(0, "end")
        state.clear()
        picture.config(image="")
        try:
            doc = load_bytes(text.encode(), ".json", service.evidence.home)
        except ValueError as exc:
            note.set(str(exc))
            return
        go.state(["disabled"])
        note.set("正在重放并评估可建模性…")
        from isolated_replay import run

        future = pool.submit(run, doc, ROOT / "out" / "studio", mode.get(), 3, text)

        def finish():
            if not future.done():
                window.after(100, finish)
                return
            go.state(["!disabled"])
            try:
                report = future.result()
                if editor.get("1.0", "end-1c") != text:
                    note.set("序列已编辑，请重新计算。")
                    return
                state.update(report=report, text=text)
                root = Path(report["directory"])
                path = root / "predicted.png"
                if not path.exists():
                    path = root / "current.png"
                if path.exists():
                    photo = ImageTk.PhotoImage(Image.open(path), master=window)
                    picture.configure(image=photo)
                    picture.image = photo
                for row in report["recommendations"]:
                    results.insert(
                        "end",
                        f"{row['op']}   {row['status']}   可建模系数 {row['modelability']:.2f}",
                    )
                note.set(f"推演结果 {report['stop']}　输出 {root}")
            except Exception as exc:
                note.set(str(exc))

        finish()

    def adopt():
        selection = results.curselection()
        if not selection or state.get("text") != editor.get("1.0", "end-1c"):
            return
        choice = state["report"]["recommendations"][selection[0]]["candidate"]
        if choice:
            root = Path(state["report"]["directory"])
            replace(
                accept(
                    json.loads((root / "simplified.json").read_text(encoding="utf8")),
                    choice,
                )
            )
            note.set("已采用候选。待定符号可在 bindings 中填写。")

    ttk.Button(
        top, text="打开序列", command=lambda: open_path(filedialog.askopenfilename())
    ).pack(side="left", padx=5)
    go = ttk.Button(top, text="重放并预测", command=submit)
    go.pack(side="left")
    ttk.Button(right, text="采用所选指令", command=adopt).pack(anchor="w")

    def close():
        pool.shutdown(wait=False, cancel_futures=True)
        window.destroy()

    window.protocol("WM_DELETE_WINDOW", close)
    open_path(path or EXAMPLE)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path, nargs="?", default=EXAMPLE)
    p.add_argument("--catalog", action="store_true")
    p.add_argument("--mode", choices=("local", "assist", "teacher"), default="local")
    p.add_argument("--gui", action="store_true")
    p.add_argument(
        "--kernel-candidate",
        action="store_true",
        help="Evaluate the experimental supervised kernel-state weights in a CLI replay.",
    )
    p.add_argument("--horizon", type=int, default=3)
    p.add_argument("--out", type=Path, default=ROOT / "out" / "sequences")
    a = p.parse_args()
    if a.catalog:
        print(json.dumps({k: sorted(v) for k, v in CATALOG.items()}, indent=2))
    elif a.gui:
        import tkinter as tk

        window = tk.Tk()
        studio(window, a.source)
        window.mainloop()
    else:
        service = SequenceService()
        raw = a.source.read_bytes()
        doc = load_bytes(raw, a.source.suffix, service.evidence.home)
        from isolated_replay import run

        report = run(doc, a.out, a.mode, a.horizon, kernel_candidate=a.kernel_candidate)
        print(json.dumps(report, indent=2, ensure_ascii=False))
