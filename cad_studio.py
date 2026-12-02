import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from cad_sequence import CATALOG, DIALECT
from evidence import ROOT
from sequence_runtime import SequenceService, accept


EXAMPLE = ROOT / "examples" / "flanged_sleeve.json"


def load_bytes(raw, suffix, home):
    archive = home / "originals"
    archive.mkdir(parents=True, exist_ok=True)
    (archive / sha256(raw).hexdigest()).write_bytes(raw)
    if suffix.lower() == ".gcad":
        from local_topology import load
        import io
        import zipfile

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


def new_design():
    return {
        "dialect": DIALECT,
        "units": "m",
        "bindings": {},
        "relations": {},
        "history": [],
    }


def studio(window, path=None, initial_context=None, initial_mode="local"):
    import tkinter as tk
    from tkinter import filedialog, ttk
    from tkinter.scrolledtext import ScrolledText
    from PIL import Image, ImageTk

    window.title("通用 CAD 序列")
    window.geometry("960x660")
    top = ttk.Frame(window, padding=10)
    top.pack(fill="x")
    task = ttk.Frame(window, padding=(10, 0, 10, 6))
    task.pack(fill="x")
    context_input = tk.StringVar()
    ttk.Label(task, text="设计任务").pack(side="left")
    ttk.Entry(task, textvariable=context_input).pack(
        side="left", fill="x", expand=True, padx=6
    )
    mode = tk.StringVar(value=initial_mode)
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
    explanation = tk.StringVar()
    ttk.Label(right, textvariable=explanation, wraplength=365).pack(anchor="w")
    note = tk.StringVar(value="就绪")
    ttk.Label(window, textvariable=note, wraplength=910, padding=10).pack(fill="x")
    pool = ThreadPoolExecutor(max_workers=1)
    service = SequenceService()
    state = {}

    def replace(doc):
        context_input.set(doc.get("context", ""))
        editor.delete("1.0", "end")
        editor.insert(
            "1.0",
            json.dumps(
                {k: v for k, v in doc.items() if k != "context"},
                indent=2,
                ensure_ascii=False,
            ),
        )

    def snapshot():
        return editor.get("1.0", "end-1c"), context_input.get().strip()

    def document_text():
        text, context = snapshot()
        doc = json.loads(text)
        if not isinstance(doc, dict):
            raise ValueError("请输入 CAD 文档对象。")
        if context:
            doc["context"] = context
        return json.dumps(doc, ensure_ascii=False, indent=2)

    def save_design():
        try:
            text = document_text()
            target = filedialog.asksaveasfilename(
                defaultextension=".json", filetypes=[("CAD 序列", "*.json")]
            )
            if target:
                Path(target).write_text(text, encoding="utf8")
        except (ValueError, OSError) as exc:
            note.set(str(exc))

    def open_path(p):
        if p:
            try:
                p = Path(p)
                replace(load_bytes(p.read_bytes(), p.suffix, service.evidence.home))
            except (ValueError, OSError) as exc:
                note.set(str(exc))

    def submit():
        inputs = snapshot()
        results.delete(0, "end")
        explanation.set("")
        state.clear()
        picture.config(image="")
        try:
            text = document_text()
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
                if snapshot() != inputs:
                    note.set("序列已编辑，请重新计算。")
                    return
                state.update(report=report, inputs=inputs)
                root = Path(report["directory"])
                path = root / "predicted.png"
                if not path.exists():
                    path = root / "current.png"
                if path.exists():
                    photo = ImageTk.PhotoImage(Image.open(path), master=window)
                    picture.configure(image=photo)
                    picture.image = photo
                for row in report["recommendations"]:
                    detail = (
                        f"  自由度 {row['pose_dof']}"
                        if "pose_dof" in row
                        else f"  可建模系数 {row['modelability']:.2f}"
                        if "modelability" in row
                        else ""
                    )
                    results.insert("end", f"{row['op']}   {row['status']}{detail}")
                for decision in report.get("design_decisions", []):
                    results.insert("end", decision)
                if report["recommendations"]:
                    results.selection_set(0)
                    describe()
                note.set(f"推演结果 {report['stop']}　输出 {root}")
            except Exception as exc:
                note.set(str(exc))

        finish()

    def chosen():
        selection = results.curselection()
        if not selection or state.get("inputs") != snapshot():
            return
        report = state["report"]
        i = selection[0]
        if i < len(report["recommendations"]):
            return report["recommendations"][i]
        focus = report["design_decisions"][i - len(report["recommendations"])]
        return {"candidate": {"kind": "scope", "focus": focus}, "task_reason": focus}

    def describe(_event=None):
        row = chosen() or {}
        details = [
            row.get("task_reason", row.get("reason", "")),
            row.get("semantic_judgement", {}).get("reason", ""),
        ]
        if row.get("constraints"):
            details.append("、".join(c["op"] for c in row["constraints"]))
        explanation.set("\n".join(s for s in details if s))

    def adopt():
        choice = (chosen() or {}).get("candidate")
        if choice:
            root = Path(state["report"]["directory"])
            replace(
                accept(
                    json.loads((root / "simplified.json").read_text(encoding="utf8")),
                    choice,
                )
            )
            note.set("已采用候选。待定符号可在 bindings 中填写。")

    results.bind("<<ListboxSelect>>", describe)
    ttk.Button(top, text="新建任务", command=lambda: replace(new_design())).pack(
        side="left"
    )
    ttk.Button(top, text="保存", command=save_design).pack(side="left")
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
    if path is None:
        replace(new_design())
    else:
        open_path(path)
    if initial_context is not None:
        context_input.set(initial_context)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path, nargs="?")
    p.add_argument(
        "--context",
        help="Design task or assembly intent, including before the first CAD command.",
    )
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
        studio(window, a.source, a.context, a.mode)
        window.mainloop()
    else:
        service = SequenceService()
        source = a.source or (EXAMPLE if a.context is None else None)
        doc = (
            load_bytes(source.read_bytes(), source.suffix, service.evidence.home)
            if source
            else new_design()
        )
        if a.context is not None:
            doc["context"] = a.context
        from isolated_replay import run

        report = run(doc, a.out, a.mode, a.horizon, kernel_candidate=a.kernel_candidate)
        print(json.dumps(report, indent=2, ensure_ascii=False))
