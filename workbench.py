"""Standalone local editor. All geometry and neural inference run in this process."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from queue import Empty, Queue
import re
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from PIL import Image, ImageTk

from kernel import write_step
from prepare import json_text
from rendering import conditions, fit_camera, studio_rgb, triangles
from run import EXAMPLE, LABELS, Engine, accepted, summary_line
from symbolic import (
    ARITY,
    LABEL,
    NeedValues,
    as_document,
    commands,
    empty_doc,
    instantiate,
    language,
    numeric_events,
)


def field_dialog(root, title, fields):
    win = tk.Toplevel(root)
    win.title(title)
    win.transient(root)
    body = ttk.Frame(win, padding=14)
    body.pack(fill="both", expand=True)
    entries, answer = {}, []
    for index, (key, label, initial) in enumerate(fields):
        ttk.Label(body, text=label).grid(row=index, column=0, sticky="w", padx=(0, 12), pady=2)
        entry = ttk.Entry(body, width=24)
        entry.grid(row=index, column=1, pady=2)
        entry.insert(0, str(initial) if initial is not None else "")
        entries[key] = entry

    def ok(_=None):
        answer.append({name: w.get().strip() for name, w in entries.items()})
        win.destroy()

    ttk.Button(body, text="确定", command=ok).grid(row=len(entries), column=1, sticky="e", pady=(8, 0))
    win.bind("<Return>", ok)
    win.bind("<Escape>", lambda _: win.destroy())
    win.grab_set()
    if entries:
        next(iter(entries.values())).focus_set()
    root.wait_window(win)
    return answer[0] if answer else None


def assign(doc, name, expression):
    doc["relations"].pop(name, None)
    if not expression:
        doc["bindings"][name] = None
        return
    try:
        doc["bindings"][name] = float(expression)
    except ValueError:
        match = re.fullmatch(r"(equal|half|double|opposite|midpoint)\(([^)]+)\)", expression)
        if not match:
            raise ValueError("可输入毫米值或关系表达式，例如 half(Rhub)。")
        kind = match[1]
        args = [a.strip() for a in match[2].split(",")]
        if len(args) != ARITY[kind] or any(not a.isidentifier() for a in args):
            raise ValueError("关系表达式的符号或参数个数有误。")
        doc["bindings"].pop(name, None)
        doc["relations"][name] = {"kind": kind, "args": args}


REL_ZH = {
    "CENTER": "基准原点",
    "FREE_XY": "独立中心坐标",
    "COAXIAL_LAST": "与上个凸台同轴",
    "HALF_PARENT_RADIUS": "半径等于凸台半径的一半",
    "HEIGHT_EQ_PLATE": "高等于板厚",
    "H_FREE": "独立高度",
    "R_FREE": "独立半径",
    "DEPTH_FREE": "独立深度",
    "DEPTH_HALF_PLATE": "深度等于半板厚",
    "MIRROR_XY": "双轴镜像",
    "MIRROR_X": "左右镜像",
    "R_SHARED": "等径",
    "LW_FREE": "独立长宽",
}


def description(cmd):
    return " · ".join([LABEL[cmd[0]], *[REL_ZH[t] for t in cmd[1:] if t in REL_ZH]])


class Workbench:
    def __init__(self, root, engine, path=EXAMPLE, *, dialogs=filedialog, fields=field_dialog):
        self.root, self.engine = root, engine
        self.dialogs, self.fields = dialogs, fields
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.mail = Queue()
        self.revision, self.ticket = 0, None
        self.future = self.analysis = self.forecast = None
        self.azimuth = -55
        self.photos = {}
        self.undo_stack = []
        self.choice = tk.StringVar()
        self.status = tk.StringVar(value="正在读取建模历史…")
        self.suffix = tk.StringVar()
        root.title("建模序列工作台")
        root.minsize(890, 600)
        root.geometry("1080x705")
        style = ttk.Style(root)
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 17, "bold"))
        style.configure("Section.TLabel", font=("Microsoft YaHei UI", 10, "bold"))
        main = ttk.Frame(root, padding=16)
        main.pack(fill="both", expand=True)
        bar = ttk.Frame(main)
        bar.pack(fill="x", pady=(0, 12))
        ttk.Label(bar, text="建模序列工作台", style="Title.TLabel").pack(side="left")
        ttk.Button(bar, text="新建底板", command=self.new_plate).pack(side="left", padx=(16, 4))
        ttk.Button(bar, text="添加特征", command=self.add_feature).pack(side="left", padx=3)
        ttk.Button(bar, text="参数与关系", command=self.parameters).pack(side="left", padx=3)
        ttk.Button(bar, text="公开草图", command=self.public_window).pack(side="left", padx=3)
        ttk.Button(bar, text="通用序列", command=self.sequence_window).pack(side="left", padx=3)
        ttk.Button(bar, text="保存历史", command=self.save_history).pack(side="right")
        ttk.Button(bar, text="打开历史", command=self.load_history).pack(side="right", padx=6)
        panes = ttk.Panedwindow(main, orient="horizontal")
        panes.pack(fill="both", expand=True)
        left, right = ttk.Frame(panes), ttk.Frame(panes, padding=(14, 0, 0, 0))
        panes.add(left, weight=2)
        panes.add(right, weight=3)
        notebook = ttk.Notebook(left)
        notebook.pack(fill="both", expand=True)
        edit_tab, tree_tab = ttk.Frame(notebook), ttk.Frame(notebook)
        notebook.add(tree_tab, text="特征与符号关系")
        notebook.add(edit_tab, text="源序列 · 可编辑")
        self.editor = ScrolledText(
            edit_tab, width=36, height=22, wrap="none", font=("Consolas", 10), undo=True
        )
        self.editor.pack(fill="both", expand=True)
        self.simplified = ScrolledText(
            tree_tab, width=36, height=22, wrap="word", font=("Consolas", 10), state="disabled"
        )
        self.simplified.pack(fill="both", expand=True)
        ttk.Button(left, text="撤销最后一条操作", command=self.undo_operation).pack(anchor="w", pady=(8, 0))
        pair = ttk.Frame(right)
        pair.pack(fill="both", expand=True)
        self.panels = {}
        for col, (key, caption) in enumerate((("current", "当前实体"), ("predicted", "完工预测 · 扩散预览"))):
            frame = ttk.Frame(pair)
            frame.grid(row=0, column=col, sticky="nsew", padx=(0, 3))
            ttk.Label(frame, text=caption, style="Section.TLabel").pack(anchor="w")
            self.panels[key] = ttk.Label(frame, anchor="center")
            self.panels[key].pack(fill="both", expand=True)
            pair.columnconfigure(col, weight=1, uniform="preview")
        pair.rowconfigure(0, weight=1)
        angles = ttk.Frame(right)
        angles.pack(fill="x", pady=(0, 12))
        ttk.Button(angles, text="左转 20°", command=lambda: self.rotate(-20)).pack(side="left")
        ttk.Button(angles, text="右转 20°", command=lambda: self.rotate(20)).pack(side="left", padx=5)
        ttk.Label(right, text="下一步候选", style="Section.TLabel").pack(anchor="w")
        self.choices = ttk.Combobox(right, textvariable=self.choice, state="readonly", width=44)
        self.choices.pack(fill="x", pady=5)
        self.choices.bind("<<ComboboxSelected>>", lambda _: self.refresh_branch())
        ttk.Label(right, textvariable=self.suffix, wraplength=475, justify="left").pack(anchor="w", pady=6)
        actions = ttk.Frame(right)
        actions.pack(fill="x", pady=(4, 0))
        self.adopt = ttk.Button(actions, text="采用所选操作", command=self.accept, state="disabled")
        self.adopt.pack(side="left")
        self.save_step = ttk.Button(
            actions, text="导出预测 STEP", command=self.export_prediction, state="disabled"
        )
        self.save_step.pack(side="left", padx=6)
        ttk.Button(actions, text="导出当前 STEP", command=self.export_current).pack(side="left")
        ttk.Label(main, textvariable=self.status, wraplength=970, justify="left").pack(
            anchor="w", pady=(11, 0)
        )
        self.editor.bind("<<Modified>>", self.modified)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.replace(path.read_text(encoding="utf-8-sig"))
        self.poll = root.after(45, self.drain)

    def replace(self, text):
        self.editor.delete("1.0", "end")
        self.editor.insert("1.0", text)
        self.editor.edit_modified(False)
        self.changed()

    def modified(self, _event):
        if self.editor.edit_modified():
            self.editor.edit_modified(False)
            self.undo_stack.clear()
            self.changed()

    def commit(self, doc):
        self.undo_stack.append(self.editor.get("1.0", "end-1c"))
        self.replace(json_text(doc))

    def invalidate(self):
        self.revision += 1
        if self.future is not None:
            self.future.cancel()
        self.forecast = None
        self.save_step.state(["disabled"])
        self.adopt.state(["disabled"])
        self.suffix.set("")

    def changed(self):
        self.invalidate()
        self.analysis = None
        self.choices.set("")
        self.choices["values"] = ()
        for panel in self.panels.values():
            panel.configure(image="")
        self.set_simplified("")
        self.status.set("等待输入完成…")
        if self.ticket is not None:
            self.root.after_cancel(self.ticket)
        self.ticket = self.root.after(350, self.start_analysis)

    def start_analysis(self):
        self.ticket = None
        try:
            events = json.loads(self.editor.get("1.0", "end-1c"))
        except ValueError as exc:
            self.status.set(f"JSON 暂时无法读取 · {exc}")
            return
        self.status.set("正在求解草图、回放历史并核验候选…")
        self.submit(self.revision, events=events)

    def rotate(self, delta):
        self.azimuth += delta
        self.refresh_branch()

    def refresh_branch(self):
        if self.analysis is None:
            return
        index = self.choices.current()
        if index < 0:
            return
        self.invalidate()
        self.panels["predicted"].configure(image="")
        self.status.set("正在计算所选分支的完工预测…")
        self.submit(self.revision, analysis=self.analysis, index=index)

    def submit(self, revision, *, events=None, analysis=None, index=0):
        azimuth = self.azimuth

        def work():
            try:
                active = analysis or self.engine.analyze(events)
                if revision != self.revision:
                    return
                mesh = triangles(active.state.shape)
                current = studio_rgb(conditions(mesh, fit_camera([mesh], azimuth), 244))
                self.mail.put((revision, "geometry", (active, index, current)))
                forecast = self.engine.forecast(active, index)
                if revision != self.revision:
                    return
                images, timing = self.engine.frames(active, forecast, 244, azimuth)
                self.mail.put((revision, "preview", (forecast, images, timing)))
            except Exception as exc:
                self.mail.put((revision, "error", str(exc)))

        self.future = self.pool.submit(work)

    def set_simplified(self, text):
        self.simplified.configure(state="normal")
        self.simplified.delete("1.0", "end")
        self.simplified.insert("1.0", text)
        self.simplified.configure(state="disabled")

    def show(self, key, image):
        self.photos[key] = ImageTk.PhotoImage(Image.fromarray(image), master=self.root)
        self.panels[key].configure(image=self.photos[key])

    def drain(self):
        while True:
            try:
                revision, tag, payload = self.mail.get_nowait()
            except Empty:
                break
            if revision != self.revision:
                continue
            if tag == "error":
                self.status.set(f"无法计算本次编辑 · {payload}")
            elif tag == "geometry":
                self.analysis, index, current = payload
                self.show("current", current)
                a = self.analysis
                _, graph = language(a.doc, a.ops)
                history = [f"{LABELS.get(op['op'], op['op'])}    {summary_line(op)}" for op in a.ops]
                edges = [f"{e['from']}   {e['relation']}   {', '.join(e['to'])}" for e in graph]
                self.set_simplified("\n".join(history) + "\n\n" + "\n".join(edges))
                names = []
                for choice, _state in a.candidates:
                    names.append(f"{description(choice['command'])}    {choice['probability']:.1%}")
                self.choices["values"] = names
                self.choices.current(index)
                if a.candidates[index][0]["operation"]:
                    self.adopt.state(["!disabled"])
                self.status.set(
                    f"几何等价已验证 · {len(a.events)} 条记录 → {len(a.ops)} 步 · 正在生成扩散预览…"
                )
            elif tag == "preview":
                self.forecast, images, timing = payload
                self.show("current", images["current"])
                if "predicted" in images:
                    self.show("predicted", images["predicted"])
                else:
                    self.panels["predicted"].configure(image="")
                names = [LABELS[s["action"]] for s in self.forecast.actions]
                names.append(
                    {
                        "model_finish": "结束建模",
                        "step_limit": "达到推演上限",
                        "safety_limit": "达到安全预算",
                        "needs_binding": "待赋值 " + ", ".join(self.forecast.unbound),
                    }[self.forecast.stop_reason]
                )
                self.suffix.set("预测序列　" + " → ".join(names))
                if self.forecast.final_state is not None:
                    self.save_step.state(["!disabled"])
                a = self.analysis
                v = a.proof["raw_only_mm3"] + a.proof["simplified_only_mm3"]
                suffix = (
                    f"扩散采样 {timing['ddim_ms']:.0f} ms"
                    if timing["ddim_ms"] is not None
                    else "打开「参数与关系」给待定符号赋值"
                )
                self.status.set(f"{len(a.events)} 条记录 → {len(a.ops)} 步　双向差集 {v:.3g} mm³　{suffix}")
        self.poll = self.root.after(45, self.drain)

    def accept(self):
        index = self.choices.current()
        if self.analysis is not None and index >= 0:
            candidate = self.analysis.candidates[index][0]
            if candidate["operation"]:
                doc = accepted(self.analysis.doc, candidate)
                self.complete_and_commit(doc, candidate["unbound"])

    def complete_and_commit(self, doc, missing):
        doc = as_document(doc)
        if missing:
            values = self.fields(self.root, "给新特征的符号赋值", [(n, n, "") for n in missing])
            if values is None:
                return
            try:
                for n, v in values.items():
                    assign(doc, n, v)
                numeric_events(doc, doc["history"])
            except ValueError as exc:
                self.status.set(str(exc))
                return
        self.commit(doc)

    def new_plate(self):
        values = self.fields(
            self.root,
            "新底板 · mm",
            [(k, t, "") for k, t in (("L", "长度 L"), ("W", "宽度 W"), ("T", "板厚 T"))],
        )
        if values is None:
            return
        try:
            doc = empty_doc()
            doc["bindings"] = {k: float(v) for k, v in values.items()}
            doc["history"] = [{"op": "plate", "id": "base", "length": "$L", "width": "$W", "thickness": "$T"}]
            self.commit(doc)
        except ValueError as exc:
            self.status.set(str(exc))

    def add_feature(self):
        if self.analysis is None:
            return
        a = self.analysis
        options = [cmd for cmd in commands(a.ops) if cmd[0] != "STOP"]
        win = tk.Toplevel(self.root)
        win.title("添加参数化特征")
        choice = ttk.Combobox(win, values=[description(c) for c in options], width=48, state="readonly")
        choice.pack(padx=12, pady=12)
        choice.current(0)
        selected = []

        def select():
            selected.append(choice.current())
            win.destroy()

        ttk.Button(win, text="采用此约束", command=select).pack(pady=(0, 10))
        win.transient(self.root)
        win.grab_set()
        self.root.wait_window(win)
        if not selected:
            return
        op, doc = instantiate(a.doc, a.ops, options[selected[0]])
        doc = {**doc, "history": [*doc["history"], op]}
        missing = []
        try:
            numeric_events(doc, [op])
        except NeedValues as exc:
            missing = exc.names
        self.complete_and_commit(doc, missing)

    def parameters(self):
        try:
            doc = as_document(json.loads(self.editor.get("1.0", "end-1c")))
            values = dict(doc["bindings"])
            for name, rel in doc["relations"].items():
                values[name] = rel["kind"] + "(" + ",".join(rel["args"]) + ")"
            if self.forecast:
                for name in self.forecast.unbound:
                    values.setdefault(name, None)
            edited = self.fields(
                self.root, "符号绑定 · mm 或 half(R) 等关系", [(n, n, v) for n, v in values.items()]
            )
            if edited is None:
                return
            for name, expr in edited.items():
                assign(doc, name, expr)
            self.commit(doc)
        except ValueError as exc:
            self.status.set(str(exc))

    def undo_operation(self):
        if self.undo_stack:
            self.replace(self.undo_stack.pop())
            return
        try:
            doc = as_document(json.loads(self.editor.get("1.0", "end-1c")))
            if len(doc["history"]) > 1:
                doc["history"].pop()
                self.replace(json_text(doc))
        except ValueError as exc:
            self.status.set(str(exc))

    def load_history(self):
        name = self.dialogs.askopenfilename(filetypes=[("JSON", "*.json")])
        if name:
            try:
                source=json.loads(Path(name).read_text(encoding="utf-8-sig"))
                from cad_sequence import is_sequence
                if is_sequence(source):
                    self.sequence_window(Path(name))
                else:
                    self.commit(as_document(source))
            except (OSError, ValueError) as exc:
                messagebox.showerror("读取失败", str(exc), parent=self.root)

    def save_history(self):
        if self.analysis is None:
            self.status.set("完成本次序列的几何验证后即可保存。")
            return
        name = self.dialogs.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")])
        if name:
            try:
                Path(name).write_text(json_text(self.analysis.doc) + "\n", encoding="utf-8")
            except OSError as exc:
                messagebox.showerror("保存失败", str(exc), parent=self.root)

    def export_prediction(self):
        if self.forecast is None or self.forecast.final_state is None:
            return
        self.export_shape(self.forecast.final_state.shape)

    def sequence_window(self, path=None):
        from cad_studio import studio
        studio(tk.Toplevel(self.root),path)

    def export_current(self):
        if self.analysis is not None:
            self.export_shape(self.analysis.state.shape)

    def export_shape(self, shape):
        name = self.dialogs.asksaveasfilename(defaultextension=".step", filetypes=[("STEP", "*.step")])
        if name:
            try:
                write_step(shape, name)
                self.status.set(f"已导出实体　{name}")
            except (OSError, RuntimeError, ValueError) as exc:
                messagebox.showerror("导出失败", str(exc), parent=self.root)

    def public_window(self):
        from public_part import suggest
        from prepare import ROOT

        saved = ROOT / "out" / "fusion_holdout" / "comparison.json"
        example = (
            json.loads(saved.read_text(encoding="utf-8"))["id"] if saved.exists() else "37040_ecbcd25e_0013"
        )
        win = tk.Toplevel(self.root)
        win.title("Fusion 360 Gallery · 公开草图续建")
        panel = ttk.Frame(win, padding=12)
        panel.pack(fill="both", expand=True)
        part = tk.StringVar(value=example)
        depth = tk.StringVar()
        region = tk.StringVar()
        note = tk.StringVar(value="输入项目零件 ID，留空 D 可先查看符号指令。")
        ttk.Label(panel, text="零件 ID").grid(row=0, column=0, sticky="w")
        ttk.Entry(panel, textvariable=part, width=30).grid(row=1, column=0, padx=(0, 8))
        ttk.Label(panel, text="拉伸长度 D · mm").grid(row=0, column=1, sticky="w")
        ttk.Entry(panel, textvariable=depth, width=16).grid(row=1, column=1, sticky="w")
        ttk.Label(panel, text="选中轮廓 · 可留空").grid(row=0, column=2, sticky="w")
        region_box = ttk.Combobox(panel, textvariable=region, width=10)
        region_box.grid(row=1, column=2, sticky="w")
        ttk.Label(panel, text="当前实体 · 橙色为候选轮廓").grid(row=2, column=0, sticky="w", pady=(12, 0))
        ttk.Label(panel, text="续建预览").grid(row=2, column=1, sticky="w", pady=(12, 0))
        before = ttk.Label(panel)
        before.grid(row=3, column=0)
        after = ttk.Label(panel)
        after.grid(row=3, column=1)
        ttk.Label(panel, textvariable=note, wraplength=540).grid(
            row=4, column=0, columnspan=2, sticky="w", pady=8
        )
        work = {"serial": 0, "shape": None, "photos": []}
        save = ttk.Button(
            panel, text="导出续建 STEP", command=lambda: self.export_shape(work["shape"]), state="disabled"
        )
        save.grid(row=5, column=1, sticky="e")

        def compute():
            work["serial"] += 1
            serial = work["serial"]
            save.state(["disabled"])
            try:
                length = float(depth.get()) if depth.get().strip() else None
            except ValueError:
                note.set("D 需要输入毫米数值。")
                return
            note.set("正在从已有草图推断…")
            future = self.pool.submit(
                suggest, self.engine, part.get().strip(), length, region=region.get().strip() or None
            )

            def finish():
                if not win.winfo_exists() or serial != work["serial"]:
                    return
                if not future.done():
                    win.after(70, finish)
                    return
                try:
                    result, _, shape, current, preview = future.result()
                    region_box["values"] = ["", *result["visible_regions"]]
                    photos = [ImageTk.PhotoImage(Image.fromarray(current), master=win)]
                    before.configure(image=photos[0])
                    if preview is not None:
                        photos.append(ImageTk.PhotoImage(Image.fromarray(preview), master=win))
                        after.configure(image=photos[1])
                        save.state(["!disabled"])
                    else:
                        after.configure(image="")
                    work.update(shape=shape, photos=photos)
                    note.set(
                        " ".join(result["command"])
                        + ("　待赋值 D" if result["unbound"] else "　已通过实体回放")
                    )
                except (ValueError, KeyError, RuntimeError, OSError) as exc:
                    note.set(str(exc))

            win.after(60, finish)

        ttk.Button(panel, text="从草图续建", command=compute).grid(row=5, column=0, sticky="w")
        compute()

    def close(self):
        self.revision += 1
        if self.ticket is not None:
            self.root.after_cancel(self.ticket)
        self.root.after_cancel(self.poll)
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    if (EXAMPLE.parent.parent/"models"/"commands.pt").exists():
        Workbench(root, Engine())
    else:
        from cad_studio import studio
        studio(root)
    root.mainloop()
