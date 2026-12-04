import { Viewport, thumbnail } from "./view.js";

const $ = (s) => document.querySelector(s),
  all = (s) => [...document.querySelectorAll(s)];
const view = new Viewport(),
  modal = $("#modal"),
  body = $("#modal-body");
let state = null,
  selected = null,
  epoch = 0,
  pollTimer = null,
  working = false,
  modalAction = null,
  timer = null;
let hiddenParts = new Set(),
  extraParts = new Set(),
  meshes = new Map(),
  thumbMeshes = new Map();
const fragment = location.hash.slice(1);
if (fragment) {
  sessionStorage.setItem("cad-session", fragment);
  history.replaceState(null, "", location.pathname);
}
const token = sessionStorage.getItem("cad-session") || "";
const Ops = {
  box: "创建长方体",
  cylinder: "创建圆柱",
  cone: "创建圆锥",
  fuse: "布尔融合",
  cut: "布尔切除",
  common: "布尔求交",
  derive: "符号关系",
  solve: "求解约束",
};
const directionIcon = {
  assembly: "layers-intersect",
  process: "tool",
  weight: "weight",
  continue: "arrow-right",
};
function el(tag, cls, text) {
  const x = document.createElement(tag);
  if (cls) x.className = cls;
  if (text !== undefined) x.textContent = text;
  return x;
}
function icon(name) {
  const i = el("i", "ti ti-" + name);
  i.setAttribute("aria-hidden", "true");
  return i;
}
function toast(text) {
  clearTimeout(timer);
  $("#toast").textContent = text;
  $("#toast").hidden = false;
  timer = setTimeout(() => ($("#toast").hidden = true), 3900);
}
async function api(path, data, blob = false) {
  const opt = {
    method: data === undefined ? "GET" : "POST",
    headers: { "X-Cad-Session": token },
  };
  if (data !== undefined) {
    opt.headers["Content-Type"] = "application/json";
    opt.body = JSON.stringify(data);
  }
  const r = await fetch("/api/" + path, opt);
  if (!r.ok) {
    const j = await r.json().catch(() => ({}));
    throw Error(j.error || "HTTP " + r.status);
  }
  return blob ? r : await r.json();
}
const payload = () => ({ revision: state.revision, project: state.id });
async function mutate(path, data) {
  if (working) return;
  working = true;
  controls();
  try {
    const next = await api(path, data);
    await apply(next);
    return true;
  } catch (e) {
    toast(e.message);
    try {
      await apply(await api("state"));
    } catch {}
    return false;
  } finally {
    working = false;
    controls();
  }
}
function poll() {
  clearTimeout(pollTimer);
  if (state?.busy)
    pollTimer = setTimeout(async () => {
      try {
        await apply(await api("state"));
      } catch (e) {
        toast(e.message);
      }
    }, 280);
}
function mesh(kind, key) {
  const s = state,
    id = [s.id, s.revision, kind, kind === "option" ? s.round : "", key].join(
      "/",
    );
  if (!meshes.has(id)) {
    const query = new URLSearchParams({
      revision: s.revision,
      project: s.id,
      kind,
      key,
      round: s.round || "",
    });
    meshes.set(
      id,
      api("mesh?" + query).catch((e) => {
        meshes.delete(id);
        throw e;
      }),
    );
  }
  return meshes.get(id);
}
async function updateScene(fit) {
  const current = ++epoch,
    parts = new Map();
  const ids = [
    ...new Set([
      ...state.roots.map((r) => r.id).filter((id) => !hiddenParts.has(id)),
      ...extraParts,
    ]),
  ];
  try {
    const values = await Promise.all(ids.map((id) => mesh("part", id)));
    if (current !== epoch) return;
    ids.forEach((id, i) => parts.set(id, values[i]));
    view.assign(parts, fit);
    $("#face-count").textContent =
      values.reduce((n, v) => n + v.i.length / 3, 0).toLocaleString() +
      " 个三角面";
    $("#stage-message").hidden = Boolean(parts.size);
    $("#stage-message").textContent = state.roots.length
      ? "实体已隐藏"
      : "当前工程尚无实体";
    await updateGhost();
  } catch (e) {
    if (current === epoch) toast(e.message);
  }
}
async function updateGhost() {
  const key = selected,
    round = state?.round,
    card = state?.cards.find((c) => c.key === key);
  if (!key || !card?.has_mesh) {
    view.setGhost(null);
    return;
  }
  try {
    const m = await mesh("option", key);
    if (selected === key && state.round === round) view.setGhost(m);
  } catch (e) {
    if (selected === key) toast(e.message);
  }
}
function treeRows(sel, rows, isTool) {
  const parent = $(sel);
  parent.replaceChildren();
  for (const r of rows) {
    const visible = isTool ? extraParts.has(r.id) : !hiddenParts.has(r.id),
      row = el(
        "div",
        "tree-item" +
          (isTool ? "" : " solid") +
          (!visible ? " hiddenpart" : ""),
      );
    row.append(icon(isTool ? "box-model-2" : "cube"), el("span", null, r.name));
    const eye = el("button", "tiny");
    eye.append(icon(visible ? "eye" : "eye-off"));
    eye.title = (visible ? "隐藏" : "显示") + r.name;
    eye.setAttribute("aria-label", eye.title);
    eye.onclick = () => {
      const set = isTool ? extraParts : hiddenParts;
      if (set.has(r.id)) set.delete(r.id);
      else set.add(r.id);
      tree();
      updateScene(false);
    };
    row.append(eye);
    parent.append(row);
  }
  if (!rows.length) parent.append(el("div", "tree-item", "暂无"));
}
function tree() {
  treeRows("#solid-rows", state.roots, false);
  treeRows("#tools-rows", state.tools, true);
  $("#solid-count").textContent = state.roots.length;
  $("#tool-count").textContent = state.tools.length;
  $("#history-count").textContent = state.history.length;
  const list = $("#history");
  list.replaceChildren();
  [...state.history].reverse().forEach((s, i) => {
    const li = el("li");
    li.append(
      el(
        "span",
        "history-no",
        String(state.history.length - i).padStart(2, "0"),
      ),
      el("span", null, Ops[s.op] || s.op),
      el("span", "hist-id", s.id || ""),
    );
    list.append(li);
  });
  const dims = $("#dims");
  dims.replaceChildren();
  const mapping = {
    outer_r: ["法兰外径", 2],
    bore_r: ["中心孔径", 2],
    hub_r: ["轴肩外径", 2],
    top_z: ["总高度", 1],
    stock_h: ["底板厚度", 1],
    bore_radius: ["孔半径", 1],
  };
  let items = Object.entries(mapping)
    .filter(([k]) => k in state.bindings)
    .map(([k, [title, f]]) => [title, state.bindings[k] * f]);
  if (!items.length)
    items = Object.entries(state.bindings)
      .filter(([k, v]) => v !== 0)
      .slice(0, 4);
  for (const [name, v] of items.slice(0, 4)) {
    const div = el("div", "dim-row");
    const b = el("b", null, Number((v * 1000).toFixed(3)).toString());
    b.append(el("small", null, "mm"));
    div.append(el("span", null, name), b);
    dims.append(div);
  }
}
function describe(c) {
  if (c.status === "duplicate") return "与同轮另一方向的几何结果相同。";
  if (c.status === "failed") return c.detail || c.code;
  if (c.status === "pending") return "模型正在读取环境编码…";
  return (
    c.description ||
    (c.effect === "finish"
      ? "核验最终交付实体。"
      : c.effect === "relation"
        ? "更新符号关系，几何体保持当前状态。"
        : "查看与已提交实体的几何差异。")
  );
}
let cardSignature = "";
function cards() {
  const fingerprint = JSON.stringify([
    state.id,
    state.revision,
    state.round,
    state.cards,
    selected,
  ]);
  if (fingerprint === cardSignature) return;
  cardSignature = fingerprint;
  const list = $("#cards");
  list.replaceChildren();
  const round = state.round;
  for (const c of state.cards) {
    const btn = el(
      "button",
      "option " + c.status + (c.key === selected ? " chosen" : ""),
    );
    btn.dataset.key = c.key;
    btn.setAttribute("aria-pressed", String(c.key === selected));
    btn.disabled = c.status !== "ready";
    const top = el("div", "top");
    top.append(
      icon(directionIcon[c.key] || "sparkles"),
      el("span", null, c.direction),
      el("i", "pick"),
    );
    const line = el("div", "body"),
      copy = el("div", "text");
    copy.append(
      el(
        "h3",
        null,
        c.title ||
          {
            pending: "正在预测",
            failed: "未通过验证",
            duplicate: "相同的下一步",
          }[c.status] ||
          "候选",
      ),
      el("p", null, describe(c)),
    );
    line.append(copy);
    if (c.has_mesh && state.roots.length) {
      const canvas = el("canvas", "thumb");
      canvas.setAttribute("aria-hidden", "true");
      line.append(canvas);
      const cid = state.id + state.revision + round + c.key;
      if (thumbMeshes.has(cid)) {
        const im = thumbMeshes.get(cid);
        canvas.width = im.width;
        canvas.height = im.height;
        canvas.getContext("2d").drawImage(im, 0, 0);
      } else
        Promise.all([mesh("part", state.roots[0].id), mesh("option", c.key)])
          .then(([m, g]) => {
            if (state.round !== round) return;
            thumbnail(canvas, m, g);
            thumbMeshes.set(cid, canvas);
          })
          .catch(() => {});
    }
    btn.append(top, line);
    if (c.delta_m3 !== null && c.delta_m3 !== undefined) {
      const delta = el("div", "delta");
      delta.append(
        icon(c.delta_m3 < 0 ? "circle-minus" : "circle-plus"),
        el(
          "span",
          null,
          (c.delta_m3 > 0 ? "+" : "") +
            Math.round(c.delta_m3 * 1e9).toLocaleString() +
            " mm³",
        ),
      );
      btn.append(delta);
    }
    btn.onclick = () => {
      selected = selected === c.key ? null : c.key;
      cards();
      controls();
      updateGhost();
    };
    list.append(btn);
  }
  const no = $("#no-options");
  no.hidden = Boolean(state.cards.length);
  if (!no.hidden)
    no.textContent = state.completed
      ? "工单已完成，可以导出实体或继续提交设计变更。"
      : state.mode === "replay"
        ? "打开随包案例查看已记录的三条预测，或连接模型生成新方案。"
        : "点击生成候选，比较同一版本的不同设计方向。";
}
function controls() {
  if (!state) return;
  const chosen = state.cards.find(
    (c) => c.key === selected && c.status === "ready",
  );
  $("#confirm").disabled = !chosen || state.busy || working || Boolean(state.interface_error);
  $("#confirm").setAttribute("aria-busy", String(working));
  $("#selection-note span").textContent = chosen
    ? chosen.effect === "finish"
      ? "确认后执行工单验收。"
      : chosen.effect === "relation"
        ? "此步更新符号关系。"
        : "当前为半透明预览，采纳后写入历史。"
    : "选择一个方向，在模型上查看叠加效果。";
  $("#alpha").disabled = !chosen?.has_mesh;
  $("#generate").disabled = state.busy || working || state.completed || Boolean(state.interface_error);
  $("#generate span").textContent = state.busy
    ? "生成中"
    : state.mode === "replay" && state.cards.length
      ? "切换模型"
      : state.cards.length
        ? "重新生成"
        : "生成候选";
  $("#round-status").textContent = state.busy
    ? "计算中"
    : state.round
      ? "同一工程版本"
      : "";
  $("#option-count").textContent = String(
    state.cards.filter((c) => c.status === "ready").length,
  );
  $("#foot-state").textContent = state.interface_error ? "工程待重新验证" : state.busy
    ? "预测中"
    : chosen
      ? "预览中"
      : state.completed
        ? "已完成"
        : "就绪";
}
async function apply(next) {
  const newProject = state?.id !== next.id,
    newRev = newProject || state?.revision !== next.revision,
    newRound = newRev || state?.round !== next.round;
  if (newRound) {
    selected = null;
    view.setGhost(null);
    thumbMeshes.clear();
  }
  if (newRev) {
    meshes.clear();
    if (newProject) {
      hiddenParts.clear();
      extraParts.clear();
    }
  }
  state = next;
  const dim = state.annotations.find(
    (a) => a.kind === "diameter" && Number.isFinite(state.bindings[a.symbol]),
  );
  view.dimension = dim
    ? "Ø " +
      Number(
        (state.bindings[dim.symbol] * (dim.factor || 1) * 1000).toFixed(3),
      ) +
      " mm"
    : null;
  $("#dimensions").disabled = !view.dimension;
  for (const s of ["#tree-name", "#breadcrumb-name", "#stage-name"])
    $(s).textContent = state.name;
  $("#collection").textContent = state.collection;
  $("#tree-code").textContent = state.code;
  $("#stage-code").textContent = state.code;
  $("#stage-tag").textContent = state.stage;
  $("#kernel").textContent =
    state.geometry.id.toUpperCase() + " " + state.geometry.version;
  const solver = state.solver;
  const status = {
    SOLVER_RUNTIME_MISSING: "待接入运行库",
    SOLVER_BRIDGE_MISSING: "桥接程序缺失",
    SOLVER_LICENSE_MISSING: "缺少授权",
    SOLVER_LICENSE_EXPIRED: "授权已过期",
    SOLVER_INTERFACE_MISMATCH: "接口不兼容",
  };
  if (newProject && state.restore_notice)
    toast("求解接口暂不可用，已保留原工程：" + state.restore_notice.file);
  $("#solver").textContent = solver.status === "registered"
    ? [solver.id, solver.version].filter(Boolean).join(" ")
    : (status[solver.code] || (solver.status === "unavailable" ? "接口不可用" : "未注册"));
  $("#solver").title = [
    solver.id, solver.code,
    ...Object.entries(solver.dimensions || {}).map(([d, v]) =>
      d + "D · " + (v.code || v.constraints.join(", "))),
  ].filter(Boolean).join(" / ");
  $("#model-label").textContent = {
    replay: "离线案例回放",
    local: state.model || "内网模型",
    deepseek: "DeepSeek V4.1 Flash",
  }[state.mode];
  $("#rev").textContent = "REV " + String(state.revision).padStart(2, "0");
  $("#saved-label").textContent = "本地已保存";
  if (newRev) {
    tree();
    await updateScene(newProject);
  }
  cards();
  controls();
  poll();
}
async function goGenerate() {
  if (state.mode === "replay" && state.cards.length) {
    settings();
    return;
  }
  await mutate("generate", payload());
}
$("#generate").onclick = goGenerate;
$("#confirm").onclick = async () => {
  if (!selected) return;
  if (
    await mutate("accept", { ...payload(), round: state.round, key: selected })
  )
    toast("已采纳，工程历史已更新");
};
function showModal(title, nodes, submit, callback) {
  $("#modal-title").textContent = title;
  body.replaceChildren(...nodes);
  $("#modal-submit").textContent = submit || "确定";
  $("#modal-submit").hidden = !callback;
  $("#modal-cancel").hidden = !callback;
  modalAction = callback;
  modal.showModal();
}
$("#modal-close").onclick = $("#modal-cancel").onclick = () => modal.close();
$("#modal-form").onsubmit = async (e) => {
  e.preventDefault();
  if (modalAction) {
    $("#modal-submit").disabled = true;
    try {
      await modalAction();
    } catch (err) {
      toast(err.message);
    } finally {
      $("#modal-submit").disabled = false;
    }
  }
};
function field(label, child) {
  const wrapper = el("div"),
    l = el("label", null, label);
  child.id = "f-" + Math.random().toString(36).slice(2);
  l.htmlFor = child.id;
  wrapper.append(l, child);
  return wrapper;
}
function optionInput(items, value) {
  const s = el("select");
  for (const [v, label] of items) {
    const o = el("option", null, label);
    o.value = v;
    s.append(o);
  }
  s.value = value;
  return s;
}
function settings() {
  const cfg = state.config,
    mode = optionInput(
      [
        ["replay", "随包案例回放"],
        ["local", "内网 Chat Completions"],
        ["deepseek", "DeepSeek V4.1 Flash"],
      ],
      cfg.mode || "replay",
    );
  const url = el("input"),
    model = el("input"),
    pass = el("input");
  url.placeholder = "http://model.internal:8000/v1";
  url.value = cfg.base_url || "";
  model.placeholder = "内网部署的模型 ID";
  model.value = cfg.model || "";
  pass.type = "password";
  pass.autocomplete = "off";
  pass.placeholder = "可选，仅在本次运行中使用";
  const strategy = optionInput(
    [
      ["server", "服务端已关闭思考"],
      ["vllm", "vLLM · enable_thinking=false"],
      ["deepseek", "DeepSeek 兼容 · thinking=disabled"],
      ["reasoning_effort", "reasoning_effort=none"],
    ],
    cfg.thinking_control || "server",
  );
  const group = el("div");
  group.append(
    field("模型基址", url),
    field("模型 ID", model),
    field("非思考模式", strategy),
  );
  const k = field("API 密钥", pass);
  const hint = el("p", "help");
  const vis = () => {
    group.hidden = mode.value !== "local";
    k.hidden = mode.value === "replay";
    hint.textContent =
      mode.value === "replay"
        ? "该案例使用随包保存的真实预测，可离线选择与采纳。"
        : "先由模型编码工单和内核观测，再并行预测三个方向。只传递环境编码和公开设计决策。";
  };
  mode.onchange = vis;
  vis();
  showModal(
    "模型连接",
    [field("预测来源", mode), group, k, hint],
    "保存连接",
    async () => {
      if (
        mode.value === "local" &&
        (!url.value.trim() || !model.value.trim())
      ) {
        toast("请填写模型基址和模型 ID");
        return;
      }
      if (
        await mutate("configure", {
          mode: mode.value,
          base_url: url.value.trim(),
          model: model.value.trim(),
          thinking_control: strategy.value,
          api_key: pass.value,
        })
      ) {
        modal.close();
        toast("模型配置已保存");
      }
    },
  );
}
$("#settings").onclick = $("#connection").onclick = settings;
function edit() {
  const text = el("textarea");
  text.placeholder = "例如：增大中心孔以适配新的输出轴，保留螺栓孔位。";
  text.required = true;
  const pick = optionInput(
      [
        ["", "仅提交文字要求"],
        ...Object.keys(state.bindings).map((k) => [k, k]),
      ],
      "",
    ),
    val = el("input");
  val.type = "number";
  val.step = "any";
  val.placeholder = "mm";
  val.disabled = true;
  pick.onchange = () => {
    val.disabled = !pick.value;
    val.value = pick.value
      ? Number((state.bindings[pick.value] * 1000).toFixed(7))
      : "";
  };
  const row = el("div", "inline");
  row.append(pick, val);
  showModal(
    "提交设计变更",
    [
      field("变更要求", text),
      el("label", null, "同步修改尺寸（可选，mm）"),
      row,
      el("p", "help", "提交后重建当前几何，并重新编码变更与内核反馈。"),
    ],
    "提交变更",
    async () => {
      if (!text.value.trim() || (pick.value && !val.value)) {
        toast("请补全变更要求和尺寸");
        return;
      }
      if (
        await mutate("edit", {
          ...payload(),
          instruction: text.value.trim(),
          bindings: pick.value
            ? { [pick.value]: Number(val.value) / 1000 }
            : {},
        })
      ) {
        modal.close();
        toast("工程已重建，旧预测已失效");
      }
    },
  );
}
all(".edit-trigger").forEach((b) => (b.onclick = edit));
function openProject() {
  const load = el("button", "dialog-option"),
    sample = el("button", "dialog-option");
  load.type = sample.type = "button";
  load.append(
    icon("file-import"),
    el("span", null, "打开本地工程或 JSON 工单"),
  );
  sample.append(icon("cube"), el("span", null, "打开示例 · 输出端定位法兰"));
  load.onclick = () => $("#file-input").click();
  sample.onclick = async () => {
    if (await mutate("example", {})) {
      modal.close();
      if (state.mode === "replay") await mutate("generate", payload());
    }
  };
  showModal(
    "打开工程",
    [
      load,
      sample,
      el("p", "help", "可先从“导出”保存当前工程，在其他内网工作站继续。"),
    ],
    null,
    null,
  );
}
$("#open-project").onclick = openProject;
$("#brand").onclick = (e) => {
  e.preventDefault();
  openProject();
};
$("#file-input").onchange = async (e) => {
  try {
    const f = e.target.files[0];
    if (!f) return;
    const data = JSON.parse(await f.text());
    if (await mutate("open", data)) modal.close();
  } catch (err) {
    toast(err.message);
  } finally {
    e.target.value = "";
  }
};
function popup(id, button) {
  const pop = $(id),
    btn = $(button);
  btn.onclick = (e) => {
    e.stopPropagation();
    const show = pop.hidden;
    all(".popup").forEach((p) => (p.hidden = true));
    pop.hidden = !show;
    btn.setAttribute("aria-expanded", String(show));
  };
}
popup("#export-menu", "#export");
popup("#view-menu", "#view-menu-btn");
document.addEventListener("click", () =>
  all(".popup").forEach((p) => (p.hidden = true)),
);
function download(blob, name) {
  const url = URL.createObjectURL(blob),
    a = el("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}
$("#export-project").onclick = async () => {
  try {
    download(
      new Blob([JSON.stringify(await api("project"), null, 2)], {
        type: "application/json",
      }),
      state.name + ".cadproj",
    );
  } catch (e) {
    toast(e.message);
  }
};
$("#export-step").onclick = async () => {
  try {
    const q = new URLSearchParams(payload());
    for (const k of [
      ...state.roots.map((p) => p.id).filter((k) => !hiddenParts.has(k)),
      ...extraParts,
    ])
      q.append("part", k);
    const r = await api("step?" + q, undefined, true);
    download(
      await r.blob(),
      r.headers.get("content-disposition")?.match(/filename="([^"]+)"/)?.[1] ||
        "model.step",
    );
  } catch (e) {
    toast(e.message);
  }
};
$("#tree-tab").onclick = $("#history-tab").onclick = (e) => {
  const history = e.currentTarget.id === "history-tab";
  $("#tree-page").hidden = history;
  $("#history-page").hidden = !history;
  $("#tree-tab").classList.toggle("active", !history);
  $("#history-tab").classList.toggle("active", history);
};
all(".group-toggle").forEach(
  (b) =>
    (b.onclick = () => {
      const target = $(
        "#" + (b.dataset.group === "solid" ? "solid" : "tools") + "-rows",
      );
      target.hidden = !target.hidden;
      b.firstElementChild.className =
        "ti ti-chevron-" + (target.hidden ? "right" : "down");
    }),
);
$("#alpha").oninput = (e) => {
  const v = Number(e.target.value);
  $("#alpha-value").value = v + "%";
  e.target.style.setProperty("--progress", ((v - 15) / 70) * 100 + "%");
  view.setAlpha(1 - v / 100);
};
$("#orbit").onclick = () => {
  view.controls.mouseButtons.LEFT = 0;
  $("#orbit").classList.add("active");
  $("#pan").classList.remove("active");
};
$("#pan").onclick = () => {
  view.controls.mouseButtons.LEFT = 2;
  $("#pan").classList.add("active");
  $("#orbit").classList.remove("active");
};
$("#fit").onclick = () => {
  view.orient("iso", true);
  $("#view-name").textContent = "等轴测";
};
all("[data-view]").forEach(
  (b) =>
    (b.onclick = () => {
      view.orient(b.dataset.view);
      $("#view-name").textContent = b.textContent;
    }),
);
$("#grid").onclick = (e) => {
  view.gridOn = !view.gridOn;
  if (view.grid) view.grid.visible = view.gridOn;
  e.currentTarget.classList.toggle("on", view.gridOn);
  e.currentTarget.setAttribute("aria-pressed", view.gridOn);
  view.draw();
};
$("#dimensions").onclick = (e) => {
  view.dimOn = !view.dimOn;
  e.currentTarget.classList.toggle("on", view.dimOn);
  e.currentTarget.setAttribute("aria-pressed", view.dimOn);
  view.draw();
};
$("#mobile-tree").onclick = () => $("#tree-panel").classList.toggle("open");
$("#mobile-pred").onclick = () => $("#predict-panel").classList.toggle("open");
all("[data-close-panel]").forEach(
  (b) => (b.onclick = () => b.closest("aside").classList.remove("open")),
);
document.addEventListener("keydown", (e) => {
  if (modal.open || ["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName))
    return;
  if (e.key.toLowerCase() === "f") $("#fit").click();
  if (e.key === "Escape") {
    selected = null;
    cards();
    controls();
    updateGhost();
  }
});
try {
  await apply(await api("state"));
  if (
    state.mode === "replay" &&
    !state.completed &&
    !state.cards.length &&
    state.code === "FL-06" &&
    state.history.length === state.revision
  )
    await mutate("generate", payload());
} catch (e) {
  $("#stage-message").hidden = false;
  $("#stage-message").textContent = e.message;
  toast(e.message);
}
