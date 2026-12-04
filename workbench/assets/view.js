import * as T from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { RoomEnvironment } from "./vendor/RoomEnvironment.js";

const mm = 1000;
const sun = new T.Vector3(-0.55, -0.35, 1).normalize();
const iso = new T.Vector3(1.02, -1.58, 1.19).normalize();
const vec = (p, i) => new T.Vector3(p[i] * mm, p[i + 1] * mm, p[i + 2] * mm);
const stage = document.querySelector("#viewport");
const layer = document.querySelector("#dimension-layer");
const axis = document.querySelector("#axis");

function edges(mesh, color, alpha, overlay) {
  const vertices = [];
  for (const line of mesh.edges ?? [])
    for (let i = 3; i < line.length; i += 3)
      vertices.push(
        ...line.slice(i - 3, i).map((n) => n * mm),
        ...line.slice(i, i + 3).map((n) => n * mm),
      );
  const geom = new T.BufferGeometry();
  geom.setAttribute("position", new T.Float32BufferAttribute(vertices, 3));
  return new T.LineSegments(
    geom,
    new T.LineBasicMaterial({
      color,
      transparent: true,
      opacity: alpha,
      depthWrite: false,
      depthTest: !overlay,
    }),
  );
}
function object(mesh, ghost) {
  const g = new T.BufferGeometry();
  g.setAttribute(
    "position",
    new T.Float32BufferAttribute(
      mesh.p.map((n) => n * mm),
      3,
    ),
  );
  g.setIndex(mesh.i);
  g.computeVertexNormals();
  const mat = ghost
    ? new T.MeshBasicMaterial({
        color: 0xe68537,
        transparent: true,
        opacity: 0.38,
        side: T.FrontSide,
        depthWrite: false,
        depthTest: false,
        forceSinglePass: true,
      })
    : new T.MeshStandardMaterial({
        color: 0x708f93,
        metalness: 0.62,
        roughness: 0.32,
        side: T.DoubleSide,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
      });
  const shape = new T.Mesh(g, mat);
  shape.castShadow = !ghost;
  shape.receiveShadow = !ghost;
  shape.renderOrder = ghost ? 3 : 0;
  const wire = edges(
    mesh,
    ghost ? 0xaf5825 : 0x263c3c,
    ghost ? 0.7 : 0.53,
    ghost,
  );
  wire.renderOrder = ghost ? 4 : 1;
  const group = new T.Group();
  group.add(shape, wire);
  group.userData = { mesh, ghost };
  return group;
}
function dispose(group) {
  group.traverse((o) => {
    o.geometry?.dispose();
    o.material?.dispose();
  });
}
function bounds(meshes) {
  const b = new T.Box3();
  for (const mesh of meshes)
    for (let i = 0; i < mesh.p.length; i += 3) b.expandByPoint(vec(mesh.p, i));
  return b;
}
function screen(point, camera, w, h) {
  const p = point.clone().project(camera);
  return [((p.x + 1) * w) / 2, ((1 - p.y) * h) / 2, p.z];
}
function strokeLine(ctx, a, b, color, width = 1) {
  ctx.beginPath();
  ctx.moveTo(...a.slice(0, 2));
  ctx.lineTo(...b.slice(0, 2));
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.stroke();
}
function polyDraw(ctx, meshes, camera, width, height, opacity = 0.38) {
  const faces = [];
  for (const { mesh, ghost, selectedSpan } of meshes) {
    const points = [],
      pixels = [];
    for (let i = 0; i < mesh.p.length; i += 3) {
      const v = vec(mesh.p, i);
      points.push(v);
      pixels.push(screen(v, camera, width, height));
    }
    for (let i = 0; i < mesh.i.length; i += 3) {
      const [ia, ib, ic] = mesh.i.slice(i, i + 3),
        a = pixels[ia],
        b = pixels[ib],
        c = pixels[ic];
      const n = points[ib]
        .clone()
        .sub(points[ia])
        .cross(points[ic].clone().sub(points[ia]))
        .normalize();
      const lit = 0.65 + 0.35 * Math.max(-0.6, n.dot(sun));
      const picked =
        selectedSpan && i / 3 >= selectedSpan[0] && i / 3 < selectedSpan[1];
      const rgb = ghost
        ? [225, 138, 64]
        : picked
          ? [61, 163, 180]
          : [133, 164, 163];
      faces.push({
        p: [a, b, c],
        z: (a[2] + b[2] + c[2]) / 3,
        ghost,
        fill:
          "rgb(" +
          rgb.map((x) => Math.min(255, Math.round(x * lit))).join(",") +
          ")",
      });
    }
  }
  faces.sort((a, b) =>
    a.ghost !== b.ghost ? Number(a.ghost) - Number(b.ghost) : b.z - a.z,
  );
  for (const f of faces) {
    ctx.beginPath();
    ctx.moveTo(...f.p[0].slice(0, 2));
    ctx.lineTo(...f.p[1].slice(0, 2));
    ctx.lineTo(...f.p[2].slice(0, 2));
    ctx.closePath();
    ctx.fillStyle = f.fill;
    ctx.globalAlpha = f.ghost ? opacity : 1;
    ctx.fill();
    if (!f.ghost) {
      ctx.strokeStyle = f.fill;
      ctx.lineWidth = 0.45;
      ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;
}
export function thumbnail(canvas, base, preview) {
  if (!base) return;
  const scale = 2,
    w = (canvas.width = 150 * scale),
    h = (canvas.height = 104 * scale);
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  const boxes = bounds(preview ? [base, preview] : [base]);
  const c = boxes.getCenter(new T.Vector3()),
    size = boxes.getSize(new T.Vector3());
  const span = Math.max(size.x, size.y, size.z, 1) * 0.94;
  const cam = new T.OrthographicCamera(
    (-span * w) / h / 2,
    (span * w) / h / 2,
    span / 2,
    -span / 2,
    0.01,
    50000,
  );
  cam.up.set(0, 0, 1);
  cam.position.copy(c).addScaledVector(iso, span * 4);
  cam.lookAt(c);
  cam.updateMatrixWorld();
  polyDraw(
    ctx,
    [
      { mesh: base, ghost: false },
      ...(preview ? [{ mesh: preview, ghost: true }] : []),
    ],
    cam,
    w,
    h,
    0.85,
  );
}

export class Viewport {
  constructor() {
    this.scene = new T.Scene();
    this.parts = new Map();
    this.ghost = null;
    this.opacity = 0.38;
    this.gridOn = true;
    this.dimOn = true;
    this.camera = new T.OrthographicCamera(-90, 90, 75, -75, 0.01, 100000);
    this.camera.up.set(0, 0, 1);
    this.camera.position.copy(iso).multiplyScalar(350);
    this.span = 140;
    this.dirty = false;
    this.dpr = Math.min(2, window.devicePixelRatio || 1);
    try {
      this.renderer = new T.WebGLRenderer({
        alpha: true,
        antialias: true,
        powerPreference: "high-performance",
        preserveDrawingBuffer: false,
      });
      this.renderer.setPixelRatio(this.dpr);
      this.renderer.setClearColor(0xffffff, 0);
      this.renderer.shadowMap.enabled = true;
      this.renderer.shadowMap.type = T.PCFSoftShadowMap;
      this.renderer.toneMapping = T.ACESFilmicToneMapping;
      this.renderer.toneMappingExposure = 1.09;
      const pmrem = new T.PMREMGenerator(this.renderer),
        room = new RoomEnvironment();
      this.env = pmrem.fromScene(room, 0.04);
      this.scene.environment = this.env.texture;
      this.scene.environmentIntensity = 0.9;
      room.dispose();
      pmrem.dispose();
      this.canvas = this.renderer.domElement;
    } catch {
      this.renderer = null;
      this.canvas = document.createElement("canvas");
      this.ctx = this.canvas.getContext("2d");
    }
    this.canvas.dataset.renderer = this.renderer ? "webgl" : "software";
    stage.append(this.canvas);
    this.controls = new OrbitControls(this.camera, this.canvas);
    this.ray = new T.Raycaster();
    this.picked = null;
    let start = null;
    this.canvas.addEventListener("pointerdown", (event) => {
      if (!event.isPrimary || event.button !== 0) {
        start = null;
        return;
      }
      start = [event.pointerId, event.clientX, event.clientY];
    });
    this.canvas.addEventListener("pointercancel", () => {
      start = null;
    });
    this.canvas.addEventListener("pointermove", (event) => {
      if (
        start &&
        Math.hypot(event.clientX - start[1], event.clientY - start[2]) > 4
      )
        start = null;
    });
    this.canvas.addEventListener("pointerup", (event) => {
      if (!start || start[0] !== event.pointerId || event.button !== 0) return;
      start = null;
      const rect = this.canvas.getBoundingClientRect();
      this.camera.updateMatrixWorld();
      this.scene.updateMatrixWorld(true);
      this.ray.setFromCamera(
        new T.Vector2(
          (2 * (event.clientX - rect.left)) / rect.width - 1,
          1 - (2 * (event.clientY - rect.top)) / rect.height,
        ),
        this.camera,
      );
      const targets = [...this.parts.values()].map(
        (group) => group.children[0],
      );
      const hit = this.ray.intersectObjects(targets, false)[0];
      this.onPick?.(
        hit ? { body: hit.object.parent.name, triangle: hit.faceIndex } : null,
      );
    });
    this.controls.enableDamping = false;
    this.controls.minZoom = 0.03;
    this.controls.maxZoom = 90;
    this.controls.addEventListener("change", () => this.draw());
    this.controls.addEventListener("start", () => {
      document.querySelector("#view-name").textContent = "自由视角";
    });
    this.controls.mouseButtons = {
      LEFT: T.MOUSE.ROTATE,
      MIDDLE: T.MOUSE.DOLLY,
      RIGHT: T.MOUSE.PAN,
    };
    const hemi = new T.HemisphereLight(0xeff6f8, 0x92a69a, 1.45);
    this.scene.add(hemi);
    this.key = new T.DirectionalLight(0xfff6e7, 3.0);
    this.key.castShadow = true;
    this.key.shadow.mapSize.set(2048, 2048);
    this.key.shadow.bias = -0.00018;
    this.key.shadow.normalBias = 0.04;
    this.scene.add(this.key, this.key.target);
    const fill = new T.DirectionalLight(0xd7e8f1, 1.35);
    fill.position.set(-65, 65, 110);
    this.scene.add(fill);
    this.floor = new T.Mesh(
      new T.PlaneGeometry(1, 1),
      new T.ShadowMaterial({
        opacity: 0.13,
        transparent: true,
        depthWrite: false,
      }),
    );
    this.floor.receiveShadow = true;
    this.floor.renderOrder = -2;
    this.scene.add(this.floor);
    this.grid = null;
    this.baseBounds = new T.Box3();
    this.span = 140;
    this.resize = new ResizeObserver(() => {
      this.resizeCanvas();
      this.draw();
    });
    this.resize.observe(stage);
  }
  resizeCanvas() {
    const w = stage.clientWidth,
      h = stage.clientHeight;
    if (!w || !h) return;
    this.camera.left = (-this.span * w) / h / 2;
    this.camera.right = -this.camera.left;
    this.camera.top = this.span / 2;
    this.camera.bottom = -this.camera.top;
    this.camera.updateProjectionMatrix();
    if (this.renderer) this.renderer.setSize(w, h, false);
    else {
      this.canvas.width = w * this.dpr;
      this.canvas.height = h * this.dpr;
    }
    layer.width = w * this.dpr;
    layer.height = h * this.dpr;
  }
  assign(parts, fit = false) {
    for (const [id, g] of this.parts)
      if (!parts.has(id) || parts.get(id) !== g.userData.mesh) {
        this.scene.remove(g);
        dispose(g);
        this.parts.delete(id);
      }
    for (const [id, m] of parts)
      if (!this.parts.has(id)) {
        const g = object(m, false);
        g.name = id;
        this.parts.set(id, g);
        this.scene.add(g);
      }
    this.baseBounds = bounds(parts.values());
    this.prepareFloor();
    if (fit && parts.size) this.orient("iso", true);
    this.draw();
  }
  prepareFloor() {
    const b = this.baseBounds;
    if (b.isEmpty()) return;
    const c = b.getCenter(new T.Vector3()),
      s = b.getSize(new T.Vector3()),
      unit = Math.max(s.x, s.y, s.z, 0.001);
    const z = b.min.z - unit * 0.004;
    this.floor.scale.set(unit * 12, unit * 12, 1);
    this.floor.position.set(c.x, c.y, z);
    if (this.grid) {
      this.scene.remove(this.grid);
      this.grid.geometry.dispose();
      this.grid.material.dispose();
    }
    const step = 10 ** Math.floor(Math.log10(unit / 6));
    const realStep = unit / step > 28 ? step * 5 : step;
    const grid = new T.GridHelper(realStep * 100, 100, 0xb5c4b9, 0xb9c9bd);
    grid.rotation.x = Math.PI / 2;
    grid.position.set(
      Math.round(c.x / realStep) * realStep,
      Math.round(c.y / realStep) * realStep,
      z - 0.015 * realStep,
    );
    grid.material.transparent = true;
    grid.material.opacity = 0.34;
    grid.material.depthWrite = false;
    grid.visible = this.gridOn;
    this.grid = grid;
    this.scene.add(grid);
    this.key.position
      .copy(c)
      .add(new T.Vector3(-unit * 0.8, -unit * 1.4, unit * 2));
    this.key.target.position.copy(c);
    Object.assign(this.key.shadow.camera, {
      left: -unit * 1.1,
      right: unit * 1.1,
      top: unit * 1.1,
      bottom: -unit * 1.1,
      near: unit * 0.05,
      far: unit * 5,
    });
    this.key.shadow.camera.updateProjectionMatrix();
  }
  orient(view, fit = false) {
    const visible =
      this.baseBounds.isEmpty() && this.ghost
        ? bounds([this.ghost.userData.mesh])
        : this.baseBounds;
    if (visible.isEmpty()) return;
    const c = visible.getCenter(new T.Vector3()),
      s = visible.getSize(new T.Vector3()),
      unit = Math.max(s.x, s.y, s.z, 0.001);
    const dir =
      {
        iso,
        top: new T.Vector3(0, -0.0001, 1),
        front: new T.Vector3(0, -1, 0.0001),
        right: new T.Vector3(1, 0, 0.0001),
      }[view] || iso;
    this.controls.target.copy(c);
    this.camera.position.copy(c).addScaledVector(dir.normalize(), unit * 3.3);
    if (fit) {
      this.span = Math.max(
        unit * 1.05,
        (unit * 1.32 * stage.clientHeight) / Math.max(1, stage.clientWidth),
      );
      this.camera.zoom = 1;
      this.resizeCanvas();
    }
    this.camera.near = unit * 0.001;
    this.camera.far = unit * 100;
    this.camera.updateProjectionMatrix();
    this.controls.update();
    this.draw();
  }
  setSelection(body, span) {
    if (this.picked) {
      this.scene.remove(this.picked);
      dispose(this.picked);
      this.picked = null;
    }
    for (const part of this.parts.values()) delete part.userData.selectedSpan;
    const source = this.parts.get(body);
    if (source) source.userData.selectedSpan = span;
    const mesh = source?.userData.mesh;
    if (this.renderer && mesh && span) {
      const geom = new T.BufferGeometry();
      const vertices = [];
      for (const i of mesh.i.slice(span[0] * 3, span[1] * 3))
        vertices.push(...mesh.p.slice(i * 3, i * 3 + 3).map((n) => n * mm));
      geom.setAttribute("position", new T.Float32BufferAttribute(vertices, 3));
      const mat = new T.MeshBasicMaterial({
        color: 0x289cbd,
        opacity: 0.64,
        transparent: true,
        side: T.DoubleSide,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: -2,
        polygonOffsetUnits: -2,
      });
      this.picked = new T.Mesh(geom, mat);
      this.picked.renderOrder = 2;
      this.scene.add(this.picked);
    }
    this.draw();
  }
  setGhost(m) {
    if (this.ghost) {
      this.scene.remove(this.ghost);
      dispose(this.ghost);
      this.ghost = null;
    }
    if (m) {
      this.ghost = object(m, true);
      this.scene.add(this.ghost);
      if (this.baseBounds.isEmpty()) this.orient("iso", true);
    }
    this.setAlpha(this.opacity);
    document.querySelector("#ghost-legend").hidden = !m;
  }
  setAlpha(opacity) {
    this.opacity = opacity;
    if (this.ghost) {
      this.ghost.children[0].material.opacity = opacity;
      this.ghost.children[1].material.opacity = Math.min(0.88, opacity + 0.27);
    }
    this.draw();
  }
  draw() {
    if (this.dirty) return;
    this.dirty = true;
    requestAnimationFrame(() => {
      this.dirty = false;
      this.paint();
    });
  }
  paint() {
    const w = stage.clientWidth,
      h = stage.clientHeight;
    if (!w || !h) return;
    this.camera.updateMatrixWorld();
    if (this.renderer) {
      this.renderer.render(this.scene, this.camera);
    } else {
      const ctx = this.ctx;
      ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      if (this.gridOn && !this.baseBounds.isEmpty()) {
        const c = this.baseBounds.getCenter(new T.Vector3()),
          size = this.baseBounds.getSize(new T.Vector3()).length();
        for (let i = -14; i <= 14; i++)
          for (let a = 0; a < 2; a++) {
            const p = c.clone(),
              q = c.clone();
            p.z = q.z = this.baseBounds.min.z;
            p.setComponent(a, c.getComponent(a) + (size * i) / 10);
            q.setComponent(a, p.getComponent(a));
            p.setComponent(1 - a, c.getComponent(1 - a) - size * 1.6);
            q.setComponent(1 - a, c.getComponent(1 - a) + size * 1.6);
            strokeLine(
              ctx,
              screen(p, this.camera, w, h),
              screen(q, this.camera, w, h),
              "#cbd6cc",
              0.5,
            );
          }
      }
      polyDraw(
        ctx,
        [...this.parts.values(), ...(this.ghost ? [this.ghost] : [])].map(
          (g) => g.userData,
        ),
        this.camera,
        w,
        h,
        this.opacity,
      );
    }
    const ctx = layer.getContext("2d");
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (this.dimOn && this.dimension && !this.baseBounds.isEmpty()) {
      let lo = null,
        hi = null,
        bottom = -Infinity;
      for (const part of this.parts.values()) {
        const data = part.userData.mesh.p;
        for (let i = 0; i < data.length; i += 3) {
          const p = screen(vec(data, i), this.camera, w, h);
          if (!lo || p[0] < lo[0]) lo = p;
          if (!hi || p[0] > hi[0]) hi = p;
          bottom = Math.max(bottom, p[1]);
        }
      }
      const y = Math.min(h - 70, bottom + 22);
      if (hi && lo && hi[0] - lo[0] > 65 && y > bottom + 3) {
        const a = [lo[0], y],
          d = [hi[0], y];
        ctx.setLineDash([3, 4]);
        strokeLine(ctx, lo, a, "#81968a80");
        strokeLine(ctx, hi, d, "#81968a80");
        ctx.setLineDash([]);
        strokeLine(ctx, a, d, "#83988a");
        for (const t of [a, d])
          strokeLine(ctx, [t[0] - 3, y + 4], [t[0] + 3, y - 4], "#748c7d");
        const x = (d[0] + a[0]) / 2,
          label = this.dimension;
        ctx.font = "550 11px Inter, sans-serif";
        const width = ctx.measureText(label).width + 14;
        ctx.fillStyle = "#eaf0e9";
        ctx.fillRect(x - width / 2, y - 9, width, 18);
        ctx.fillStyle = "#4d6b59";
        ctx.textAlign = "center";
        ctx.fillText(label, x, y + 4);
      }
    }
    const ac = axis.getContext("2d");
    ac.clearRect(0, 0, 100, 90);
    const inv = this.camera.quaternion.clone().invert();
    for (const [v, col, tag] of [
      [new T.Vector3(1, 0, 0), "#aa6858", "X"],
      [new T.Vector3(0, 1, 0), "#668759", "Y"],
      [new T.Vector3(0, 0, 1), "#578397", "Z"],
    ]) {
      v.applyQuaternion(inv);
      const end = [44 + v.x * 27, 48 - v.y * 27];
      strokeLine(ac, [44, 48], end, col, 2.2);
      ac.font = "600 12px Inter, sans-serif";
      ac.fillStyle = col;
      ac.fillText(tag, end[0] + v.x * 6 - 3, end[1] - v.y * 6 + 4);
    }
  }
}
