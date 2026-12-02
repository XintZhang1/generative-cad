"""Render and inspect a placed STEP assembly. All mesh coordinates are millimetres."""

import argparse
import base64
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

import cadquery as cq
import numpy as np
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from PIL import Image, ImageDraw, ImageFont


GROUPS = {
    "hull": ("船壳", "#478493"),
    "structure": ("船体骨架", "#93a780"),
    "deck": ("甲板", "#c2ac85"),
    "piping": ("管系", "#d38243"),
    "outfit": ("舾装", "#7895ab"),
}
PALETTE = ["#678ba0", "#9eac93", "#d49762", "#a79ab1", "#a4b3ad"]
MATERIALS = {
    "copper": "#be8161",
    "brass": "#baa370",
    "bronze": "#af9061",
    "rubber": "#414a50",
    "glass": "#8dbac5",
}


@dataclass
class Mesh:
    points: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    segments: np.ndarray


def load_mesh(path):
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone or not reader.TransferRoots():
        raise ValueError(f"Could not transfer STEP geometry from {path}")
    shape = cq.Shape.cast(reader.OneShape())
    box = shape.BoundingBox()
    tol = min(2.0, max(0.025, 0.00012 * box.DiagonalLength))
    vertices, triangles = shape.tessellate(tol, 0.13)
    pts = np.asarray([p.toTuple() for p in vertices], dtype="<f4")
    faces = np.asarray(triangles, dtype="<u4").reshape(-1, 3)
    if not faces.size or not np.isfinite(pts).all():
        raise ValueError(f"No finite tessellated faces in {path}")
    a, b, c = pts[faces].transpose(1, 0, 2)
    fn = np.cross(b - a, c - a)
    vn = np.zeros_like(pts)
    for col in faces.T:
        np.add.at(vn, col, fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-20)
    edges = []
    for edge in shape.Edges():
        if edge.Length() <= 1e-8:
            continue
        samples, _ = edge.sample(tol)
        points = np.array([p.toTuple() for p in samples], dtype="<f4")
        if len(points) > 1:
            edges.append(np.stack((points[:-1], points[1:]), axis=1))
    segments = np.concatenate(edges) if edges else np.empty((0, 2, 3), dtype="<f4")
    return Mesh(pts, faces, vn, segments)


def rotation(angles):
    a, b, c = np.radians(angles)
    x, y, z = np.cos([a, b, c])
    i, j, k = np.sin([a, b, c])
    return np.array(
        [
            [z * y, z * j * i - k * x, z * j * x + k * i],
            [k * y, k * j * i + z * x, k * j * x - z * i],
            [-j, y * i, y * x],
        ]
    )


def rgb(color):
    return tuple(int(color[i : i + 2], 16) / 255 for i in (1, 3, 5))


def records(design, parts_root):
    specs = {p["id"]: p for p in design["parts"]}
    meshes, rows, colors, group_names = {}, [], {}, {}
    for instance in design["instances"]:
        name, group = instance["part"], instance["group"]
        if name not in specs:
            raise ValueError(f"Unknown part {name}")
        if name not in meshes:
            path = (parts_root / name / "part.step").resolve()
            if parts_root.resolve() not in path.parents:
                raise ValueError(f"Invalid part path {name}")
            meshes[name] = load_mesh(path)
        if group not in colors:
            group_names[group], colors[group] = GROUPS.get(
                group, (group, PALETTE[len(colors) % len(PALETTE)])
            )
        material = str(specs[name].get("material", "")).lower()
        color = specs[name].get("color", MATERIALS.get(material, colors[group]))
        if not isinstance(color, str) or not re.fullmatch("#[a-fA-F0-9]{6}", color):
            color = colors[group]
        rot = rotation(instance.get("rotation_deg", [0, 0, 0]))
        move = np.array(instance["translation_m"], dtype=float) * 1000
        if (
            move.shape != (3,)
            or not np.isfinite(move).all()
            or not np.isfinite(rot).all()
        ):
            raise ValueError(f"Invalid world pose for {instance['id']}")
        world = meshes[name].points @ rot.T + move
        rows.append(
            dict(
                id=instance["id"],
                part=name,
                group=group,
                color=color,
                rotation=rot,
                move=move,
                bounds=np.stack((world.min(0), world.max(0))),
            )
        )
    if not rows:
        raise ValueError("An assembly requires placed instances.")
    return meshes, rows, colors, group_names


def bounds(rows):
    boxes = np.array([r["bounds"] for r in rows])
    return np.stack((boxes[:, 0].min(0), boxes[:, 1].max(0)))


def mesh_mappers(mesh):
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

    def poly(points, cells, faces):
        pts = vtk.vtkPoints()
        pts.SetData(numpy_to_vtk(np.ascontiguousarray(points), deep=True))
        data = vtk.vtkPolyData()
        data.SetPoints(pts)
        array = vtk.vtkCellArray()
        offsets = np.arange(len(cells) + 1, dtype=np.int64) * cells.shape[1]
        array.SetData(
            numpy_to_vtkIdTypeArray(offsets, deep=True),
            numpy_to_vtkIdTypeArray(cells.flatten().astype(np.int64), deep=True),
        )
        if faces:
            data.SetPolys(array)
            normals = numpy_to_vtk(mesh.normals, deep=True)
            normals.SetName("Normals")
            data.GetPointData().SetNormals(normals)
        else:
            data.SetLines(array)
        return data

    lines = mesh.segments.reshape(-1, 3)
    return poly(mesh.points, mesh.faces, True), poly(
        lines, np.arange(len(lines)).reshape(-1, 2), False
    )


def corners(box):
    return np.array(
        [[x, y, z] for x in box[:, 0] for y in box[:, 1] for z in box[:, 2]]
    )


def native_image(geometry, rows, box, direction, clip=None, size=(2352, 1380)):
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    renderer = vtk.vtkRenderer()
    renderer.SetBackground(0.952, 0.961, 0.955)
    renderer.SetBackground2(0.985, 0.986, 0.975)
    renderer.GradientBackgroundOn()
    renderer.UseFXAAOn()
    screen = vtk.vtkRenderWindow()
    screen.SetOffScreenRendering(1)
    screen.SetMultiSamples(0)
    screen.SetSize(*size)
    screen.AddRenderer(renderer)
    mappers = {}
    for row in rows:
        name = row["part"]
        if name not in mappers:
            mappers[name] = []
            for geom in geometry[name]:
                mapper = vtk.vtkPolyDataMapper()
                mapper.SetInputData(geom)
                mapper.SetResolveCoincidentTopologyToPolygonOffset()
                if clip:
                    axis, low, high = clip
                    for sign, limit in [(1, low), (-1, high)]:
                        origin, norm = np.zeros(3), np.zeros(3)
                        origin[axis], norm[axis] = limit, sign
                        plane = vtk.vtkPlane()
                        plane.SetNormal(*norm)
                        plane.SetOrigin(*origin)
                        mapper.AddClippingPlane(plane)
                mappers[name].append(mapper)
        transform = vtk.vtkMatrix4x4()
        for i in range(3):
            for j in range(3):
                transform.SetElement(i, j, row["rotation"][i, j])
            transform.SetElement(i, 3, row["move"][i])
        for idx, mapper in enumerate(mappers[name]):
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.SetUserMatrix(transform)
            prop = actor.GetProperty()
            if idx:
                prop.SetColor(*(0.46 * np.array(rgb(row["color"]))))
                prop.SetLineWidth(1)
                prop.LightingOff()
            else:
                prop.SetColor(*rgb(row["color"]))
                prop.SetAmbient(0.32)
                prop.SetDiffuse(0.73)
                prop.SetSpecular(0.20)
                prop.SetSpecularPower(34)
                prop.SetInterpolationToPhong()
            renderer.AddActor(actor)
        if clip:
            axis, low, high = clip
            for limit in (low, high):
                if not row["bounds"][0, axis] < limit < row["bounds"][1, axis]:
                    continue
                normal = row["rotation"][axis]
                plane = vtk.vtkPlane()
                plane.SetNormal(*normal)
                plane.SetOrigin(*(normal * (limit - row["move"][axis])))
                cutter = vtk.vtkCutter()
                cutter.SetCutFunction(plane)
                cutter.SetInputData(geometry[name][0])
                lines = vtk.vtkPolyDataMapper()
                lines.SetInputConnection(cutter.GetOutputPort())
                lines.ScalarVisibilityOff()
                stroke = vtk.vtkActor()
                stroke.SetMapper(lines)
                stroke.SetUserMatrix(transform)
                stroke.GetProperty().SetColor(0.16, 0.22, 0.24)
                stroke.GetProperty().SetLineWidth(1.8)
                stroke.GetProperty().LightingOff()
                renderer.AddActor(stroke)
    eye = np.array(direction, dtype=float)
    eye /= np.linalg.norm(eye)
    right = np.cross([0.0, 0.0, 1.0], eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)
    center = box.mean(0)
    # Frame the visible cropped instance bounds, rather than the empty corners of the entire enclosure.
    candidate = [
        corners(
            np.stack(
                (np.maximum(r["bounds"][0], box[0]), np.minimum(r["bounds"][1], box[1]))
            )
        )
        for r in rows
        if np.all(r["bounds"][1] >= box[0]) and np.all(r["bounds"][0] <= box[1])
    ]
    coords = np.concatenate(candidate) if candidate else corners(box)
    projected = np.column_stack((coords @ right, coords @ up))
    middle = (projected.min(0) + projected.max(0)) / 2
    center += right * (middle[0] - center @ right) + up * (middle[1] - center @ up)
    span = np.ptp(projected, axis=0)
    distance = max(np.linalg.norm(box[1] - box[0]), 1.0) * 2.5
    cam = renderer.GetActiveCamera()
    cam.SetPosition(*(center + distance * eye))
    cam.SetFocalPoint(*center)
    cam.SetViewUp(*up)
    cam.ParallelProjectionOn()
    cam.SetParallelScale(max(span[1], span[0] * size[1] / size[0], 0.01) * 0.54)
    renderer.ResetCameraClippingRange()
    try:
        screen.Render()
        grab = vtk.vtkWindowToImageFilter()
        grab.SetInput(screen)
        grab.ReadFrontBufferOff()
        grab.Update()
        buf = vtk_to_numpy(grab.GetOutput().GetPointData().GetScalars())
        return Image.fromarray(buf.reshape(size[1], size[0], -1)[::-1].copy()).convert(
            "RGB"
        )
    finally:
        screen.Finalize()


def font(size):
    for name in (
        "C:/Windows/Fonts/msyh.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def sheet(path, title, rows, colors, names, box, image):
    width, height = image.size
    groups = list(dict.fromkeys(r["group"] for r in rows))
    paper = Image.new("RGB", (width, height + 196), "#fafbf7")
    paper.paste(image, (0, 98))
    d = ImageDraw.Draw(paper)
    d.text((40, 18), title, font=font(41), fill="#26393b")
    amount = f"{len(set(r['part'] for r in rows))} 类零件   /   {len(rows)} 个实例"
    d.text((width - 40, 50), amount, font=font(23), fill="#516365", anchor="rm")
    d.line((0, 97, width, 97), fill="#ccd4d0", width=2)
    x, y = 40, height + 136
    face = font(23)
    for group in groups:
        label = names[group]
        d.rounded_rectangle((x, y, x + 20, y + 20), radius=4, fill=colors[group])
        d.text((x + 29, y + 10), label, font=face, fill="#38494b", anchor="lm")
        x += int(d.textlength(label, font=face)) + 68
    extent = (box[1] - box[0]) / 1000
    if x < width - 490:
        d.text(
            (width - 40, y + 10),
            "XYZ 包围尺寸   " + " × ".join(f"{n:.3g}" for n in extent) + " m",
            font=face,
            fill="#516365",
            anchor="rm",
        )
    paper.save(path)


def packed(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def write_viewer(path, title, meshes, rows, colors, names, axis, offsets):
    defs = {
        k: dict(
            p=packed(m.points),
            n=packed(m.normals),
            f=packed(m.faces),
            e=packed(m.segments),
        )
        for k, m in meshes.items()
    }
    dataset = dict(
        title=title,
        meshes=defs,
        colors=colors,
        names=names,
        axis=axis,
        instances=[
            dict(
                id=r["id"],
                p=r["part"],
                g=r["group"],
                c=rgb(r["color"]),
                m=r["rotation"].T.flatten().tolist(),
                t=r["move"].tolist(),
                b=r["bounds"].tolist(),
                ex=offsets[r["group"]].tolist(),
            )
            for r in rows
        ],
    )
    path.write_text(
        VIEWER.replace(
            "__ASSEMBLY_DATA__",
            json.dumps(dataset, ensure_ascii=True, separators=(",", ":")).replace(
                "<", r"\u003c"
            ),
        ),
        encoding="utf8",
    )


VIEWER = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>工程装配查看器</title><style>
*{box-sizing:border-box}body{margin:0;background:#f1f4ef;color:#223b3d;font:15px system-ui,"Microsoft YaHei",sans-serif}
main{display:grid;grid-template-columns:285px 1fr;height:100dvh}aside{padding:24px 18px;overflow:auto;border-right:1px solid #d4dcd6;background:#fafbf7}
h1{font-size:22px;margin:0 0 8px}h2{font-size:16px;margin:23px 0 8px}p{color:#5d706e;line-height:1.55;font-size:13px}
label,.row{display:flex;align-items:center;gap:7px;margin:6px 0}label{cursor:pointer}.row label{flex:1}
button,select{background:#fff;color:#253c3d;border:1px solid #bdcac3;border-radius:4px;padding:5px 9px;cursor:pointer}button:hover{background:#e7f0e9}
input[type=range],select{width:100%}i{display:inline-block;width:12px;height:12px;border-radius:3px}
canvas{display:block;width:100%;height:100%;touch-action:none}section{position:relative;min-width:0;min-height:0}
.tools{display:flex;gap:8px;flex-wrap:wrap}#state{position:absolute;bottom:14px;left:16px;pointer-events:none;color:#4c6262;background:#f8faf5e0;padding:5px 9px}
@media(max-width:700px){main{grid-template-columns:166px 1fr}aside{padding:12px 8px}h1{font-size:17px}.row{gap:1px}.row button{padding:2px}}
</style><main><aside><h1 id="title"></h1><p id="count"></p><div class="tools"><button id="all">显示全装</button><button id="fit">适配视图</button></div>
<h2>分系统</h2><div id="groups"></div><h2>查看零件</h2><select id="parts"></select>
<h2>装配视图</h2><label><input id="edge" type="checkbox" checked>显示真实边线</label>
<label id="hullLabel"><input id="ghost" type="checkbox">半透明船壳</label><label><input id="clip" type="checkbox">纵向分段剖视</label>
<label for="station">剖切位置</label><input id="station" type="range" min="0" max="100" value="50">
<label for="explode">分解距离</label><input id="explode" type="range" min="0" max="100" value="0">
<p>拖动旋转，滚轮缩放。按住 Shift 拖动平移。点“隔离”可查看内部零件。</p></aside>
<section><canvas id="canvas"></canvas><output id="state"></output></section></main>
<script>const D=__ASSEMBLY_DATA__;
const $=id=>document.getElementById(id), canvas=$('canvas'), gl=canvas.getContext('webgl2',{antialias:true,alpha:false});
$('title').textContent=D.title; document.title=D.title+' · 三维总装'; $('count').textContent=Object.keys(D.meshes).length+' 类零件 · '+D.instances.length+' 个实例';
if(!gl){$('state').textContent='此浏览器未能启用 WebGL 2。请查看随附的工程图。';throw Error('WebGL 2 unavailable')}
const vs=`#version 300 es
layout(location=0) in vec3 p;layout(location=1) in vec3 n;
uniform vec3 move,center,right,up,eye;uniform mat3 rot;uniform vec2 scale;uniform float depth;
out vec3 normal,world;
void main(){world=rot*p+move;vec3 q=world-center;gl_Position=vec4(dot(q,right)*scale.x,dot(q,up)*scale.y,-dot(q,eye)*depth,1.);normal=rot*n;}`;
const fs=`#version 300 es
precision highp float;in vec3 normal,world;uniform vec3 color,axis,eye;uniform vec2 slab;uniform int clipped,edge;uniform float alpha;
out vec4 frag;void main(){float x=dot(world,axis);if(clipped!=0&&(x<slab.x||x>slab.y))discard;
vec3 n=normalize(normal);if(dot(n,eye)<0.)n=-n;float k=.54+.43*max(0.,dot(n,normalize(vec3(-.45,-.4,.85))))+.14*max(0.,dot(n,eye));
frag=vec4(color*(edge!=0?.52:k),alpha);}`;
function shader(type,src){let s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));return s}
const prog=gl.createProgram();gl.attachShader(prog,shader(gl.VERTEX_SHADER,vs));gl.attachShader(prog,shader(gl.FRAGMENT_SHADER,fs));gl.linkProgram(prog);
if(!gl.getProgramParameter(prog,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(prog));gl.useProgram(prog);
const U=Object.fromEntries('move center right up eye rot scale depth color axis slab clipped edge alpha'.split(' ').map(n=>[n,gl.getUniformLocation(prog,n)]));
function binary(s,T){const bytes=atob(s),raw=new Uint8Array(bytes.length);for(let i=0;i<bytes.length;i++)raw[i]=bytes.charCodeAt(i);return new T(raw.buffer)}
function buf(target,data){const b=gl.createBuffer();gl.bindBuffer(target,b);gl.bufferData(target,data,gl.STATIC_DRAW)}
function attrib(i,v){buf(gl.ARRAY_BUFFER,v);gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,3,gl.FLOAT,false,0,0)}
const mesh={};for(const [name,d] of Object.entries(D.meshes)){
 const surf=gl.createVertexArray();gl.bindVertexArray(surf);attrib(0,binary(d.p,Float32Array));attrib(1,binary(d.n,Float32Array));
 const ix=binary(d.f,Uint32Array);buf(gl.ELEMENT_ARRAY_BUFFER,ix);
 const line=gl.createVertexArray();gl.bindVertexArray(line);const ed=binary(d.e,Float32Array);attrib(0,ed);mesh[name]={surf,line,n:ix.length,l:ed.length/3}}
gl.bindVertexArray(null);gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LEQUAL);
const groups=Object.keys(D.colors),checks={}, choice=$('parts');let az=-1.03,el=.49,zoom=1,pan=[0,0],ctr=[0,0,0],span=1,reach=1;
let shown=[], box=[], ex=0; const axis=[0,0,0];axis[D.axis]=1; const counts={};
for(const r of D.instances)counts[r.p]=(counts[r.p]||0)+1;
choice.add(new Option('所有零件',''));for(const p of Object.keys(counts).sort())choice.add(new Option(p+' × '+counts[p],p));
for(const g of groups){const row=document.createElement('div');row.className='row';const lab=document.createElement('label'), cb=document.createElement('input');
 cb.type='checkbox';cb.checked=true;checks[g]=cb;const dot=document.createElement('i');dot.style.background=D.colors[g];lab.append(cb,dot,document.createTextNode(D.names[g]));
 const btn=document.createElement('button');btn.textContent='隔离';btn.onclick=()=>{for(const n of groups)checks[n].checked=n===g;choice.value='';refresh(true)};
 cb.onchange=()=>refresh(false);row.append(lab,btn);$('groups').append(row)}
if(!checks.hull)$('hullLabel').hidden=true;
function updateExtent(){ex=+$('explode').value/100;shown=D.instances.filter(r=>checks[r.g].checked&&(!choice.value||r.p===choice.value));
 box=[[Infinity,Infinity,Infinity],[-Infinity,-Infinity,-Infinity]];
 for(const r of shown)for(let i=0;i<3;i++){const t=r.ex[i]*ex;box[0][i]=Math.min(box[0][i],r.b[0][i]+t);box[1][i]=Math.max(box[1][i],r.b[1][i]+t)}}
function fit(){if(!shown.length)return;ctr=box[0].map((v,i)=>(v+box[1][i])/2);
 const dims=box[0].map((v,i)=>box[1][i]-v);span=Math.max(Math.hypot(...dims)*.52,.01);reach=span*4;zoom=1;pan=[0,0]}
function refresh(autosize){updateExtent();if(autosize)fit();render()}
function render(){const dpr=Math.min(devicePixelRatio||1,2),w=Math.max(1,Math.round(canvas.clientWidth*dpr)),h=Math.max(1,Math.round(canvas.clientHeight*dpr));
 if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}gl.viewport(0,0,w,h);gl.clearColor(.946,.959,.945,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
 $('state').textContent=shown.length+' 个可见实例';if(!shown.length)return;
 const a=Math.cos(az),b=Math.sin(az),c=Math.cos(el),s=Math.sin(el),right=[-b,a,0],up=[-a*s,-b*s,c],eye=[a*c,b*c,s];
 const aspect=w/h,half=span/zoom;const center=ctr.map((v,i)=>v+right[i]*pan[0]+up[i]*pan[1]);
 for(const [n,v] of Object.entries({right,up,eye,center,axis}))gl.uniform3fv(U[n],v);
 gl.uniform2f(U.scale,1/(half*Math.max(1,aspect)),1/(half*Math.max(1,1/aspect)));gl.uniform1f(U.depth,1/Math.max(reach,1));
 const len=box[1][D.axis]-box[0][D.axis],mid=box[0][D.axis]+len*+$('station').value/100;
 gl.uniform2f(U.slab,mid-len*.07,mid+len*.07);gl.uniform1i(U.clipped,$('clip').checked?1:0);
 const ghost=r=>r.g==='hull'&&$('ghost').checked;
 function draw(r,lines){const m=mesh[r.p];gl.uniformMatrix3fv(U.rot,false,r.m);gl.uniform3fv(U.move,r.t.map((v,i)=>v+ex*r.ex[i]));
 gl.uniform3fv(U.color,r.c);gl.uniform1i(U.edge,lines?1:0);gl.uniform1f(U.alpha,ghost(r)?(lines?.33:.20):1);
 gl.bindVertexArray(lines?m.line:m.surf);if(lines){gl.drawArrays(gl.LINES,0,m.l)}else{gl.drawElements(gl.TRIANGLES,m.n,gl.UNSIGNED_INT,0)}}
 function batch(rs){gl.enable(gl.POLYGON_OFFSET_FILL);gl.polygonOffset(1,1);for(const r of rs)draw(r,false);gl.disable(gl.POLYGON_OFFSET_FILL);
 if($('edge').checked)for(const r of rs)draw(r,true)}
 batch(shown.filter(r=>!ghost(r)));gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);gl.depthMask(false);
 batch(shown.filter(ghost));gl.depthMask(true);gl.disable(gl.BLEND);gl.bindVertexArray(null)}
$('all').onclick=()=>{for(const g of groups)checks[g].checked=true;choice.value='';$('clip').checked=false;$('explode').value=0;refresh(true)};
$('fit').onclick=()=>refresh(true);choice.onchange=()=>{if(choice.value){for(const g of groups)checks[g].checked=true}refresh(true)};
for(const id of ['ghost','edge','clip','station'])$(id).oninput=render;$('explode').oninput=()=>refresh(true);
let drag=null;canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY]};
canvas.onpointerup=canvas.onpointercancel=()=>drag=null;canvas.onpointermove=e=>{if(!drag)return;const dx=e.clientX-drag[0],dy=e.clientY-drag[1];drag=[e.clientX,e.clientY];
 if(e.shiftKey||e.buttons===2){let f=2*span/zoom/Math.min(canvas.clientWidth,canvas.clientHeight);pan[0]-=dx*f;pan[1]+=dy*f}
 else{az-=dx*.007;el=Math.max(-1.48,Math.min(1.48,el+dy*.007))}render()};
canvas.oncontextmenu=e=>e.preventDefault();canvas.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(.1,Math.min(80,zoom*Math.exp(-e.deltaY*.0014)));render()},{passive:false});
new ResizeObserver(render).observe(canvas);refresh(true);
</script></html>"""


def build_views(design, parts_root, out):
    parts_root, out = Path(parts_root), Path(out)
    meshes, rows, colors, names = records(design, parts_root)
    for group in names:
        metadata = design.get("groups", {})
        if isinstance(metadata, dict) and isinstance(metadata.get(group), dict):
            names[group] = (
                metadata[group].get("name_zh")
                or metadata[group].get("name")
                or names[group]
            )
    out.mkdir(parents=True, exist_ok=True)
    (out / "details").mkdir(exist_ok=True)
    full = bounds(rows)
    extent = np.ptp(full, axis=0)
    axis = {"X": 0, "Y": 1}.get(
        design.get("longitudinal_axis"), int(np.argmax(extent[:2]))
    )
    lateral = 1 - axis
    width = max(extent[lateral], extent[2], 0.05 * extent[axis], 1.0)
    groups = list(colors)
    offsets = {}
    for i, g in enumerate(groups):
        if g in GROUPS:
            side, above = {
                "hull": (0.0, 0.0),
                "structure": (0.0, 0.73),
                "deck": (0.0, 1.46),
                "piping": (-0.83, 0.79),
                "outfit": (0.25, 2.08),
            }[g]
        else:
            side, above = (0.56 * math.sin(i * 2.4), 0.49 * i)
        delta = np.zeros(3)
        delta[lateral], delta[2] = width * side, width * above
        offsets[g] = delta
    title = (
        design.get("title_zh")
        or design.get("title")
        or design.get("name")
        or ("民用船舶总装" if "hull" in colors else "工程总装")
    )
    if not isinstance(title, str):
        title = "工程总装"
    write_viewer(out / "viewer.html", title, meshes, rows, colors, names, axis, offsets)
    geometry = {k: mesh_mappers(m) for k, m in meshes.items()}
    files = {}
    eye = np.array([0.68, -1.0, 0.50]) if axis == 0 else np.array([1.0, -0.68, 0.50])

    def shot(file, caption, selected, view=eye, clip=None):
        box = bounds(selected)
        if clip:
            box[0, clip[0]], box[1, clip[0]] = clip[1:]
        image = native_image(geometry, selected, box, view, clip)
        sheet(out / file, caption, selected, colors, names, box, image)
        files[file] = dict(
            caption=caption,
            instances=len(selected),
            groups=sorted({r["group"] for r in selected}),
            bounds_m=(box / 1000).tolist(),
            camera_direction=np.asarray(view).tolist(),
        )
        if clip:
            files[file]["clip_m"] = {
                "axis": "XYZ"[clip[0]],
                "limits": [clip[1] / 1000, clip[2] / 1000],
            }

    shot("assembly.png", title + " · 总装视图", rows)
    exploded = [
        {
            **r,
            "move": r["move"] + offsets[r["group"]],
            "bounds": r["bounds"] + offsets[r["group"]],
        }
        for r in rows
    ]
    shot("exploded.png", "分系统分解视图", exploded)
    centre = full.mean(0)[axis]

    def slice_at(selected, fraction):
        box = bounds(selected)
        mid = float(np.clip(centre, box[0, axis], box[1, axis]))
        # Focus the cut on a real transverse member or fitting close to midships.
        centers = np.array([r["bounds"][:, axis].mean() for r in selected])
        mid = float(centers[np.argmin(np.abs(centers - mid))])
        half = max(
            (box[1, axis] - box[0, axis]) * fraction / 2,
            min(width * 0.15, (box[1, axis] - box[0, axis]) / 2),
        )
        low, high = max(box[0, axis], mid - half), min(box[1, axis], mid + half)
        return [
            r
            for r in selected
            if r["bounds"][0, axis] <= high and r["bounds"][1, axis] >= low
        ], (axis, low, high)

    if "hull" in colors and full[1, axis] > full[0, axis]:
        selected, clip = slice_at(rows, 0.13)
        cut_eye = (
            np.array([1.5, -0.55, 0.50]) if axis == 0 else np.array([0.55, -1.5, 0.50])
        )
        shot("section.png", "船体分段剖视", selected, cut_eye, clip)
    for i, g in enumerate(groups):
        chosen = [r for r in rows if r["group"] == g]
        slug = re.sub(r"[^\w-]+", "_", g).strip("_") or "group"
        filename = f"details/{i + 1:02d}-{slug}.png"
        shot(filename, names[g] + " · 分系统视图", chosen)
        if g == "structure":
            # This view isolates frames from hull plating and longitudinal occlusion.
            sel, clip = slice_at(chosen, 0.25)
            cut_eye = (
                np.array([1.15, -0.80, 0.56])
                if axis == 0
                else np.array([0.8, -1.15, 0.56])
            )
            shot("frames.png", "船体骨架 · 分段特写", sel, cut_eye, clip)
        elif g == "piping":
            sel, clip = slice_at(chosen, 0.30)
            shot("piping.png", "管系 · 管段与连接件特写", sel, eye, clip)
    info = dict(
        title=title,
        units="m",
        instances=len(rows),
        unique_parts=len(meshes),
        bounds_m=(full / 1000).tolist(),
        counts=dict(Counter(r["group"] for r in rows)),
        viewer="viewer.html",
        part_meshes={
            k: dict(
                vertices=len(m.points),
                triangles=len(m.faces),
                edge_segments=len(m.segments),
            )
            for k, m in meshes.items()
        },
        views=files,
    )
    (out / "views.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--parts-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build_views(json.loads(args.design.read_bytes()), args.parts_root, args.out)
