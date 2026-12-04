"""Open a pinned STEP part and suppress the selected real bore for a restoration work order."""
from functools import lru_cache
from hashlib import file_digest, sha256
import json
from math import isclose, isfinite, pi
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import urlopen

import cadquery as cq
from OCP.BRepAlgoAPI import BRepAlgoAPI_Defeaturing
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCP.BOPAlgo import BOPAlgo_BOP, BOPAlgo_Operation, BOPAlgo_PaveFiller

from history import DesignError
from local_topology import GEOMETRIC_MM

ROOT = Path(__file__).resolve().parent


def catalog():
    return json.loads((ROOT / "quality/engineering_sources.json").read_bytes())


def fetch_source(key):
    meta = catalog()[key]
    path = ROOT / meta["local"]
    if path.is_file():
        with path.open("rb") as f:
            if file_digest(f, "sha256").hexdigest() == meta["sha256"]:
                return path
    path.parent.mkdir(parents=True, exist_ok=True)
    repo, revision, name = meta["repo"], meta["commit"], quote(meta["path"])
    errors = []
    urls = ([f"https://media.githubusercontent.com/media/{repo}/{revision}/{name}"] if meta.get("git_lfs") else
            [f"https://raw.githubusercontent.com/{repo}/{revision}/{name}", f"https://cdn.jsdelivr.net/gh/{repo}@{revision}/{name}"])
    for url in urls:
        staged = None
        try:
            with urlopen(url, timeout=50) as stream, NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                staged = Path(tmp.name)
                digest = sha256()
                while chunk := stream.read(1024*1024):
                    tmp.write(chunk)
                    digest.update(chunk)
            if digest.hexdigest() != meta["sha256"]:
                raise ValueError("Downloaded bytes differ from the source manifest")
            staged.replace(path)
            return path
        except (OSError, URLError, ValueError) as exc:
            errors.append(str(exc))
        finally:
            if staged is not None:
                staged.unlink(missing_ok=True)
    raise DesignError(f"Unable to fetch {key} at {revision}: " + " | ".join(errors))


@lru_cache(maxsize=4)
def stock(asset):
    meta = catalog().get(asset)
    if not meta or "suppressed_opening" not in meta:
        raise DesignError("Use a pinned STEP work order with a declared opening.")
    cut = meta["suppressed_opening"]
    path = ROOT / meta["local"]
    if not path.is_file() or sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise DesignError(f"Fetch the pinned source for {asset} before native replay.")
    solids = cq.importers.importStep(str(path)).val().Solids()
    if len(solids) != 1:
        raise DesignError("The STEP work order needs its declared single solid.")
    target = solids[0]
    origin = cq.Vector(*cut["centre_mm"])
    normal = cq.Vector(*cut["normal"])
    radius = cut["diameter_mm"]/2
    matching = []
    for face in target.Faces():
        if face.geomType() != "CYLINDER":
            continue
        cyl = BRepAdaptor_Surface(face.wrapped).Cylinder()
        if not isclose(cyl.Radius(), radius, rel_tol=0, abs_tol=GEOMETRIC_MM):
            continue
        rims = [e for e in face.Edges() if e.geomType() == "CIRCLE" and e.IsClosed()]
        if len(rims) != 2:
            continue
        centres = [e.arcCenter() for e in rims]
        if (min((p-origin).Length for p in centres) <= GEOMETRIC_MM and
                min((p-(origin - normal*cut["depth_mm"])).Length for p in centres) <= GEOMETRIC_MM):
            matching.append(face)
    if len(matching) != 1:
        raise DesignError("The held-out cylindrical wall is absent or ambiguous.")
    tool = BRepAlgoAPI_Defeaturing()
    tool.SetShape(target.wrapped)
    tool.AddFaceToRemove(matching[0].wrapped)
    tool.Build()
    if not tool.IsDone():
        raise DesignError("OCCT could not suppress the selected source feature.")
    blank = cq.Shape.cast(tool.Shape())
    added = blank.Volume()-target.Volume()
    if (not blank.isValid() or len(blank.Solids()) != 1 or added <= (blank.Area()+target.Area())*GEOMETRIC_MM or
            abs(added-pi*radius**2*cut["depth_mm"]) > target.Area()*GEOMETRIC_MM):
        raise DesignError("Removing the selected wall did not produce the expected local stock.")
    return target, blank, cq.Plane(origin=origin, normal=normal)


def workplane(asset):
    _, blank, plane = stock(asset)
    detached = cq.Shape.cast(BRepBuilderAPI_Copy(blank.wrapped, False, False).Shape())
    return cq.Workplane(plane, obj=detached).newObject([])


def compare_target(asset, wrapped):
    target, _, _ = stock(asset)
    result = solid_difference(target, wrapped)
    if "excess_mm3" in result:
        result["source_sha256"] = catalog()[asset]["sha256"]
    return result


def solid_difference(target, wrapped):
    actual = cq.Shape.cast(wrapped) if wrapped is not None else None
    if (actual is None or not target.isValid() or len(target.Solids()) != 1 or
            not actual.isValid() or len(actual.Solids()) != 1):
        return {"status": "unmet", "code": "NO_SINGLE_SOLID"}
    # Both directed differences must classify the same partition, leaving both input B-reps intact.
    partition = BOPAlgo_PaveFiller()
    for shape in (actual, target):
        partition.AddArgument(shape.wrapped)
    partition.SetNonDestructive(True)
    partition.SetRunParallel(True)
    partition.Perform()
    if partition.HasErrors():
        return {"status": "unmet", "code": "INCONCLUSIVE_BOOLEAN", "phase": "intersection"}
    masses = []
    for direction, operation in (("excess", BOPAlgo_Operation.BOPAlgo_CUT),
                                 ("missing", BOPAlgo_Operation.BOPAlgo_CUT21)):
        result = BOPAlgo_BOP()
        result.AddArgument(actual.wrapped)
        result.AddTool(target.wrapped)
        result.SetOperation(operation)
        result.SetNonDestructive(True)
        result.SetRunParallel(True)
        result.PerformWithFiller(partition)
        if result.HasErrors() or result.Shape().IsNull():
            return {"status": "unmet", "code": "INCONCLUSIVE_BOOLEAN", "phase": direction}
        residual = cq.Shape.cast(result.Shape())
        if not residual.isValid():
            return {"status": "unmet", "code": "INCONCLUSIVE_BOOLEAN", "phase": direction}
        mass = sum(abs(s.Volume()) for s in residual.Solids())
        if not isfinite(mass):
            return {"status": "unmet", "code": "INCONCLUSIVE_BOOLEAN", "phase": direction}
        masses.append(mass)
    excess, missing = masses
    limit = (actual.Area()+target.Area()) * GEOMETRIC_MM
    return {"status": "verified" if excess+missing <= limit else "unmet",
            "excess_mm3": excess,
            "missing_mm3": missing, "volume_tolerance_mm3": limit}
