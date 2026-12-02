from inspect import signature
from math import isfinite
from local_topology import MM_PER_M
from symbolic import value


POWERS = {"length": 1, "area": 2, "volume": 3, "angle_deg": 0, "count": 0, "scalar": 0}


def parameter_types(**groups):
    return {
        name: quantity for quantity, names in groups.items() for name in names.split()
    }


PARAMETERS = {
    "box": {"length": "length", "width": "length", "height": "length"},
    "rect": {"xLen": "length", "yLen": "length", "w": "length", "h": "length"},
    "circle": {"radius": "length", "r": "length"},
    "extrude": {"until": "length", "taper": "angle_deg"},
    "fillet": {"radius": "length", "d": "length"},
    "chamfer": {"length": "length", "length2": "length"},
    "hole": {"diameter": "length", "depth": "length"},
    "shell": {"thickness": "length"},
    "localTolerance": {"distance": "length"},
    "item": {"i": "count"},
    "polarArray": {
        "radius": "length",
        "startAngle": "angle_deg",
        "angle": "angle_deg",
        "count": "count",
    },
    "workplane": {"offset": "length", "origin": "length"},
    "Workplane": {"origin": "length"},
    "rotate": {
        "axisStartPoint": "length",
        "axisEndPoint": "length",
        "startVector": "length",
        "endVector": "length",
        "angleDegrees": "angle_deg",
    },
    "Solid.makeCylinder": {
        "radius": "length",
        "height": "length",
        "pnt": "length",
        "dir": "scalar",
        "angleDegrees": "angle_deg",
    },
    "cylinder": {
        "height": "length",
        "radius": "length",
        "direct": "scalar",
        "angle": "angle_deg",
    },
    "Vertex.makeVertex": {"x": "length", "y": "length", "z": "length"},
    "Solid.makeBox": parameter_types(length="length width height pnt", scalar="dir"),
    "Solid.makeSphere": parameter_types(
        length="radius pnt",
        scalar="dir",
        angle_deg="angleDegrees1 angleDegrees2 angleDegrees3",
    ),
    "Solid.makeCone": parameter_types(
        length="radius1 radius2 height pnt", scalar="dir", angle_deg="angleDegrees"
    ),
    "Solid.makeTorus": parameter_types(
        length="radius1 radius2 pnt",
        scalar="dir",
        angle_deg="angleDegrees1 angleDegrees2",
    ),
    "Solid.makeWedge": parameter_types(
        length="dx dy dz xmin zmin xmax zmax pnt", scalar="dir"
    ),
    "wedge": parameter_types(length="dx dy dz xmin zmin xmax zmax pnt", scalar="dir"),
    "sphere": parameter_types(
        length="radius", scalar="direct", angle_deg="angle1 angle2 angle3"
    ),
    "translate": parameter_types(length="vec vector"),
    "transformed": parameter_types(length="offset", angle_deg="rotate"),
    "mirror": parameter_types(length="basePointVector", scalar="mirrorPlane"),
    "scale": parameter_types(scalar="factor"),
    "revolve": parameter_types(length="axisStart axisEnd", angle_deg="angleDegrees"),
    "cutBlind": parameter_types(length="until", angle_deg="taper"),
    "twistExtrude": parameter_types(length="distance", angle_deg="angleDegrees"),
    "cboreHole": parameter_types(length="diameter cboreDiameter cboreDepth depth"),
    "cskHole": parameter_types(
        length="diameter cskDiameter depth", angle_deg="cskAngle"
    ),
    "Plane": parameter_types(length="origin", scalar="xDir normal"),
    "polyline": parameter_types(length="listOfXYTuple"),
    "pushPoints": parameter_types(length="pntList"),
    "center": parameter_types(length="x y"),
    "move": parameter_types(length="xDist yDist"),
    "moveTo": parameter_types(length="x y"),
    "line": parameter_types(length="xDist yDist"),
    "lineTo": parameter_types(length="x y"),
    "hLine": parameter_types(length="distance"),
    "vLine": parameter_types(length="distance"),
    "hLineTo": parameter_types(length="xCoord"),
    "vLineTo": parameter_types(length="yCoord"),
    "bezier": parameter_types(length="listOfXYTuple pts"),
    "spline": parameter_types(length="listOfXYTuple pts"),
    "splineApprox": parameter_types(length="points"),
    "polygon": parameter_types(
        length="diameter pts", count="nSides", angle_deg="angle"
    ),
    "rarray": parameter_types(
        length="xSpacing ySpacing xs ys", count="xCount yCount nx ny"
    ),
    "threePointArc": parameter_types(length="point1 point2"),
    "tangentArcPoint": parameter_types(length="endpoint"),
    "radiusArc": parameter_types(length="endPoint radius"),
    "sagittaArc": parameter_types(length="endPoint sag"),
    "polarLine": parameter_types(length="distance", angle_deg="angle"),
    "polarLineTo": parameter_types(length="distance", angle_deg="angle"),
    "offset2D": parameter_types(length="d"),
    "slot2D": parameter_types(length="length diameter", angle_deg="angle"),
    "ellipse": parameter_types(
        length="x_radius y_radius a1 a2", angle_deg="rotation_angle angle"
    ),
    "ellipseArc": parameter_types(
        length="x_radius y_radius", angle_deg="angle1 angle2 rotation_angle"
    ),
    "Edge.makeBezier": parameter_types(length="points"),
    "Edge.makeLine": parameter_types(length="v1 v2"),
    "Edge.makeThreePointArc": parameter_types(length="v1 v2 v3"),
    "Edge.makeCircle": parameter_types(
        length="radius pnt", scalar="dir", angle_deg="angle1 angle2"
    ),
    "Edge.makeEllipse": parameter_types(
        length="x_radius y_radius pnt", scalar="dir xdir", angle_deg="angle1 angle2"
    ),
    "Wire.makePolygon": parameter_types(length="listOfVertices"),
    "Wire.makeCircle": parameter_types(length="radius center", scalar="normal"),
    "Face.makePlane": parameter_types(length="length width basePnt", scalar="dir"),
}


def parameter_names(action, op):
    known = {
        "Vertex.makeVertex": ["x", "y", "z"],
        "localTolerance": ["distance"],
        "Vector": ["x", "y", "z"],
    }
    if op in known:
        return known[op]
    try:
        return list(signature(action).parameters)
    except (TypeError, ValueError):
        return []


def bound(doc, expr, param, op):
    number = value(doc, expr)
    if doc.get("units", "mm") == "m":
        types = doc.get("quantities", {})
        quantity = types.get(expr.split("$", 1)[1])
        expected = PARAMETERS.get(op, {}).get(param)
        if expected and quantity and quantity != expected:
            raise ValueError(f"{op}.{param} expects {expected}, got {quantity}.")
        unit = expected or quantity
        if unit is None:
            raise ValueError(f"Declare the quantity type of {expr} for {op}.{param}.")
        power = POWERS[unit]
        number *= MM_PER_M**power
    if not isfinite(number):
        raise ValueError("Nonfinite model parameter.")
    return int(number) if float(number).is_integer() else number
