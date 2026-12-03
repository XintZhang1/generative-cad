"""Native transverse sections for the two civil source hulls."""


import json
from math import pi
from local_topology import MM_PER_M, TOPOLOGICAL_MM
from naval_acceptance import actual_cylinder, metal_at
from naval_build import crossing
from naval_hull import Hull
from naval_piping import PIPE
from naval_project import pipe_plan, resolve_ops
from naval_structure import bulkhead_from_section, cut_passage


HOST = "S3"


ALLOWANCE = "S5"


ROUTES = {"ballast": ("S1", "S4"), "service_water": ("S0", "S2")}


class PassageSection:
    def inspect(self, station):
        plate = self.plate(station)
        rows = []
        for role, (ref, od) in self.route_symbols.items():
            _, centre = crossing(self.lines[role], station)
            has_metal = metal_at(plate, [c * MM_PER_M for c in centre])
            rows.append(
                dict(
                    role=role, ref=ref, od=od, crosses=[self.host] if has_metal else []
                )
            )
        return rows

    def dimensions(self, station, edits):
        symbols = {self.allowance_symbol: self.clearance}
        for role, (_, od) in self.route_symbols.items():
            segment, _ = crossing(self.lines[role], station)
            symbols[od] = edits.get(role, PIPE[segment["dn"]][0])
        return symbols

    def construct(self, steps, station, edits):
        """Interpret predicted references, allowing a well-typed but incorrect design."""
        refs = {ref: role for role, (ref, _) in self.route_symbols.items()}
        symbols = self.dimensions(station, edits)
        location = diameter = None
        solid = self.plate(station)
        complete = False
        for step in steps:
            match step:
                case ["OP.locate_crossing", route, host] if location is None:
                    if host != self.host or route not in refs:
                        raise ValueError("Unbound route or transverse host")
                    segment, centre = crossing(self.lines[refs[route]], station)
                    location = (route, host, centre, segment["axis_a"])
                case ["OP.derive_bore", "REL.sum", a, b] if diameter is None:
                    if a not in symbols or b not in symbols:
                        raise ValueError("Bore expression requires two length symbols")
                    diameter = symbols[a] + symbols[b]
                case ["OP.cut_passage", host, route] if not complete:
                    if (
                        location is None
                        or diameter is None
                        or (route, host) != location[:2]
                    ):
                        raise ValueError(
                            "Passage requires its own crossing and a bore expression"
                        )
                    solid = cut_passage(solid, location[2], location[3], diameter)
                    complete = True
                case _:
                    raise ValueError("Unknown, duplicated, or unsupported CAD action")
        return solid, complete

    def measure(self, solid, requested, station, edits):
        _, center = crossing(self.lines[requested], station)
        center_mm = [v * MM_PER_M for v in center]
        other = next(r for r in self.route_symbols if r != requested)
        _, other_center = crossing(self.lines[other], station)
        od = self.dimensions(station, edits)[self.route_symbols[requested][1]]
        desired = (od + self.clearance) * MM_PER_M
        measured = actual_cylinder(solid, center_mm, desired / 2)
        gauge = self.bindings["divider_gauge"] * MM_PER_M
        expected_volume = pi * (desired / 2) ** 2 * gauge
        # Measure the small removed solid directly. Subtracting two hull-sized
        # quadratures loses accuracy at the scale of the cylindrical cutout.
        removed = self.plate(station).cut(solid).Volume()
        checks = dict(
            valid_single_solid=bool(solid.isValid() and len(solid.Solids()) == 1),
            cylinder_diameter=bool(
                measured and abs(2 * measured[1] - desired) <= TOPOLOGICAL_MM
            ),
            cylinder_axis=bool(measured and measured[2] <= TOPOLOGICAL_MM),
            through_plate=bool(measured and abs(measured[3] - gauge) <= TOPOLOGICAL_MM),
            open_at_requested_route=not metal_at(solid, center_mm),
            other_route_still_solid=metal_at(
                solid, [v * MM_PER_M for v in other_center]
            ),
            removed_volume=abs(removed - expected_volume)
            <= pi * desired * TOPOLOGICAL_MM * gauge,
        )
        return dict(
            passed=all(checks.values()),
            checks=checks,
            station_m=station,
            expected_center_m=center,
            requested_od_m=od,
            measured_bore_mm=2 * measured[1] if measured else None,
            removed_volume_mm3=removed,
        )


class KCSSection(PassageSection):
    route_symbols = ROUTES
    host, host_role, allowance_symbol = HOST, "divider", ALLOWANCE

    def __init__(self, root):
        source = root / "data" / "ship-kcs" / "KCS_hull_SVA.igs"
        self.hull = Hull.from_file(source)
        archive = root / "examples" / "kcs_shoulder_run"
        inputs = json.loads((archive / "local_input.json").read_bytes())
        self.bindings = inputs["bindings"]
        source_program = json.loads((archive / "program.json").read_bytes())
        route_ops = [
            op
            for stage in source_program["stages"]
            for op in stage["ops"]
            if op["op"] == "ROUTE_PIPE"
        ]
        geometry_prefix = {
            "relations": {},
            "stages": [{"id": "GA", "ops": route_ops}],
        }
        rows = resolve_ops(
            geometry_prefix, self.bindings, quantities=inputs["quantities"]
        )
        self.lines = {a["system"]: pipe_plan(a, self.bindings) for _, _, _, a in rows}
        self.station = self.bindings["divider_station"]
        self.clearance = self.bindings["diametral_clearance"]
        self._plates = {}

    def plate(self, station):
        if station not in self._plates:
            b = self.bindings
            self._plates[station] = bulkhead_from_section(
                self.hull.section_at(station),
                b["divider_gauge"],
                block_x=(b["block_aft"], b["block_fore"]),
            )
        return self._plates[station]


class NAPAWeb(PassageSection):
    """One actual transverse deck-beam web; two new design-fixture routes are imposed."""

    route_symbols = {"service_water": ("S8", "S0"), "ballast": ("S2", "S6")}
    host, host_role, allowance_symbol = "S5", "frame", "S1"

    def __init__(self, root):
        from hashlib import file_digest, sha256
        from itertools import groupby
        from xml.etree import ElementTree as ET
        from zipfile import ZipFile
        import cadquery as cq
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
        from OCP.Geom import Geom_BSplineCurve
        from OCP.TColgp import TColgp_Array1OfPnt
        from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
        from OCP.gp import gp_Pnt

        folder = root / "data" / "ship-kcs"
        manifest_bytes = (root / "naval_data" / "NAPA-OHCM.source.json").read_bytes()
        manifest = json.loads(manifest_bytes)
        archive = folder / "NAPA-OHCM_MID-SHIP-V286.zip"
        with archive.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != manifest["sha256"]:
                raise ValueError("NAPA OCX bytes differ from the source manifest")
        self.input_hashes = {archive.name: manifest["sha256"], "NAPA-OHCM.source.json": sha256(manifest_bytes).hexdigest()}
        with ZipFile(archive) as z:
            doc = ET.fromstring(z.read("NAPA-OHCM_MID-SHIP-V286.3docx"))
        member = "P:P1/MDKBEAM#12"
        plate = doc.find(f".//{{*}}Plate[@name='{member}']")
        curve = plate.find("./{*}OuterContour/{*}NURBS3D")
        properties = curve.find("{*}NURBSproperties")
        points = curve.findall("./{*}ControlPtList/{*}ControlPoint")
        if properties.get("isRational") != "false" or any(
            float(p.get("weight")) != 1 for p in points
        ):
            raise ValueError("Expected the polynomial deck-beam web contour")

        def metres(element):
            if element.get("unit") != "Um":
                raise ValueError("Expected OCX coordinates and thickness in metres")
            return float(element.get("numericvalue"))

        poles = TColgp_Array1OfPnt(1, len(points))
        xyz = []
        for index, point in enumerate(points, 1):
            coords = [metres(point.find("./{*}Point3D/{*}" + ax)) for ax in "XYZ"]
            xyz.append(coords)
            poles.SetValue(index, gp_Pnt(*(v * MM_PER_M for v in coords)))
        self.station = xyz[0][0]
        if max(abs(p[0] - self.station) for p in xyz) > TOPOLOGICAL_MM / MM_PER_M:
            raise ValueError("The selected web is not transverse")
        knots = list(map(float, curve.find("{*}KnotVector").get("value").split()))
        knot_groups = [(k, len(list(group))) for k, group in groupby(knots)]
        values = TColStd_Array1OfReal(1, len(knot_groups))
        mults = TColStd_Array1OfInteger(1, len(knot_groups))
        for i, (k, n) in enumerate(knot_groups, 1):
            values.SetValue(i, k)
            mults.SetValue(i, n)
        spine = Geom_BSplineCurve(
            poles, values, mults, int(properties.get("degree")), False
        )
        # Keep the native NURBS spans. Its repeated interior knots mark sharp
        # changes in tangent, which need explicit vertices on this plate outline.
        wire = cq.Wire.assembleEdges(
            [
                cq.Edge(BRepBuilderAPI_MakeEdge(spine, a[0], b[0]).Edge())
                for a, b in zip(knot_groups, knot_groups[1:])
            ]
        )
        gauge = metres(plate.find("./{*}PlateMaterial/{*}Thickness"))
        self.bindings = {"divider_gauge": gauge}
        self.web = bulkhead_from_section(wire, gauge)
        centre = self.web.Center()
        self.clearance = 0.025
        self.lines = {}
        for role, offset, dn in [
            ("ballast", 1.0, "DN100"),
            ("service_water", -1.0, "DN80"),
        ]:
            y, z = centre.y / MM_PER_M + offset, centre.z / MM_PER_M
            segment = dict(
                kind="straight",
                dn=dn,
                axis_a=[1, 0, 0],
                a_m=[self.station - 1.0, y, z],
                b_m=[self.station + 1.0, y, z],
            )
            self.lines[role] = dict(system=role, items=[segment])
        material = plate.find("./{*}PlateMaterial").get("localRef")
        density_node = doc.find(f".//{{*}}Material[@id='{material}']/{{*}}Density")
        if density_node.get("unit") != "UKgOverm3":
            raise ValueError("Expected SI density for the source plate")
        dry_mass = float(
            plate.find("./{*}PhysicalProperties/{*}DryWeight").get("numericvalue")
        )
        volume_m3 = self.web.Volume() / MM_PER_M**3
        predicted_mass = volume_m3 * float(density_node.get("numericvalue"))
        self.metadata = dict(
            source=manifest["source_page"],
            archive_sha256=manifest["sha256"],
            ocx_plate=member,
            plate_id=plate.get("id"),
            degree=int(properties.get("degree")),
            poles=len(points),
            gauge_m=gauge,
            source_dry_mass_kg=dry_mass,
            volume_m3=volume_m3,
            computed_mass_kg=predicted_mass,
            mass_relative_error=abs(predicted_mass / dry_mass - 1),
            scope="Independent NAPA OCX web outer NURBS and source gauge only. Routes, fittings allowance and requested operations are hypothetical. Bare web study excludes stiffeners and local structural checks; 'frame' denotes its transverse web role in the decoder.",
        )

    def plate(self, station):
        return self.web.translate(((station - self.station) * MM_PER_M, 0.0, 0.0))
