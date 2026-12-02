"""Independent geometry acceptance for paired tabletop civilian design briefs.

Probes use world-space lengths in metres. Only score() touches OCCT; scenes()
can be used without CAD libraries. The evaluator consumes no feature history.
"""

from itertools import product


FRAME = "桌面实心展示模型，单位 m。X 为纵向，+X 为前，+Y 为左，Z 向上，底面 Z=0，主体纵横中心对准原点。各部件须连成一体或实际接触。"


def scenes():
    specifications = [
        (
            "boat",
            dict(
                hull_length=0.24,
                beam=0.08,
                hull_height=0.032,
                cabin_length=0.062,
                cabin_width=0.045,
                cabin_height=0.031,
                cabin_offset=0.048,
            ),
            "民用港口工作艇。船体用 hull_length、beam、hull_height，船首最后四分之一逐渐收尖，中段较宽。甲板上有一间实心甲板室，长宽高分别为 cabin_length、cabin_width、cabin_height。",
            {
                "forward": "甲板室中心在中横剖面前方 cabin_offset，后甲板敞开。",
                "aft": "甲板室中心在中横剖面后方 cabin_offset，前甲板敞开。",
            },
        ),
        (
            "plane",
            dict(
                fuselage_length=0.20,
                fuselage_width=0.032,
                fuselage_height=0.036,
                wingspan=0.22,
                wing_chord=0.046,
                wing_thickness=0.005,
                high_wing_z=0.030,
                low_wing_z=0.006,
                tail_span=0.08,
                tail_chord=0.030,
                tail_offset=0.070,
            ),
            "民用滑翔机。实心细长机身的长度、宽度、高度用 fuselage_length、fuselage_width、fuselage_height，机身底在 Z=0。左右主翼对称，在机身纵向中点，翼展 wingspan、弦长 wing_chord、厚 wing_thickness。纵向中点后方 tail_offset 有左右对称的平尾，展长 tail_span、弦长 tail_chord。",
            {
                "high": "采用上单翼，主翼中面距地 high_wing_z。",
                "low": "采用下单翼，主翼中面距地 low_wing_z。",
            },
        ),
        (
            "car",
            dict(
                length=0.24,
                body_width=0.08,
                body_floor=0.014,
                body_height=0.028,
                wheel_radius=0.019,
                tire_width=0.012,
                axle_spacing=0.14,
                track=0.079,
                cabin_length=0.13,
                cabin_width=0.068,
                cabin_height=0.030,
                cargo_length=0.065,
                cargo_width=0.047,
                cargo_height=0.018,
                cargo_offset=0.027,
            ),
            "民用旅行车。length、body_width、body_height 给出车身尺寸，车身底面距地 body_floor。四个圆形实心车轮分居前后桥两侧，车轴沿 Y，半径 wheel_radius、轮宽 tire_width，轴距 axle_spacing，左右轮中心距 track，轮底着地。车身中央乘员舱的长宽高用 cabin_length、cabin_width、cabin_height。舱顶带一只实心行李箱，长宽高用 cargo_length、cargo_width、cargo_height。",
            {
                "forward": "行李箱中心位于车身纵向中点前方 cargo_offset。",
                "aft": "行李箱中心位于车身纵向中点后方 cargo_offset。",
            },
        ),
        (
            "robot",
            dict(
                base_length=0.09,
                base_width=0.074,
                base_height=0.025,
                column_width=0.028,
                column_height=0.075,
                head_width=0.050,
                head_height=0.027,
                tray_length=0.048,
                tray_width=0.050,
                tray_thickness=0.006,
                tray_offset=0.036,
                tray_z=0.058,
            ),
            "室内民用导览机器人。底座长宽高用 base_length、base_width、base_height。中央窄立柱宽 column_width，自底座上表面起高 column_height。顶部头部宽 head_width、高 head_height。独立可辨的水平实心托盘长 tray_length、宽 tray_width、厚 tray_thickness，中面距地 tray_z，托盘向立柱一侧伸出并与之连接。",
            {
                "left": "只在左侧设置托盘，托盘中心在中心线左侧 tray_offset。",
                "right": "只在右侧设置托盘，托盘中心在中心线右侧 tray_offset。",
            },
        ),
    ]
    return [
        dict(
            id=kind + "_" + variant,
            brief=FRAME + brief + change,
            dimensions=dims.copy(),
        )
        for kind, dims, brief, variants in specifications
        for variant, change in variants.items()
    ]


class Probes:
    def __init__(self, shape):
        import cadquery as cq
        from OCP.BRepClass3d import BRepClass3d_SolidClassifier

        self.shape = shape if isinstance(shape, cq.Shape) else cq.Shape.cast(shape)
        self.solids = self.shape.Solids()
        self.boxes = [s.BoundingBox() for s in self.solids]
        self.classifiers = [BRepClass3d_SolidClassifier(s.wrapped) for s in self.solids]
        self.rows = {}

    def inside(self, x, y, z):
        from OCP.gp import gp_Pnt
        from OCP.TopAbs import TopAbs_IN, TopAbs_ON
        from local_topology import GEOMETRIC_MM, MM_PER_M

        x, y, z = (v * MM_PER_M for v in (x, y, z))
        for box, classifier in zip(self.boxes, self.classifiers):
            if (
                box.xmin <= x <= box.xmax
                and box.ymin <= y <= box.ymax
                and box.zmin <= z <= box.zmax
            ):
                classifier.Perform(gp_Pnt(x, y, z), GEOMETRIC_MM)
                if classifier.State() in (TopAbs_IN, TopAbs_ON):
                    return True
        return False

    def section(self, axis, at, start, stop, samples=75):
        """Measure the longest uninterrupted run of occupied sample cells."""
        xyz = list(at)
        step = (stop - start) / samples
        run = 0
        best = 0
        last = None
        for i in range(samples):
            p = start + (i + 0.5) * step
            xyz[axis] = p
            if self.inside(*xyz):
                run += 1
                if run > best:
                    best, last = run, i
            else:
                run = 0
        if last is None:
            return 0.0, None
        first = last - best + 1
        return best * step, start + (first + last + 1) * step / 2

    def connected(self):
        from local_topology import TOPOLOGICAL_MM

        reached = {0} if self.solids else set()
        frontier = list(reached)
        while frontier:
            i = frontier.pop()
            a = self.boxes[i]
            for j, b in enumerate(self.boxes):
                if j in reached:
                    continue
                if (
                    max(
                        a.xmin - b.xmax,
                        b.xmin - a.xmax,
                        a.ymin - b.ymax,
                        b.ymin - a.ymax,
                        a.zmin - b.zmax,
                        b.zmin - a.zmax,
                    )
                    > TOPOLOGICAL_MM
                ):
                    continue
                if self.solids[i].distance(self.solids[j]) <= TOPOLOGICAL_MM:
                    reached.add(j)
                    frontier.append(j)
        return bool(reached) and len(reached) == len(self.solids)

    def check(self, key, passed, measured):
        self.rows[key] = {"passed": bool(passed), "observed": measured}

    def range(self, key, actual, low, high):
        self.check(key, actual is not None and low <= actual <= high, actual)

    def envelope(self, L, W, H, center_y=True):
        from local_topology import MM_PER_M

        box = self.shape.BoundingBox()
        for key, value, target in (
            ("overall_length_m", box.xlen, L),
            ("overall_width_m", box.ylen, W),
            ("overall_height_m", box.zlen, H),
        ):
            self.range(key, value / MM_PER_M, 0.88 * target, 1.12 * target)
        self.range(
            "longitudinal_center_m",
            (box.xmax + box.xmin) / (2 * MM_PER_M),
            -0.055 * L,
            0.055 * L,
        )
        if center_y:
            self.range(
                "lateral_center_m",
                (box.ymax + box.ymin) / (2 * MM_PER_M),
                -0.055 * W,
                0.055 * W,
            )
        self.range("floor_m", box.zmin / MM_PER_M, -0.035 * H, 0.035 * H)

    def top_feature(self, prefix, z, offset, length, width, outer_l, outer_w):
        observed_l, center_x = self.section(
            0, (0, 0, z), -0.55 * outer_l, 0.55 * outer_l
        )
        observed_w, center_y = self.section(
            1, (offset, 0, z), -0.55 * outer_w, 0.55 * outer_w
        )
        self.range(prefix + "_length_m", observed_l, 0.70 * length, 1.22 * length)
        self.range(prefix + "_width_m", observed_w, 0.70 * width, 1.22 * width)
        self.range(
            prefix + "_center_x_m",
            center_x,
            offset - 0.19 * length,
            offset + 0.19 * length,
        )
        self.range(prefix + "_center_y_m", center_y, -0.12 * width, 0.12 * width)


def boat(p, d, v):
    L, W, H = d["hull_length"], d["beam"], d["hull_height"]
    K = d["cabin_height"]
    p.envelope(L, W, H + K)
    mid, _ = p.section(1, (0, 0, 0.72 * H), -0.55 * W, 0.55 * W)
    tip, _ = p.section(1, (0.45 * L, 0, 0.72 * H), -0.55 * W, 0.55 * W)
    p.range("hull_midbeam_m", mid, 0.70 * W, 1.12 * W)
    p.check(
        "tapered_bow",
        0.03 * W <= tip <= 0.79 * mid,
        {"near_bow_beam_m": tip, "midbeam_m": mid},
    )
    offset = d["cabin_offset"] * (1 if v == "forward" else -1)
    p.top_feature(
        "deckhouse", H + 0.53 * K, offset, d["cabin_length"], d["cabin_width"], L, W
    )


def tail_measurements(p, d, side, sign):
    """Clip the aft geometry outside the fuselage, then section it at fixed span stations."""
    import cadquery as cq
    from local_topology import MM_PER_M, GEOMETRIC_MM

    chord = d["tail_chord"] * MM_PER_M
    semispan = d["tail_span"] * MM_PER_M / 2
    root = 0.51 * d["fuselage_width"] * MM_PER_M
    tail_x = -d["tail_offset"] * MM_PER_M
    # A generous fore/aft window allows swept tips while excluding the main wing.
    x0, x1 = tail_x - 1.2 * chord, tail_x + 1.2 * chord
    box = p.shape.BoundingBox()
    outer = max(abs(box.ymin), abs(box.ymax), root) + 1
    z0, z1 = box.zmin - 1, box.zmax + 1
    y0 = root if sign > 0 else -outer
    clip = cq.Solid.makeBox(x1 - x0, outer - root, z1 - z0, (x0, y0, z0))
    panel = p.shape.intersect(clip)
    reach = 0.0
    lengths = []
    if panel.Solids():
        bounds = panel.BoundingBox()
        reach = bounds.ymax if sign > 0 else -bounds.ymin
        for fraction in (0.25, 0.65):
            y = sign * (root + fraction * (semispan - root))
            outline = cq.Wire.makePolygon(
                [(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], close=True
            )
            section = panel.intersect(cq.Face.makeFromWires(outline))
            # The X projection of each connected section is an interval. Join
            # touching intervals so split faces do not shorten the measured chord.
            intervals = sorted(
                (b.xmin, b.xmax)
                for b in (face.BoundingBox() for face in section.Faces())
            )
            merged = []
            for lo, hi in intervals:
                if merged and lo <= merged[-1][1] + GEOMETRIC_MM:
                    merged[-1][1] = max(merged[-1][1], hi)
                else:
                    merged.append([lo, hi])
            lengths.append(max((hi - lo for lo, hi in merged), default=0.0) / MM_PER_M)
    p.range(
        side + "_tail_semispan_m",
        reach / MM_PER_M,
        0.88 * semispan / MM_PER_M,
        1.12 * semispan / MM_PER_M,
    )
    p.check(
        side + "_tail_chords_m",
        len(lengths) == 2
        and all(
            0.51 * d["tail_chord"] <= value <= 1.24 * d["tail_chord"]
            for value in lengths
        ),
        lengths,
    )


def plane(p, d, v):
    L, W, H = d["fuselage_length"], d["wingspan"], d["fuselage_height"]
    p.envelope(L, W, H)
    thickness = d["wing_thickness"]
    mount = d[v + "_wing_z"]
    width, _ = p.section(1, (0.23 * L, 0, 0.5 * H), -0.30 * W, 0.30 * W)
    p.range(
        "fuselage_width_m",
        width,
        0.50 * d["fuselage_width"],
        1.18 * d["fuselage_width"],
    )
    for side, s in (("left", 1), ("right", -1)):
        y = s * 0.26 * W
        height, center = p.section(2, (0, y, 0), -0.05 * H, 1.05 * H)
        p.range(side + "_wing_level_m", center, mount - 0.15 * H, mount + 0.15 * H)
        p.range(side + "_wing_thickness_m", height, 0.35 * thickness, 1.70 * thickness)
        chord, _ = p.section(0, (0, y, mount), -0.25 * L, 0.25 * L)
        p.range(
            side + "_wing_chord_m",
            chord,
            0.51 * d["wing_chord"],
            1.24 * d["wing_chord"],
        )
        tail_measurements(p, d, side, s)


def car(p, d, v):
    L, W, R = d["length"], d["body_width"], d["wheel_radius"]
    roof = d["body_floor"] + d["body_height"] + d["cabin_height"]
    p.envelope(L, max(W, d["track"] + d["tire_width"]), roof + d["cargo_height"])
    p.top_feature(
        "passenger_cabin",
        roof - 0.43 * d["cabin_height"],
        0,
        d["cabin_length"],
        d["cabin_width"],
        L,
        W,
    )
    p.top_feature(
        "roof_cargo",
        roof + 0.47 * d["cargo_height"],
        d["cargo_offset"] * (1 if v == "forward" else -1),
        d["cargo_length"],
        d["cargo_width"],
        L,
        W,
    )
    p.check("underbody_clearance", not p.inside(0, 0, 0.45 * d["body_floor"]), None)
    for axle, side in product((-1, 1), repeat=2):
        x = axle * d["axle_spacing"] / 2
        y = side * (d["track"] / 2 + 0.32 * d["tire_width"])
        inner = sum(
            p.inside(x + a * 0.57 * R, y, R + b * 0.57 * R)
            for a, b in product((-1, 1), repeat=2)
        )
        corners = sum(
            p.inside(x + a * 0.90 * R, y, R + b * 0.90 * R)
            for a, b in product((-1, 1), repeat=2)
        )
        floor = p.inside(x, y, 0.12 * R)
        p.check(
            f"round_wheel_{axle}_{side}",
            inner == 4 and corners <= 1 and floor,
            {"inner_probes": inner, "outer_corners": corners, "near_floor": floor},
        )


def robot(p, d, v):
    L, W, H = d["base_length"], d["base_width"], d["base_height"]
    C = d["column_height"]
    s = 1 if v == "left" else -1
    tray, offset = d["tray_width"], d["tray_offset"]
    p.envelope(
        L,
        W / 2 + max(W / 2, offset + tray / 2),
        H + C + d["head_height"],
        center_y=False,
    )
    for name, z, expected in (
        ("base", H * 0.50, W),
        ("column", H + 0.72 * C, d["column_width"]),
        ("head", H + C + 0.48 * d["head_height"], d["head_width"]),
    ):
        width, center = p.section(1, (0, 0, z), -W, W)
        p.range(name + "_width_m", width, expected * 0.66, expected * 1.18)
        p.range(name + "_center_y_m", center, -0.12 * expected, 0.12 * expected)
    y = s * (offset + 0.12 * tray)
    z = d["tray_z"]
    length, _ = p.section(0, (0, y, z), -0.55 * L, 0.55 * L)
    p.range("tray_length_m", length, 0.69 * d["tray_length"], 1.20 * d["tray_length"])
    depth, level = p.section(2, (0, y, 0), H + 0.04 * C, H + 0.94 * C)
    p.range(
        "tray_thickness_m",
        depth,
        0.43 * d["tray_thickness"],
        1.55 * d["tray_thickness"],
    )
    p.range("tray_level_m", level, z - 0.08 * C, z + 0.08 * C)
    occupied = p.inside(0, -y, z)
    p.check("opposite_side_open", not occupied, occupied)


def score(case, shape):
    """Score the unlabelled union of all solids. The shape uses OCCT millimetres."""
    kind, variant = case["id"].split("_")
    p = Probes(shape)
    p.check(
        "valid_positive_solids",
        bool(p.solids) and p.shape.isValid() and all(s.Volume() > 0 for s in p.solids),
        len(p.solids),
    )
    if p.rows["valid_positive_solids"]["passed"]:
        p.check("components_touch", p.connected(), len(p.solids))
        {"boat": boat, "plane": plane, "car": car, "robot": robot}[kind](
            p, case["dimensions"], variant
        )
    return {"passed": all(row["passed"] for row in p.rows.values()), "checks": p.rows}
