"""Acceptance for the included flange prototype after the designer chooses a direction."""

from intranet.compiler import Rejection


def verify_interface(geometry, program, parts, job):
    original = program.bodies[job["presentation"]["roots"][0]]
    final = parts["flange"]
    current = final
    while current != original:
        cmd = program.commands[current]
        if cmd[0] not in {"fuse", "cut", "common"}:
            raise Rejection(
                "FLANGE_LINEAGE",
                "the submitted flange must retain the original drive interface",
            )
        current = cmd[1]
    if final == original:
        raise Rejection("FLANGE_UNCHANGED", "submit the modified flange")
    s = program.symbols
    z = s["disc_h"] / 2
    points = [(s[f"bolt_{i}_x"], s[f"bolt_{i}_y"], z) for i in range(1, 7)]
    points.extend(
        [(0, 0, z), (0, 0, s["hub_z"]), ((s["bore_r"] + s["hub_r"]) / 2, 0, s["hub_z"])]
    )
    _, states = geometry.inspect(program.commands, probes=[(final, p) for p in points])
    if states != ["outside"] * 8 + ["inside"]:
        raise Rejection(
            "FLANGE_INTERFACE",
            "the six mounting bores and shaft interface must remain open",
        )
    return {
        "mounting_bores": 6,
        "point_checks": len(points),
        "original_interface_retained": True,
    }
