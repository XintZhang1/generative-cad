"""Build symbolic prefix/continuation records for offline engineering workflow learning."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / "out" / "workflow-decoder"


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def lines(path):
    with path.open(encoding="utf8") as source:
        for line in source:
            yield json.loads(line)


def observed(task, kernel, history):
    return ["TASK", *task, "KERNEL", *kernel, "HISTORY", *history]


def events(history):
    return [token for action in history for token in ["EVENT", *action]]


def record(split, family, domain, context, target, **metadata):
    return dict(split=split, family=family, domain=domain, context=context, target=target, **metadata)


def public_rows(corpus, frozen):
    from cad_sequence import symbolic_view
    from sequence_model import encode

    observations = {r["id"]: r for r in lines(frozen)}
    for row in lines(corpus):
        sig = row["signature"]
        doc = row["document"]
        split = row["split"]
        history = doc["history"]
        for count in range(1, len(history) + 1):
            evidence = observations.get(f"{sig}.{count}")
            if split != "train" and not evidence:
                continue
            if evidence and "excluded" in evidence:
                continue
            prefix = {**doc, "history": history[:count]}
            if count != len(history):
                prefix.pop("result", None)
            tokens = encode(symbolic_view(prefix))
            target = history[count]["op"] if count < len(history) else "FINISH"
            if evidence and (tokens != evidence["prefix"] or target != evidence["label"]
                             or split != evidence["split"]):
                raise ValueError(f"Frozen prefix mismatch for {sig}.{count}")
            state = evidence["state"] if evidence else ["STATE.UNOBSERVED"]
            yield record(split, f"zero:{sig}", "public",
                         observed(["author_continuation"], state, tokens),
                         ["OP." + target], audit_public=bool(evidence and split == "test"),
                         source="Zero-To-CAD-1m", source_id=row["id"], prefix_length=count)


def fusion_rows(path):
    """Keep actual sketch constraints, selected profiles and author operation order."""
    for row in lines(path):
        stream = row["tokens"]
        for index, token in enumerate(stream):
            if token != "EXTRUDE":
                continue
            end = stream.index("END_OP", index + 1)
            # A real completed sketch is available here. No future feature or target shape.
            yield record(row["split"], "fusion:" + row["project"], "fusion",
                         observed(["author_feature_after_sketch"], ["STATE.UNOBSERVED"], stream[:index]),
                         ["OP.extrude", *stream[index + 1:end]], source="Fusion360Gallery-r1.0.1",
                         source_id=row["id"], prefix_length=index)


def penetration_context(*, routes, hosts, requested_route, requested_host, history,
                        allowance=None, through=True):
    """Interface for both synthetic straight runs and real CAD kernel observations."""
    task = ["passage", "ROUTE." + requested_route, "HOST." + requested_host,
            "INTENT.through" if through else "INTENT.inspect"]
    state = []
    for route in routes:
        state += ["ROUTE", "ROLE." + route["role"], route["ref"], "OUTER_DIAMETER", route["od"]]
        for host_ref in route["crosses"]:
            state += ["CROSSES", host_ref]
        state.append("END_ROUTE")
    for host in hosts:
        state += ["HOST", "ROLE." + host["role"], host["ref"]]
    state += ["DIAMETRAL_ALLOWANCE", allowance or "UNBOUND"]
    return observed(task, state, events(history))


def script_rows(split, family, domain, context_at, steps, rejected_at, **metadata):
    for index, target in enumerate(steps):
        row = record(split, family, domain, context_at(index, steps[:index]), target,
                     source="analytic_workflow_synthesis", **metadata)
        comparison = rejected_at(index, target)
        if comparison is not None:
            alternative, reason = comparison
            if alternative == target:
                raise ValueError("Identical preference candidates")
            row.update(rejected=alternative, preference_reason=reason)
        yield row


def shuffled(items, rng):
    items = list(items)
    rng.shuffle(items)
    return items


def passage_family(split, family, rng):
    # Straight service runs through parallel transverse plates. Strict crossing excludes end contacts.
    symbols = shuffled([f"S{i}" for i in range(9)], rng)
    positions = sorted(rng.sample(range(3, 95), 2))
    hosts = [{"role": name, "ref": symbols[i + 4]} for i, name in enumerate(("divider", "frame"))]
    routes = []
    for i, role in enumerate(("ballast", "service_water")):
        fore = rng.choice([100, 100, 100, positions[0], positions[-1]])
        route = {"ref": symbols[2*i], "od": symbols[2*i + 1], "role": role,
                 "crosses": [h["ref"] for h, x in zip(hosts, positions) if 0 < x < fore]}
        routes.append(route)
    allowance = symbols[6] if rng.random() > 0.12 else None
    view_routes, view_hosts = shuffled(routes, rng), shuffled(hosts, rng)
    # Some bulkheads have only one visible host. Do not require a fictitious second host.
    if rng.random() < 0.25:
        view_hosts = view_hosts[:1]
        visible = {h["ref"] for h in view_hosts}
        view_routes = [{**r, "crosses": [h for h in r["crosses"] if h in visible]} for r in view_routes]
    for route in view_routes:
        other = next(r for r in view_routes if r["ref"] != route["ref"])
        for host in view_hosts:
            rr, hr, od = route["ref"], host["ref"], route["od"]
            inspect = ["OP.inspect_route", rr, hr]
            locate = ["OP.locate_crossing", rr, hr]
            relation = ["OP.derive_bore", "REL.sum", od, allowance]
            cut = ["OP.cut_passage", hr, rr]
            if hr not in route["crosses"]:
                steps = [inspect]
            elif allowance is None:
                steps = [locate, ["OP.needs_binding", "ROLE.clearance"]]
            else:
                steps = [locate, relation, cut, ["OP.FINISH"]]

            def context_at(index, prior):
                return penetration_context(routes=view_routes, hosts=view_hosts,
                                           requested_route=route["role"], requested_host=host["role"],
                                           allowance=allowance, history=prior)

            def rejected_at(index, target):
                op = target[0]
                if op == "OP.inspect_route":
                    return cut, "The requested run does not cross the selected plate."
                if op == "OP.needs_binding":
                    return cut, "The diametral allowance has not been specified."
                if op == "OP.locate_crossing":
                    return [op, other["ref"], hr], "The unselected service would drive the hole."
                if op == "OP.derive_bore":
                    return [op, "REL.sum", other["od"], allowance], "Wrong parent dimension on resize."
                if op == "OP.cut_passage":
                    return [op, hr, other["ref"]], "Bore centre belongs to the other run."
                return cut, "The penetration already exists."

            yield from script_rows(split, family, "penetration", context_at, steps, rejected_at,
                                   task_role=route["role"], host_role=host["role"])


def mounting_family(split, family, rng):
    refs = shuffled([f"S{i}" for i in range(9)], rng)
    mount, shoe, datum, rail_axis, rail_normal, key_axis, supply_axis = refs[:7]
    assembly = shuffled([["COMP.mount", mount], ["COMP.shoe", shoe], ["DATUM.seat", datum],
                         ["DATUM.travel", rail_axis], ["DATUM.normal", rail_normal],
                         ["DATUM.key", key_axis], ["DATUM.neighbour_axis", supply_axis]], rng)
    # Measured radial clearance is conditional on the two components. Do not infer a fit from names.
    bore = rng.choice([8, 10, 12, 16])  # nominal mm in the procedural drawing
    pin = bore + rng.choice([-0.12, -0.05, -0.02, 0.06])
    blocked = pin >= bore
    for mode in ("fixed", "slide"):
        state = [x for row in assembly for x in row] + [
            "FIT.interference" if blocked else "FIT.clearance", "INTERFACE.keyed_linear_guide"]
        task = ["mount_carriage", "MOTION." + mode, "AXIS.travel"]
        seated = ["OP.mate_plane", shoe, datum, rail_normal]
        aligned = ["OP.align_guide", shoe, mount, rail_axis]
        locked = ["OP.lock_travel", shoe, rail_axis]
        checked = ["OP.check_travel", shoe, rail_axis]
        last = checked if mode == "slide" else locked
        steps = [["OP.review_fit", shoe, mount]] if blocked else [seated, aligned, last, ["OP.FINISH"]]

        def context_at(index, prior):
            # Planar mate leaves two translations and rotation about its normal; keyed guide removes two.
            status = ("FREE", "PLANAR", "AXIAL", "AXIAL" if mode == "slide" else "FIXED")[index]
            return observed(task, [*state, "DOF." + status], events(prior))

        def rejected_at(index, target):
            if blocked:
                return seated, "The observed mating diameters interfere."
            if index == 0:
                return ["OP.mate_plane", shoe, datum, supply_axis], "Normal refers to an adjacent interface."
            if index == 1:
                return ["OP.align_guide", shoe, mount, supply_axis], "Wrong travel direction datum."
            if index == 2:
                return (locked if mode == "slide" else ["OP.FINISH"]), "The requested free motion would be lost or left unconstrained."
            return (locked if mode == "slide" else ["OP.unlock_travel", shoe, rail_axis]), "Would change the required remaining motion."

        yield from script_rows(split, family, "assembly", context_at, steps, rejected_at, motion=mode)


def analysis_family(split, family, rng):
    support, contact, load_a, load_b, pair_a, pair_b, neighbour = shuffled([f"S{i}" for i in range(7)], rng)
    regions = shuffled([["REGION.support", support], ["REGION.seat", contact],
                        ["REGION.inlet", load_a], ["REGION.outlet", load_b],
                        ["REGION.partner", pair_a], ["REGION.fastener", pair_b],
                        ["REGION.adjacent", neighbour]], rng)
    state = [token for row in regions for token in row]
    # Preparation only. Contact models are explicitly specified in the design brief.
    paired = rng.random() > 0.15
    state += ["PAIR.contact" if paired else "PAIR.gap_unresolved", contact, pair_a]
    for role, load, other in [("inlet", load_a, load_b), ("outlet", load_b, load_a)]:
        for kind in ("bonded", "sliding"):
            task = ["prepare_analysis_regions", "LOAD." + role, "CONTACT." + kind]
            fixed = ["OP.name_support_region", support]
            select = ["OP.name_load_region", load]
            pairing = ["OP.bind_contact", "CONTACT." + kind, contact, pair_a]
            steps = [fixed, select, pairing, ["OP.FINISH"]] if paired else [
                fixed, select, ["OP.inspect_gap", contact, pair_a]]

            def context_at(index, prior):
                return observed(task, state, events(prior))

            def rejected_at(index, target):
                if index == 0:
                    return ["OP.name_support_region", neighbour], "Wrong support region."
                if index == 1:
                    return ["OP.name_load_region", other], "Wrong load application port."
                if not paired:
                    return pairing, "Unresolved gap prevents accepting this contact."
                if index == 2:
                    opposite = "sliding" if kind == "bonded" else "bonded"
                    return ["OP.bind_contact", "CONTACT." + opposite, contact, pair_a], "Contact law contradicts the task."
                return ["OP.solve_physics"], "Region preparation has no material, mesh or load magnitude."

            yield from script_rows(split, family, "cae_prep", context_at, steps, rejected_at,
                                   load_role=role, contact_law=kind)


def procedural_rows(families):
    for domain, generator in (("penetration", passage_family), ("assembly", mounting_family),
                              ("cae_prep", analysis_family)):
        for split, n in families.items():
            for i in range(n):
                family = f"synthetic:{domain}:{split}:{i}"
                # Seed quantifies one procedural assembly, all of its counterfactuals stay in one split.
                yield from generator(split, family, random.Random(family))


def build(root, out, train_families=440, val_families=48, test_families=64):
    zero = root / "data/zero-to-cad/cases.jsonl"
    frozen = root / ".cad/kernel-evidence-v1/prefixes.jsonl"
    fusion = root / "data/public/fusion_symbols.jsonl"
    family_counts = {"train": train_families, "val": val_families, "test": test_families}
    out.mkdir(parents=True, exist_ok=True)
    counts, lengths, families = Counter(), defaultdict(list), {}
    preferences = Counter()
    audit = 0
    with TemporaryDirectory(dir=out) as temp:
        tmp = Path(temp)
        with (tmp / "workflow_rows.jsonl").open("w", encoding="utf8", newline="\n") as dest:
            for rows in (public_rows(zero, frozen), fusion_rows(fusion), procedural_rows(family_counts)):
                for row in rows:
                    split, domain, family = row["split"], row["domain"], row["family"]
                    if families.setdefault(family, split) != split:
                        raise ValueError(f"Family spans dataset splits: {family}")
                    if any(not isinstance(t, str) for t in row["context"] + row["target"]):
                        raise TypeError(f"Non-token in row {family}")
                    key = f"{split}/{domain}"
                    counts[key] += 1
                    lengths[key].append(len(row["context"]))
                    audit += row.get("audit_public", False)
                    if row.get("rejected"):
                        preferences[key] += 1
                    dest.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        if audit != 359:
            raise ValueError(f"Unexpected frozen public audit size {audit}.")
        summary = {}
        for key, values in lengths.items():
            values.sort()
            summary[key] = {"median": values[len(values)//2], "max": values[-1],
                            "over_1024": sum(v > 1024 for v in values), "over_2048": sum(v > 2048 for v in values)}
        report = {
            "schema": "workflow-cad/1", "rows": dict(counts), "family_counts_by_split": dict(Counter(families.values())),
            "procedural_families_per_domain": family_counts, "context_lengths": summary,
            "audit_public_rows": audit, "preferences": dict(preferences),
            "sha256": digest(tmp / "workflow_rows.jsonl"),
            "sources": {"Zero-To-CAD-1m": {"revision": "09dbd1805a5e73a2757f380b93042b8089cd4f3f", "file_sha256": digest(zero),
                                           "frozen_prefix_sha256": digest(frozen), "origin": "https://huggingface.co/datasets/ADSKAILab/Zero-To-CAD-1m"},
                        "Fusion360Gallery": {"release": "r1.0.1", "file_sha256": digest(fusion),
                                             "origin": "https://github.com/AutodeskAILab/Fusion360GalleryDataset"}},
            "scope": {"public": "Real source program prefixes and author op tags. Task intent unknown. Unmeasured states are explicit.",
                      "fusion": "Author feature history, symbolized sketch constraints and author extrusion continuation. Project-disjoint local cleaning split.",
                      "penetration": "Procedural finite straight spans and transverse planes. Strict interior crossing, current host and route selection, diametral clearance. Training observations are analytic, not measured B-rep.",
                      "assembly": "Procedural keyed linear guide with paired fixed/sliding intents, analytic diametral fit and idealized remaining freedoms; no native solver results.",
                      "cae_prep": "Procedural semantic region/contact assignment tasks. No physical solution or CAE accuracy labels.",
                      "preferences": "AI-authored deterministic comparisons against violated engineering conditions. No independent human labels.",
                      "holdout": "Public source part/project and procedural scene families isolated. Synthetic splits share the same workflow generators; they are not independent industrial projects."}
        }
        (tmp / "corpus.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        (tmp / "workflow_rows.jsonl").replace(out / "workflow_rows.jsonl")
        (tmp / "corpus.json").replace(out / "corpus.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    args = parser.parse_args()
    result = build(args.root, args.out)
    print(json.dumps({"rows": result["rows"], "audit_public": result["audit_public_rows"],
                      "digest": result["sha256"]}))
