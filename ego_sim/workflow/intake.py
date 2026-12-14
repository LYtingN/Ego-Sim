"""Hash-only intake for declared captures. Never sample or probe held-out media."""

import math

from ego_sim.io import sha256, validate_video_splits


def positive(value):
    """Check for a finite positive measurement."""
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def declaration(cfg):
    """Read the capture declaration from the camera audit request."""
    return cfg.get("camera_audit", {}).get("capture_declaration") or {}


def evidence(record, base, sources):
    """Verify a nonempty source file against its declared digest."""
    if not isinstance(record, dict) or not isinstance(record.get("source"), str):
        return None
    try:
        path = (base / record["source"]).resolve()
        if not path.is_file() or not path.stat().st_size:
            return None
        if path not in sources:
            sources[path] = sha256(path)
        if sources[path] == record.get("sha256"):
            return sources[path]
    except (OSError, ValueError, RuntimeError):
        return None


def dimensions(decl, base, sources):
    """Check measurement evidence and determine eligibility for a metric claim."""
    checks = {}
    tags, sizes = [], []
    tables = decl.get("supports", [])
    for i, row in enumerate(tables):
        tag = row.get("tag", {})
        key = f"supports[{i}]"
        valid = positive(tag.get("black_edge_mm")) and bool(evidence(tag, base, sources))
        tags.append(valid)
        checks[key + ".tag"] = valid and tag.get("flat") is True and type(tag.get("id")) is int and tag["id"] >= 0
    checks["two_tagged_supports"] = (
        len(tables) >= 2
        and all(checks.values())
        and len({str(t.get("tag", {}).get("id")) for t in tables}) == len(tables)
    )
    rows = [(f"supports[{i}]", t, ("length_mm", "width_mm", "height_mm")) for i, t in enumerate(tables)]
    rows.append(("object", decl.get("object", {}), ("height_mm", "diameter_mm", "mass_g")))
    for key, row, fields in rows:
        proof = bool(evidence(row, base, sources))
        for field in fields:
            valid = positive(row.get(field)) and proof
            checks[key + "." + field] = valid
            if field != "mass_g":
                sizes.append(valid)
    return checks, any(tags) and any(sizes)


def bind_scale(cfg, base):
    """Expand evidence paths on new requests and include them in the frozen inputs."""
    claim = cfg.get("limits", {}).get("metric_scale_measured", False)
    if type(claim) is not bool:
        raise ValueError("metric_scale_measured must be boolean")
    decl = declaration(cfg)
    if decl.get("sealed_validation") and any(v.get("split") == "validation" for v in cfg.get("videos", [])):
        raise ValueError("Sealed validation media may only enter hash-only intake")
    if not claim:
        return set()
    sources = {}
    _, eligible = dimensions(decl, base, sources)
    if not eligible:
        raise ValueError("metric_scale_measured requires evidenced tag edge and physical dimension")
    for row in [*decl.get("supports", []), decl.get("object", {})]:
        for item in [row, row.get("tag", {})]:
            if item.get("source"):
                item["source"] = str((base / item["source"]).resolve())
    return set(sources)


def check(cfg, base):
    """Report missing capture declarations and files without decoding media."""
    decl = declaration(cfg)
    sources = {}
    checks, eligible = dimensions(decl, base, sources)
    claim = cfg.get("limits", {}).get("metric_scale_measured", False)
    checks["scale_claim"] = type(claim) is bool and (not claim or eligible)
    checks["sealed_validation"] = decl.get("sealed_validation") is True
    checks["fixed_focal_length"] = decl.get("fixed_focal_length") is True
    checks["stabilization_recorded"] = decl.get("stabilization") in ("off", "unavoidable")
    checks["calibration"] = bool(evidence(decl.get("calibration"), base, sources))
    photos = {}
    for i, row in enumerate(decl.get("closeups", [])):
        digest = evidence(row, base, sources)
        width = row.get("object_width_px")
        valid = bool(digest) and digest not in photos and positive(width) and width >= 300
        checks[f"closeups[{i}]"] = valid
        if valid:
            photos[digest] = row.get("top") is True
    checks["twenty_closeups"] = len(photos) >= 20
    checks["top_view"] = any(photos.values())
    checks["full_orbit"] = decl.get("full_orbit") is True
    mode = decl.get("auxiliary")
    checks["auxiliary"] = mode in ("depth", "side")
    if mode == "side":
        for key in ("tripod", "transverse", "covers_supports_object_tags"):
            checks[key] = decl.get(key) is True
        checks["side_calibration"] = bool(evidence(decl.get("side_calibration"), base, sources))
    elif mode == "depth":
        for key in ("synchronized", "rgb_aligned", "sensor_depth"):
            checks[key] = decl.get(key) is True
        checks["depth_unit_m"] = positive(decl.get("depth_unit_m"))
    videos = cfg.get("videos", [])
    try:
        counts = validate_video_splits(videos)
        checks["independent_validation"] = counts["independent_validation"]
    except (ValueError, KeyError, TypeError):
        counts = {}
        checks["independent_validation"] = False
    checks["fit_count"] = counts.get("fit_sequences", 0) >= 12
    checks["validation_count"] = counts.get("validation_sequences", 0) >= 4
    ids, seen = set(), set()
    for i, row in enumerate(videos):
        key = f"videos[{i}]"
        name = row.get("id")
        checks[key + ".id"] = isinstance(name, str) and bool(name.strip()) and name not in ids
        if checks[key + ".id"]:
            ids.add(name)
        for channel, record in [
            ("rgb", dict(source=row.get("path"), sha256=row.get("sha256"))),
            ("auxiliary", row.get("auxiliary")),
        ]:
            digest = evidence(record, base, sources)
            checks[key + "." + channel] = bool(digest) and digest not in seen
            seen.add(digest)
        for field in ("pause_before", "pause_after_release", "visible_carry"):
            checks[key + "." + field] = row.get(field) is True
        if mode == "side":
            checks[key + ".clap"] = row.get("clap") is True
    missing = [k for k, ok in checks.items() if not ok]
    return dict(
        complete=not missing,
        checks=checks,
        missing=missing,
        sequences=counts,
        metric_scale_measured=claim is True and eligible,
        scale_evidence_sufficient=eligible,
        decoded_frames=0,
        hashes_checked=len(sources),
        distinct_closeups=len(photos),
        scope="Hash verification and declared measurements only. No geometric or motion validation.",
    )
