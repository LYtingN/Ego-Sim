"""Bounded, view-independent RGB material correction on the assembled scene."""

from ego_sim.worlds.palette import calibrate

from . import revision


def author(w, root, out):
    report = revision.author(w, root, out)
    report["observations"]["appearance_fitted"] = calibrate(w, root / "fit", out)
    report["priors"]["diffuse"] = "Bounded robust per-geometry RGB residuals. Not measured reflectance."
    return report
