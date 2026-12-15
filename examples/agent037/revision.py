"""Second office study. Authoring inputs are RGB and RGB-derived SfM only."""

from . import envelope, galley, lab, lounge, program


def layout(w, out):
    envelope.decorate(w)


def author(w, root, out):
    report = program.author(
        w, root, out, decorators=[layout, galley.decorate, lounge.decorate, lab.decorate, envelope.equipment]
    )
    report["observations"]["walls"] = [5, 15, 20, 345, 350, 365, 380, 385]
    report["observations"]["room_details"] = {
        "living": [
            145,
            155,
            160,
            165,
            170,
            182,
            185,
            200,
            225,
            230,
            235,
            240,
            245,
            250,
            255,
            265,
            270,
            275,
            280,
            285,
            300,
            310,
            312,
            315,
            320,
            325,
            330,
            335,
        ],
        "lab": [380, 390, 395, 400, 410, 420, 425, 430, 455, 490],
        "kitchen": [10, 15, 35, 40, 45, 50, 135, 365, 520, 525, 550],
    }
    report["priors"]["furniture"] = (
        "Rigid faceted proxies including clothes, inferred upholstery, clutter and wire runs. "
        "Thin parts are visual only. Assumed marker rolling resistance. No material measurement."
    )
    report["priors"]["layout"] = "Partition, returns, blinds, glazed doors and lighting inferred from RGB."
    return report
