#!/usr/bin/env python3
"""Generate the academic networking poster as horizon.png."""

from dataclasses import dataclass
from math import erfc, pi, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from matplotlib.font_manager import FontProperties, findSystemFonts
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parent
W, H, DPI = 1080, 1350, 100
# Ability is latent and has the same bounded support for both candidates.
LOWER, UPPER = -4.0, 4.0
CUTOFF = 0.0
# Given ability a, the CV score s is normal with mean a and shared SD 1.
# Varying s at fixed a gives the sampling density shown in the CV panel.
# Fixing the observed s and varying a gives the likelihood used in the update.
CV_SD = 1.0
FONT_PATHS = {}

matplotlib.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
})


@dataclass(frozen=True)
class Candidate:
    """One observed CV score and an optional Gaussian prior on ability."""

    cv: float
    prior_mean: float | None = None
    prior_sd: float | None = None

    def prior(self, ability):
        """Return the prior density, with zero density outside the ability range."""
        ability = np.asarray(ability)
        if self.prior_mean is None:
            return np.where((LOWER <= ability) & (ability <= UPPER), 1 / (UPPER - LOWER), 0.0)
        return truncated_normal(ability, self.prior_mean, self.prior_sd)

    def posterior_parameters(self, cv_sd):
        """Return the centre and scale of the normal kernel before truncation."""
        if self.prior_mean is None:
            # A uniform prior is constant on its support, so the posterior
            # there has the shape of the likelihood centred on the observed CV.
            return self.cv, cv_sd
        # Multiplying the two normal kernels adds their precisions, which
        # are inverse variances. The centre is the precision-weighted mean.
        precision = 1 / self.prior_sd**2 + 1 / cv_sd**2
        mean = (self.prior_mean / self.prior_sd**2 + self.cv / cv_sd**2) / precision
        return mean, 1 / sqrt(precision)

    def below_cutoff(self, cv_sd):
        """Integrate the posterior from the lower ability bound to the cutoff."""
        mean, sd = self.posterior_parameters(cv_sd)
        # Divide by the total normal mass on the support to account for truncation.
        upper = min(max(CUTOFF, LOWER), UPPER)
        return normal_mass(LOWER, upper, mean, sd) / normal_mass(LOWER, UPPER, mean, sd)


# A has a narrow truncated normal prior. B has a uniform prior on [LOWER, UPPER].
# Each posterior uses only that candidate's prior and observed CV score.
CANDIDATES = (
    Candidate(cv=0.7, prior_mean=0.7, prior_sd=0.2),
    Candidate(cv=1.5),
)


def normal_pdf(x, mean, sd):
    return np.exp(-0.5 * ((x - mean) / sd)**2) / (sd * sqrt(2 * pi))


def normal_mass(low, high, mean, sd):
    """Return normal probability mass between two bounds."""
    z_low = (low - mean) / (sd * sqrt(2))
    z_high = (high - mean) / (sd * sqrt(2))
    # Use survival probabilities in the right tail and CDF values otherwise.
    # This avoids subtracting two values close to one in either tail.
    if z_low >= 0:
        return (erfc(z_low) - erfc(z_high)) / 2
    return (erfc(-z_high) - erfc(-z_low)) / 2


def truncated_normal(x, mean, sd):
    """Restrict the normal density to the ability range and renormalise it."""
    x = np.asarray(x)
    density = normal_pdf(x, mean, sd) / normal_mass(LOWER, UPPER, mean, sd)
    return np.where((LOWER <= x) & (x <= UPPER), density, 0.0)


def verify_model(candidates, cv_sd):
    """Check the closed-form update against numerical Bayes normalisation."""
    ability = np.linspace(LOWER, UPPER, 30001)
    cutoff = min(max(CUTOFF, LOWER), UPPER)
    tail_ability = np.r_[ability[ability < cutoff], cutoff]
    for candidate in candidates:
        prior = candidate.prior(ability)
        # The prior times the likelihood is the joint density at the observed CV.
        # Integrating it over ability gives the denominator in Bayes' theorem.
        joint = prior * normal_pdf(candidate.cv, ability, cv_sd)
        parameters = candidate.posterior_parameters(cv_sd)
        posterior = truncated_normal(ability, *parameters)
        np.testing.assert_allclose(np.trapezoid(prior, ability), 1.0, atol=1e-8)
        np.testing.assert_allclose(posterior, joint / np.trapezoid(joint, ability), atol=1e-8)
        np.testing.assert_allclose(
            np.trapezoid(truncated_normal(tail_ability, *parameters), tail_ability),
            candidate.below_cutoff(cv_sd),
            atol=1e-8,
        )


def font(size, weight="regular"):
    if weight in FONT_PATHS:
        return FontProperties(fname=FONT_PATHS[weight], size=size * 72 / DPI)
    return FontProperties(
        family="DejaVu Sans",
        weight="bold" if weight in ("semibold", "bold", "heavy") else "normal",
        size=size * .86 * 72 / DPI,
    )


def prepare_fonts(directory):
    source = next(
        (path for path in sorted(findSystemFonts()) if Path(path).name == "SF-Pro.ttf"),
        None,
    )
    if source is None:
        return
    with TTFont(source, recalcTimestamp=False) as variable_font:
        names = variable_font["name"]
        for instance in variable_font["fvar"].instances:
            weight = names.getDebugName(instance.subfamilyNameID).lower()
            if weight not in {"regular", "medium", "semibold", "bold"}:
                continue
            static_font = instantiateVariableFont(
                variable_font, instance.coordinates, updateFontNames=True,
            )
            path = directory / f"{weight}.ttf"
            static_font.save(path)
            FONT_PATHS[weight] = path


@dataclass(frozen=True)
class Palette:
    ink: str
    muted: str
    grid: str
    edge: str
    a: str
    b: str
    condition1: str
    condition2: str


HORIZON = Palette("#FCF9FF", "#DCD9E7", "#484057", "#8B819E",
                  "#BDB4FF", "#FFC8A8", "#E1D9F0", "#AFA7C6")


DASH = (0, (5, 3.2))
THEORY = r"$p(a\mid s)=\dfrac{p(s\mid a)\,p(a)}{p(s)}$"
NOTE = "Illustrative model with fictional candidates and arbitrary score units."
TAKEAWAY = "Share your work and build research relationships."


class Poster:
    def __init__(self, candidates):
        self.p = HORIZON
        self.candidates = candidates
        self.fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor="#161322")
        self.page = self.fig.add_axes([0, 0, 1, 1])
        self.page.set(xlim=(0, W), ylim=(H, 0))
        self.page.axis("off")

    def text(self, x, y, value, size, colour=None, weight="regular", align="left"):
        self.page.text(
            x, y, value, fontproperties=font(size, weight), color=colour or self.p.ink,
            ha=align, va="top", zorder=5, linespacing=1.16,
        )

    def line(self, x1, y1, x2, y2, colour=None, width=1.0, style="-"):
        self.page.plot(
            [x1, x2], [y1, y2], color=colour or self.p.edge, lw=width,
            linestyle=style, solid_capstyle="round", zorder=4,
        )

    def card(self, x, y, width, height, face, edge, radius=23):
        self.page.add_patch(FancyBboxPatch(
            (x, y), width, height, boxstyle=f"round,pad=0,rounding_size={radius}",
            fc=face, ec=edge, lw=.9, zorder=2,
        ))

    def gradient(self, base, blooms):
        x, y = np.meshgrid(np.linspace(0, W, 450), np.linspace(0, H, 563))
        rgb = np.broadcast_to(mcolors.to_rgb(base), (*x.shape, 3)).copy()
        for colour, cx, cy, sx, sy, strength in blooms:
            share = strength * np.exp(-((x - cx) / sx)**2 - ((y - cy) / sy)**2)
            rgb += share[..., None] * (np.array(mcolors.to_rgb(colour)) - rgb)
        self.page.imshow(rgb, extent=(0, W, H, 0), aspect="auto",
                         interpolation="bilinear", zorder=0)

    def legend_item(self, x, y, value, colour, style):
        self.line(x, y + 13, x + 36, y + 13, colour, 2.5, style)
        self.text(x + 48, y, value, 23, self.p.muted, "medium")

    def chart(self, kind, x, y, width, height):
        chart = self.fig.add_axes([x / W, (H - y - height) / H, width / W, height / H])
        chart.patch.set_alpha(0)
        chart.set_axisbelow(True)
        chart.spines[["top", "right", "left"]].set_visible(False)
        chart.spines["bottom"].set_color(self.p.edge)
        chart.set_xlim(-4.55, 4.55)
        chart.set_xticks([-4, -2, 0, 2, 4])
        chart.tick_params(axis="both", colors=self.p.muted, length=0, pad=5)
        chart.set_xlabel(
            r"CV score, $s$" if kind == "cv" else r"Ability, $a$",
            fontproperties=font(21, "medium"), color=self.p.ink, labelpad=5,
        )
        chart.set_ylabel("Density", fontproperties=font(17), color=self.p.muted, labelpad=6)
        chart.yaxis.grid(color=self.p.grid, lw=.65)
        if kind == "cv":
            chart.set_ylim(0, .48)
            chart.set_yticks([0, .2, .4], labels=["0", "0.2", "0.4"])
            self.cv_curves(chart)
        else:
            chart.set_ylim(0, 2.2)
            chart.set_yticks([0, 1, 2], labels=["0", "1", "2"])
            self.ability_curves(chart, kind)
        for label in chart.get_xticklabels() + chart.get_yticklabels():
            label.set_fontproperties(font(18))

    def cv_curves(self, chart):
        score = np.linspace(-4.55, 4.55, 1001)
        label_height = normal_pdf(0, 0, CV_SD) + .02
        abilities = [candidate.cv for candidate in self.candidates]
        densities = [normal_pdf(score, ability, CV_SD) for ability in abilities]
        overlap = np.minimum(*densities)
        chart.fill_between(score, overlap, color=self.p.condition2, alpha=.17, linewidth=0)
        for ability, density, colour, offset, align in zip(
            abilities, densities, (self.p.condition1, self.p.condition2),
            (-.10, .10), ("right", "left"),
        ):
            chart.plot(score, density, color=colour, lw=2.2)
            chart.text(ability + offset, label_height, f"ability {ability:g}", color=colour, ha=align,
                       va="bottom", fontproperties=font(17, "medium"))
        for candidate, colour in zip(self.candidates, (self.p.a, self.p.b)):
            chart.vlines(candidate.cv, 0, .30, color=colour, lw=1.6,
                         linestyles=(0, (3, 3)), zorder=4)
            chart.scatter([candidate.cv], [0], color=colour, s=22, zorder=5, clip_on=False)

    def ability_curves(self, chart, kind):
        ability = np.linspace(LOWER, UPPER, 1001)
        if kind == "posterior":
            chart.axvline(CUTOFF, color=self.p.edge, lw=1.15, ls=(0, (2, 3)), zorder=3)
            chart.text(CUTOFF - .14, 2, "Cutoff", color=self.p.muted, ha="right",
                       va="top", fontproperties=font(17, "medium"))
        for candidate, colour, style in zip(self.candidates, (self.p.a, self.p.b), ("-", DASH)):
            if kind == "prior":
                density = candidate.prior(ability)
            else:
                density = truncated_normal(ability, *candidate.posterior_parameters(CV_SD))
                chart.fill_between(ability, density, where=ability <= CUTOFF,
                                   color=colour, alpha=.19, linewidth=0, zorder=2)
            chart.plot(
                np.r_[-4.55, LOWER, ability, UPPER, 4.55],
                np.r_[0, 0, density, 0, 0],
                color=colour, lw=2.5, ls=style, solid_capstyle="round", zorder=4,
            )


def horizon_poster():
    p = Poster(CANDIDATES)
    a, b = CANDIDATES
    p.gradient("#171422", [
        ("#4B4A98", 990, 50, 790, 490, .94),
        ("#874E69", 35, 285, 570, 146, .77),
        ("#A36A65", 190, 335, 610, 71, .59),
        ("#332847", 900, 930, 850, 710, .72),
    ])
    p.text(540, 56, "A BAYESIAN VIEW OF POSTDOC HIRING", 22, "#E4DCF9", "semibold", "center")
    p.text(540, 94, "Why networking", 88, weight="bold", align="center")
    p.text(540, 182, "matters in academia", 88, weight="bold", align="center")
    p.text(540, 281, "A committee brings prior beliefs to a CV.", 29, "#FFF1F2", align="center")
    p.legend_item(350, 329, "Candidate A", HORIZON.a, "-")
    p.legend_item(551, 329, "Candidate B", HORIZON.b, DASH)
    prior_caption = (f"A’s prior has mean {a.prior_mean:g} and SD {a.prior_sd:g}.\n"
                     "B’s prior is flat over [−4, 4].")
    cv_caption = "Both curves have SD 1 and overlap."

    left, right, y = 55, 548, 376
    for x, title, kind, caption in (
        (left, "Prior beliefs", "prior", prior_caption),
        (right, "CV score model", "cv", cv_caption),
    ):
        p.card(x, y, 477, 304, "#292337", "#574963")
        p.text(x + 23, y + 20, title, 35, weight="semibold")
        p.text(x + 25, y + 67, caption, 23, HORIZON.muted)
        p.chart(kind, x + 67, y + 144, 382, 99)
    p.text(right + 25, y + 101, f"Candidate A  {a.cv:.1f}", 21, HORIZON.a, "semibold")
    p.text(right + 247, y + 101, f"Candidate B  {b.cv:.1f}", 21, HORIZON.b, "semibold")

    p.card(55, 696, 970, 414, "#252133", "#554960")
    p.text(79, 718, "Posterior beliefs", 37, weight="semibold")
    p.text(80, 771, "A’s narrow prior dominates its posterior.", 24, HORIZON.muted)
    p.chart("posterior", 126, 828, 506, 169)
    p.line(676, 805, 676, 1075, "#62566F", .8)
    p.text(705, 812, "Chance of falling below\nthe ability cutoff", 24, HORIZON.muted, "medium")
    risk_a = np.format_float_positional(
        100 * a.below_cutoff(CV_SD), precision=3, unique=False, fractional=False, trim="-",
    )
    p.text(705, 882, "Candidate A", 21, HORIZON.muted, "medium")
    p.text(702, 912, f"{risk_a}%", 44, HORIZON.a, "bold")
    p.text(705, 979, "Candidate B", 21, HORIZON.muted, "medium")
    p.text(702, 1009, f"{b.below_cutoff(CV_SD):.2%}", 44, HORIZON.b, "bold")
    p.text(84, 1054, THEORY, 23, HORIZON.muted)

    p.text(57, 1153, "During your PhD", 23, HORIZON.muted, "medium")
    p.text(57, 1192, TAKEAWAY, 28, weight="semibold")
    p.text(58, 1273, NOTE, 20, HORIZON.muted)
    return p


def main():
    verify_model(CANDIDATES, CV_SD)
    with TemporaryDirectory(prefix="poster-fonts-") as directory:
        prepare_fonts(Path(directory))
        poster = horizon_poster()
        poster.fig.savefig(ROOT / "horizon.png", dpi=DPI)
        plt.close(poster.fig)


if __name__ == "__main__":
    main()
