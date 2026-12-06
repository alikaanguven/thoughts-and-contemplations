#!/usr/bin/env python3
"""Rebuild the original four posters, or the revised Horizon with --horizon."""

from argparse import ArgumentParser
from dataclasses import dataclass
from math import erf, pi, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties, findSystemFonts
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
W, H, DPI = 1080, 1350, 100
LOWER, UPPER = -4.0, 4.0
CUTOFF = 0.0
CV_SD = 1.1
HORIZON_CV_SD = 1.0
ABILITY_SHOWN = (-1, 2)
FONT_PATHS = {}

matplotlib.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
})


@dataclass(frozen=True)
class Candidate:
    cv: float
    prior_mean: float | None = None
    prior_sd: float | None = None

    def prior(self, ability):
        if self.prior_mean is None:
            return np.full_like(ability, 1 / (UPPER - LOWER))
        return truncated_normal(ability, self.prior_mean, self.prior_sd)

    def posterior_parameters(self, cv_sd):
        if self.prior_mean is None:
            return self.cv, cv_sd
        precision = 1 / self.prior_sd**2 + 1 / cv_sd**2
        mean = (self.prior_mean / self.prior_sd**2 + self.cv / cv_sd**2) / precision
        return mean, 1 / sqrt(precision)

    def below_cutoff(self, cv_sd):
        mean, sd = self.posterior_parameters(cv_sd)
        return normal_mass(LOWER, CUTOFF, mean, sd) / normal_mass(LOWER, UPPER, mean, sd)


A, B = Candidate(0.8, 1.7, 0.85), Candidate(1.3)
HORIZON_CANDIDATES = Candidate(0.7, 0.7, 0.2), Candidate(1.5)


def normal_pdf(x, mean, sd):
    return np.exp(-0.5 * ((x - mean) / sd)**2) / (sd * sqrt(2 * pi))


def normal_mass(low, high, mean, sd):
    return 0.5 * (erf((high - mean) / (sd * sqrt(2))) - erf((low - mean) / (sd * sqrt(2))))


def truncated_normal(x, mean, sd):
    return normal_pdf(x, mean, sd) / normal_mass(LOWER, UPPER, mean, sd)


def verify_model(candidates, cv_sd):
    ability = np.linspace(LOWER, UPPER, 30001)
    for candidate in candidates:
        prior = candidate.prior(ability)
        joint = prior * normal_pdf(candidate.cv, ability, cv_sd)
        posterior = truncated_normal(ability, *candidate.posterior_parameters(cv_sd))
        np.testing.assert_allclose(np.trapezoid(prior, ability), 1.0, atol=1e-8)
        np.testing.assert_allclose(posterior, joint / np.trapezoid(joint, ability), atol=1e-8)
        below = ability <= CUTOFF
        np.testing.assert_allclose(
            np.trapezoid(posterior[below], ability[below]),
            candidate.below_cutoff(cv_sd),
            atol=1e-8,
        )
    a, b = candidates
    assert a.cv < b.cv and a.below_cutoff(cv_sd) < b.below_cutoff(cv_sd)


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


INDIGO = Palette("#FCFCFF", "#D1DAF8", "#3B4D91", "#7483BC",
                 "#72EBF4", "#FFC995", "#CBD7FF", "#A9BBED")
BLACK = Palette("#F6F7F9", "#C0C6D0", "#30363F", "#666E7D",
                "#8DE8FF", "#FFD2A0", "#C2CAD6", "#9FA9BC")
STARLIGHT = Palette("#192138", "#49556A", "#DBDEE7", "#7C879B",
                    "#145DBF", "#9C431C", "#445D81", "#68788F")
HORIZON = Palette("#FCF9FF", "#DCD9E7", "#484057", "#8B819E",
                  "#BDB4FF", "#FFC8A8", "#E1D9F0", "#AFA7C6")


DASH = (0, (5, 3.2))
THEORY = r"$p(a\mid s)=\dfrac{p(s\mid a)\,p(a)}{p(s)}$"
NOTE = "Illustrative model with fictional candidates and arbitrary score units."
TAKEAWAY = "Share your work, make your role clear and build research relationships."


class Poster:
    def __init__(self, palette, background, *, candidates=(A, B), cv_sd=CV_SD,
                 ability_step=.3, ability_max=.64, cv_abilities=None):
        self.p = palette
        self.candidates = candidates
        self.cv_sd = cv_sd
        self.ability_step = ability_step
        self.ability_max = ability_max
        self.cv_abilities = cv_abilities
        self.fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=background)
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

    def legend(self, x, y, step=285):
        self.legend_item(x, y, "A · Familiar candidate", self.p.a, "-")
        self.legend_item(x + step, y, "B · Unfamiliar candidate", self.p.b, DASH)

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
            ticks = [0, self.ability_step, 2 * self.ability_step]
            chart.set_ylim(0, self.ability_max)
            chart.set_yticks(ticks, labels=[f"{tick:g}" for tick in ticks])
            self.ability_curves(chart, kind)
        for label in chart.get_xticklabels() + chart.get_yticklabels():
            label.set_fontproperties(font(18))

    def cv_curves(self, chart):
        score = np.linspace(-4.55, 4.55, 1001)
        colours = self.p.condition1, self.p.condition2
        label_height = max(.39, normal_pdf(0, 0, self.cv_sd) + .02)
        abilities = self.cv_abilities or ABILITY_SHOWN
        densities = [normal_pdf(score, ability, self.cv_sd) for ability in abilities]
        if self.cv_abilities:
            overlap = np.minimum(*densities)
            chart.fill_between(score, overlap, color=self.p.condition2, alpha=.17, linewidth=0)
        for index, (ability, density, colour) in enumerate(zip(abilities, densities, colours)):
            chart.plot(score, density, color=colour, lw=2.2)
            if self.cv_abilities:
                offset, alignment = ((-.10, "right"), (.10, "left"))[index]
                label = f"ability {ability:g}"
            else:
                offset, alignment = 0, "center"
                label = f"Ability {ability:+d}".replace("-", "−")
            chart.text(ability + offset, label_height, label, color=colour, ha=alignment,
                       va="bottom", fontproperties=font(17, "medium"))
        for candidate, colour in zip(self.candidates, (self.p.a, self.p.b)):
            chart.vlines(candidate.cv, 0, .30, color=colour, lw=1.6,
                         linestyles=(0, (3, 3)), zorder=4)
            chart.scatter([candidate.cv], [0], color=colour, s=22, zorder=5, clip_on=False)

    def ability_curves(self, chart, kind):
        ability = np.linspace(LOWER, UPPER, 1001)
        if kind == "posterior":
            chart.axvline(CUTOFF, color=self.p.edge, lw=1.15, ls=(0, (2, 3)), zorder=3)
            chart.text(CUTOFF - .14, 2 * self.ability_step, "Cutoff", color=self.p.muted, ha="right",
                       va="top", fontproperties=font(17, "medium"))
        for candidate, colour, style in zip(self.candidates, (self.p.a, self.p.b), ("-", DASH)):
            if kind == "prior":
                density = candidate.prior(ability)
            else:
                density = truncated_normal(ability, *candidate.posterior_parameters(self.cv_sd))
                chart.fill_between(ability, density, where=ability <= CUTOFF,
                                   color=colour, alpha=.19, linewidth=0, zorder=2)
            chart.plot(
                np.r_[-4.55, LOWER, ability, UPPER, 4.55],
                np.r_[0, 0, density, 0, 0],
                color=colour, lw=2.5, ls=style, solid_capstyle="round", zorder=4,
            )

    def scores(self, x, y, spacing=116, size=23, label_prefix=""):
        a, b = self.candidates
        self.text(x, y, f"{label_prefix}A  {a.cv:.1f}", size, self.p.a, "semibold")
        self.text(x + spacing, y, f"{label_prefix}B  {b.cv:.1f}", size, self.p.b, "semibold")

    def risks(self, x, y, spacing, size):
        for offset, candidate, letter, colour in zip(
            (0, spacing), self.candidates, ("A", "B"), (self.p.a, self.p.b),
        ):
            risk = candidate.below_cutoff(self.cv_sd)
            self.text(x + offset, y, f"{risk:.1%}", size, colour, "bold")
            self.text(x + offset, y + size + 8, f"Candidate {letter}", 20, self.p.muted)


def indigo_poster():
    p = Poster(INDIGO, "#121745")
    p.gradient("#10153C", [
        ("#3B47A0", 10, 0, 820, 540, .76),
        ("#3252A6", 1070, 450, 470, 710, .58),
        ("#392C77", 1070, 1320, 460, 420, .68),
    ])
    p.text(61, 54, "A BAYESIAN VIEW OF POSTDOC HIRING", 22, "#C2D3FF", "semibold")
    p.text(57, 91, "Why networking", 87, weight="bold")
    p.text(57, 180, "matters in academia", 87, weight="bold")
    p.text(63, 284, "What a hiring committee knows before it reads the CV can shape its decision.",
           27, INDIGO.muted)
    p.legend(65, 332)

    for y, title, kind in (
        (381, "Prior beliefs", "prior"),
        (586, "CV score model", "cv"),
        (791, "Posterior beliefs", "posterior"),
    ):
        p.card(58, y, 964, 191, "#202B67", "#435698")
        p.text(82, y + 23, title, 36, weight="semibold")
        p.chart(kind, 505, y + 28, 477, 103)
    p.text(84, 450, "The committee has seen A’s work.\nB has a flat prior over [−4, 4].", 24, INDIGO.muted)
    p.text(84, 654, "Possible CV scores at fixed\nability, with SD 1.1.", 24, INDIGO.muted)
    p.scores(84, 722)
    p.text(84, 859, "Update each prior using\nthe observed CV score.", 24, INDIGO.muted)
    p.text(84, 922, THEORY, 24)

    p.card(58, 1007, 964, 195, "#1B2152", "#495799")
    p.text(85, 1030, "Chance of falling below the ability cutoff", 23, INDIGO.muted, "medium")
    p.risks(83, 1061, 191, 61)
    p.line(492, 1056, 492, 1170, "#5564AA", .8)
    p.text(525, 1057, "A has a lower CV score and a\nlower estimated chance of\nfalling short.", 29, weight="semibold")
    p.text(61, 1225, TAKEAWAY, 27, weight="medium")
    p.text(62, 1273, NOTE, 20, INDIGO.muted)
    return p


def keynote_poster():
    p = Poster(BLACK, "#0B0D12")
    p.gradient("#090A0D", [("#252935", 540, 40, 630, 400, .76)])
    p.text(540, 52, "A BAYESIAN VIEW OF POSTDOC HIRING", 21, BLACK.muted, "semibold", "center")
    p.text(540, 91, "Why networking", 90, weight="bold", align="center")
    p.text(540, 177, "matters in academia", 90, weight="bold", align="center")
    p.text(540, 284, "A committee can read two similar CVs with different starting beliefs.",
           27, BLACK.muted, align="center")
    p.legend(274, 332)
    p.line(70, 375, 1010, 375, "#424851", .8)

    for y, title, kind, caption in (
        (396, "Prior beliefs", "prior", "The committee has seen A’s work. B has a flat prior over [−4, 4]."),
        (602, "CV score model", "cv", "Possible scores at fixed ability, with SD 1.1."),
        (808, "Posterior beliefs", "posterior", "Update each prior with the observed CV score."),
    ):
        p.text(70, y, title, 34, weight="semibold")
        p.text(1009, y + 7, caption, 22, BLACK.muted, align="right")
        p.chart(kind, 131, y + 49, 858, 88)
        p.line(70, y + 188, 1010, y + 188, "#424851", .8)
    p.scores(402, 609, spacing=84, size=22)
    p.text(442, 804, THEORY, 22, BLACK.muted, align="center")

    p.text(70, 1024, "Chance of falling below\nthe ability cutoff", 32, weight="semibold")
    p.risks(581, 1009, 237, 72)
    p.text(70, 1113, "A has the lower CV score\nand the lower estimated risk.", 24, BLACK.muted)
    p.line(70, 1181, 1010, 1181, "#424851", .8)
    p.text(70, 1214, TAKEAWAY, 27, weight="medium")
    p.text(70, 1266, NOTE, 20, BLACK.muted)
    return p


def starlight_poster():
    p = Poster(STARLIGHT, "#F7F5F0")
    p.gradient("#F8F7F3", [
        ("#EADBC7", 1075, 0, 790, 385, .78),
        ("#E0E6F3", 1060, 1230, 590, 445, .49),
    ])
    p.text(63, 56, "A BAYESIAN VIEW OF POSTDOC HIRING", 22, STARLIGHT.muted, "semibold")
    p.text(58, 93, "Why networking", 89, weight="bold")
    p.text(58, 183, "matters in academia", 89, weight="bold")
    p.text(63, 286, "Familiarity can change how a hiring committee interprets a CV.", 28, STARLIGHT.muted)
    p.line(62, 347, 1019, 347, "#B8BDC9", .9)
    p.line(412, 379, 412, 1095, "#CBCFD9", .8)

    p.legend_item(63, 384, "A · Familiar candidate", STARLIGHT.a, "-")
    p.legend_item(63, 423, "B · Unfamiliar candidate", STARLIGHT.b, DASH)
    p.text(63, 491, "The committee has\nseen A’s work. B starts\nwith a flat prior.", 30, weight="semibold")
    p.text(63, 625, "A has a lower CV score\nand a lower estimated\nchance of falling short.", 26, STARLIGHT.muted)
    p.text(63, 745, "Chance of falling below\nthe ability cutoff", 24, STARLIGHT.muted, "medium")
    p.risks(62, 816, 164, 54)
    p.text(64, 977, "Bayes’ theorem", 23, STARLIGHT.muted, "medium")
    p.text(63, 1016, THEORY, 27)

    for y, title, kind, caption in (
        (377, "Prior beliefs", "prior", "Ability before the CV. B’s prior is flat over [−4, 4]."),
        (620, "CV score model", "cv", "Possible scores at fixed ability, with SD 1.1."),
        (863, "Posterior beliefs", "posterior", "Ability after updating with each observed CV score."),
    ):
        p.text(452, y, title, 34, weight="semibold")
        p.text(454, y + 47, caption, 22, STARLIGHT.muted)
        p.chart(kind, 515, y + 89, 486, 102)
    p.scores(827, 625, spacing=93, size=22)

    p.card(61, 1146, 958, 112, "#EEEAE1", "#DAD4C7", radius=18)
    p.text(83, 1167, "During your PhD", 23, STARLIGHT.muted, "medium")
    p.text(83, 1206, TAKEAWAY, 27, weight="semibold")
    p.text(63, 1282, NOTE, 20, STARLIGHT.muted)
    return p


def horizon_poster(revised=False):
    if revised:
        p = Poster(HORIZON, "#161322", candidates=HORIZON_CANDIDATES,
                   cv_sd=HORIZON_CV_SD, ability_step=1.0, ability_max=2.2,
                   cv_abilities=tuple(candidate.cv for candidate in HORIZON_CANDIDATES))
    else:
        p = Poster(HORIZON, "#161322")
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
    if revised:
        p.legend_item(350, 329, "Candidate A", HORIZON.a, "-")
        p.legend_item(551, 329, "Candidate B", HORIZON.b, DASH)
        a_prior = p.candidates[0]
        prior_caption = (f"A’s prior has mean {a_prior.prior_mean:g} and SD {a_prior.prior_sd:g}.\n"
                         "B’s prior is flat over [−4, 4].")
        cv_caption = "Both curves have SD 1 and overlap."
    else:
        p.legend(274, 329)
        prior_caption = "The committee has seen A’s work.\nB’s prior is flat over [−4, 4]."
        cv_caption = "Possible scores at fixed ability,\nwith SD 1.1."

    left, right, y = 55, 548, 376
    for x, title, kind, caption in (
        (left, "Prior beliefs", "prior", prior_caption),
        (right, "CV score model", "cv", cv_caption),
    ):
        p.card(x, y, 477, 304, "#292337", "#574963")
        p.text(x + 23, y + 20, title, 35, weight="semibold")
        p.text(x + 25, y + 67, caption, 23, HORIZON.muted)
        p.chart(kind, x + 67, y + 144, 382, 99)
    if revised:
        p.scores(right + 25, y + 101, spacing=222, size=21, label_prefix="Candidate ")
    else:
        p.scores(right + 290, y + 101, spacing=75, size=20)

    p.card(55, 696, 970, 414, "#252133", "#554960")
    p.text(79, 718, "Posterior beliefs", 37, weight="semibold")
    posterior_caption = ("A’s narrow prior dominates its posterior." if revised else
                         "Update each prior using the observed CV score.")
    p.text(80, 771, posterior_caption, 24, HORIZON.muted)
    p.chart("posterior", 126, 828, 506, 169)
    p.line(676, 805, 676, 1075, "#62566F", .8)
    p.text(705, 812, "Chance of falling below\nthe ability cutoff", 24, HORIZON.muted, "medium")
    if revised:
        a, b = p.candidates
        risk_a = np.format_float_positional(
            100 * a.below_cutoff(p.cv_sd), precision=3, unique=False, fractional=False, trim="-",
        )
        p.text(705, 882, "Candidate A", 21, HORIZON.muted, "medium")
        p.text(702, 912, f"{risk_a}%", 44, HORIZON.a, "bold")
        p.text(705, 979, "Candidate B", 21, HORIZON.muted, "medium")
        p.text(702, 1009, f"{b.below_cutoff(p.cv_sd):.2%}", 44, HORIZON.b, "bold")
    else:
        p.risks(705, 890, 151, 51)
        p.text(705, 1000, "A has the lower CV score\nand the lower estimated risk.", 22, HORIZON.muted)
    p.text(84, 1054, THEORY, 23, HORIZON.muted)

    p.text(57, 1153, "During your PhD", 23, HORIZON.muted, "medium")
    p.text(57, 1192, TAKEAWAY, 28, weight="semibold")
    p.text(58, 1273, NOTE, 20, HORIZON.muted)
    return p


DESIGNS = (
    ("01-indigo", "Indigo", indigo_poster),
    ("02-keynote-black", "Keynote Black", keynote_poster),
    ("03-starlight", "Starlight", starlight_poster),
    ("04-horizon", "Horizon", horizon_poster),
)


def create_preview():
    margin, label_height, thumb_w, thumb_h = 26, 42, 405, 506
    width = 3 * margin + 2 * thumb_w
    height = 3 * margin + 2 * (thumb_h + label_height)
    sheet = Image.new("RGB", (width, height), "#EDF0F6")
    draw = ImageDraw.Draw(sheet)
    label_font = ImageFont.truetype(font(24, "semibold").get_file() or
                                   matplotlib.font_manager.findfont(font(24, "semibold")), 23)
    for index, (filename, name, _) in enumerate(DESIGNS):
        x = margin + index % 2 * (thumb_w + margin)
        y = margin + index // 2 * (thumb_h + label_height + margin)
        with Image.open(ROOT / f"{filename}.png") as file:
            sheet.paste(file.convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS), (x, y))
        draw.text((x, y + thumb_h + 18), name, fill="#192138", font=label_font)
    sheet.save(ROOT / "poster-preview.png")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", action="store_true", help="Export the revised Horizon poster.")
    revised = parser.parse_args().horizon
    if revised:
        verify_model(HORIZON_CANDIDATES, HORIZON_CV_SD)
    else:
        verify_model((A, B), CV_SD)
    metadata = {
        "Title": "Why networking matters in academia",
        "Subject": ("A Bayesian model of postdoc hiring" if revised else
                    "Four poster designs illustrating a Bayesian model of postdoc hiring"),
        "CreationDate": None,
        "ModDate": None,
    }
    with TemporaryDirectory(prefix="poster-fonts-") as directory:
        prepare_fonts(Path(directory))
        if revised:
            poster = horizon_poster(revised=True)
            poster.fig.savefig(ROOT / "horizon.png", dpi=DPI)
            poster.fig.savefig(ROOT / "horizon.pdf", dpi=2 * DPI, metadata=metadata)
            plt.close(poster.fig)
            return
        with PdfPages(ROOT / "academic-networking-posters.pdf", metadata=metadata) as pdf:
            for filename, _, make_poster in DESIGNS:
                poster = make_poster()
                poster.fig.savefig(ROOT / f"{filename}.png", dpi=DPI)
                pdf.savefig(poster.fig, dpi=2 * DPI)
                plt.close(poster.fig)
        create_preview()


if __name__ == "__main__":
    main()
