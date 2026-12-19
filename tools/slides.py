"""Збирає презентацію з уже порахованих результатів у results/.

Запуск:  python tools/slides.py
Нічого не рахує заново, лише читає CSV і малює.
"""
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

RESULTS = pathlib.Path("results")
FIGS = RESULTS / "figures"
SLIDE_FIGS = FIGS / "slides"
SLIDE_FIGS.mkdir(parents=True, exist_ok=True)

ACCENT = "#1F5673"
INK = "#1A1A1A"
GREY = "#6B6B6B"
HAIR = "#D8D4CE"
PAPER = "#FDFCFA"
DARK = "#13202B"
WARM = "#A8502A"

HEAD_FONT, BODY_FONT = "Georgia", "Segoe UI"
W, H = 13.333, 7.5
M = 0.85                      # ліве поле, спільне для всіх слайдів

plt.rcParams.update({
    "figure.dpi": 220, "savefig.facecolor": PAPER, "figure.facecolor": PAPER,
    "axes.facecolor": PAPER, "font.size": 9, "font.family": "DejaVu Sans",
    "axes.edgecolor": GREY, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": GREY, "ytick.color": GREY, "axes.grid": False,
    "axes.spines.top": False, "axes.spines.right": False,
})


def rgb(h):
    return RGBColor.from_string(h.lstrip("#").upper())


# ----------------------------------------------------------------- фігури

def fig_plate():
    """Розкладка планшета: умова змінюється тільки вниз по рядках."""
    rows = ["B", "C", "D", "E", "F", "G", "H", "I", "J", "L", "M", "N", "O"]
    cond = {"B": ("DMSO", ""), "C": ("Piperine", "EC90"), "D": ("Piperine", "EC50"),
            "E": ("Piperine", "EC20"), "F": ("Cmpd 1", "EC90"), "G": ("Cmpd 1", "EC50"),
            "H": ("Cmpd 1", "EC20"), "I": ("Cmpd 2", "EC90"), "J": ("Cmpd 2", "EC50"),
            "O": ("Cmpd 2", "EC20"), "L": ("Cmpd 3", "EC90"), "M": ("Cmpd 3", "EC50"),
            "N": ("Cmpd 3", "EC20")}
    shade = {"DMSO": "#FFFFFF", "Piperine": "#DCE6EC", "Cmpd 1": "#C6D6E0",
             "Cmpd 2": "#AEC5D3", "Cmpd 3": "#95B3C6"}

    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    for y, r in enumerate(rows):
        c, d = cond[r]
        for x in range(4):
            ax.add_patch(Rectangle((x, -y), 0.92, 0.92, facecolor=shade[c],
                                   edgecolor=HAIR, lw=0.6))
        ax.text(-0.35, -y + 0.46, r, ha="right", va="center", fontsize=8, color=GREY)
        label = c if not d else f"{c}  {d}"
        ax.text(4.25, -y + 0.46, label, ha="left", va="center", fontsize=8.5,
                color=ACCENT if c == "DMSO" else INK,
                fontweight="bold" if c == "DMSO" else "normal")
    ax.add_patch(Rectangle((-0.06, 0.06 - 0.12), 4.1, 1.0, fill=False,
                           edgecolor=ACCENT, lw=1.6))
    for x in range(4):
        ax.text(x + 0.46, 1.25, str(x + 2), ha="center", va="center",
                fontsize=8, color=GREY)
    ax.text(1.85, 1.95, "колонки, 4 технічні репліки", ha="center",
            fontsize=8.5, color=GREY)
    ax.annotate("", xy=(-0.95, -12.6), xytext=(-0.95, 0.6),
                arrowprops=dict(arrowstyle="-|>", color=WARM, lw=1.4))
    ax.text(-1.5, -6.0, "умова змінюється\nлише вниз", rotation=90,
            ha="center", va="center", fontsize=8.5, color=WARM, linespacing=1.4)
    ax.set_xlim(-2.6, 8.4)
    ax.set_ylim(-13.1, 2.4)
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig(SLIDE_FIGS / "plate.png", bbox_inches="tight")
    plt.close(fig)


def fig_structures():
    h = pd.read_csv(RESULTS / "main_structure_heatmap.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    im = ax.imshow(h.to_numpy().astype(float), cmap="BuPu", aspect="auto")
    ax.set_xticks(range(len(h.columns)),
                  [c.replace(", ", ",\n") for c in h.columns], fontsize=8)
    ax.set_yticks(range(len(h.index)), h.index, fontsize=8.5)
    for i in range(h.shape[0]):
        for j in range(h.shape[1]):
            v = h.iat[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                    color="white" if v > 13 else INK)
    ax.set_xticks(np.arange(-.5, len(h.columns), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(h.index), 1), minor=True)
    ax.grid(which="minor", color=PAPER, lw=1.4)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
    cb.set_label("сила ефекту, RMS z", fontsize=8)
    cb.ax.tick_params(labelsize=7.5)
    cb.outline.set_visible(False)
    fig.tight_layout(pad=0.2)
    fig.savefig(SLIDE_FIGS / "structures.png", bbox_inches="tight")
    plt.close(fig)


def fig_null_and_power():
    null = pd.read_csv(RESULTS / "main_permutation_null.csv")
    clf = pd.read_csv(RESULTS / "main_classification.csv").iloc[0]
    obs = float(clf["condition_level_accuracy"])

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.15),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    a = axes[0]
    at_or_above = null["accuracy"] >= obs - 1e-9
    a.bar(null["accuracy"], null["count"], width=0.062,
          color=[ACCENT if k else HAIR for k in at_or_above], edgecolor="none")
    a.axvline(obs, color=WARM, lw=1.8)
    a.annotate(f"спостережено {obs:.0%}", xy=(obs, null["count"].max() * 0.93),
               xytext=(obs + 0.075, null["count"].max() * 0.97), fontsize=8.5,
               color=WARM, arrowprops=dict(arrowstyle="-", color=WARM, lw=0.9))
    a.text(0.40, null["count"].max() * 0.55,
           "467 із 576 перестановок\nвлучають не гірше", fontsize=8.5,
           color=ACCENT, linespacing=1.5)
    a.set_xlabel("точність класифікації сполуки", fontsize=8.5)
    a.set_ylabel("перестановок", fontsize=8.5)
    a.set_title("Точний нуль, усі 576 перестановок", fontsize=9.5,
                color=INK, loc="left", pad=8)
    a.tick_params(labelsize=8)

    b = axes[1]
    acc = np.array([0.35, 0.40, 0.50, 0.60, 0.70, 0.80])
    pw = np.array([0.085, 0.158, 0.387, 0.665, 0.882, 0.981])
    b.plot(acc * 100, pw * 100, marker="o", color=ACCENT, lw=1.6, ms=4.5)
    b.axhline(80, color=GREY, lw=0.8, ls="--")
    b.text(36, 82, "80 %", fontsize=8, color=GREY)
    b.axvline(58.3, color=WARM, lw=1.2)
    b.text(59.5, 12, "поріг значущості\n58 %, тобто 7 із 12", fontsize=8.5,
           color=WARM, linespacing=1.5)
    b.set_xlabel("істинна точність класифікатора, %", fontsize=8.5)
    b.set_ylabel("шанс її побачити, %", fontsize=8.5)
    b.set_title("Що цей тест узагалі здатен виявити", fontsize=9.5,
                color=INK, loc="left", pad=8)
    b.tick_params(labelsize=8)
    b.set_ylim(0, 105)
    fig.tight_layout(pad=0.4, w_pad=2.6)
    fig.savefig(SLIDE_FIGS / "null_power.png", bbox_inches="tight")
    plt.close(fig)


def fig_compound_x():
    p = pd.read_csv(RESULTS / "bonus_X_profile.csv")
    s = p[p.dose == "EC80"].set_index("feature")["z_all11"].sort_values()
    s = pd.concat([s.head(3), s.tail(5)])
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    ax.barh(range(len(s)), s.to_numpy(),
            color=[WARM if v < 0 else ACCENT for v in s], height=0.62)
    for i, v in enumerate(s):
        ax.text(v + (0.45 if v > 0 else -0.45), i, f"{v:+.1f}", va="center",
                ha="left" if v > 0 else "right", fontsize=8,
                color=ACCENT if v > 0 else WARM)
    ax.set_yticks(range(len(s)), [f.replace(" wv", "  wv") for f in s.index],
                  fontsize=8.5)
    ax.axvline(0, color=INK, lw=0.9)
    for v in (-2, 2):
        ax.axvline(v, color=HAIR, lw=0.9, ls="--")
    ax.set_xlabel("z проти 11 контрольних лунок, доза EC80", fontsize=8.5)
    ax.set_xlim(-7, 16)
    ax.tick_params(labelsize=8)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout(pad=0.2)
    fig.savefig(SLIDE_FIGS / "compound_x.png", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------- слайди

def textbox(slide, x, y, w, h, text, size, font=BODY_FONT, color=INK,
            bold=False, italic=False, space=0, align=PP_ALIGN.LEFT, line=1.25):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, part in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line
        if space and i:
            p.space_before = Pt(space)
        r = p.add_run()
        r.text = part
        r.font.size = Pt(size)
        r.font.name = font
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = rgb(color)
    return tb


def background(slide, color):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(color)


def rule(slide, x, y, w, color=HAIR, pt=0.75):
    from pptx.enum.shapes import MSO_SHAPE
    ln = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y),
                                Inches(w), Emu(int(pt * 12700)))
    ln.fill.solid()
    ln.fill.fore_color.rgb = rgb(color)
    ln.line.fill.background()
    ln.shadow.inherit = False
    return ln


def header(slide, label, assertion, n):
    textbox(slide, M, 0.52, 10, 0.3, label.upper(), 10.5, BODY_FONT, ACCENT,
            bold=True)
    textbox(slide, M, 0.88, 11.3, 1.3, assertion, 25, HEAD_FONT, INK, line=1.16)
    rule(slide, M, 2.26, W - 2 * M)
    textbox(slide, W - M - 0.6, H - 0.52, 0.6, 0.3, str(n), 9.5, BODY_FONT, GREY,
            align=PP_ALIGN.RIGHT)


def build():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    blank = prs.slide_layouts[6]

    # 1. обкладинка
    s = prs.slides.add_slide(blank)
    background(s, DARK)
    textbox(s, M, 2.25, 10, 0.3, "WINTER OMICS HACKATHON  ·  ТРЕК ENAMINE",
            11, BODY_FONT, "#7FA8BC", bold=True)
    textbox(s, M, 2.78, 11.2, 1.9,
            "Що ці дані дозволяють стверджувати,\nа що ні", 40, HEAD_FONT,
            "#F5F1EA", line=1.14)
    rule(s, M, 4.92, 3.1, "#7FA8BC", 1.2)
    textbox(s, M, 5.22, 10.5, 1.0,
            "Фенотипове профілювання 4T1 і MDA-MB-231 за Cell Painting.\n"
            "52 лунки, 238 ознак, один нерандомізований планшет.",
            13.5, BODY_FONT, "#C3CDD6", line=1.5)
    textbox(s, M, H - 1.15, 6, 0.3, "Команда JINX", 13, HEAD_FONT, "#F5F1EA")

    # 2. конфаундинг
    s = prs.slides.add_slide(blank)
    background(s, PAPER)
    header(s, "Дизайн експерименту",
           "Кожна умова займає цілий рядок, тому ефект рядка\n"
           "й ефект сполуки не розділяються в принципі", 2)
    s.shapes.add_picture(str(SLIDE_FIGS / "plate.png"), Inches(M), Inches(2.52),
                         height=Inches(4.35))
    x = 6.55
    textbox(s, x, 2.56, 5.9, 0.3, "ЩО З ЦЬОГО ВИПЛИВАЄ", 10, BODY_FONT, ACCENT,
            bold=True)
    textbox(s, x, 2.98, 5.95, 3.1,
            "Контроль стоїть лише в рядку B, у верхнього краю планшета. "
            "Усі z-оцінки нормуються на найуразливішу позицію.\n"
            "Чотири лунки однієї умови сусідні, тож це технічні репліки, "
            "а не незалежні спостереження.\n"
            "Ефект колонки перевірено трьома тестами: монотонний тренд, "
            "крайові колонки проти внутрішніх і кореляція кожної ознаки з "
            "номером колонки. Доказів не знайдено, але на чотирьох лунках "
            "це не те саме, що доведена відсутність.",
            12.5, BODY_FONT, INK, space=11, line=1.42)
    rule(s, x, 5.74, 5.95)
    textbox(s, x, 5.94, 5.9, 0.3, "ДЕТАЛЬ, ЯКУ ЛЕГКО ПРОҐАВИТИ", 10, BODY_FONT,
            WARM, bold=True)
    textbox(s, x, 6.36, 5.95, 0.9,
            "Рядка K в наборі немає, і EC20 для Cmpd 2 перенесено в рядок O, "
            "під усі рядки Cmpd 3. Хто читає карту на автоматі, переплутає мітки.",
            12.5, BODY_FONT, INK, line=1.42)

    # 3. спільний фенотип
    s = prs.slides.add_slide(blank)
    background(s, PAPER)
    header(s, "Ознаки і структури",
           "Усі чотири сполуки рухають клітину в один бік,\n"
           "а відрізняються переважно силою", 3)
    s.shapes.add_picture(str(SLIDE_FIGS / "structures.png"), Inches(M),
                         Inches(2.5), height=Inches(4.05))
    x = 8.35
    textbox(s, x, 2.54, 4.15, 0.3, "НА EC90 ПРОВІДНІ ОЗНАКИ ОДНАКОВІ", 10,
            BODY_FONT, ACCENT, bold=True)
    textbox(s, x, 2.96, 4.15, 2.6,
            "Площа ядра падає, z від −53 до −66.\n"
            "Сигнал РНК і ядерець росте, z від +47 до +87.\n"
            "Однорідність хроматину падає.\n"
            "Це справджується для всіх чотирьох сполук без винятку.",
            12.5, BODY_FONT, INK, space=9, line=1.42)
    rule(s, x, 5.62, 4.15)
    textbox(s, x, 5.78, 4.2, 1.2,
            "Cmpd 3 немонотонна: на EC90 ефект удвічі слабший, ніж на EC50, "
            "при тому самому напрямку (проєкція 0.52, косинус +0.85). "
            "Клітин лишається 32 %. Схоже на селекцію вцілілих.",
            11.5, BODY_FONT, GREY, line=1.38)

    # 4. головний результат
    s = prs.slides.add_slide(blank)
    background(s, PAPER)
    header(s, "Розрізнення сполук",
           "Дозогенералізовної сигнатури сполуки не виявлено,\n"
           "і ми показуємо межу цього твердження", 4)
    s.shapes.add_picture(str(SLIDE_FIGS / "null_power.png"), Inches(M),
                         Inches(2.46), width=Inches(W - 2 * M))
    rule(s, M, 5.98, W - 2 * M)
    textbox(s, M, 6.14, 5.3, 1.1,
            "Nearest centroid, leave-one-dose-level-out на 12 профілях умов. "
            "Евклідова метрика 3 з 12 (p = 0.57), косинусна 2 з 12 (p = 0.81). "
            "Відбір ознак міткосліпий і однаковий для спостереженого й для нуля.",
            11.5, BODY_FONT, GREY, line=1.38)
    textbox(s, 6.55, 6.14, 5.95, 1.1,
            "Писати «сполуки нерозрізнювані» ми не маємо права. Чесне "
            "формулювання: відмінностей не виявлено цим методом, і потужність "
            "дизайну не дозволяє виключити їх існування.",
            11.5, BODY_FONT, INK, line=1.38)

    # 5. бонус
    s = prs.slides.add_slide(blank)
    background(s, PAPER)
    header(s, "Бонус, сполука X",
           "Найбільше схоже на інгібітор гістондеацетилаз,\n"
           "але два класи лишаються живими", 5)
    s.shapes.add_picture(str(SLIDE_FIGS / "compound_x.png"), Inches(M),
                         Inches(2.56), height=Inches(3.9))
    x = 7.25
    textbox(s, x, 2.6, 5.25, 0.3, "ЧОМУ НЕ ІНШІ КЛАСИ", 10, BODY_FONT, ACCENT,
            bold=True)
    textbox(s, x, 3.0, 5.3, 2.3,
            "Антимітотики дали б округлення й меншу площу проєкції, а вона "
            "зросла в 12.7 сигми.\n"
            "Гальмування mTOR зменшило б клітину й ядерцеву активність, "
            "спостерігається протилежне.",
            12.5, BODY_FONT, INK, space=9, line=1.42)
    textbox(s, x, 4.72, 5.25, 0.3, "ЧОГО ВИКЛЮЧИТИ НЕ МОЖНА", 10, BODY_FONT,
            WARM, bold=True)
    textbox(s, x, 5.12, 5.3, 1.9,
            "Сенесценція після пошкодження ДНК пояснює геть усі ці "
            "спостереження не гірше.\n"
            "Багатоядерність не вимірюється взагалі: лічильники ядер і клітин "
            "у наборі збігаються до одиниці, тому Aurora та PLK лишаються "
            "можливими.",
            12.5, BODY_FONT, INK, space=9, line=1.42)
    rule(s, M, 6.72, W - 2 * M)
    textbox(s, M, 6.88, 11.6, 0.4,
            "Розвели б класи: ацетилювання гістонів, γH2AX, кількість ядер на "
            "клітину, розподіл вмісту ДНК. Жодного з цих вимірювань у наборі немає.",
            11.5, BODY_FONT, GREY, italic=True)

    out = pathlib.Path("JINX_Enamine.pptx")
    prs.save(out)
    print(f"збережено {out}, слайдів: {len(prs.slides.__iter__.__self__._sldIdLst)}")


if __name__ == "__main__":
    fig_plate()
    fig_structures()
    fig_null_and_power()
    fig_compound_x()
    build()
