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
    rows = ["B", "C", "D", "E", "F", "G", "H", "I", "J", None,
            "L", "M", "N", "O"]
    cond = {"B": ("DMSO", ""), "C": ("Piperine", "EC90"), "D": ("Piperine", "EC50"),
            "E": ("Piperine", "EC20"), "F": ("Cmpd 1", "EC90"), "G": ("Cmpd 1", "EC50"),
            "H": ("Cmpd 1", "EC20"), "I": ("Cmpd 2", "EC90"), "J": ("Cmpd 2", "EC50"),
            "O": ("Cmpd 2", "EC20"), "L": ("Cmpd 3", "EC90"), "M": ("Cmpd 3", "EC50"),
            "N": ("Cmpd 3", "EC20")}
    shade = {"DMSO": "#FFFFFF", "Piperine": "#CBDDEC", "Cmpd 1": "#F0CFC8",
             "Cmpd 2": "#C9E0D2", "Cmpd 3": "#D8CEE8"}

    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    for y, r in enumerate(rows):
        if r is None:  # рядка K у даних немає, показуємо пропуск явно
            ax.add_patch(Rectangle((0, -y + 0.22), 3.92, 0.48, fill=False,
                                   edgecolor=WARM, lw=0.7, ls=(0, (3, 3))))
            ax.text(-0.35, -y + 0.46, "K", ha="right", va="center", fontsize=8,
                    color=WARM)
            ax.text(4.25, -y + 0.46, "у даних відсутній", ha="left", va="center",
                    fontsize=8, color=WARM, style="italic")
            continue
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
    ax.annotate("", xy=(-0.95, -13.6), xytext=(-0.95, 0.6),
                arrowprops=dict(arrowstyle="-|>", color=WARM, lw=1.4))
    ax.text(-1.5, -6.5, "умова змінюється\nлише вниз", rotation=90,
            ha="center", va="center", fontsize=8.5, color=WARM, linespacing=1.4)
    ax.text(-0.95, -15.0, "Ці кольори означають ту саму сполуку на всіх слайдах:",
            ha="left", va="center", fontsize=8, color=GREY)
    for k, cmp_ in enumerate(("Piperine", "Cmpd 1", "Cmpd 2", "Cmpd 3")):
        x0 = -0.95 + k * 2.3
        ax.add_patch(Rectangle((x0, -16.1), 0.55, 0.5, facecolor=shade[cmp_],
                               edgecolor=HAIR, lw=0.6))
        ax.text(x0 + 0.75, -15.85, cmp_, ha="left", va="center", fontsize=8,
                color=INK)
    ax.set_xlim(-2.6, 8.4)
    ax.set_ylim(-16.6, 2.4)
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


def fig_pca():
    """Дві панелі: хмара лунок із траєкторіями доз і PC1 проти кількості клітин."""
    pc = pd.read_csv(RESULTS / "main_pca_wells.csv")
    var = pd.read_csv(RESULTS / "main_pca_variance.csv")
    e1, e2 = var["explained"].iloc[0], var["explained"].iloc[1]
    cmap = {"Piperine": "#1f77b4", "Cmpd 1": "#C1452B", "Cmpd 2": "#2E7D4F",
            "Cmpd 3": "#7A5BA6", "DMSO": "#8A8A8A"}
    mark = {"0.1%": "o", "EC20": "^", "EC50": "s", "EC90": "D"}

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.3, 3.45),
                               gridspec_kw={"width_ratios": [1.12, 1]})

    for cond, g in pc.groupby("condition"):
        cmp_, dose = cond.rsplit(" ", 1)
        a.scatter(g["PC1"], g["PC2"], c=cmap[cmp_], marker=mark[dose], s=26,
                  alpha=0.40, edgecolor="none")
    cent = pc.groupby(["compound", "dose"])[["PC1", "PC2"]].median()
    for cmp_ in ("Piperine", "Cmpd 1", "Cmpd 2", "Cmpd 3"):
        p = cent.loc[cmp_].reindex(["EC20", "EC50", "EC90"])
        a.plot(p["PC1"], p["PC2"], color=cmap[cmp_], lw=1.3, zorder=3, alpha=0.9)
        for dose, row in p.iterrows():
            a.scatter(row["PC1"], row["PC2"], c=cmap[cmp_], marker=mark[dose],
                      s=66, edgecolor="white", lw=0.8, zorder=4)
        a.annotate(cmp_, xy=(p["PC1"].iloc[-1], p["PC2"].iloc[-1]), fontsize=8,
                   color=cmap[cmp_], xytext=(5, 3), textcoords="offset points")
    d0 = cent.loc[("DMSO", "0.1%")]
    a.scatter(d0["PC1"], d0["PC2"], c="#8A8A8A", s=110, marker="*", zorder=5)
    a.annotate("DMSO", xy=(d0["PC1"], d0["PC2"]), fontsize=8, color="#666666",
               xytext=(6, -10), textcoords="offset points")
    far = pc.loc[pc["PC2"].idxmax()]
    a.set_ylim(-42, 74)
    a.annotate(f"{far['condition']}, PC2 = {far['PC2']:.0f}\nодна лунка, поза шкалою",
               xy=(far["PC1"], 70), xytext=(far["PC1"] + 16, 44), fontsize=7.5,
               color="#666666", ha="left",
               arrowprops=dict(arrowstyle="->", color="#999999", lw=0.8))
    a.set_xlabel(f"PC1, {e1:.0%}", fontsize=8.5)
    a.set_ylabel(f"PC2, {e2:.0%}", fontsize=8.5)
    a.set_title("Лінії сполучають три виміряні дози, це не неперервний шлях",
                fontsize=9.5, color=INK, loc="left", pad=8)
    a.tick_params(labelsize=8)
    for dose, m in mark.items():
        if dose == "0.1%":
            continue
        a.scatter([], [], c="#555555", marker=m, s=34, label=f"доза {dose}")
    a.scatter([], [], c="#8A8A8A", marker="*", s=90, label="DMSO, контроль")
    a.legend(frameon=False, fontsize=7.5, loc="upper left", handletextpad=0.1,
             borderpad=0.1, labelspacing=0.3)


    for cond, g in pc.groupby("condition"):
        cmp_, dose = cond.rsplit(" ", 1)
        b.scatter(g["cells"], g["PC1"], c=cmap[cmp_], marker=mark[dose], s=46,
                  edgecolor="white", lw=0.6)
    rho = pc["PC1"].corr(pc["cells"], method="spearman")
    b.set_xlabel("кількість клітин у лунці", fontsize=8.5)
    b.set_ylabel(f"PC1, {e1:.0%}", fontsize=8.5)
    b.set_title(f"Та сама вісь, збоку: rho = {rho:+.2f} з кількістю клітин",
                fontsize=9.5, color=INK, loc="left", pad=8)
    b.tick_params(labelsize=8)
    fig.tight_layout(pad=0.4, w_pad=2.4, rect=(0, 0.055, 1, 1))
    fig.text(0.5, 0.012,
             "На обох панелях: колір це сполука, форма це доза, "
             "бліді значки це окремі лунки, яскраві це медіана умови.",
             ha="center", fontsize=8, color=GREY, style="italic")
    fig.savefig(SLIDE_FIGS / "pca.png", bbox_inches="tight")
    plt.close(fig)


def fig_classification():
    """Контраст: усередині дози сполуки розрізняються, між дозами ні."""
    null = pd.read_csv(RESULTS / "main_permutation_null.csv")
    clf = pd.read_csv(RESULTS / "main_classification.csv").iloc[0]
    wd = pd.read_csv(RESULTS / "main_within_dose.csv")
    obs = float(clf["condition_level_accuracy"])

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.2, 3.1),
                               gridspec_kw={"width_ratios": [1, 1.05]})

    pos = np.arange(len(wd))
    a.bar(pos, wd["accuracy"] * 100, width=0.56, color=ACCENT, edgecolor="none")
    a.axhline(25, color=WARM, lw=1.2, ls="--")
    a.text(len(wd) - 0.42, 27, "випадок, 25 %", fontsize=8, color=WARM,
           ha="right")
    for i, r in wd.iterrows():
        a.text(i, r["accuracy"] * 100 + 2.5,
               f"{r['accuracy'] * r['n_wells']:.0f}/{r['n_wells']:.0f}",
               ha="center", fontsize=9, color=INK)
        a.text(i, 6, "p < 0.001" if r["p_value"] < 0.001 else f"p = {r['p_value']:.2f}",
               ha="center", fontsize=8, color="white")
    a.set_xticks(pos, wd["dose"], fontsize=9)
    a.set_ylabel("точність, %", fontsize=8.5)
    a.set_ylim(0, 118)
    a.tick_params(labelsize=8)
    a.set_title("Усередині однієї дози: 16 лунок, 4 групи",
                fontsize=9.5, color=INK, loc="left", pad=8)

    at_or_above = null["accuracy"] >= obs - 1e-9
    b.bar(null["accuracy"] * 100, null["count"], width=6.2,
          color=[ACCENT if k else HAIR for k in at_or_above], edgecolor="none")
    b.axvline(obs * 100, color=WARM, lw=1.8)
    top = null["count"].max()
    b.set_ylim(0, top * 1.22)
    b.annotate(f"спостережено {obs:.0%}", xy=(obs * 100, top * 1.02),
               xytext=(obs * 100 + 5, top * 1.13), fontsize=8.5, color=WARM,
               arrowprops=dict(arrowstyle="-", color=WARM, lw=0.9))
    n_ge = int(null.loc[at_or_above, "count"].sum())
    b.text(40, top * 0.52,
           f"синім: {n_ge} із {int(null['count'].sum())} перестановок\n"
           f"влучають не гірше за нашу",
           fontsize=8.5, color=ACCENT, linespacing=1.5)
    b.axvline(58.3, color=GREY, lw=1.0, ls="--")
    b.text(59.5, top * 0.18, "поріг\n7 із 12", fontsize=8,
           color=GREY, linespacing=1.5)
    b.set_xlabel("точність, %", fontsize=8.5)
    b.set_ylabel("перестановок", fontsize=8.5)
    b.tick_params(labelsize=8)
    b.set_title("Між дозами, косинус: навчання на двох, перевірка на третій",
                fontsize=9.5, color=INK, loc="left", pad=8)
    fig.tight_layout(pad=0.4, w_pad=2.6)
    fig.savefig(SLIDE_FIGS / "classification.png", bbox_inches="tight")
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
    ax.text(2.25, len(s) - 0.35, "пунктир: |z| = 2", fontsize=7.5, color=GREY,
            style="italic", va="center")
    ax.set_xlabel("z-оцінка проти 11 контрольних лунок, доза EC80", fontsize=8.5)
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

    # ---------------------------------------------------------------- 1
    s = prs.slides.add_slide(blank)
    background(s, PAPER)
    textbox(s, M, 0.46, 10, 0.3, "WARM-UP І ДИЗАЙН ПЛАНШЕТА", 11, BODY_FONT,
            ACCENT, bold=True)
    textbox(s, M, 0.82, 11.3, 1.3,
            "Кожна умова займає свій рядок планшета,\n"
            "тому ефект рядка й ефект сполуки нероздільні",
            25, HEAD_FONT, INK, line=1.16)
    rule(s, M, 2.20, W - 2 * M)
    s.shapes.add_picture(str(SLIDE_FIGS / "plate.png"), Inches(M), Inches(2.46),
                         height=Inches(4.3))
    x = 6.55
    textbox(s, x, 2.50, 5.9, 0.3, "ЩО ЗРОБИЛИ У WARM-UP", 10.5, BODY_FONT,
            ACCENT, bold=True)
    textbox(s, x, 2.92, 5.95, 1.5,
            "238 ознак, після трьох фільтрів лишилось 108\n"
            "Профіль умови це медіана z по чотирьох лунках\n"
            "z це відхилення від контролю, поділене на його розкид\n"
            "8 умов із 12 відтворювані, усі 4 провали на EC20",
            13, BODY_FONT, INK, line=1.52)
    rule(s, x, 4.86, 5.95)
    textbox(s, x, 5.02, 5.9, 0.3, "ЩО З ЦЬОГО ВИПЛИВАЄ", 10.5, BODY_FONT,
            ACCENT, bold=True)
    textbox(s, x, 5.42, 5.95, 1.8,
            "Контроль стоїть лише в рядку B, біля краю\n"
            "Чотири лунки умови сусідні, це технічні репліки\n"
            "Ефект колонки шукали трьома тестами, не знайшли\n"
            "Ефект рядка перевірити неможливо в принципі",
            13, BODY_FONT, INK, line=1.52)
    textbox(s, M, H - 0.62, 7, 0.3,
            "Команда JINX. Код і результати: github.com/llllenah/jinx-cell-painting",
            11, HEAD_FONT, GREY)

    # ---------------------------------------------------------------- 2
    s = prs.slides.add_slide(blank)
    background(s, PAPER)
    header(s, "Основне завдання. Вибір представлення",
           "Головна вісь варіації це сила ефекту,\n"
           "а не ідентичність сполуки", 2)
    s.shapes.add_picture(str(SLIDE_FIGS / "pca.png"), Inches(M), Inches(2.36),
                         width=Inches(W - 2 * M))
    rule(s, M, 6.00, W - 2 * M)
    textbox(s, M, 6.16, 5.3, 0.3, "ЩО ПОКАЗУЄ", 10.5, BODY_FONT, ACCENT,
            bold=True)
    textbox(s, M, 6.54, 5.3, 1.1,
            "Доза пояснює 62 % розкиду вздовж PC1, сполука лише 26 %\n"
            "PC1 і сила ефекту RMS z: rho = +0.97",
            13, BODY_FONT, INK, line=1.46)
    textbox(s, 6.55, 6.16, 5.6, 0.3, "ЧОГО НЕ ПОКАЗУЄ", 10.5, BODY_FONT,
            WARM, bold=True)
    textbox(s, 6.55, 6.54, 5.6, 1.1,
            "31 % дисперсії лишається поза площиною\n"
            "Слабкі за дисперсією ознаки, а саме вони розрізняли б сполуки",
            13, BODY_FONT, INK, line=1.46)

    # ---------------------------------------------------------------- 3
    s = prs.slides.add_slide(blank)
    background(s, PAPER)
    header(s, "Основне завдання. Питання 1, 2 і 3",
           "Сила ефекту росте з дозою у трьох сполук,\n"
           "а напрямок зміни в усіх однаковий", 3)
    s.shapes.add_picture(str(SLIDE_FIGS / "structures.png"), Inches(M),
                         Inches(2.5), height=Inches(4.05))
    x = 8.35
    textbox(s, x, 2.54, 4.2, 0.3, "НА EC90 У ВСІХ ЧОТИРЬОХ", 10.5, BODY_FONT,
            ACCENT, bold=True)
    textbox(s, x, 2.96, 4.2, 1.9,
            "31 ознака зі 108 рухається в той самий бік\n"
            "Площа ядра падає, z від −7 до −66\n"
            "Сигнал РНК і ядерець росте, z від +30 до +88\n"
            "Однорідність хроматину падає",
            13, BODY_FONT, INK, line=1.46)
    rule(s, x, 4.86, 4.2)
    textbox(s, x, 5.04, 4.2, 0.3, "ВИНЯТОК, CMPD 3", 10.5, BODY_FONT, WARM,
            bold=True)
    textbox(s, x, 5.46, 4.2, 1.8,
            "RMS z падає з 12.3 на EC50 до 7.5 на EC90\n"
            "Напрямок той самий, косинус +0.85\n"
            "Клітин лишається 32 %\n"
            "Схоже на селекцію вцілілих клітин",
            13, BODY_FONT, INK, line=1.46)
    textbox(s, M, 6.76, 7.2, 0.4,
            "Комірка це RMS z по ознаках каналу, тому знак зміни в ній "
            "втрачається.",
            11, BODY_FONT, GREY, italic=True)

    # ---------------------------------------------------------------- 4
    s = prs.slides.add_slide(blank)
    background(s, PAPER)
    header(s, "Основне завдання. Питання 4",
           "Усередині дози групи лунок роздільні,\n"
           "але між дозами підпис не переноситься", 4)
    s.shapes.add_picture(str(SLIDE_FIGS / "classification.png"), Inches(M),
                         Inches(2.44), width=Inches(W - 2 * M))
    rule(s, M, 5.92, W - 2 * M)
    textbox(s, M, 6.10, 5.3, 0.3, "ЩО ЦЕ ЗНАЧИТЬ", 10.5, BODY_FONT, ACCENT,
            bold=True)
    textbox(s, M, 6.50, 5.5, 0.9,
            "Умови не однакові: на EC90 лунка впізнається без помилок\n"
            "Але центр, порахований на інших дозах, їх не впізнає",
            12.5, BODY_FONT, INK, line=1.46)
    textbox(s, 6.55, 6.10, 5.95, 0.3, "ЧОГО ЦЕ НЕ ДОВОДИТЬ", 10.5, BODY_FONT,
            WARM, bold=True)
    textbox(s, 6.55, 6.50, 5.95, 0.9,
            "Група це водночас сполука й рядок планшета\n"
            "Ліві числа описують роздільність лунок, не дію сполуки",
            13, BODY_FONT, INK, line=1.46)

    # ---------------------------------------------------------------- 5
    s = prs.slides.add_slide(blank)
    background(s, PAPER)
    header(s, "Бонус. Сполука X, лінія MDA-MB-231",
           "Два класи виключаються, один не вимірюється,\n"
           "два розвести цим набором неможливо", 5)
    s.shapes.add_picture(str(SLIDE_FIGS / "compound_x.png"), Inches(M),
                         Inches(2.46), height=Inches(3.95))
    x = 7.25
    textbox(s, x, 2.56, 5.3, 0.3, "ФЕНОТИП НА EC80", 10.5, BODY_FONT, ACCENT,
            bold=True)
    textbox(s, x, 2.98, 5.3, 1.2,
            "Клітина більша, 116 %\n"
            "Ядро більше, 108 %, сигнал ДНК на одиницю площі 92 %\n"
            "Ядерцевих і мембранних структур більше\n"
            "Клітин 86 %, вираженої цитотоксичності немає",
            13, BODY_FONT, INK, line=1.44)
    textbox(s, x, 4.66, 5.3, 0.3, "ВИКЛЮЧИЛИ", 10.5, BODY_FONT, ACCENT,
            bold=True)
    textbox(s, x, 5.08, 5.3, 0.8,
            "A, антимітотики: дали б стиснуті ядра й загибель\n"
            "E, синтез білка: зменшив би клітину і ядерця",
            13, BODY_FONT, INK, line=1.44)
    textbox(s, x, 5.92, 5.3, 0.3, "НЕ ВСТАНОВЛЮЄТЬСЯ", 10.5, BODY_FONT, WARM,
            bold=True)
    textbox(s, x, 6.34, 5.35, 0.8,
            "D, мітотичні кінази: лічильники ядер і клітин тотожні\n"
            "B, HDAC, і C, пошкодження ДНК: немає ні текстури\n"
            "хроматину, ні маркера пошкодження",
            13, BODY_FONT, INK, line=1.44)
    rule(s, M, 6.56, 5.95)
    textbox(s, M, 6.70, 5.95, 0.32,
            "Якщо називати одну, то B, але аргумент один і слабкий.",
            11.5, BODY_FONT, GREY, italic=True)
    textbox(s, M, 7.02, 7.2, 0.32,
            "Код, ноутбуки для Colab і всі таблиці: "
            "github.com/llllenah/jinx-cell-painting",
            11, HEAD_FONT, GREY)

    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "JINX.pptx")
    prs.save(out)
    print(f"збережено {out}, слайдів: {len(prs.slides.__iter__.__self__._sldIdLst)}")


if __name__ == "__main__":
    fig_plate()
    fig_structures()
    fig_pca()
    fig_classification()
    fig_compound_x()
    build()
