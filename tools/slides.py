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


def fig_pca():
    """Дві панелі: хмара лунок із траєкторіями доз і PC1 проти кількості клітин."""
    pc = pd.read_csv(RESULTS / "main_pca_wells.csv")
    var = pd.read_csv(RESULTS / "main_pca_variance.csv")
    e1, e2 = var["explained"].iloc[0], var["explained"].iloc[1]
    cmap = {"Piperine": "#1f77b4", "Cmpd 1": "#C1452B", "Cmpd 2": "#2E7D4F",
            "Cmpd 3": "#7A5BA6", "DMSO": "#8A8A8A"}
    mark = {"0.1%": "o", "EC20": "^", "EC50": "s", "EC90": "D"}

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.3, 3.05),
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
    a.set_xlabel(f"PC1, {e1:.0%}", fontsize=8.5)
    a.set_ylabel(f"PC2, {e2:.0%}", fontsize=8.5)
    a.set_title("Лінії сполучають три виміряні дози, це не неперервний шлях",
                fontsize=9.5, color=INK, loc="left", pad=8)
    a.tick_params(labelsize=8)
    for dose, m in mark.items():
        a.scatter([], [], c="#555555", marker=m, s=34, label=dose)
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
    fig.tight_layout(pad=0.4, w_pad=2.4)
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
    a.set_title("Усередині однієї дози: 16 лунок, 4 групи, LOO (описово)",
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
           f"{n_ge} із {int(null['count'].sum())} перестановок\nвлучають не гірше",
           fontsize=8.5, color=ACCENT, linespacing=1.5)
    b.axvline(58.3, color=GREY, lw=1.0, ls="--")
    b.text(59.5, top * 0.18, "поріг значущості\n7 із 12", fontsize=8,
           color=GREY, linespacing=1.5)
    b.set_xlabel("точність, %", fontsize=8.5)
    b.set_ylabel("перестановок", fontsize=8.5)
    b.tick_params(labelsize=8)
    b.set_title("Між дозами: навчання на двох, перевірка на третій",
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

    # ---------------------------------------------------------------- 1
    s = prs.slides.add_slide(blank)
    background(s, PAPER)
    textbox(s, M, 0.46, 10, 0.3,
            "WINTER OMICS HACKATHON  ·  ТРЕК ENAMINE  ·  КОМАНДА JINX",
            10.5, BODY_FONT, ACCENT, bold=True)
    textbox(s, M, 0.82, 11.3, 1.3,
            "Кожна умова займає цілий рядок планшета,\n"
            "тому ефект рядка й ефект сполуки нероздільні",
            25, HEAD_FONT, INK, line=1.16)
    rule(s, M, 2.20, W - 2 * M)
    s.shapes.add_picture(str(SLIDE_FIGS / "plate.png"), Inches(M), Inches(2.46),
                         height=Inches(4.3))
    x = 6.55
    textbox(s, x, 2.50, 5.9, 0.3, "ЩО З ЦЬОГО ВИПЛИВАЄ", 10, BODY_FONT, ACCENT,
            bold=True)
    textbox(s, x, 2.90, 5.95, 2.2,
            "Контроль стоїть лише в рядку B, біля верхнього краю. Усі z-оцінки "
            "нормуються на найуразливішу позицію.\n"
            "Чотири лунки однієї умови сусідні, тож це технічні репліки, а не "
            "незалежні спостереження. Одиницею аналізу всюди далі є профіль "
            "умови, не лунка.\n"
            "Ефект колонки перевірено трьома тестами, доказів не знайдено. "
            "Ефект рядка не перевіряється взагалі.",
            12, BODY_FONT, INK, space=10, line=1.40)
    rule(s, x, 5.18, 5.95)
    textbox(s, x, 5.34, 5.9, 0.3, "КОНТРОЛЬ ЯКОСТІ, WARM-UP", 10, BODY_FONT,
            ACCENT, bold=True)
    textbox(s, x, 5.74, 5.95, 1.3,
            "52 лунки · 238 → 233 → 108 ознак після трьох фільтрів\n"
            "8 з 12 умов пройшли поріг відтворюваності 0.8\n"
            "усі 4, що не пройшли, це EC20",
            12, BODY_FONT, INK, line=1.46)

    # ---------------------------------------------------------------- 2
    s = prs.slides.add_slide(blank)
    background(s, PAPER)
    header(s, "Вибір представлення даних",
           "Домінантна вісь варіації це сила спільної відповіді,\n"
           "а не ідентичність сполуки", 2)
    s.shapes.add_picture(str(SLIDE_FIGS / "pca.png"), Inches(M), Inches(2.42),
                         width=Inches(W - 2 * M))
    rule(s, M, 5.72, W - 2 * M)
    textbox(s, M, 5.88, 5.3, 1.5,
            "PC1 56.9 % · PC2 12.4 % · разом 69.3 % · до 90 % треба 5 компонент. "
            "Доза пояснює 62 % розкиду PC1, сполука 26 %.\n"
            "Що PC1 справді є віссю сили ефекту, показано окремо: rho з RMS z "
            "дорівнює +0.97, а з віддаленням від DMSO уздовж PC1 +0.99.",
            11.5, BODY_FONT, INK, space=8, line=1.38)
    textbox(s, 6.55, 5.88, 5.95, 1.5,
            "Чого це представлення не передає: 30.7 % дисперсії поза площиною; "
            "малодисперсні ознаки, що могли б розрізняти сполуки, бо PCA "
            "максимізує дисперсію й міток не бачить; знак і природу змін "
            "окремих ознак. Тому поруч іде теплова карта.",
            11.5, BODY_FONT, GREY, line=1.38)

    # ---------------------------------------------------------------- 3
    s = prs.slides.add_slide(blank)
    background(s, PAPER)
    header(s, "Фенотип і доза",
           "Сила ефекту росте з дозою у трьох сполук із чотирьох,\n"
           "а напрямок зміни в усіх однаковий", 3)
    s.shapes.add_picture(str(SLIDE_FIGS / "structures.png"), Inches(M),
                         Inches(2.5), height=Inches(4.05))
    x = 8.35
    textbox(s, x, 2.54, 4.15, 0.3, "НА EC90 ПРОВІДНІ ОЗНАКИ ОДНАКОВІ", 10,
            BODY_FONT, ACCENT, bold=True)
    textbox(s, x, 2.96, 4.15, 2.5,
            "Площа ядра падає, z від −53 до −66.\n"
            "Сигнал РНК і ядерець росте, z від +47 до +87.\n"
            "Однорідність хроматину падає.\n"
            "Так у всіх чотирьох сполук без винятку.",
            12, BODY_FONT, INK, space=9, line=1.40)
    rule(s, x, 5.30, 4.15)
    textbox(s, x, 5.46, 4.2, 0.3, "ВИНЯТОК", 10, BODY_FONT, WARM, bold=True)
    textbox(s, x, 5.86, 4.2, 1.5,
            "Cmpd 3 немонотонна: RMS z падає з 12.3 на EC50 до 7.5 на EC90, тобто "
            "до 61 %, за збереженого напрямку (косинус +0.85). Клітин лишається "
            "32 %, розкид між репліками найбільший. Схоже на селекцію вцілілих.",
            11.5, BODY_FONT, GREY, line=1.36)
    textbox(s, M, 6.72, 7.2, 0.4,
            "Комірка це RMS z по ознаках каналу, тому знак зміни в ній "
            "втрачається, а одна сильна ознака може визначити колір усієї групи.",
            10.5, BODY_FONT, GREY, italic=True)

    # ---------------------------------------------------------------- 4
    s = prs.slides.add_slide(blank)
    background(s, PAPER)
    header(s, "Розрізнення сполук",
           "Усередині дози групи лунок роздільні,\n"
           "але між дозами підпис не переноситься", 4)
    s.shapes.add_picture(str(SLIDE_FIGS / "classification.png"), Inches(M),
                         Inches(2.44), width=Inches(W - 2 * M))
    rule(s, M, 5.92, W - 2 * M)
    textbox(s, M, 6.08, 5.3, 1.2,
            "Отже річ не в тому, що умови однакові. На EC90 лунка впізнається без "
            "жодної помилки. Але центроїд, порахований на інших дозах, стає "
            "непридатним: профіль повертається зі зміною дози сильніше, ніж "
            "відрізняються умови між собою.",
            11.5, BODY_FONT, INK, line=1.38)
    textbox(s, 6.55, 6.08, 5.95, 1.3,
            "Межі. Група це одночасно сполука й рядок планшета, тому ліві числа "
            "описують роздільність лунок, а не специфічність сполуки: перестановка "
            "міток руйнує просторову структуру, якої в даних не прибрати. Праворуч "
            "критичне значення 7 з 12 взято з точного нуля, а не з біному.",
            11.5, BODY_FONT, GREY, line=1.34)

    # ---------------------------------------------------------------- 5
    s = prs.slides.add_slide(blank)
    background(s, PAPER)
    header(s, "Бонус, сполука X",
           "Два класи виключаються даними, один не вимірюється,\n"
           "а два розвести цим набором неможливо", 5)
    s.shapes.add_picture(str(SLIDE_FIGS / "compound_x.png"), Inches(M),
                         Inches(2.52), height=Inches(3.6))
    x = 7.25
    textbox(s, x, 2.56, 5.3, 0.3, "ФЕНОТИП НА EC80", 10, BODY_FONT, ACCENT,
            bold=True)
    textbox(s, x, 2.96, 5.3, 1.2,
            "Велика сплощена клітина (116 %) з великим розрідженим ядром "
            "(площа 108 %, щільність ДНК 92 %), більше ядерцевих і мембранних "
            "структур, проліферація майже збережена (86 %).",
            12, BODY_FONT, INK, line=1.40)
    textbox(s, x, 4.22, 5.3, 0.3, "ЩО ВИКЛЮЧАЄТЬСЯ", 10, BODY_FONT, ACCENT,
            bold=True)
    textbox(s, x, 4.62, 5.3, 1.1,
            "A, антимітотики: дали б конденсовані ядра й загибель.\n"
            "E, синтез білка: зменшив би клітину й ядерцеву активність.",
            12, BODY_FONT, INK, space=7, line=1.40)
    textbox(s, x, 5.76, 5.3, 0.3, "ЧОГО ВСТАНОВИТИ НЕ МОЖНА", 10, BODY_FONT,
            WARM, bold=True)
    textbox(s, x, 6.16, 5.35, 1.1,
            "D не вимірюється: лічильники ядер і клітин у наборі тотожні.\n"
            "B і C не розводяться жодним спостереженням: немає ні текстури "
            "хроматину, ні маркера пошкодження ДНК.",
            12, BODY_FONT, INK, space=7, line=1.40)
    rule(s, M, 6.46, 5.95)
    textbox(s, M, 6.62, 5.95, 0.7,
            "Якщо називати одну, то B. Єдиний аргумент це масштаб: зміна помірна, "
            "а сенесценція зазвичай виражена значно сильніше. Аргумент слабкий.",
            11, BODY_FONT, GREY, italic=True, line=1.36)

    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "JINX_Enamine.pptx")
    prs.save(out)
    print(f"збережено {out}, слайдів: {len(prs.slides.__iter__.__self__._sldIdLst)}")


if __name__ == "__main__":
    fig_plate()
    fig_structures()
    fig_pca()
    fig_classification()
    fig_compound_x()
    build()
