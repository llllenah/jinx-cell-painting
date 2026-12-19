# %% [markdown]
# # Winter Omics Hackathon, трек Enamine
# ## Ноутбук 3 з 3: бонус, механізм дії сполуки X
#
# Команда JINX. Планшет MDA-MB-231, 19 ознак, канали wv1, wv3, wv4, wv5.
# Текстурних ознак і каналу wv2 немає.
#
# Критерій відтворюваності з кроків 5–6 warm-up сюди **не застосовується**: ТЗ прямо
# зазначає, що він розрахований на широкий набір ознак, а тут їх 19 і ефект
# зосереджений у кількох. Аналіз ведемо на рівні окремих ознак.
#
# Ноутбук самодостатній.

# %%
import pathlib
import sys
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DATA, RESULTS = pathlib.Path("data"), pathlib.Path("results")
FIGS = RESULTS / "figures"
for p in (DATA / "bonus-task", RESULTS, FIGS):
    p.mkdir(parents=True, exist_ok=True)

BONUS_CSV = DATA / "bonus-task" / "CP_MDA_MB_231_summary_by_well_bonus_task.csv"
MAIN_CSV = DATA / "main-task" / "CP_4T1summary_by_well_raw_data_main_task.csv"
for path, fid in [(BONUS_CSV, "1fdbdP7uv3GbUwJlIIMeke8RWyhKxna4t"),
                  (MAIN_CSV, "1DUcBlU2IqjcMqaCbD5fOm7C6X7aTI3kr")]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(f"https://drive.google.com/uc?export=download&id={fid}", path)

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})

b = pd.read_csv(BONUS_CSV)
META = ["Row", "Column", "WELL LABEL", "Z", "T", "Plate ID"]
ALL_FEATURES = [c for c in b.columns if c not in META]

# Розкладка з ТЗ і легенди карти планшета.
RANGE_ROWS, X_ROWS = list("HIJKL"), list("IJK")
DOSE_OF_COLUMN = {15: "EC80", 16: "EC50", 17: "EC20"}
DOSE_ORDER = ["EC20", "EC50", "EC80"]
COUNT = "Nuclei Nuclei Count wv1"

in_range = b.Row.isin(RANGE_ROWS) & b.Column.between(14, 17)
is_x = in_range & b.Row.isin(X_ROWS) & b.Column.between(15, 17)
X, D = b[is_x].copy(), b[in_range & ~is_x].copy()
X["dose"] = X["Column"].map(DOSE_OF_COLUMN)
OUT = b[~in_range]

assert len(X) == 9 and len(D) == 11 and len(OUT) == 65
print(f"сполука X: {len(X)} лунок, DMSO в діапазоні: {len(D)}, поза діапазоном: {len(OUT)}")

# %% [markdown]
# ## 1. Три з 19 ознак це одне й те саме вимірювання
#
# Якщо кілька колонок містять ідентичні числа, вони отримують кратну вагу в RMS,
# евклідовій відстані, косинусі й у будь-якому підрахунку «скільки ознак змінилось».
# Тому дублікати треба знайти й прибрати **до** всіх метрик.

# %%
dups = {}
for i, f1 in enumerate(ALL_FEATURES):
    for f2 in ALL_FEATURES[i + 1:]:
        if np.allclose(b[f1], b[f2], rtol=0, atol=0):
            dups.setdefault(f1, []).append(f2)
print("ідентичні колонки:", dups if dups else "немає")

drop = [f for v in dups.values() for f in v]
FEATURES = [f for f in ALL_FEATURES if f not in drop]
NO_COUNT = [f for f in FEATURES if "Count" not in f]
print(f"\nознак: {len(ALL_FEATURES)} -> {len(FEATURES)} після вилучення дублікатів")
print(f"без лічильників узагалі: {len(NO_COUNT)}")

# %% [markdown]
# ## 2. Позиційний ефект, виміряний на лунках, які ТЗ велить ігнорувати
#
# 65 лунок поза робочим діапазоном позначені в карті планшета як «ignore, not part of
# the data set». Їхні обробки нам невідомі, тому **як контроль вони непридатні**.
#
# Але як **зонд позиції** вони безцінні: якщо по них видно плавний градієнт уздовж
# планшета, значить позиція на цьому планшеті впливає, і це треба враховувати при
# порівнянні доз, які тут розкладені по колонках.

# %%
probe = OUT.groupby("Column")[COUNT].agg(mean="mean", sd="std", n="size").round(0)
print("кількість клітин по колонках поза діапазоном:")
print(probe.to_string())

rho_col = {f: stats.spearmanr(OUT["Column"], OUT[f]).statistic for f in FEATURES}
strong = {f: r for f, r in rho_col.items() if abs(r) > 0.5}
print(f"\nознак із |rho| > 0.5 проти номера колонки: {len(strong)} із {len(FEATURES)}")
for f, r in sorted(strong.items(), key=lambda kv: -abs(kv[1])):
    print(f"   {r:+.2f}  {f}")

print("\nDMSO всередині робочого діапазону, по колонках:")
print(D.groupby("Column")[COUNT].agg(mean="mean", sd="std", n="size").round(0).to_string())
rho_in = stats.spearmanr(D["Column"], D[COUNT])
print(f"нахил усередині діапазону: rho = {rho_in.statistic:+.2f}, p = {rho_in.pvalue:.2f}")
print("\nВИСНОВОК: по планшету градієнт великий і реальний, у робочому діапазоні 14-17")
print("він виходить на плато. Порівняння доз тут не є замаскованим градієнтом,")
print("але контролю в колонках 15-17 лише по дві лунки, тож потужність низька.")

probe.to_csv(RESULTS / "bonus_position_probe.csv", encoding="utf-8")

fig, ax = plt.subplots(figsize=(6.6, 3.4))
ax.errorbar(probe.index, probe["mean"], yerr=probe["sd"], marker="o", lw=1.2,
            capsize=3, color="0.35", label="поза діапазоном, обробки невідомі")
dd = D.groupby("Column")[COUNT].agg(["mean", "std"])
ax.errorbar(dd.index, dd["mean"], yerr=dd["std"], marker="s", lw=1.2, capsize=3,
            color="#1f77b4", label="DMSO у робочому діапазоні")
ax.axvspan(13.5, 17.5, color="#1f77b4", alpha=0.07)
ax.annotate("робочий діапазон", xy=(15.5, ax.get_ylim()[0]), xytext=(0, 6),
            textcoords="offset points", ha="center", fontsize=8, color="#1f77b4")
ax.set_xlabel("колонка планшета")
ax.set_ylabel("кількість клітин")
ax.set_title("Позиційний градієнт по планшеті виходить на плато до робочих колонок")
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(FIGS / "bonus_position.png", bbox_inches="tight")

# %% [markdown]
# ## 3. Профіль сполуки X
#
# Рахуємо z двома способами і дивимось, чи змінюються від цього висновки:
#
# * `z_all11` — центр і масштаб за всіма 11 контрольними лунками діапазону;
# * `z_colmatched` — центр за контрольними лунками тієї самої колонки (їх лише дві),
#   масштаб усе одно за всіма 11, бо на двох лунках оцінка розкиду не має сенсу.

# %%
mu_all, sd_all = D[FEATURES].mean(), D[FEATURES].std(ddof=1)
rows = []
for col, dose in DOSE_OF_COLUMN.items():
    xs = X[X.Column == col]
    mu_col = D[D.Column == col][FEATURES].mean()
    for f in FEATURES:
        rows.append({
            "feature": f,
            "channel": next((w for w in ("wv1", "wv3", "wv4", "wv5") if f.endswith(w)), "?"),
            "dose": dose,
            "mean_X": xs[f].mean(),
            "z_all11": (xs[f].mean() - mu_all[f]) / sd_all[f],
            "z_colmatched": (xs[f].mean() - mu_col[f]) / sd_all[f],
            "sd_across_3_reps": xs[f].std(ddof=1),
            "sd_ratio_to_dmso": xs[f].std(ddof=1) / sd_all[f],
        })
prof = pd.DataFrame(rows)
prof["direction"] = np.where(prof["z_all11"] > 0, "вгору", "вниз")
prof.to_csv(RESULTS / "bonus_X_profile.csv", index=False, encoding="utf-8")

for dose in DOSE_ORDER:
    sub = prof[prof.dose == dose].reindex(prof[prof.dose == dose]["z_all11"].abs().sort_values(ascending=False).index)
    print(f"\n--- {dose}, топ-6 за |z| ---")
    print(sub.head(6)[["feature", "z_all11", "z_colmatched", "sd_ratio_to_dmso"]].to_string(index=False))

print("\nчи змінює колонковий контроль знак z:")
flips = prof[np.sign(prof["z_all11"]) != np.sign(prof["z_colmatched"])]
print(flips.groupby("dose").size().reindex(DOSE_ORDER, fill_value=0).to_string())
for dose in DOSE_ORDER:
    s = prof[prof.dose == dose]
    print(f"   {dose}: rho рангів |z| між двома нормалізаціями = "
          f"{stats.spearmanr(s['z_all11'].abs(), s['z_colmatched'].abs()).statistic:+.2f}")

# %% [markdown]
# ## 4. Кількість клітин проти номінального рівня EC
#
# EC80, EC50 і EC20 визначені в **окремому** тесті життєздатності. Це інший endpoint,
# ніж кількість клітин у Cell Painting, тому прирівнювати їх не можна. Ми лише міряємо
# розбіжність і не вигадуємо їй пояснення.

# %%
cc = []
for col, dose in DOSE_OF_COLUMN.items():
    xs, dc = X[X.Column == col], D[D.Column == col]
    cc.append({"dose": dose, "X_mean": xs[COUNT].mean(), "X_sd": xs[COUNT].std(ddof=1),
               "pct_all11": 100 * xs[COUNT].mean() / D[COUNT].mean(),
               "pct_colmatched": 100 * xs[COUNT].mean() / dc[COUNT].mean(),
               "z_all11": (xs[COUNT].mean() - D[COUNT].mean()) / D[COUNT].std(ddof=1),
               "nominal_effect_pct": int(dose[2:])})
cnt = pd.DataFrame(cc).set_index("dose").reindex(DOSE_ORDER)
cnt["observed_reduction_pct"] = 100 - cnt["pct_all11"]
cnt["gap_to_nominal"] = cnt["nominal_effect_pct"] - cnt["observed_reduction_pct"]
print(cnt.round(1).to_string())
cnt.to_csv(RESULTS / "bonus_cellcount.csv", encoding="utf-8")
print("\nРозбіжність виміряна, не пояснена: причину з наявних даних встановити не можна.")

# %% [markdown]
# ## 5. Наскільки відтворюваний профіль на кожній дозі
#
# Критерій «чи збігається знак у трьох реплікатів» надто грубий: за чистого шуму
# ймовірність розбіжності знаків становить 1 − 2·(1/2)³ = 0.75, тобто близько
# трьох чвертей ознак «розбігаються» просто так. Тому дивимось на амплітуду
# й на узгодженість напрямку з найвищою дозою.

# %%
z80 = prof[prof.dose == "EC80"].set_index("feature")["z_all11"]
rep = []
for dose in DOSE_ORDER:
    s = prof[prof.dose == dose].set_index("feature")
    sign_mix = int((np.sign(s["z_all11"]) != np.sign(z80)).sum())
    rep.append({"dose": dose,
                "features_abs_z_gt2": int((s["z_all11"].abs() > 2).sum()),
                "max_abs_z": s["z_all11"].abs().max(),
                "median_abs_z": s["z_all11"].abs().median(),
                "median_sd_ratio_to_dmso": s["sd_ratio_to_dmso"].median(),
                "n_disagree_direction_with_EC80": sign_mix,
                "cosine_with_EC80": float(s["z_all11"] @ z80 /
                                          (np.linalg.norm(s["z_all11"]) * np.linalg.norm(z80)))})
reptbl = pd.DataFrame(rep).set_index("dose")
print(reptbl.round(2).to_string())
reptbl.to_csv(RESULTS / "bonus_replicate_consistency.csv", encoding="utf-8")
print(f"\nза чистого шуму очікувана частка ознак із розбіжним знаком: 0.75, "
      f"тобто {0.75*len(FEATURES):.0f} із {len(FEATURES)}")

# %% [markdown]
# ## 6. Проксі інтегрального сигналу ДНК на ядро
#
# Площа ядра зростає, середня інтенсивність ДНК падає. Якщо їхній добуток не
# змінюється, вміст ДНК на ядро той самий, а ядро просто більше.
#
# **Три застереження, без яких цей аргумент нечесний.**
#
# 1. Строго `mean(A·I) = mean(A)·mean(I) + Cov(A, I)`. Ми маємо лише усереднені по
#    лунці величини, тож добуток це **проксі**, а не вимірювання. На основному наборі,
#    де є `Total Intensity`, похибку такого проксі виміряно (ноутбук 2, розділ 10),
#    і вона там кілька відсотків. Але то інша лінія й інший препроцесинг.
# 2. Ми міряємо ДНК **на ядро**, а не на клітину. Багатоядерна клітина з двома
#    нормальними ядрами дає незмінну ДНК на ядро при подвоєній ДНК на клітину.
# 3. У цьому наборі `Nuclei Count` і `Cells Cell Count` збігаються до одиниці, тобто
#    кількість ядер на клітину тут **не вимірюється взагалі**. Отже багатоядерність
#    цими даними ні підтвердити, ні спростувати не можна.

# %%
AREA, INT = "Nuclei Area wv1", "Nuclei Intensity wv1"
prod_D = D[AREA] * D[INT]
print(f"{'доза':6} {'площа %':>9} {'інтенс. %':>10} {'добуток %':>11} {'z добутку':>10}")
for col, dose in DOSE_OF_COLUMN.items():
    xs = X[X.Column == col]
    pz = ((xs[AREA] * xs[INT]).mean() - prod_D.mean()) / prod_D.std(ddof=1)
    print(f"{dose:6} {100*xs[AREA].mean()/D[AREA].mean():9.1f} "
          f"{100*xs[INT].mean()/D[INT].mean():10.1f} "
          f"{100*(xs[AREA]*xs[INT]).mean()/prod_D.mean():11.1f} {pz:10.2f}")
print("\nz близький до нуля не доводить еквівалентність: це просто мала різниця,")
print("а межі еквівалентності ми не задавали.")

# %% [markdown]
# ## 7. Опис фенотипу
#
# ТЗ вимагає не лише клас, а й словесний опис того, що видно. Збираємо його з
# чисел вище, не додаючи нічого, чого в даних немає.

# %%
e80 = prof[prof.dose == "EC80"].set_index("feature")["z_all11"]
print(f"""ФЕНОТИП СПОЛУКИ X НА EC80, MDA-MB-231

Клітина помітно більша за площею проєкції: z = {e80['Cells Area wv5']:+.1f},
тобто {100*X[X.Column==15]['Cells Area wv5'].mean()/D['Cells Area wv5'].mean():.0f} % від контролю.

Ядро теж збільшене: z = {e80['Nuclei Area wv1']:+.1f},
{100*X[X.Column==15][AREA].mean()/D[AREA].mean():.0f} % від контролю,
при цьому середня інтенсивність ДНК падає до
{100*X[X.Column==15][INT].mean()/D[INT].mean():.0f} % (z = {e80['Nuclei Intensity wv1']:+.1f}).
Разом це означає, що хроматин розподілений по більшій площі рідше.

Дискретних структур у каналі ядерець і РНК на клітину більше:
z = {e80['Organelles 1 Org per Cell wv3']:+.1f}. У каналі мембрани, Гольджі
та актину теж більше: z = {e80['Organelles Org per Cell wv4']:+.1f}.

Кількість клітин знижена слабко: {cnt.loc['EC80','pct_all11']:.0f} % від контролю,
z = {e80['Nuclei Nuclei Count wv1']:+.1f}. Для концентрації, названої EC80,
це мало.

Фенотип дозозалежний: косинус профілю EC50 з профілем EC80 становить
{reptbl.loc['EC50','cosine_with_EC80']:+.2f}, тобто напрямок той самий за меншої
амплітуди. На EC20 косинус {reptbl.loc['EC20','cosine_with_EC80']:+.2f}, тобто
відтворюваного фенотипу там немає.

Коротко: велика сплощена клітина з великим розрідженим ядром, підвищеною
кількістю ядерцевих і мембранних структур, за майже збереженої проліферації.""")

# %% [markdown]
# ## 8. Таблиця доказів за класами механізмів
#
# Для кожного спостереження зазначаємо, яким класам воно суперечить, а яким ні.
# Жодного класу не виключаємо категорично там, де дані цього не дозволяють.

# %%
CLASSES = ["A антимітотики", "B HDAC", "C топоізомерази, ДНК",
           "D Aurora, PLK", "E mTOR, синтез білка"]
ev = [
    {"спостереження": "площа клітини різко зростає (z +12.7 на EC80)",
     "A": "суперечить: мітотичне округлення зменшує площу проєкції",
     "B": "узгоджується", "C": "узгоджується: сенесцентноподібне сплощення",
     "D": "узгоджується", "E": "суперечить: гальмування mTOR зменшує розмір клітини"},
    {"спостереження": "площа ядра зростає (z +9.0)",
     "A": "суперечить: очікувані конденсовані або фрагментовані ядра",
     "B": "узгоджується", "C": "узгоджується", "D": "узгоджується",
     "E": "радше суперечить"},
    {"спостереження": "середня інтенсивність ДНК падає (z -3.9)",
     "A": "суперечить", "B": "узгоджується: деконденсація хроматину",
     "C": "узгоджується", "D": "неінформативно", "E": "неінформативно"},
    {"спостереження": "проксі інтегральної ДНК на ядро не змінився (z -0.34)",
     "A": "неінформативно", "B": "узгоджується",
     "C": "НЕ виключає: пошкодження ДНК не зобов'язане підвищувати її вміст",
     "D": "НЕ виключає: багатоядерність зберігає ДНК на ядро, подвоюючи ДНК на клітину",
     "E": "неінформативно"},
    {"спостереження": "ядерець на клітину більше (z +5.7)",
     "A": "неінформативно", "B": "узгоджується", "C": "узгоджується",
     "D": "неінформативно",
     "E": "суперечить: гальмування синтезу білка зменшує ядерцеву активність"},
    {"спостереження": "кількість клітин лише 85.6% від контролю на EC80",
     "A": "суперечить: очікувана значна загибель", "B": "узгоджується: радше цитостатика",
     "C": "частково суперечить", "D": "частково суперечить", "E": "узгоджується"},
    {"спостереження": "кількість ядер на клітину не вимірюється (лічильники ідентичні)",
     "A": "неінформативно", "B": "неінформативно", "C": "неінформативно",
     "D": "КЛЮЧОВА ПРОГАЛИНА: саме цим тестом і відрізнявся б клас D",
     "E": "неінформативно"},
    {"спостереження": "текстурних ознак хроматину в наборі немає",
     "A": "неінформативно", "B": "прямого підтвердження деконденсації немає",
     "C": "неінформативно", "D": "неінформативно", "E": "неінформативно"},
    {"спостереження": "EC20 не дає відтворюваного фенотипу",
     "A": "неінформативно", "B": "неінформативно", "C": "неінформативно",
     "D": "неінформативно", "E": "неінформативно"},
]
evidence = pd.DataFrame(ev)
evidence.to_csv(RESULTS / "bonus_evidence.csv", index=False, encoding="utf-8")
for r in ev:
    print("\n*", r["спостереження"])
    for k in "ABCDE":
        print(f"    {k}: {r[k]}")

# %% [markdown]
# ## 9. Висновок
#
# Що з цих даних встановлюється:
#
# * **A, антимітотики, виключено.** Антимітотик дає конденсовані або фрагментовані
#   ядра й помітну загибель. Спостерігається протилежне: ядра збільшені (z +9.0),
#   середня щільність ДНК у них падає (z -3.9), а клітин лишається 85.6 % від
#   контролю на дозі, названій EC80.
# * **E, синтез білка або mTOR, виключено.** Пригнічення синтезу білка зменшує
#   ядерцеву активність і зменшує клітину. Тут ядерцевих структур на клітину
#   **більше** (z +5.7), а площа клітини зросла на 16 %.
# * **D, мітотичні кінази, не перевіряється взагалі.** Відрізнила б його
#   багатоядерність, а в цьому наборі `Nuclei Nuclei Count wv1` і
#   `Cells Cell Count wv5` збігаються до одиниці в кожній лунці. Кількість ядер на
#   клітину тут тотожно дорівнює одиниці за побудовою, тому клас D ці дані не
#   можуть ні підтвердити, ні спростувати.
#
# Лишаються **B, інгібітори HDAC** і **C, пошкодження ДНК із сенесценцією**.
#
# **Жодне спостереження в цих 19 ознаках їх не розводить, і ми цього не приховуємо.**
# Причина не в нестачі старанності, а в будові набору: тут немає ні текстурних
# ознак хроматину, ні маркера пошкодження ДНК, ні розподілу вмісту ДНК по клітинах.
# До того ж інгібування HDAC само здатне запускати сенесценцію, тому B і C можуть
# бути не двома гіпотезами, а двома стадіями одного процесу.
#
# Якщо треба назвати одну, ми називаємо **B**, і єдиний аргумент тут це масштаб:
# збільшення ядра на 8 % і клітини на 16 % за майже збереженої проліферації це
# помірна зміна, тоді як сенесцентний фенотип зазвичай виражений значно сильніше.
# Аргумент слабкий, бо точка в часі нам невідома, а на ранній точці сенесценція
# виглядала б так само помірно.
#
# Що розвело б B і C за один експеримент: ацетилювання гістонів H3 і H4 проти
# γH2AX або 53BP1. Для D потрібна кількість ядер на клітину й мікроядра, для
# плоїдності розподіл інтегрального сигналу ДНК по окремих клітинах.

# %%
fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True)
order = prof[prof.dose == "EC80"].set_index("feature")["z_all11"].abs().sort_values().index
colors = {"wv1": "#1f77b4", "wv3": "#2ca02c", "wv4": "#d62728", "wv5": "#9467bd"}
for ax, dose in zip(axes, DOSE_ORDER):
    s = prof[prof.dose == dose].set_index("feature").loc[order]
    ax.barh(range(len(order)), s["z_all11"],
            color=[colors[c] for c in s["channel"]])
    for v in (-2, 2):
        ax.axvline(v, color="0.6", lw=0.7, ls="--")
    ax.axvline(0, color="0.2", lw=0.8)
    ax.set_title(dose)
    ax.set_xlabel("z проти DMSO")
axes[0].set_yticks(range(len(order)),
                   [f.replace(" wv", "  wv") for f in order], fontsize=6)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
axes[2].legend(handles, ["ДНК wv1", "РНК, ядерця wv3", "мембрана, Гольджі, актин wv4",
                         "мітохондрії wv5"], fontsize=6, frameon=False, loc="lower right")
fig.suptitle("Профіль сполуки X за трьома концентраціями", fontsize=10)
fig.tight_layout()
fig.savefig(FIGS / "bonus_X_profile.png", bbox_inches="tight")
print("фігуру записано")
