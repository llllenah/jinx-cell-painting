# %% [markdown]
# # Winter Omics Hackathon, трек Enamine
# ## Ноутбук 2 з 3: основне завдання
#
# Команда JINX. Планшет 4T1.
#
# Warm-up виконано в ноутбуці 1 строго за ТЗ. Тут починаються наші методичні рішення.
# Кожне обґрунтовується поруч, і для кожного перевіряється, наскільки висновок від нього залежить.
#
# Чотири питання ТЗ:
#
# 1. Кількісна міра відмінності умови від контролю і чому саме така.
# 2. Як міра змінюється з концентрацією, чи монотонно, і якщо ні, то чому.
# 3. Які ознаки й клітинні структури зумовлюють зміни, і чи збігаються вони між сполуками.
# 4. Чи можна за профілем розрізнити сполуки, і з якою надійністю.
#
# Ноутбук самодостатній і не залежить від ноутбука 1.

# %%
import itertools
import pathlib
import sys
import urllib.request
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

RANDOM_SEED = 0
DATA, RESULTS = pathlib.Path("data"), pathlib.Path("results")
FIGS = RESULTS / "figures"
for p in (DATA / "main-task", RESULTS, FIGS):
    p.mkdir(parents=True, exist_ok=True)

MAIN_CSV = DATA / "main-task" / "CP_4T1summary_by_well_raw_data_main_task.csv"
if not MAIN_CSV.exists():
    urllib.request.urlretrieve(
        "https://drive.google.com/uc?export=download&id=1DUcBlU2IqjcMqaCbD5fOm7C6X7aTI3kr", MAIN_CSV)

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})

CONDITIONS = {
    "B": ("DMSO", "0.1%"),
    "C": ("Piperine", "EC90"), "D": ("Piperine", "EC50"), "E": ("Piperine", "EC20"),
    "F": ("Cmpd 1", "EC90"),   "G": ("Cmpd 1", "EC50"),   "H": ("Cmpd 1", "EC20"),
    "I": ("Cmpd 2", "EC90"),   "J": ("Cmpd 2", "EC50"),   "O": ("Cmpd 2", "EC20"),
    "L": ("Cmpd 3", "EC90"),   "M": ("Cmpd 3", "EC50"),   "N": ("Cmpd 3", "EC20"),
}
META = ["Row", "Column", "WELL LABEL", "Z", "T", "Plate ID"]
COUNT = "Nuclei Nuclei Count wv1"
COMPOUNDS = ["Piperine", "Cmpd 1", "Cmpd 2", "Cmpd 3"]
DOSES = ["EC20", "EC50", "EC90"]
CONDITION_ORDER = ["DMSO 0.1%"] + [f"{c} {d}" for c in COMPOUNDS for d in DOSES]

df = pd.read_csv(MAIN_CSV)
FEATURES = [c for c in df.columns if c not in META]
df["compound"] = df["Row"].map(lambda r: CONDITIONS[r][0])
df["dose"] = df["Row"].map(lambda r: CONDITIONS[r][1])
df["condition"] = df["compound"] + " " + df["dose"]
IS_DMSO = (df["condition"] == "DMSO 0.1%").to_numpy()
TREATED = [c for c in CONDITION_ORDER if c != "DMSO 0.1%"]
well_idx = np.arange(len(df))


def select_features(X, is_ctrl, corr_threshold=0.95, cv_threshold=0.1):
    """Три фільтри кроку 2 ТЗ. Жодної мітки сполуки не використовує."""
    var_all = X.var(ddof=1)
    keep = var_all[var_all > 0].index.tolist()
    ctrl = X.loc[is_ctrl, keep]
    cv = 100 * ctrl.std(ddof=1) / ctrl.mean().abs()
    keep = cv[(cv > cv_threshold) & np.isfinite(cv)].index.tolist()
    corr = X[keep].corr().abs().to_numpy()
    mask = np.zeros(len(keep), dtype=bool)
    for j in range(len(keep)):
        if not np.any(mask & (corr[j] > corr_threshold)):
            mask[j] = True
    return [f for f, k in zip(keep, mask) if k]


def zscore(X, feats, is_ctrl):
    ctrl = X.loc[is_ctrl, feats]
    return (X[feats] - ctrl.mean()) / ctrl.std(ddof=1)


# Усі перестановки міток сполук у межах рівнів дози. Мітки на EC20 лишаємо на місці:
# глобальне перейменування класів нічого не змінює, тому (4!)^2 = 576 перестановок
# вичерпують простір, і випадкова вибірка не потрібна.
all_perm = []
for p50 in itertools.permutations(COMPOUNDS):
    for p90 in itertools.permutations(COMPOUNDS):
        lab = {}
        for src, perm in zip(DOSES, [COMPOUNDS, p50, p90]):
            for c0, c1 in zip(COMPOUNDS, perm):
                lab[f"{c0} {src}"] = c1
        all_perm.append(lab)

SELECTED = select_features(df[FEATURES], IS_DMSO)
Z = zscore(df[FEATURES], SELECTED, IS_DMSO)
profiles = Z.groupby(df["condition"]).median().reindex(CONDITION_ORDER)
print(f"ознак після відбору: {len(SELECTED)} із {len(FEATURES)}")

# %% [markdown]
# ## 0. Скільки насправді варта оцінка контрольної дисперсії
#
# Уся нормалізація спирається на **чотири** контрольні лунки, тобто три ступені свободи
# на кожну з 108 ознак. За припущення нормальності 95 % довірчий інтервал для
# справжнього стандартного відхилення це приблизно від 0.57·s до 3.73·s.
#
# Це означає, що кожен наш z має невизначеність масштабу майже вдвічі в обидва боки.
# Жоден подальший аналіз цього не усуває, тому ставимо число на початок, а не в кінець.

# %%
n_ctrl = int(IS_DMSO.sum())
dfree = n_ctrl - 1
lo = np.sqrt(dfree / stats.chi2.ppf(0.975, dfree))
hi = np.sqrt(dfree / stats.chi2.ppf(0.025, dfree))
print(f"контрольних лунок: {n_ctrl}, ступенів свободи: {dfree}")
print(f"95% інтервал для справжнього sigma: від {lo:.2f}·s до {hi:.2f}·s")

# Який нуль у критерію |z| > 2, якщо контрольна дисперсія оцінена за 4 лунками?
rng = np.random.default_rng(RANDOM_SEED)
sim = rng.standard_normal((200_000, n_ctrl + 4))
ctrl_s, trt_s = sim[:, :n_ctrl], sim[:, n_ctrl:]
zs = (trt_s - ctrl_s.mean(axis=1, keepdims=True)) / ctrl_s.std(axis=1, ddof=1, keepdims=True)
print(f"\nP(|z| > 2) для ОДНІЄЇ лунки за нульової гіпотези: {(np.abs(zs) > 2).mean():.3f}")
print(f"P(|медіана z по 4 реплікатах| > 2) за нульової гіпотези: "
      f"{(np.abs(np.median(zs, axis=1)) > 2).mean():.4f}")
print("для порівняння, наївне очікування з нормального розподілу: 0.046")
print("Висновок: поріг |z|>2 на рівні окремої лунки НЕ означає 5% хибних спрацювань.")

# %% [markdown]
# ## 1. Шумовий поріг для метрики відтворюваності
#
# Спокуслива помилка: узяти відтворюваність контролю як емпіричний шумовий поріг.
# Так робити не можна. Контрольні лунки самі задають центр нормалізації, тому
# для кожної ознаки сума їхніх z дорівнює нулю, що **примусово** створює
# від'ємну кореляцію між контрольними профілями з характерним масштабом -1/(n-1).
#
# Щоб отримати чесний поріг, нормалізуємо кожну контрольну лунку проти трьох інших
# (leave-one-out), і тільки тоді рахуємо попарні кореляції.

# %%
def median_pairwise_r(rows):
    return float(np.median([np.corrcoef(rows[i], rows[j])[0, 1]
                            for i, j in combinations(range(len(rows)), 2)]))


naive = median_pairwise_r(Z[IS_DMSO].to_numpy())
ctrl_pos = well_idx[IS_DMSO]
loo_rows = []
for i in ctrl_pos:
    others = np.setdiff1d(ctrl_pos, [i])
    mu = df[FEATURES].iloc[others][SELECTED].mean()
    sd = df[FEATURES].iloc[others][SELECTED].std(ddof=1)
    loo_rows.append(((df[FEATURES].iloc[i][SELECTED] - mu) / sd).to_numpy())
loo = median_pairwise_r(np.vstack(loo_rows))

print(f"відтворюваність DMSO, наївно (центр по тих самих лунках): {naive:+.3f}")
print(f"очікуваний артефакт центрування -1/(n-1):                 {-1/(n_ctrl-1):+.3f}")
print(f"відтворюваність DMSO з leave-one-out нормалізацією:       {loo:+.3f}")
print("\nПерше число подавати як шумовий поріг НЕ МОЖНА: це наслідок центрування.")

repro = pd.Series({c: median_pairwise_r(Z[(df['condition'] == c).to_numpy()].to_numpy())
                   for c in CONDITION_ORDER}).reindex(CONDITION_ORDER)

# %% [markdown]
# ## 2. Позиційний ефект
#
# Кожна умова займає цілий рядок, контроль лише в рядку B. Тому **ефект рядка і ефект
# сполуки не розділяються в принципі**, і жоден аналіз цього не виправить.
#
# Ефект колонки перевірити можна, бо реплікати стоять у колонках 2–5. Перевіряємо
# не лише монотонний тренд, а й нелінійні форми, і формулюємо результат як
# «не знайшли доказів», а не «ефекту немає».

# %%
ctrl_sorted = df[IS_DMSO].sort_values("Column")
vals = ctrl_sorted[SELECTED].to_numpy()
d = np.diff(vals, axis=0)
mono_obs = (np.all(d > 0, axis=0) | np.all(d < 0, axis=0)).mean()
ushape = ((vals[1:3].mean(axis=0) - vals[[0, 3]].mean(axis=0)) > 0)
edge = np.abs(vals[[0, 3]].mean(axis=0) - vals[1:3].mean(axis=0))

perms = np.array([np.diff(vals[list(p)], axis=0) for p in itertools.permutations(range(4))])
null_mono = np.array([(np.all(x > 0, axis=0) | np.all(x < 0, axis=0)).mean() for x in perms])
print("монотонний тренд по колонках у контролі")
print(f"   спостережено {100*mono_obs:.1f}%, повний нуль по всіх 24 перестановках "
      f"{100*null_mono.mean():.1f}%, p = {(null_mono >= mono_obs).mean():.3f}")

centred = df.groupby("Row")[SELECTED].transform(lambda s: s - s.mean())
rho = np.array([stats.spearmanr(df["Column"], centred[f]).statistic for f in SELECTED])
print(f"\nкореляція з номером колонки після центрування всередині рядка:")
for t in (0.3, 0.5, 0.7):
    print(f"   |rho| > {t}: {(np.abs(rho) > t).sum():3d} із {len(SELECTED)}")
print(f"   середнє {rho.mean():+.3f}, медіана {np.median(rho):+.3f}")

# крайовий ефект: колонки 2 і 5 проти 3 і 4, у контролі
t_edge, p_edge = stats.ttest_rel(vals[[0, 3]].mean(axis=0), vals[1:3].mean(axis=0))
print(f"\nкрайові колонки (2,5) проти внутрішніх (3,4) у контролі: t = {t_edge:+.2f}, p = {p_edge:.3f}")
print(f"U-подібна форма у {100*ushape.mean():.1f}% ознак (за чистого шуму очікується 50%)")

pd.DataFrame({"feature": SELECTED, "spearman_rho_vs_column": rho}).to_csv(
    RESULTS / "main_column_effect.csv", index=False, encoding="utf-8")
print("\nФОРМУЛЮВАННЯ: доказів колонкового ефекту не знайдено жодним із трьох тестів.")
print("Це не те саме, що доведена відсутність ефекту: потужність на 4 лунках мала.")

# %% [markdown]
# ## 3. Розділення умов відносно технічного розкиду
#
# Регресію ознак на кількість клітин у основний шлях не беремо: кількість клітин
# сама є ефектом сполуки, і регресія зріже частину справжнього сигналу.
#
# Замість неї рахуємо відношення міжумовної дисперсії до внутрішньоумовної, тобто
# ANOVA-подібну F-статистику. Це **не** чистий сигнал проти шуму: чисельник містить
# і біологію, і позицію на планшеті, бо вони тут не розділяються. Тому називаємо
# величину так, як вона є: condition-to-replicate variance ratio.

# %%
g = Z.groupby(df["condition"])
k, n_rep = len(CONDITION_ORDER), 4
ms_between = g.mean().var(ddof=1) * n_rep
ms_within = g.var(ddof=1).mean()
F = (ms_between / ms_within).replace([np.inf, -np.inf], np.nan)

ratio = pd.DataFrame({"feature": SELECTED, "F_condition_vs_replicate": F.to_numpy()}
                     ).sort_values("F_condition_vs_replicate", ascending=False)
ratio.to_csv(RESULTS / "main_feature_variance_ratio.csv", index=False, encoding="utf-8")
print(ratio["F_condition_vs_replicate"].describe().round(1).to_string())
print(f"\nознак із F >= 10: {(F >= 10).sum()} із {len(SELECTED)}")
print("топ-8:")
print(ratio.head(8).to_string(index=False))

# прогін без лічильників клітин і сумарних вимірювань
density = [f for f in SELECTED if "Count" in f or "Total" in f or "per Cell" in f or "with Org" in f]
NO_COUNT = [f for f in SELECTED if f not in density]
print(f"\nознак, прямо залежних від кількості об'єктів: {len(density)}; лишається {len(NO_COUNT)}")

# %% [markdown]
# ## 4. Міра відмінності від контролю
#
# Після z-нормалізації проти DMSO середній контрольний вектор нульовий **за побудовою**,
# тому косинусна відстань до центроїда контролю не визначена і як міра сили ефекту не годиться.
# Косинус лишаємо тільки для порівняння оброблених умов між собою.
#
# Беремо три міри різної природи. Їхня узгодженість це перевірка стійкості до вибору
# функції агрегації, а **не** незалежне підтвердження результату: усі три спираються
# на ту саму нестабільну оцінку контрольної дисперсії.

# %%
eff = pd.DataFrame({
    "rms_z": np.sqrt((profiles ** 2).mean(axis=1)),
    "frac_abs_z_gt2": (profiles.abs() > 2).mean(axis=1),
    "median_abs_z": profiles.abs().median(axis=1),
    "rms_z_no_count": np.sqrt((profiles[NO_COUNT] ** 2).mean(axis=1)),
})
eff["reproducibility"] = repro
eff["mean_cells"] = df.groupby("condition")[COUNT].mean().reindex(CONDITION_ORDER)
eff["pct_of_dmso"] = 100 * eff["mean_cells"] / eff.loc["DMSO 0.1%", "mean_cells"]
print(eff.round(3).to_string())

tr = eff.drop(index="DMSO 0.1%")
print("\nузгодженість ранжування умов між мірами (Spearman):")
for a, b in combinations(["rms_z", "frac_abs_z_gt2", "median_abs_z", "rms_z_no_count"], 2):
    print(f"   {a} vs {b}: {stats.spearmanr(tr[a], tr[b]).statistic:+.3f}")
eff.to_csv(RESULTS / "main_effect_measures.csv", encoding="utf-8")

# %% [markdown]
# ## 5. Доза і монотонність
#
# Три точки на сполуку, тому коефіцієнт кореляції по дозах не рахуємо: він не може
# дати значущості ні за якого результату. Дивимось знак обох переходів і узгодженість
# між мірами.
#
# Там, де монотонності немає, перевіряємо чотири альтернативи перш ніж казати «біологія»:
#
# * артефакт медіанної агрегації: `RMS(median z)` проти `median(RMS z)` по лунках;
# * вплив однієї лунки: leave-one-replicate-out;
# * зміна **напрямку** фенотипу, а не його ослаблення: проєкція `a = z90·z50 / ||z50||²`
#   і косинус між дозами;
# * нестабільність нормалізації.

# %%
rows = []
for cmp_ in COMPOUNDS:
    for m in ["rms_z", "frac_abs_z_gt2", "median_abs_z", "rms_z_no_count"]:
        v = [eff.loc[f"{cmp_} {d}", m] for d in DOSES]
        rows.append({"compound": cmp_, "measure": m, "EC20": v[0], "EC50": v[1], "EC90": v[2],
                     "monotone_up": bool(v[0] < v[1] < v[2])})
mono = pd.DataFrame(rows)
mono.to_csv(RESULTS / "main_dose_monotonicity.csv", index=False, encoding="utf-8")
ok = mono.groupby("compound")["monotone_up"].all()
print("монотонне зростання за всіма мірами:", ", ".join(ok[ok].index) or "жодної")
print("без монотонності:", ", ".join(ok[~ok].index) or "жодної")

print("\nрозбір умов без монотонності:")
for cmp_ in ok[~ok].index:
    print(f"\n--- {cmp_} ---")
    for dose in DOSES:
        sel = (df["condition"] == f"{cmp_} {dose}").to_numpy()
        zw = Z[sel].to_numpy()
        rms_of_median = np.sqrt((np.median(zw, axis=0) ** 2).mean())
        median_of_rms = np.median(np.sqrt((zw ** 2).mean(axis=1)))
        cells = df.loc[sel, COUNT]
        print(f"  {dose}: RMS(медіани) {rms_of_median:6.2f}   медіана(RMS по лунках) {median_of_rms:6.2f}"
              f"   клітин {cells.mean():6.0f} (CV {100*cells.std()/cells.mean():4.1f}%)")
        per_well = ", ".join(f"{v:.1f}" for v in np.sqrt((zw ** 2).mean(axis=1)))
        print(f"        RMS окремих лунок: {per_well}")
    z50 = profiles.loc[f"{cmp_} EC50"].to_numpy()
    z90 = profiles.loc[f"{cmp_} EC90"].to_numpy()
    a = float(z90 @ z50 / (z50 @ z50))
    cosang = float(z90 @ z50 / (np.linalg.norm(z90) * np.linalg.norm(z50)))
    resid = np.linalg.norm(z90 - a * z50) / np.linalg.norm(z90)
    print(f"  проєкція EC90 на напрямок EC50: a = {a:.2f}, косинус = {cosang:+.2f}, "
          f"частка залишку = {resid:.2f}")
    print("  a < 1 за високого косинуса означає ослаблення того самого фенотипу;")
    print("  низький косинус означав би появу іншого фенотипу.")
    # leave-one-replicate-out на EC90
    sel90 = well_idx[(df["condition"] == f"{cmp_} EC90").to_numpy()]
    loo_rms = [np.sqrt((np.median(Z.iloc[np.setdiff1d(sel90, [i])].to_numpy(), axis=0) ** 2).mean())
               for i in sel90]
    print(f"  leave-one-replicate-out RMS на EC90: " + ", ".join(f"{v:.1f}" for v in loo_rms))

# %% [markdown]
# ## 6. Схожість сполук між собою

# %%
P = profiles.loc[TREATED].to_numpy()
cos = pd.DataFrame((P / np.linalg.norm(P, axis=1, keepdims=True)) @
                   (P / np.linalg.norm(P, axis=1, keepdims=True)).T,
                   index=TREATED, columns=TREATED)
cos.to_csv(RESULTS / "main_cosine_similarity.csv", encoding="utf-8")
print(cos.round(2).to_string())
same = [cos.loc[a, b] for a, b in combinations(TREATED, 2)
        if a.rsplit(" ", 1)[0] == b.rsplit(" ", 1)[0]]
diff = [cos.loc[a, b] for a, b in combinations(TREATED, 2)
        if a.rsplit(" ", 1)[0] != b.rsplit(" ", 1)[0]]
print(f"\nнаївно, всередині сполуки: медіана {np.median(same):+.3f} (n={len(same)})")
print(f"наївно, між сполуками:     медіана {np.median(diff):+.3f} (n={len(diff)})")

# %% [markdown]
# Наївне порівняння вище **некоректне**, і це варто побачити явно. Пари всередині
# сполуки це завжди різні дози, бо одна сполука має по одній умові на дозу. А серед
# пар між сполуками є 18 пар **однакової** дози. Якщо однакова доза сама собою дає
# схожий фенотип, міжсполукова група отримує перевагу просто за складом.
#
# Коректне порівняння робиться окремо в межах кожної комбінації доз.

# %%
def dose_of(c):
    return c.rsplit(" ", 1)[1]


def cmp_of(c):
    return c.rsplit(" ", 1)[0]


print(f"{'комбінація доз':16} {'всередині':>12} {'між':>10} {'різниця':>9}  n_within n_between")
diffs = []
for d1, d2 in combinations(DOSES, 2):
    w = [cos.loc[a, b] for a, b in combinations(TREATED, 2)
         if {dose_of(a), dose_of(b)} == {d1, d2} and cmp_of(a) == cmp_of(b)]
    btw = [cos.loc[a, b] for a, b in combinations(TREATED, 2)
           if {dose_of(a), dose_of(b)} == {d1, d2} and cmp_of(a) != cmp_of(b)]
    diffs.append(np.mean(w) - np.mean(btw))
    print(f"{d1}-{d2:11} {np.mean(w):12.3f} {np.mean(btw):10.3f} "
          f"{np.mean(w)-np.mean(btw):+9.3f}  {len(w):8d} {len(btw):9d}")
T_obs = float(np.mean(diffs))
print(f"\nстатистика T (середня різниця по трьох комбінаціях): {T_obs:+.4f}")


def T_stat(label):
    out = []
    for d1, d2 in combinations(DOSES, 2):
        w, btw = [], []
        for a, b in combinations(TREATED, 2):
            if {dose_of(a), dose_of(b)} != {d1, d2}:
                continue
            (w if label[a] == label[b] else btw).append(cos.loc[a, b])
        out.append(np.mean(w) - np.mean(btw))
    return float(np.mean(out))


perm_T = np.array([T_stat(lab) for lab in all_perm])
p_T = (perm_T >= T_obs).mean()
print(f"точний нуль по 576 перестановках: середнє {perm_T.mean():+.4f}, "
      f"95-й процентиль {np.percentile(perm_T, 95):+.4f}, одностороннє p = {p_T:.4f}")
print("\nПри дозово узгодженому порівнянні перевага всередині сполуки, якщо вона є,")
print("не відрізняється від того, що дає випадкове перейменування сполук.")

# %% [markdown]
# ## 7. Чи можна розрізнити сполуки
#
# **Основна перевірка на рівні умов, а не лунок.** Чотири лунки однієї умови стоять
# поруч в одному рядку і не є незалежними експериментальними одиницями, тому
# точність на 48 лунках відповідає на питання «чи впізнаємо нову технічну репліку
# вже відомої умови», а не на питання ТЗ.
#
# Тримаємо цілий рівень EC: класифікатор ніколи не бачив цієї дози для жодної сполуки.
# Дванадцять профілів умов, чотири класи, випадковий орієнтир 25 %.
#
# Відбір ознак **не використовує мітки сполук**, тому для кожного з трьох фолдів він
# рахується один раз і той самий застосовується і до справжніх міток, і до всіх
# перестановок. Так спостережене й нуль проходять ідентичну процедуру.
#
# Перестановок усього (4!)³ = 13824, а з точністю до глобального перейменування класів
# достатньо зафіксувати один рівень, тобто (4!)² = 576. Перебираємо їх **усі точно**.

# %%
fold_feats = {}
for dose in DOSES:
    hold = (df["dose"] == dose).to_numpy() & ~IS_DMSO
    fit_rows = well_idx[~hold]
    fold_feats[dose] = select_features(df[FEATURES].iloc[fit_rows], IS_DMSO[fit_rows])
    print(f"фолд '{dose}': відібрано {len(fold_feats[dose])} ознак на навчальній частині")


# Нормалізація і профілі від міток сполук не залежать, тому рахуємо їх один раз на фолд
# і перевикористовуємо для справжніх міток і для всіх перестановок. Так спостережене
# значення і нуль проходять ідентичну процедуру.
fold_profiles = {d: zscore(df[FEATURES], fold_feats[d], IS_DMSO)
                 .groupby(df["condition"]).median() for d in DOSES}


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def lodo_condition_accuracy(label_of_condition, metric="euclidean"):
    """Точність на рівні умов. label_of_condition: умова -> сполука.

    metric='euclidean' враховує і напрямок, і амплітуду профілю.
    metric='cosine' працює лише з напрямком: профілі нормуються на одиничну довжину.
    Другий варіант чесніший для питання ТЗ, бо амплітуда тут це переважно доза,
    а доза у цій схемі якраз і винесена в тестовий фолд.
    """
    correct = 0
    for dose in DOSES:
        prof = fold_profiles[dose]
        train = [c for c in TREATED if not c.endswith(dose)]
        test = [c for c in TREATED if c.endswith(dose)]
        classes = sorted({label_of_condition[c] for c in train})
        vecs = {c: (unit(prof.loc[c].to_numpy()) if metric == "cosine" else prof.loc[c].to_numpy())
                for c in TREATED}
        cent = np.vstack([np.mean([vecs[c] for c in train if label_of_condition[c] == k], axis=0)
                          for k in classes])
        if metric == "cosine":
            cent = np.vstack([unit(r) for r in cent])
        for c in test:
            score = (-(vecs[c] @ cent.T) if metric == "cosine"
                     else ((vecs[c] - cent) ** 2).sum(axis=1))
            correct += (classes[int(score.argmin())] == label_of_condition[c])
    return correct / len(TREATED)


true_label = {c: c.rsplit(" ", 1)[0] for c in TREATED}
summary = {}
for metric in ("euclidean", "cosine"):
    obs_m = lodo_condition_accuracy(true_label, metric)
    perm_m = np.array([lodo_condition_accuracy(lab, metric) for lab in all_perm])
    p_m = (perm_m >= obs_m).mean()
    summary[metric] = (obs_m, perm_m.mean(), np.percentile(perm_m, 95), p_m)
    print(f"\nметрика {metric}: точність {obs_m:.3f} ({int(round(obs_m*12))}/12), "
          f"нуль {perm_m.mean():.3f}, 95-й процентиль {np.percentile(perm_m, 95):.3f}, "
          f"точне p = {p_m:.4f}  ({len(all_perm)} перестановок)")

obs, _, _, p_val = summary["cosine"]
perm_acc = np.array([lodo_condition_accuracy(lab, "cosine") for lab in all_perm])
print("\nОсновною вважаємо косинусну метрику: амплітуда профілю це переважно доза,")
print("а доза у цій схемі винесена в тестовий фолд, тому евклідова відстань її і міряє.")

# %% [markdown]
# ### 7.1 Чутливість: а якщо прибрати EC20
#
# Косинусна нормалізація має неприємну властивість: слабкий шумовий вектор після
# ділення на власну довжину стає повноцінним напрямком і входить у центроїд з тією
# самою вагою, що й сильний відтворюваний профіль. А EC20 це рівно ті чотири умови,
# які провалили критерій відтворюваності в warm-up.
#
# Тому повторюємо класифікацію лише на EC50 і EC90: навчання на одному рівні,
# перевірка на іншому, 8 прогнозів, точний нуль з 24 перестановок.
#
# **Це рішення ухвалене після перегляду даних**, тому результат нижче має статус
# додаткового exploratory-аналізу, а не запланованої перевірки.

# %%
TWO = ["EC50", "EC90"]
pairs = [c for c in TREATED if dose_of(c) in TWO]


def two_level_accuracy(label, metric="cosine"):
    correct = 0
    for test_dose in TWO:
        train_dose = [d for d in TWO if d != test_dose][0]
        prof = fold_profiles[test_dose]
        vecs = {c: (unit(prof.loc[c].to_numpy()) if metric == "cosine"
                    else prof.loc[c].to_numpy()) for c in pairs}
        tr = [c for c in pairs if dose_of(c) == train_dose]
        classes = sorted({label[c] for c in tr})
        cent = np.vstack([np.mean([vecs[c] for c in tr if label[c] == k], axis=0)
                          for k in classes])
        if metric == "cosine":
            cent = np.vstack([unit(r) for r in cent])
        for c in [c for c in pairs if dose_of(c) == test_dose]:
            score = (-(vecs[c] @ cent.T) if metric == "cosine"
                     else ((vecs[c] - cent) ** 2).sum(axis=1))
            correct += (classes[int(score.argmin())] == label[c])
    return correct / len(pairs)


two_perm = []
for p90 in itertools.permutations(COMPOUNDS):
    lab = {f"{c} EC50": c for c in COMPOUNDS}
    lab.update({f"{c0} EC90": c1 for c0, c1 in zip(COMPOUNDS, p90)})
    two_perm.append(lab)

for metric in ("euclidean", "cosine"):
    o = two_level_accuracy(true_label, metric)
    pn = np.array([two_level_accuracy(l, metric) for l in two_perm])
    print(f"лише EC50 і EC90, {metric}: {o:.3f} ({int(round(o*8))}/8), "
          f"нуль {pn.mean():.3f}, точне p = {(pn >= o).mean():.4f}  ({len(two_perm)} перестановок)")

# %% [markdown]
# ### 7.2 Яку різницю цей тест узагалі здатен побачити
#
# Відсутність доказів відмінності це не доказ відсутності відмінності. Щоб не
# підміняти одне одним, рахуємо, яка точність узагалі була б значущою.
#
# Спрощена модель із 12 незалежними прогнозами й біноміальним нулем 0.25 дає
# критичне значення й потужність нижче. Прогнози насправді залежні через спільний
# контроль і перекриття навчальних фолдів, тому це **ілюстрація масштабу проблеми**,
# а не оцінка потужності нашого пермутаційного тесту.

# %%
n_pred = len(TREATED)
crit = next(k for k in range(n_pred + 1) if stats.binom.sf(k - 1, n_pred, 0.25) <= 0.05)
print(f"прогнозів: {n_pred}, нуль 0.25, одностороння alpha 0.05")
print(f"для значущості потрібно щонайменше {crit}/{n_pred} = {crit/n_pred:.1%}")
print("\nпотужність спрощеної біноміальної моделі:")
for true_acc in (0.35, 0.40, 0.50, 0.60, 0.70, 0.80):
    print(f"   справжня точність {true_acc:.0%}: потужність "
          f"{stats.binom.sf(crit - 1, n_pred, true_acc):.1%}")
print("\nОтже навіть удвічі кращий за випадок класифікатор цей тест побачив би")
print("менш ніж у половині випадків. Формулювання висновку має це враховувати.")

# допоміжна перевірка на рівні лунок
pred, truth = [], []
for dose in DOSES:
    f = fold_feats[dose]
    z = zscore(df[FEATURES], f, IS_DMSO)
    hold = (df["dose"] == dose).to_numpy() & ~IS_DMSO
    tr_i, te_i = well_idx[~hold & ~IS_DMSO], well_idx[hold]
    classes = sorted(set(df["compound"].iloc[tr_i]))
    cent = np.vstack([z.iloc[tr_i][df["compound"].iloc[tr_i] == c].mean().to_numpy() for c in classes])
    for i in te_i:
        dist = ((z.iloc[i].to_numpy() - cent) ** 2).sum(axis=1)
        pred.append(classes[int(dist.argmin())])
        truth.append(df["compound"].iloc[i])
acc_well = np.mean(np.array(pred) == np.array(truth))
print(f"\nдопоміжно, на рівні лунок: {acc_well:.3f} ({int(acc_well*48)}/48)")
cm = pd.crosstab(pd.Series(truth, name="справжня"), pd.Series(pred, name="прогноз"))
print(cm.to_string())
cm.to_csv(RESULTS / "main_confusion_lodo.csv", encoding="utf-8")
pd.Series(perm_acc).value_counts().sort_index().rename("count").rename_axis(
    "accuracy").to_csv(RESULTS / "main_permutation_null.csv", encoding="utf-8")
pd.DataFrame({"condition_level_accuracy": [obs], "n_permutations": [len(all_perm)],
              "perm_mean": [perm_acc.mean()], "perm_p95": [np.percentile(perm_acc, 95)],
              "exact_p_value": [p_val], "well_level_accuracy": [acc_well]}).to_csv(
    RESULTS / "main_classification.csv", index=False, encoding="utf-8")

# %% [markdown]
# ## 8. Чутливість до методичних рішень

# %%
base_rank = eff.drop(index="DMSO 0.1%")["rms_z"].rank()


def rank_corr(feats, is_ctrl):
    z = zscore(df[FEATURES], feats, is_ctrl)
    e = np.sqrt((z.groupby(df["condition"]).median().reindex(TREATED) ** 2).mean(axis=1))
    return stats.spearmanr(e.rank(), base_rank).statistic, e.idxmax()


print("поріг кореляційного фільтра:")
for thr in (0.90, 0.95, 0.99):
    f = select_features(df[FEATURES], IS_DMSO, corr_threshold=thr)
    r, top = rank_corr(f, IS_DMSO)
    print(f"   |r|>{thr}: {len(f):3d} ознак, rho рангів {r:+.3f}, найсильніша {top}")

print("\nвиключення однієї контрольної лунки:")
for drop in ctrl_pos:
    m = IS_DMSO.copy()
    m[drop] = False
    f = select_features(df[FEATURES], m)
    r, top = rank_corr(f, m)
    print(f"   без {df['WELL LABEL'].iloc[drop]}: {len(f):3d} ознак, rho {r:+.3f}, найсильніша {top}")

print("\nрегуляризована контрольна дисперсія (s -> sqrt(s^2 + lambda^2), lambda = медіана s):")
ctrl = df[FEATURES].loc[IS_DMSO, SELECTED]
s = ctrl.std(ddof=1)
zr = (df[FEATURES][SELECTED] - ctrl.mean()) / np.sqrt(s ** 2 + s.median() ** 2)
er = np.sqrt((zr.groupby(df["condition"]).median().reindex(TREATED) ** 2).mean(axis=1))
print(f"   rho рангів до базових: {stats.spearmanr(er.rank(), base_rank).statistic:+.3f}")

# %% [markdown]
# ## 9. Які клітинні структури змінюються
#
# Канал wv4 охоплює плазматичну мембрану, апарат Гольджі й актиновий цитоскелет
# **разом**, тому приписувати його зміни лише актину не можна.
#
# Груповий RMS приховує напрямок змін, тому поруч подаємо провідні окремі ознаки зі знаком.

# %%
CHANNEL = {"wv1": "ДНК (wv1)", "wv2": "ЕР (wv2)", "wv3": "РНК, ядерця (wv3)",
           "wv4": "мембрана, Гольджі, актин (wv4)", "wv5": "мітохондрії (wv5)"}
SHAPE = ("Area", "Perimeter", "Form Factor", "Elongation", "Compactness", "Chord Ratio",
         "Gyration Radius", "Displacement", "Diameter", "Fiber")
TEXTURE = ("Entropy", "Energy", "Non-uniformity", "Nonuniformity", "Run Length",
           "Emphasis", "Contrast", "Homogeneity", "Correlation")
COUNTY = ("Count", "per Cell", "with Org")


def parse(f):
    ch = next((CHANNEL[w] for w in CHANNEL if f.endswith(w)), "інше")
    obj = next((o for o in ("Nuclei", "Cells", "Organelles") if f.startswith(o)), "інше")
    kind = ("кількість" if any(k in f for k in COUNTY) else
            "текстура" if any(k in f for k in TEXTURE) else
            "форма" if any(k in f for k in SHAPE) else "інтенсивність")
    return obj, ch, kind


meta = pd.DataFrame([parse(f) for f in SELECTED], index=SELECTED,
                    columns=["object", "channel", "kind"])
print(meta.value_counts(["channel", "kind"]).to_string())

heat = pd.DataFrame({ch: np.sqrt((profiles.loc[TREATED, meta.index[meta["channel"] == ch]] ** 2).mean(axis=1))
                     for ch in sorted(meta["channel"].unique())})
heat.to_csv(RESULTS / "main_structure_heatmap.csv", encoding="utf-8")
print("\nсила ефекту по структурах (RMS z):")
print(heat.round(2).to_string())
print("\nкількість ознак у кожній групі:", meta["channel"].value_counts().to_dict())

top = []
for cond in TREATED:
    s_ = profiles.loc[cond].sort_values(key=abs, ascending=False).head(5)
    for f, v in s_.items():
        top.append({"condition": cond, "feature": f, "z": round(float(v), 2),
                    "direction": "вгору" if v > 0 else "вниз", **meta.loc[f].to_dict(),
                    "F_cond_vs_repl": round(float(F[f]), 1)})
top_df = pd.DataFrame(top)
top_df.to_csv(RESULTS / "main_top_features.csv", index=False, encoding="utf-8")
print("\nпровідні ознаки на EC90:")
print(top_df[top_df["condition"].str.endswith("EC90")].to_string(index=False))

# %% [markdown]
# ## 10. Наскільки добуток середніх наближає середнє добутку
#
# У бонусному наборі ми оцінюємо інтегральний сигнал ДНК на ядро як добуток
# середньої площі на середню інтенсивність. Строго кажучи
# `mean(A·I) = mean(A)·mean(I) + Cov(A, I)`, тож це лише проксі.
#
# На основному наборі є і `Total Intensity`, і `Area`, і `Intensity`, тому тут
# похибку такого проксі можна **виміряти** і тим самим обмежити.

# %%
A, I, T = df["Nuclei Area wv1"], df["Nuclei Intensity wv1"], df["Nuclei Total Intensity wv1"]
r = T / (A * I)
print(f"Total / (Area x Intensity): медіана {r.median():.4f}, межі {r.min():.4f} до {r.max():.4f}")
by_cond = r.groupby(df["condition"]).mean().reindex(CONDITION_ORDER)
print("\nвідношення за умовами:")
print(by_cond.round(4).to_string())
shift = 100 * (by_cond / by_cond["DMSO 0.1%"] - 1)
print(f"\nнайбільший зсув проксі відносно контролю: {shift.abs().max():.2f}%")
print("Отже на цьому планшеті проксі зміщене не більш ніж на кілька відсотків,")
print("але це 4T1 з іншим препроцесингом, тому на бонусний набір переноситься обережно.")

# %% [markdown]
# ## 11. Фігури

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for cmp_ in COMPOUNDS:
    axes[0].plot(DOSES, [eff.loc[f"{cmp_} {d}", "rms_z"] for d in DOSES], marker="o", label=cmp_)
    axes[1].plot(DOSES, [eff.loc[f"{cmp_} {d}", "pct_of_dmso"] for d in DOSES], marker="o", label=cmp_)
axes[0].set_ylabel("сила ефекту, RMS z")
axes[0].set_title("Морфологічний ефект проти дози")
axes[1].axhline(100, color="0.5", lw=0.8, ls="--")
axes[1].set_ylabel("кількість клітин, % від DMSO")
axes[1].set_title("Кількість клітин проти дози")
axes[1].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIGS / "main_dose_response.png", bbox_inches="tight")
plt.show()

fig, ax = plt.subplots(figsize=(6.4, 4.4))
im = ax.imshow(heat.to_numpy().astype(float), cmap="magma", aspect="auto")
ax.set_xticks(range(len(heat.columns)), heat.columns, rotation=30, ha="right", fontsize=7)
ax.set_yticks(range(len(heat.index)), heat.index, fontsize=7)
ax.set_title("Сила ефекту за клітинними структурами (RMS z)")
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.8)
fig.tight_layout()
fig.savefig(FIGS / "main_structure_heatmap.png", bbox_inches="tight")
plt.show()

fig, ax = plt.subplots(figsize=(5.8, 5.0))
im = ax.imshow(cos.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(TREATED)), TREATED, rotation=80, fontsize=6)
ax.set_yticks(range(len(TREATED)), TREATED, fontsize=6)
ax.set_title("Косинусна схожість профілів умов")
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.8)
fig.tight_layout()
fig.savefig(FIGS / "main_cosine_similarity.png", bbox_inches="tight")
plt.show()

print("фігури записано в", FIGS)
