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

naive_mean = float(np.mean([np.corrcoef(Z[IS_DMSO].to_numpy()[i], Z[IS_DMSO].to_numpy()[j])[0, 1]
                            for i, j in combinations(range(n_ctrl), 2)]))
print(f"відтворюваність DMSO, наївно, медіана 6 пар: {naive:+.3f}")
print(f"те саме, середнє 6 пар:                     {naive_mean:+.3f}")
print(f"нижня математична межа для СЕРЕДНЬОГО, -1/(n-1): {-1 / (n_ctrl - 1):+.3f}")
print(f"відтворюваність DMSO з leave-one-out нормалізацією: {loo:+.3f}")
assert naive_mean >= -1 / (n_ctrl - 1) - 1e-9, "середнє не може бути нижчим за межу"
print("\nМедіана може лежати нижче -1/3, середнє не може: для n стандартизованих")
print("векторів ||sum||^2 >= 0 задає цю межу жорстко. Тому порівнювати медіану")
print("з -1/3 як з очікуваним значенням не можна, і ми цього не робимо.")
print("Головне: перше число подавати як шумовий поріг НЕ МОЖНА, це наслідок центрування.")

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
# ## 3.5 Зменшення розмірності
#
# Розмірність зменшуємо у два кроки, і це різні за природою кроки.
#
# **Крок перший, відбір ознак (238 -> 108).** Три фільтри кроку 2 ТЗ: нульова
# дисперсія, CV у контролі нижче 0.1 %, кореляція |r| > 0.95. Останній прибирає
# найбільше, бо ознаки Cell Painting дублюють одна одну за побудовою: площа,
# периметр і діаметр того самого об'єкта це фактично одне вимірювання. Відбір
# **не використовує мітки сполук**, тому не створює оптимістичного зсуву.
#
# **Крок другий, PCA (108 -> 2 для картинки).** PCA тут описовий інструмент, а не
# тест: він показує, як влаштована варіація, але нічого не доводить. Рахуємо його
# через SVD центрованої матриці, без додаткових залежностей.

# %%
Zc = Z.to_numpy() - Z.to_numpy().mean(axis=0)
U, S, Vt = np.linalg.svd(Zc, full_matrices=False)
scores = U * S
expl = S ** 2 / (S ** 2).sum()

# Знак компоненти в SVD довільний: v1 і -v1 описують ту саму вісь. Поки знак не
# зафіксовано, знак будь-якої кореляції з PC1 не означає нічого. Фіксуємо так,
# щоб контроль лежав на нижньому кінці PC1.
if scores[IS_DMSO, 0].mean() > scores[:, 0].mean():
    scores[:, 0] *= -1
    Vt[0] *= -1

steps = pd.DataFrame({
    "крок": ["вихідні ознаки", "після нульової дисперсії", "після CV контролю > 0.1%",
             "після |r| > 0.95", "PC1 + PC2"],
    "ознак": [len(FEATURES),
              int((df[FEATURES].var(ddof=1) > 0).sum()),
              len(select_features(df[FEATURES], IS_DMSO, corr_threshold=1.1)),
              len(SELECTED), 2],
})
steps["частка дисперсії"] = ["", "", "", "", f"{expl[:2].sum():.1%}"]
print(steps.to_string(index=False))
print(f"\nPC1 пояснює {expl[0]:.1%}, PC2 {expl[1]:.1%}, разом {expl[:2].sum():.1%}")
print(f"компонент до 90 % дисперсії: {int(np.searchsorted(np.cumsum(expl), 0.90)) + 1}")

rms_well = np.sqrt((Z.to_numpy() ** 2).mean(axis=1))
pc = pd.DataFrame({"PC1": scores[:, 0], "PC2": scores[:, 1], "PC3": scores[:, 2],
                   "condition": df["condition"], "compound": df["compound"],
                   "dose": df["dose"], "cells": df[COUNT], "well": df["WELL LABEL"],
                   "rms_z": rms_well})
pc.to_csv(RESULTS / "main_pca_wells.csv", index=False, encoding="utf-8")
pd.DataFrame({"component": np.arange(1, len(expl) + 1), "explained": expl,
              "cumulative": np.cumsum(expl)}).to_csv(
    RESULTS / "main_pca_variance.csv", index=False, encoding="utf-8")

load = pd.Series(Vt[0], index=SELECTED)
print("\nнайбільші навантаження PC1:")
print(load.reindex(load.abs().sort_values(ascending=False).index).head(6).round(2).to_string())
pd.DataFrame({"feature": SELECTED, "PC1": Vt[0], "PC2": Vt[1]}).to_csv(
    RESULTS / "main_pca_loadings.csv", index=False, encoding="utf-8")

# %% [markdown]
# ### З чим пов'язана перша компонента
#
# Назвати PC1 «віссю сили ефекту» було б логічним стрибком: PC1 це проєкція зі
# знаком на напрямок найбільшої дисперсії, а сила ефекту в нас виміряна іншою
# величиною, RMS z, тобто довжиною вектора від центру контролю. Це різні речі, і
# збіг треба показати, а не припустити.
#
# Другий підводний камінь: чотири лунки однієї умови це технічні репліки. p-value
# звичайного тесту на 52 лунках трактував би їх як 52 незалежні спостереження й
# вийшов би надмірно впевненим. Тому на рівні лунок наводимо лише коефіцієнт, як
# описову величину, а тест рахуємо на 13 профілях умов.

# %%
rho_cells_well = stats.spearmanr(pc["PC1"], pc["cells"]).statistic
print(f"на рівні лунок (n = {len(pc)}, технічні репліки, тому без p-value):")
print(f"   PC1 проти кількості клітин: rho = {rho_cells_well:+.2f}")

cond_pc = pc.groupby("condition")[["PC1", "cells", "rms_z"]].median().reindex(CONDITION_ORDER)
r1 = stats.spearmanr(cond_pc["PC1"], cond_pc["cells"])
r2 = stats.spearmanr(cond_pc["PC1"], cond_pc["rms_z"])
print(f"\nна рівні профілів умов (n = {len(cond_pc)}):")
print(f"   PC1 проти кількості клітин: rho = {r1.statistic:+.2f}, p = {r1.pvalue:.3f}")
print(f"   PC1 проти сили ефекту RMS z: rho = {r2.statistic:+.2f}, p = {r2.pvalue:.3f}")

# Віддалення вздовж PC1 від контролю, а не сама координата: саме цю величину
# логічно порівнювати з RMS z, бо обидві міряють відхід від контрольного стану.
dist_pc1 = (cond_pc["PC1"] - cond_pc.loc["DMSO 0.1%", "PC1"]).abs()
r3 = stats.spearmanr(dist_pc1, cond_pc["rms_z"])
print(f"   |PC1 - PC1(DMSO)| проти RMS z: rho = {r3.statistic:+.2f}, p = {r3.pvalue:.3f}")

# %% [markdown]
# ### Чи не циркулярна ця перевірка
#
# Частина ознак прямо залежить від кількості об'єктів у лунці (лічильники,
# сумарні інтенсивності, «на клітину»). Якщо вони беруть участь у PCA, а потім
# кількість клітин використовується як зовнішнє підтвердження змісту PC1, то
# перевірка не незалежна. Перераховуємо PCA без них і дивимось, чи вціліє
# картина. Повністю розв'язати це неможливо: щільність клітин впливає і на форму,
# і на контакти з сусідами, і на сегментацію, тому навіть ознаки без слова Count
# частково від неї залежать.

# %%
Zn = Z[NO_COUNT].to_numpy()
Zn = Zn - Zn.mean(axis=0)
Un, Sn, Vtn = np.linalg.svd(Zn, full_matrices=False)
pc1_nc = Un[:, 0] * Sn[0]
if pc1_nc[IS_DMSO].mean() > pc1_nc.mean():
    pc1_nc = -pc1_nc
expl_nc = Sn ** 2 / (Sn ** 2).sum()

print(f"PCA без {len(SELECTED) - len(NO_COUNT)} ознак, залежних від кількості об'єктів "
      f"({len(NO_COUNT)} ознак):")
print(f"   PC1 пояснює {expl_nc[0]:.1%} проти {expl[0]:.1%} на повному наборі")
rho_old_new = stats.spearmanr(pc1_nc, pc["PC1"].to_numpy()).statistic
print(f"   нова PC1 проти старої: rho = {rho_old_new:+.4f}")
for name, other in (("кількість клітин", pc["cells"].to_numpy()),
                    ("RMS z", rms_well)):
    r_old = stats.spearmanr(pc["PC1"].to_numpy(), other).statistic
    r_new = stats.spearmanr(pc1_nc, other).statistic
    print(f"   проти «{name}» на тих самих 52 лунках: стара {r_old:+.3f}, нова {r_new:+.3f}")
print("   (якби rho(стара, нова) дорівнювало рівно 1, обидва стовпці збіглися б:")
print("    рангова кореляція з третьою величиною залежить лише від рангів)")

pd.DataFrame({"well": df["WELL LABEL"], "condition": df["condition"],
              "PC1_all": pc["PC1"], "PC1_no_count": pc1_nc,
              "cells": df[COUNT], "rms_z": rms_well}).to_csv(
    RESULTS / "main_pca_no_count.csv", index=False, encoding="utf-8")

# %% [markdown]
# ### Чотири погляди на ті самі дві компоненти
#
# Один графік тут обманює, тому показуємо чотири. Якщо сполуки мають власні
# фенотипи, на панелі Б точки однакового кольору мають триматися купи. Якщо
# головне це доза, купи триматимуться однакові **символи**, а траєкторії на
# панелі В підуть паралельно.
#
# Відрізки на панелі В не є виміряною неперервною траєкторією: вони лише
# сполучають три спостережені рівні дози. Що відбувається між ними, ці дані не
# кажуть.

# %%
CMAP = {"Piperine": "#1f77b4", "Cmpd 1": "#d62728", "Cmpd 2": "#2ca02c",
        "Cmpd 3": "#9467bd", "DMSO": "#777777"}
MARK = {"0.1%": "o", "EC20": "^", "EC50": "s", "EC90": "D"}

def eta_sq(values, groups):
    g = pd.Series(values).groupby(pd.Series(groups).to_numpy())
    total = ((values - values.mean()) ** 2).sum()
    within = sum(((v - v.mean()) ** 2).sum() for _, v in g)
    return 1 - within / total


eta_dose = eta_sq(pc["PC1"].to_numpy(), df["dose"])
eta_cmp = eta_sq(pc["PC1"].to_numpy(), df["compound"])
print(f"частка розкиду PC1, пояснена дозою: {eta_dose:.0%}; сполукою: {eta_cmp:.0%}")

fig, ax = plt.subplots(2, 2, figsize=(11, 8.6))

a = ax[0, 0]
a.bar(np.arange(1, 11), expl[:10] * 100, color="#4C72A8")
a.plot(np.arange(1, 11), np.cumsum(expl[:10]) * 100, color="#C1452B", marker="o", ms=4)
a.axhline(90, color="0.6", lw=0.8, ls="--")
a.set_xlabel("компонента")
a.set_ylabel("дисперсія, %")
a.set_title("А. Дві компоненти несуть майже все", loc="left", fontsize=10)

b = ax[0, 1]
for cond, g in pc.groupby("condition"):
    cmp_, dose = cond.rsplit(" ", 1)
    b.scatter(g["PC1"], g["PC2"], c=CMAP[cmp_], marker=MARK[dose], s=52,
              edgecolor="white", lw=0.6)
b.set_xlabel(f"PC1, {expl[0]:.0%}")
b.set_ylabel(f"PC2, {expl[1]:.0%}")
b.set_title(f"Б. Доза пояснює {eta_dose:.0%} розкиду PC1, сполука {eta_cmp:.0%}",
            loc="left", fontsize=10)
for cmp_, col in CMAP.items():
    b.scatter([], [], c=col, label=cmp_, s=42)
b.legend(frameon=False, fontsize=7.5, loc="best")

c = ax[1, 0]
cent = pc.groupby("condition")[["PC1", "PC2"]].mean()
for cmp_ in COMPOUNDS:
    p = cent.loc[[f"{cmp_} {d}" for d in DOSES]]
    c.plot(p["PC1"], p["PC2"], color=CMAP[cmp_], marker="o", ms=5, lw=1.5, label=cmp_)
    c.annotate(cmp_, xy=(p["PC1"].iloc[-1], p["PC2"].iloc[-1]), fontsize=7.5,
               color=CMAP[cmp_], xytext=(4, 4), textcoords="offset points")
d0 = cent.loc["DMSO 0.1%"]
c.scatter(d0["PC1"], d0["PC2"], c="#777777", s=70, marker="*", zorder=5)
c.annotate("DMSO", xy=(d0["PC1"], d0["PC2"]), fontsize=7.5, color="#555555",
           xytext=(4, -10), textcoords="offset points")
c.set_xlabel(f"PC1, {expl[0]:.0%}")
c.set_ylabel(f"PC2, {expl[1]:.0%}")
c.set_title("В. Траєкторії доз не паралельні й перетинаються", loc="left", fontsize=10)

d = ax[1, 1]
for cond, g in pc.groupby("condition"):
    cmp_, dose = cond.rsplit(" ", 1)
    d.scatter(g["cells"], g["PC1"], c=CMAP[cmp_], marker=MARK[dose], s=52,
              edgecolor="white", lw=0.6)
d.set_xlabel("кількість клітин у лунці")
d.set_ylabel(f"PC1, {expl[0]:.0%}")
d.set_title(f"Г. PC1 пов'язана зі зменшенням кількості клітин, rho = {rho_cells_well:+.2f}",
            loc="left", fontsize=10)
fig.tight_layout(pad=1.4)
fig.savefig(FIGS / "main_pca.png", bbox_inches="tight")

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


def lodo_condition_accuracy(label_of_condition, metric="euclidean", only=None):
    """Точність на рівні умов. label_of_condition: умова -> сполука.

    metric='euclidean' враховує і напрямок, і амплітуду профілю.
    metric='cosine' працює лише з напрямком: профілі нормуються на одиничну довжину.
    Другий варіант чесніший для питання ТЗ, бо амплітуда тут це переважно доза,
    а доза у цій схемі якраз і винесена в тестовий фолд.
    """
    correct = 0
    for dose in (DOSES if only is None else [only]):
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
    return correct if only else correct / len(TREATED)


true_label = {c: c.rsplit(" ", 1)[0] for c in TREATED}
summary, nulls = {}, {}
for metric in ("euclidean", "cosine"):
    obs_m = lodo_condition_accuracy(true_label, metric)
    perm_m = np.array([lodo_condition_accuracy(lab, metric) for lab in all_perm])
    p_m = (perm_m >= obs_m).mean()
    summary[metric] = (obs_m, perm_m.mean(), np.percentile(perm_m, 95), p_m)
    nulls[metric] = perm_m
    print(f"\nметрика {metric}: точність {obs_m:.3f} ({int(round(obs_m*12))}/12), "
          f"нуль {perm_m.mean():.3f}, 95-й процентиль {np.percentile(perm_m, 95):.3f}, "
          f"точне p = {p_m:.4f}  ({len(all_perm)} перестановок)")

print("\nперенесення окремо за тестовою дозою (косинусна метрика):")
for d in DOSES:
    hit = lodo_condition_accuracy(true_label, "cosine", only=d)
    print(f"   тестова доза {d}: {hit} з 4")

obs, _, _, p_val = summary["cosine"]
perm_acc = nulls["cosine"]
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
# Критичне значення беремо **з самого нульового розподілу**, а не з біному.
# Біноміальна модель припускала б, що 12 прогнозів незалежні, а вони не є:
# навчальні фолди перетинаються, кількість представників кожного класу в
# тестовому фолді фіксована, і всі умови нормовані на один спільний контроль.
# Нульовий розподіл із 576 перестановок усе це відтворює точно.

# %%
n_pred = len(TREATED)
print(f"прогнозів: {n_pred}, одностороння alpha 0.05")
print("критичне значення з точного нульового розподілу:")
for metric, null in nulls.items():
    k_crit = next(k for k in range(n_pred + 1)
                  if (null >= k / n_pred - 1e-9).mean() <= 0.05)
    print(f"   {metric}: треба щонайменше {k_crit}/{n_pred} = {k_crit / n_pred:.1%} "
          f"(нуль у середньому {null.mean():.1%})")

# Для порівняння: що сказала б наївна біноміальна модель. Це ілюстрація масштабу
# проблеми, а не оцінка потужності нашого тесту: справжня потужність потребувала б
# симуляції альтернативи з повним відтворенням процедури класифікації.
crit_b = next(k for k in range(n_pred + 1) if stats.binom.sf(k - 1, n_pred, 0.25) <= 0.05)
print(f"\nдля порівняння, біноміальна модель із незалежними прогнозами: {crit_b}/{n_pred}")
print("її оцінки потужності (НЕ потужність нашого тесту, лише орієнтир):")
for true_acc in (0.35, 0.50, 0.70):
    print(f"   за справжньої точності {true_acc:.0%}: "
          f"{stats.binom.sf(crit_b - 1, n_pred, true_acc):.0%}")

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
# ### 7.3 А всередині однієї дози сполуки розрізняються?
#
# Попередній тест питав конкретну річ: чи переноситься інформація про сполуку
# **між дозами**. Негативна відповідь на нього не означає, що сполуки взагалі
# однакові. Можливий і такий світ: на кожному рівні дози чотири сполуки
# розрізняються ідеально, але зі зміною дози профіль змінюється настільки, що
# центроїди, пораховані на інших дозах, стають непридатними.
#
# Перевіряємо саме це: усередині кожного рівня дози, leave-one-well-out по
# 16 лунках, чотири групи, орієнтир 25 %.
#
# **Чим це НЕ є.** Нуль нижче отримано перемішуванням міток між окремими лунками
# того самого рівня дози. Така перестановка руйнує просторову структуру, яка в
# справжніх даних є: чотири репліки однієї умови стоять сусідніми лунками одного
# рядка. Умова обмінності порушена, тому p-value тут **не є доказом специфічності
# сполуки**: систематичний ефект рядка дав би такі самі числа за цілковитої
# відсутності різниці між сполуками. Перестановка цілими рядками не рятує, бо
# лише перейменовує класи й лишає точність незмінною.
#
# Тому точності нижче читаємо як **описову міру роздільності груп лунок**, а
# p-value як порівняння з випадковим перемішуванням без урахування позиції.
# Чи має ця роздільність біологічне походження, цей планшет сказати не може.

# %%
rng = np.random.default_rng(20261219)


def within_dose_accuracy(labels, z):
    """LOO по лунках одного рівня дози, nearest centroid, евклідова відстань."""
    idx = range(len(z))
    lab = np.asarray(labels)
    hit = 0
    for k in range(len(idx)):
        keep = np.ones(len(idx), bool)
        keep[k] = False
        classes = sorted(set(lab[keep]))
        cent = np.vstack([z[keep][lab[keep] == c].mean(axis=0) for c in classes])
        hit += classes[int(((z[k] - cent) ** 2).sum(axis=1).argmin())] == lab[k]
    return hit / len(idx)


rows = []
for dose in DOSES:
    idx = well_idx[(df["dose"] == dose).to_numpy() & ~IS_DMSO]
    true_lab = df["compound"].iloc[idx].to_numpy()
    zw = Z.iloc[idx].to_numpy()
    obs_d = within_dose_accuracy(true_lab, zw)
    null = np.array([within_dose_accuracy(rng.permutation(true_lab), zw)
                     for _ in range(2000)])
    p = (null >= obs_d).mean()
    rows.append({"dose": dose, "n_wells": len(idx), "accuracy": obs_d,
                 "perm_mean": null.mean(), "p_value": p})
    print(f"{dose}: {obs_d * len(idx):.0f}/{len(idx)} = {obs_d:.0%}, "
          f"нуль {null.mean():.0%}, p = {p:.4f}")

within = pd.DataFrame(rows)
within.to_csv(RESULTS / "main_within_dose.csv", index=False, encoding="utf-8")
print("\nЧитати це треба так: всередині дози лунки однієї групи схожі між собою")
print("більше, ніж на чужі, і на EC90 роздільність повна. Але група це одночасно")
print("і сполука, і рядок планшета, тому біологічне походження цієї роздільності")
print("з цих даних не встановлюється.")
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

# Спільний напрямок на EC90. Критерій: однаковий знак у всіх чотирьох сполук
# І |z| > 3 у кожної. Без порога на величину збіг знака трапляється часто й
# випадково, тому саме число «однаковий знак» подавати як результат не можна.
ec90 = profiles.loc[[f"{c} EC90" for c in COMPOUNDS]]
same_sign = (np.sign(ec90) == np.sign(ec90.iloc[0])).all(axis=0)
strong = (ec90.abs() > 3).all(axis=0)
shared = SELECTED_IDX = ec90.columns[same_sign & strong]
print(f"\nспільний напрямок на EC90: {same_sign.sum()} ознак зі знаком, "
      f"з них {len(shared)} мають |z| > 3 у всіх чотирьох")
pd.DataFrame({"feature": shared,
              **{c: ec90.loc[f"{c} EC90", shared].round(1).to_numpy() for c in COMPOUNDS}}
             ).to_csv(RESULTS / "main_shared_direction.csv", index=False, encoding="utf-8")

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

fig, ax = plt.subplots(figsize=(6.4, 4.4))
im = ax.imshow(heat.to_numpy().astype(float), cmap="magma", aspect="auto")
ax.set_xticks(range(len(heat.columns)), heat.columns, rotation=30, ha="right", fontsize=7)
ax.set_yticks(range(len(heat.index)), heat.index, fontsize=7)
ax.set_title("Сила ефекту за клітинними структурами (RMS z)")
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.8)
fig.tight_layout()
fig.savefig(FIGS / "main_structure_heatmap.png", bbox_inches="tight")

fig, ax = plt.subplots(figsize=(5.8, 5.0))
im = ax.imshow(cos.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(TREATED)), TREATED, rotation=80, fontsize=6)
ax.set_yticks(range(len(TREATED)), TREATED, fontsize=6)
ax.set_title("Косинусна схожість профілів умов")
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.8)
fig.tight_layout()
fig.savefig(FIGS / "main_cosine_similarity.png", bbox_inches="tight")

print("фігури записано в", FIGS)
