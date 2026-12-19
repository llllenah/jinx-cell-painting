# %% [markdown]
# # Winter Omics Hackathon, трек Enamine
# ## Ноутбук 1 з 3: Warm-up
#
# Команда JINX. Набір: планшет 4T1, Cell Painting, 52 лунки, 238 ознак.
#
# Цей ноутбук виконує warm-up **буквально за інструкцією ТЗ, розділ 03**, без відхилень.
# Усе, що є нашим методичним рішенням, винесено в ноутбук 2.
#
# Три правила ТЗ, яких ми тримаємось:
#
# 1. Лунки не виключаємо. Мала кількість клітин це біологічний результат, а не дефект.
# 2. Низька відтворюваність за низьких концентрацій очікувана і сама по собі є результатом.
#    Такі умови позначаємо, але не видаляємо.
# 3. Ознаки вилучаємо лише за правилом кроку 2.
#
# Ноутбук самодостатній: дані завантажуються з Google Drive у першій клітинці,
# монтувати Drive не потрібно. Повний прогін з нуля займає менше хвилини.

# %%
import pathlib
import sys
import urllib.request

import numpy as np
import pandas as pd

# Локальна консоль Windows за замовчуванням не UTF-8. У Colab це нічого не змінює.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

RANDOM_SEED = 0
rng = np.random.default_rng(RANDOM_SEED)

DATA = pathlib.Path("data")
RESULTS = pathlib.Path("results")
for p in (DATA / "main-task", DATA / "bonus-task", RESULTS):
    p.mkdir(parents=True, exist_ok=True)

# Файли з Google Drive хакатону. ID узяті з папки enamine_data.
FILES = {
    DATA / "main-task" / "CP_4T1summary_by_well_raw_data_main_task.csv": "1DUcBlU2IqjcMqaCbD5fOm7C6X7aTI3kr",
    DATA / "main-task" / "CP_4T1_main_task_plate_map.xlsx": "1p_IhlTaKNo8ddnknfTMf9Wrah8QtbUMt",
    DATA / "bonus-task" / "CP_MDA_MB_231_summary_by_well_bonus_task.csv": "1fdbdP7uv3GbUwJlIIMeke8RWyhKxna4t",
    DATA / "bonus-task" / "CP-MDA-MB_231_plate_map.xlsx": "17k69USU66IcZKVTRNlClX3XpYJY6J826",
}

for path, file_id in FILES.items():
    if not path.exists():
        urllib.request.urlretrieve(f"https://drive.google.com/uc?export=download&id={file_id}", path)
        print("завантажено:", path.name)
print("дані на місці")

# %% [markdown]
# ## Завантаження і звірка розкладки
#
# Карта планшета з ТЗ: кожна умова займає цілий рядок, усі лунки в колонках 2–5,
# по чотири технічні реплікати. Рядок K у наборі відсутній, тому EC20 для Cmpd 2
# винесена в рядок O. Звіряємо це з тим, що реально лежить у CSV, а не віримо на слово.

# %%
MAIN_CSV = DATA / "main-task" / "CP_4T1summary_by_well_raw_data_main_task.csv"
raw = pd.read_csv(MAIN_CSV)

# Розкладка з ТЗ, розділ 02, і з легенди файлу карти планшета.
CONDITIONS = {
    "B": ("DMSO", "0.1%"),
    "C": ("Piperine", "EC90"), "D": ("Piperine", "EC50"), "E": ("Piperine", "EC20"),
    "F": ("Cmpd 1", "EC90"),   "G": ("Cmpd 1", "EC50"),   "H": ("Cmpd 1", "EC20"),
    "I": ("Cmpd 2", "EC90"),   "J": ("Cmpd 2", "EC50"),   "O": ("Cmpd 2", "EC20"),
    "L": ("Cmpd 3", "EC90"),   "M": ("Cmpd 3", "EC50"),   "N": ("Cmpd 3", "EC20"),
}

META = ["Row", "Column", "WELL LABEL", "Z", "T", "Plate ID"]
FEATURES = [c for c in raw.columns if c not in META]

df = raw.copy()
df["compound"] = df["Row"].map(lambda r: CONDITIONS[r][0])
df["dose"] = df["Row"].map(lambda r: CONDITIONS[r][1])
df["condition"] = df["compound"] + " " + df["dose"]

# Перевірки, які мають впасти голосно, якщо файл не той.
assert len(df) == 52, f"очікували 52 лунки, маємо {len(df)}"
assert len(FEATURES) == 238, f"очікували 238 ознак, маємо {len(FEATURES)}"
assert set(df["Row"]) == set(CONDITIONS), "набір рядків не збігається з картою планшета"
assert set(df["Column"]) == {2, 3, 4, 5}, "колонки не 2-5"
assert (df.groupby("Row").size() == 4).all(), "не в кожному рядку по 4 лунки"
assert df[FEATURES].isna().sum().sum() == 0, "у даних є пропуски"

DMSO = df["condition"] == "DMSO 0.1%"
CONDITION_ORDER = ["DMSO 0.1%"] + [
    f"{c} {d}" for c in ["Piperine", "Cmpd 1", "Cmpd 2", "Cmpd 3"] for d in ["EC20", "EC50", "EC90"]
]

print(f"{len(df)} лунок, {len(FEATURES)} ознак, {df['condition'].nunique()} умов")
print("контроль:", int(DMSO.sum()), "лунок")

# %% [markdown]
# ## Крок 1. Кількість клітин
#
# Використовується лише колонка `Nuclei Nuclei Count wv1`. Крок описовий:
# нічого не вилучається, нічого не фільтрується. Для кожної умови рахуємо
# середню кількість клітин, коефіцієнт варіації по чотирьох лунках і відсоток від DMSO.
#
# Увага: цей коефіцієнт варіації не той самий, що в кроці 2. Тут він по чотирьох
# лунках однієї умови для кількості клітин, у кроці 2 — по контрольних лунках для кожної ознаки.

# %%
COUNT = "Nuclei Nuclei Count wv1"

counts = df.groupby("condition")[COUNT].agg(mean_cells="mean", sd_cells="std", n="size")
counts["cv_cells_pct"] = 100 * counts["sd_cells"] / counts["mean_cells"]
counts["pct_of_dmso"] = 100 * counts["mean_cells"] / counts.loc["DMSO 0.1%", "mean_cells"]
counts = counts.reindex(CONDITION_ORDER)

print(counts.round(1).to_string())

# %% [markdown]
# ## Крок 2. Відбір ознак
#
# Три фільтри застосовуються послідовно по стовпцях матриці. Результат це один
# перелік ознак, який далі застосовується до всієї таблиці однаково для всіх лунок.
#
# а) нульова дисперсія по всіх 52 лунках
# б) коефіцієнт варіації по контрольних лунках DMSO дорівнює нулю або менший за 0.1 %
# в) з кожної пари ознак із |r| > 0.95 по всіх 52 лунках лишається одна
#
# Фільтр (в) залежить від порядку обходу: ми йдемо у вихідному порядку стовпців
# і лишаємо першу ознаку пари. Чутливість до цього вибору перевіряємо в ноутбуці 2.

# %%
CORR_THRESHOLD = 0.95
CV_THRESHOLD_PCT = 0.1

X = df[FEATURES]

# (а) нульова дисперсія
var_all = X.var(ddof=1)
keep_a = var_all[var_all > 0].index.tolist()
print(f"(а) нульова дисперсія: вилучено {len(FEATURES) - len(keep_a)}, лишилось {len(keep_a)}")

# (б) CV у контролі
ctrl = X.loc[DMSO, keep_a]
cv_ctrl_pct = 100 * ctrl.std(ddof=1) / ctrl.mean().abs()
keep_b = cv_ctrl_pct[(cv_ctrl_pct > CV_THRESHOLD_PCT) & np.isfinite(cv_ctrl_pct)].index.tolist()
print(f"(б) CV контролю <= {CV_THRESHOLD_PCT}%: вилучено {len(keep_a) - len(keep_b)}, лишилось {len(keep_b)}")

# (в) кореляційний фільтр, жадібний обхід у вихідному порядку
corr = X[keep_b].corr().abs().to_numpy()
keep_mask = np.zeros(len(keep_b), dtype=bool)
for j in range(len(keep_b)):
    if not np.any(keep_mask & (corr[j] > CORR_THRESHOLD)):
        keep_mask[j] = True
SELECTED = [f for f, k in zip(keep_b, keep_mask) if k]
print(f"(в) |r| > {CORR_THRESHOLD}: вилучено {len(keep_b) - len(SELECTED)}, лишилось {len(SELECTED)}")
print(f"\nПІДСУМОК КРОКУ 2: {len(FEATURES)} -> {len(SELECTED)} ознак")

# %% [markdown]
# ## Кроки 3–6. Нормалізація, профілі, сила ефекту, відтворюваність
#
# Крок 3. Для кожної ознаки z-score відносно контролю: віднімаємо середнє DMSO,
# ділимо на стандартне відхилення DMSO.
#
# Крок 4. Профіль умови це медіана z-score по чотирьох реплікатах.
#
# Крок 5. Сила ефекту це корінь із середнього квадрата z-score профілю по всіх ознаках.
#
# Крок 6. Відтворюваність це медіана шести попарних кореляцій Пірсона між
# z-профілями чотирьох реплікатів однієї умови. Поріг 0.8.

# %%
from itertools import combinations

# Крок 3
mu = X.loc[DMSO, SELECTED].mean()
sd = X.loc[DMSO, SELECTED].std(ddof=1)
Z = (X[SELECTED] - mu) / sd
Z.index = df.index

# Крок 4
profiles = Z.groupby(df["condition"]).median().reindex(CONDITION_ORDER)

# Крок 5
effect = np.sqrt((profiles ** 2).mean(axis=1))

# Крок 6
def median_pairwise_r(block: pd.DataFrame) -> float:
    """Медіана попарних кореляцій Пірсона між z-профілями реплікатів умови."""
    rows = block.to_numpy()
    rs = [np.corrcoef(rows[i], rows[j])[0, 1] for i, j in combinations(range(len(rows)), 2)]
    return float(np.median(rs))

repro = Z.groupby(df["condition"]).apply(median_pairwise_r).reindex(CONDITION_ORDER)

# %% [markdown]
# ## Підсумкова таблиця warm-up
#
# Тринадцять рядків, по одному на умову, включно з DMSO.

# %%
REPRO_THRESHOLD = 0.8

warmup = pd.DataFrame({
    "mean_cells": counts["mean_cells"].round(1),
    "cv_cells_pct": counts["cv_cells_pct"].round(1),
    "pct_of_dmso": counts["pct_of_dmso"].round(1),
    "effect_size_rms_z": effect.round(3),
    "reproducibility": repro.round(3),
})
warmup["signal"] = np.where(
    warmup.index == "DMSO 0.1%", "контроль",
    np.where(warmup["reproducibility"] >= REPRO_THRESHOLD, "так", "ні"),
)
warmup.index.name = "condition"

print(warmup.to_string())
print(f"\nОзнак після відбору (крок 2): {len(SELECTED)} із {len(FEATURES)}")
print(f"Умов із відтворюваним сигналом (>= {REPRO_THRESHOLD}), без контролю: "
      f"{int((warmup['signal'] == 'так').sum())} із {len(CONDITION_ORDER) - 1}")

warmup.to_csv(RESULTS / "warmup_table.csv", encoding="utf-8")
profiles.to_csv(RESULTS / "warmup_profiles_z.csv", encoding="utf-8")
Z.assign(condition=df["condition"].to_numpy(), well=df["WELL LABEL"].to_numpy()).to_csv(
    RESULTS / "warmup_z_per_well.csv", index=False, encoding="utf-8")
pd.Series(SELECTED, name="feature").to_csv(RESULTS / "warmup_selected_features.csv", index=False, encoding="utf-8")
print("\nзаписано: warmup_table.csv, warmup_profiles_z.csv, warmup_z_per_well.csv, warmup_selected_features.csv")
