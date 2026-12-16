"""
MIMIC-IV 数据瘦身脚本（第 1 步）
================================

目标：把 90GB 的原始 CSV 里「建模用得到」的部分抽出来，存成紧凑的 parquet。

做了三件事：
  1. 建静态队列 static.csv     —— 患者基本 + ICU 出入 + 结局标签（院内死亡 / ICU 时长）
  2. 抽生命体征 vitals.parquet —— 心率/血压/呼吸/血氧/体温/GCS/FiO2
  3. 抽化验     labs.parquet   —— 乳酸/CRP/肌酐/血常规/血气/电解质

为什么这样写：
  - chartevents.csv 有 42GB、约 3 亿行，不能一次全读进内存；
    所以用「分块读 (chunksize) + 按 itemid 过滤」，内存占用始终很小。
  - 只保留建模需要的几十个指标，输出从 60GB 缩到几个 GB。

用法：
  python extract_mimic.py --test      # 小样本测试（先跑这个，几十秒）
  python extract_mimic.py             # 全量（约 5~10 分钟）
"""

import os
import time
import argparse

import pandas as pd

# ==================== 路径配置 ====================
DATA_DIR = "/root/autodl-tmp/mimic_data/mimic-iv-3.1"
OUT_DIR = "/root/autodl-tmp/mimic_processed"

HOSP = os.path.join(DATA_DIR, "hosp")
ICU = os.path.join(DATA_DIR, "icu")

# ==================== itemid 映射 ====================
# 一个指标可能有多个 itemid（比如血压分无创/动脉、体温分摄氏/华氏），
# 这里都列出来，后面再统一处理。

VITAL_ITEMIDS = {
    "heart_rate": [220045],
    # 血压：无创 (non-invasive) 和动脉 (arterial) 分开存，后面建模时再选优先级
    "sbp_ni": [220179], "dbp_ni": [220180], "map_ni": [220181],
    "sbp_art": [220050], "dbp_art": [220051], "map_art": [220052],
    "resp_rate": [220210],
    "spo2": [220277],
    "temp_c": [223762], "temp_f": [223761],
    "gcs_eye": [220739], "gcs_verbal": [223900], "gcs_motor": [223901],
    "fio2": [223835],
    # 通气相关（P/F 比、通气状态推断）
    "peep": [220339], "o2_flow": [223834],
    "tv_set": [224684], "tv_obs": [224685], "tv_spont": [224686],
    "peep_total": [224700],
}

# 文本型通气状态（气道类型/呼吸机类型/模式）——用于推断插管/撤机时间
VENT_TEXT_ITEMIDS = {
    "airway_type": [223836],
    "vent_type": [223848],
    "vent_mode": [223849, 229314],
}

LAB_ITEMIDS = {
    "lactate": [50813],
    "crp": [50889],
    "creatinine": [50912],
    "bun": [51006],
    "wbc": [51301],
    "hemoglobin": [50811, 51222],
    "platelet": [51265],
    "glucose": [50931],
    "sodium": [50983],
    "potassium": [50971],
    "bicarbonate": [50882],
    "bilirubin_total": [50885],
    "po2": [50821],
    "pco2": [50818],
    "ph": [50820],
    # Same-specimen blood-gas FiO2. Deliberately named "fio2" and not
    # "fio2_bg": the landmark builders keep a variable only when its name is in
    # FEATURES, and the audit maps itemid -> variable name. The itemid is the
    # only discriminator, exactly as MIT-LCP mimics bg.sql against chartevents.
    "fio2": [50816],
    "inr": [51237],
}

# Extracted for attribution/diagnosis only; never promoted to an evidence variable.
# 52033 (specimen type) is retained across the whole admission by the builders so
# that a specimen drawn before ICU admission can still be classified; 50815
# (blood-gas O2 flow) is the misplaced-O2-flow pattern that the published FiO2
# band rejects, and is kept so that rejection can be attributed rather than
# asserted.
LAB_CONTEXT_ITEMIDS = {52033: "specimen_type", 50815: "o2_flow_bg"}
LEGACY_EXCLUDED_LAB_ITEMIDS = {50816}

# 拍平成 itemid -> 变量名 的字典
VITAL_ID2NAME = {iid: name for name, iids in VITAL_ITEMIDS.items() for iid in iids}
LAB_ID2NAME = {iid: name for name, iids in LAB_ITEMIDS.items() for iid in iids}
VENT_TEXT_ID2NAME = {iid: name for name, iids in VENT_TEXT_ITEMIDS.items() for iid in iids}


def build_static_cohort():
    """静态队列：patients + admissions + icustays 合并，去重到「首次 ICU 入住的成年人」。"""
    t0 = time.time()

    patients = pd.read_csv(
        os.path.join(HOSP, "patients.csv"),
        usecols=["subject_id", "gender", "anchor_age", "anchor_year"],
    )
    admissions = pd.read_csv(
        os.path.join(HOSP, "admissions.csv"),
        usecols=["subject_id", "hadm_id", "admittime", "dischtime",
                 "deathtime", "admission_type", "hospital_expire_flag"],
    )
    icustays = pd.read_csv(
        os.path.join(ICU, "icustays.csv"),
        usecols=["subject_id", "hadm_id", "stay_id", "intime", "outtime",
                 "first_careunit", "last_careunit"],
    )

    df = icustays.merge(admissions, on=["subject_id", "hadm_id"], how="left")
    df = df.merge(patients, on="subject_id", how="left")

    df = df[df["anchor_age"] >= 18]  # 只留成年人（Purushotham 基准惯例）

    # 去重：每个 subject 只保留第一次入院 + 第一次 ICU
    df = df.sort_values(["subject_id", "admittime", "intime"])
    df = df.drop_duplicates(subset="subject_id", keep="first")

    # 结局标签
    df["hospital_mortality"] = df["hospital_expire_flag"].astype(int)
    df["intime"] = pd.to_datetime(df["intime"])
    df["outtime"] = pd.to_datetime(df["outtime"])
    df["icu_los_hours"] = (df["outtime"] - df["intime"]).dt.total_seconds() / 3600.0

    cols = ["subject_id", "hadm_id", "stay_id", "gender", "anchor_age",
            "admittime", "dischtime", "intime", "outtime", "admission_type",
            "first_careunit", "hospital_mortality", "icu_los_hours"]
    df = df[cols]

    print(f"  [static] 队列大小: {len(df)} 次 ICU 入住, 耗时 {time.time()-t0:.1f}s")
    return df


def extract_chartevents(test=False):
    """从 42GB chartevents 里抽生命体征 + 通气文本状态（分块读，内存友好）。"""
    t0 = time.time()
    usecols = ["subject_id", "hadm_id", "stay_id", "itemid", "charttime",
               "valuenum", "value"]
    vital_ids = set(VITAL_ID2NAME.keys())
    text_ids = set(VENT_TEXT_ID2NAME.keys())
    dtype = {"subject_id": "int32", "hadm_id": "int32", "stay_id": "int32",
             "itemid": "int32", "valuenum": "float32"}

    vchunks, tchunks = [], []
    reader = pd.read_csv(os.path.join(ICU, "chartevents.csv"),
                         usecols=usecols, chunksize=5_000_000,
                         dtype=dtype, low_memory=False)
    for i, ch in enumerate(reader):
        v = ch[ch["itemid"].isin(vital_ids)]       # 数值型关键指标
        v = v[v["valuenum"].notna()]               # 去掉空值
        vchunks.append(v)
        t = ch[ch["itemid"].isin(text_ids)]        # 文本型通气状态
        t = t[t["value"].notna()]
        tchunks.append(t)
        if test and i >= 2:  # 测试模式只读前 3 块（约 1500 万行）
            break
        if i % 10 == 0:
            n = sum(len(c) for c in vchunks)
            print(f"  [vitals] 已读 chunk {i}, 累计保留 {n} 行")

    vdf = pd.concat(vchunks, ignore_index=True)
    vdf["name"] = vdf["itemid"].map(VITAL_ID2NAME)
    vdf["charttime"] = pd.to_datetime(vdf["charttime"])
    vdf = vdf.drop(columns=["itemid", "value"])
    print(f"  [vitals] 抽出 {len(vdf)} 行, 耗时 {time.time()-t0:.1f}s")

    tdf = pd.concat(tchunks, ignore_index=True)
    tdf["name"] = tdf["itemid"].map(VENT_TEXT_ID2NAME)
    tdf["charttime"] = pd.to_datetime(tdf["charttime"])
    tdf = tdf.drop(columns=["itemid", "valuenum"])
    print(f"  [vent_text] 抽出 {len(tdf)} 行")
    return vdf, tdf


def extract_labevents(test=False):
    """从 18GB labevents 里抽关键化验（分块读）。"""
    t0 = time.time()
    usecols = ["subject_id", "hadm_id", "itemid", "charttime", "valuenum"]
    # 50816 postdates this flat artifact. Regenerating it with 50816 included would
    # silently change a frozen input of the v2 landmark build, whose audit compares
    # every inherited column. The v4 lineage extracts 50816 separately.
    lab_ids = set(LAB_ID2NAME.keys()) - LEGACY_EXCLUDED_LAB_ITEMIDS

    chunks = []
    # 注意：labevents 里有空 itemid / 空 subject_id 的行，
    # 所以不能上来就指定 int dtype（会因 NA 报错），先过滤再转类型。
    reader = pd.read_csv(os.path.join(HOSP, "labevents.csv"),
                         usecols=usecols, chunksize=2_000_000,
                         low_memory=False)
    for i, ch in enumerate(reader):
        ch = ch[ch["itemid"].isin(lab_ids)]
        ch = ch[ch["valuenum"].notna()]
        ch = ch.dropna(subset=["subject_id", "hadm_id", "itemid"])
        chunks.append(ch)
        if test and i >= 2:  # 测试模式只读前 3 块（约 600 万行）
            break
        if i % 10 == 0:
            n = sum(len(c) for c in chunks)
            print(f"  [labs] 已读 chunk {i}, 累计保留 {n} 行")

    df = pd.concat(chunks, ignore_index=True)
    for c in ["subject_id", "hadm_id", "itemid"]:
        df[c] = df[c].astype("int32")
    df["valuenum"] = df["valuenum"].astype("float32")
    df["name"] = df["itemid"].map(LAB_ID2NAME)
    df["charttime"] = pd.to_datetime(df["charttime"])
    df = df.drop(columns=["itemid"])
    print(f"  [labs] 抽出 {len(df)} 行, 耗时 {time.time()-t0:.1f}s")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="小样本测试模式")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    print("=" * 60)
    print(f"模式: {'测试（小样本）' if args.test else '全量'}")
    print(f"输出目录: {OUT_DIR}")
    print("=" * 60)

    static = build_static_cohort()
    static.to_csv(os.path.join(OUT_DIR, "static.csv"), index=False)

    vitals, vent_text = extract_chartevents(args.test)
    vitals.to_parquet(os.path.join(OUT_DIR, "vitals.parquet"), index=False)
    vent_text.to_parquet(os.path.join(OUT_DIR, "vent_text.parquet"), index=False)

    labs = extract_labevents(args.test)
    labs.to_parquet(os.path.join(OUT_DIR, "labs.parquet"), index=False)

    # 汇总
    print("=" * 60)
    print("完成! 输出文件:")
    for f in os.listdir(OUT_DIR):
        p = os.path.join(OUT_DIR, f)
        size_mb = os.path.getsize(p) / 1e6
        print(f"  {f:20s} {size_mb:8.1f} MB")
    print("=" * 60)
    print(f"vitals 里每个指标的行数:")
    print(vitals["name"].value_counts().to_string())
    print(f"\nlabs 里每个指标的行数:")
    print(labs["name"].value_counts().to_string())
    print(f"\nvent_text 里每个指标的行数:")
    print(vent_text["name"].value_counts().to_string())


if __name__ == "__main__":
    main()
