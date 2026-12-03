import pandas as pd
import numpy as np

# 数值型列，你可以根据health_raw.csv真实字段自行修改
NUMERIC_COLS = ["age", "systolic_bp", "glucose"]


def load_raw(file_path):
    """读取原始健康数据"""
    df = pd.read_csv(file_path)
    return df


def handle_missing(df):
    """缺失值处理：数值填充中位数，分类填充众数"""
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    # 分类变量
    cat_cols = df.columns.drop(NUMERIC_COLS, errors="ignore")
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])
    return df


def handle_outliers(df, cols):
    """IQR 夹逼剔除异常值，并增加生理常识过滤"""
    # 1. 标准的 IQR 夹逼
    for col in cols:  # 注意这里用传入的 cols
        if col not in df.columns:
            continue
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        df[col] = np.clip(df[col], lower, upper)

    # 2. 增加生理常识过滤：血糖不可能为负，把负数替换为中位数
    if 'glucose' in df.columns:
        median_glucose = df['glucose'].median()
        # 为了防止中位数本身也小于等于0，给个兜底值 0.1
        if median_glucose <= 0:
            median_glucose = 0.1
        df.loc[df['glucose'] <= 0, 'glucose'] = median_glucose

    return df

def encode_categorical(df):
    """简单标签编码分类特征"""
    cat_cols = df.columns.drop(NUMERIC_COLS, errors="ignore")
    for col in cat_cols:
         if col == "gender":
            df[col] = df[col].apply( lambda x: 1 if x == 1 else 0)
    return df


def normalize(df, cols):
    """min-max归一化数值列到[0,1]"""
    for col in NUMERIC_COLS:
        if col in df.columns:
            minv = df[col].min()
            maxv = df[col].max()
            if maxv - minv > 1e-6:
                df[col] = (df[col] - minv) / (maxv - minv)
    return df


def save_clean(df, out_path):
    df.to_csv(out_path, index=False)
    return