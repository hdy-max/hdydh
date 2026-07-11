"""
特征工程模块 — A 负责
====================================================
功能：
1. 基础预处理（去重、缺失值处理）
2. 特征编码（学历层次、院校类型）
3. 访问量解析（view_total 字符串 → 数值）
4. 省份级聚合特征
5. 特征归一化
6. 导出多套分析用数据
====================================================
"""
import os
import re
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler


# ── 工具函数 ──────────────────────────────────────────
def _parse_view_total(val) -> float:
    """解析 view_total 字段：'3084.9w' → 30849000.0，纯数字直接返回"""
    if pd.isna(val):
        return 0.0
    s = str(val).strip().lower()
    if not s:
        return 0.0
    match = re.match(r"([\d.]+)\s*(w|万)?", s)
    if not match:
        return 0.0
    num = float(match.group(1))
    unit = match.group(2)
    if unit in ("w", "万"):
        num *= 10000
    return num


# ── 主类 ──────────────────────────────────────────────
class FeatureEngineer:
    """特征工程类"""

    # 原始字段→处理后字段映射
    FIELD_MAP = {
        "school_id": "学校唯一标识",
        "name": "学校名称",
        "province_name": "省份",
        "city_name": "城市",
        "nature_name": "办学类型（公办/民办等）",
        "level_name": "学历层次",
        "type_name": "院校类型",
        "f211": "是否211",
        "f985": "是否985",
        "dual_class": "是否双一流",
        "admissions": "是否强基计划",
        "belong": "所属单位",
        "central": "是否中央部委直属",
        "department": "是否教育部直属",
        "tag_name": "标签",
        "view_total_num": "总访问量（数值）",
        "view_month": "月访问量",
        "view_week": "周访问量",
    }

    def __init__(self):
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.data_dir = os.path.join(os.path.dirname(self.base_dir), "data")
        self.output_dir = os.path.join(self.base_dir, "output")
        os.makedirs(self.output_dir, exist_ok=True)

        # 读取原始数据
        data_path = os.path.join(self.data_dir, "school.xlsx")
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"数据文件不存在: {data_path}，请先运行爬虫")
        self.df = pd.read_excel(data_path)
        print(f"✅ 读取原始数据: {len(self.df)} 所学校, {len(self.df.columns)} 字段")

    # ── 1. 基础预处理 ────────────────────────────────────
    def preprocess(self) -> pd.DataFrame:
        """去重、填充缺失值、类型转换"""
        df = self.df.copy()

        # 去重
        if "school_id" in df.columns:
            before = len(df)
            df = df.drop_duplicates(subset=["school_id"])
            print(f"✅ 去重: {before} → {len(df)}")

        # 关键字段不能为空
        if "name" in df.columns:
            df = df.dropna(subset=["name"])

        # 填充字符串字段
        for col in ["tag_name", "belong"]:
            if col in df.columns:
                df[col] = df[col].fillna("未知")
            else:
                df[col] = "未知"

        # 数值字段强制类型
        int_fields = ["f211", "f985", "admissions", "central", "department",
                      "is_recruitment", "view_month", "view_week"]
        for col in int_fields:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

        # dual_class 字段（可能是字符串）
        if "dual_class" in df.columns:
            if df["dual_class"].dtype == "object":
                df["dual_class"] = df["dual_class"].apply(
                    lambda x: 1 if str(x).strip() in ["1", "是", "双一流"] else 0
                )
            df["dual_class"] = pd.to_numeric(df["dual_class"], errors="coerce").fillna(0).astype(int)

        # 解析 view_total
        if "view_total" in df.columns:
            df["view_total_num"] = df["view_total"].apply(_parse_view_total)
        else:
            df["view_total_num"] = 0

        # 确保数值型浮点字段
        for col in ["rate", "inner_rate", "outer_rate"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

        self.df = df
        print(f"✅ 预处理完成，最终 {len(self.df)} 条")
        return self.df

    # ── 2. 特征编码 ────────────────────────────────────
    def encode_level(self) -> pd.DataFrame:
        """学历层次编码：本科→100，专科→60，高职→40"""
        level_map = {
            "本科": 100, "专科": 60, "高职": 40,
            "高职(专科)": 40, "本科(应用型)": 85,
            "专科(高职)": 50, "普通本科": 90, "职业本科": 70,
        }
        if "level_name" in self.df.columns:
            self.df["level_score"] = self.df["level_name"].map(level_map).fillna(50)
            print("✅ 学历层次编码完成")
        else:
            self.df["level_score"] = 70
        return self.df

    def encode_type(self) -> pd.DataFrame:
        """院校类型编码"""
        type_map = {
            "综合": 90, "综合类": 90, "理工": 85, "理工类": 85,
            "师范": 80, "师范类": 80, "财经": 80, "财经类": 80,
            "农林": 75, "农林类": 75, "医药": 75, "医药类": 75,
            "语言": 70, "语言类": 70, "艺术": 70, "艺术类": 70,
            "体育": 65, "体育类": 65, "民族": 65, "民族类": 65,
            "军事": 60, "政法": 75, "政法类": 75,
        }
        if "type_name" in self.df.columns:
            self.df["type_score"] = self.df["type_name"].map(type_map).fillna(70)
            print("✅ 院校类型编码完成")
        else:
            self.df["type_score"] = 70
        return self.df

    # ── 3. 省份级聚合特征 ──────────────────────────────
    def add_province_features(self) -> pd.DataFrame:
        """添加省份级聚合特征（每个学校获得所属省份的统计值）"""
        df = self.df.copy()
        # 按省份聚合
        prov_agg = df.groupby("province_name").agg(
            school_count=("school_id", "count"),
            count_211=("f211", "sum"),
            count_985=("f985", "sum"),
            count_dual=("dual_class", "sum"),
            count_admissions=("admissions", "sum"),
            avg_view=("view_total_num", "mean"),
        ).reset_index()
        prov_agg.rename(columns={
            "school_count": "prov_school_count",
            "count_211": "prov_count_211",
            "count_985": "prov_count_985",
            "count_dual": "prov_count_dual",
            "count_admissions": "prov_count_admissions",
            "avg_view": "prov_avg_view",
        }, inplace=True)
        # 比率特征
        prov_agg["prov_ratio_211"] = (prov_agg["prov_count_211"] / prov_agg["prov_school_count"]).fillna(0)
        prov_agg["prov_ratio_985"] = (prov_agg["prov_count_985"] / prov_agg["prov_school_count"]).fillna(0)
        prov_agg["prov_ratio_dual"] = (prov_agg["prov_count_dual"] / prov_agg["prov_school_count"]).fillna(0)

        df = df.merge(prov_agg, on="province_name", how="left")
        self.df = df
        print("✅ 省份聚合特征添加完成")
        return self.df

    # ── 4. 标签处理 ────────────────────────────────────
    def process_tags(self) -> pd.DataFrame:
        """将 tag_name 拆分为多个标签标志列"""
        df = self.df.copy()
        if "tag_name" not in df.columns:
            return self.df

        # 常见标签关键词
        tag_keywords = ["教育部直属", "部省合建", "中央部委", "省属", "市属",
                        "理工", "师范", "医药", "农林", "民族", "军事", "体育",
                        "艺术", "语言", "财经", "政法", "综合", "工科", "文科"]
        for kw in tag_keywords:
            col_name = f"tag_{kw}"
            df[col_name] = df["tag_name"].apply(
                lambda x: 1 if isinstance(x, str) and kw in x else 0
            )
        self.df = df
        print("✅ 标签特征处理完成")
        return self.df

    # ── 5. 归一化 ──────────────────────────────────────
    def normalize_features(self) -> pd.DataFrame:
        """Min-Max 归一化核心评分特征到 [0, 1]"""
        cols = ["f211", "f985", "dual_class", "level_score", "admissions", "type_score"]
        exist = [c for c in cols if c in self.df.columns]
        if exist:
            scaler = MinMaxScaler()
            self.df[exist] = scaler.fit_transform(self.df[exist])
            print(f"✅ 特征归一化完成: {exist}")
        return self.df

    # ── 6. 导出数据 ────────────────────────────────────
    def export_for_scoring(self) -> pd.DataFrame:
        """评分用数据（含省份信息）"""
        cols = ["school_id", "name", "province_name", "city_name",
                "f211", "f985", "dual_class", "level_score",
                "admissions", "type_score",
                "view_total_num", "view_month", "view_week"]
        exist = [c for c in cols if c in self.df.columns]
        out = self.df[exist].copy()
        path = os.path.join(self.output_dir, "for_scoring.csv")
        out.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"✅ 评分数据导出: {path} ({len(out)} 条)")
        return out

    def export_for_clustering(self) -> pd.DataFrame:
        """聚类用数据（不含省份）"""
        cols = ["school_id", "name", "f211", "f985", "dual_class",
                "level_score", "admissions", "type_score"]
        exist = [c for c in cols if c in self.df.columns]
        out = self.df[exist].copy()
        path = os.path.join(self.output_dir, "for_clustering.csv")
        out.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"✅ 聚类数据导出: {path} ({len(out)} 条)")
        return out

    def export_analysis_data(self) -> None:
        """导出交叉分析/关联分析等所需的全量特征数据"""
        cols = [
            "school_id", "name", "province_name", "city_name",
            "nature_name", "level_name", "type_name", "tag_name",
            "belong", "f211", "f985", "dual_class", "admissions",
            "central", "department", "level_score", "type_score",
            "view_total_num", "view_month", "view_week",
        ]
        # 加上省份聚合特征
        extra = [c for c in self.df.columns if c.startswith("prov_")]
        all_cols = cols + extra
        exist = [c for c in all_cols if c in self.df.columns]
        out = self.df[exist].copy()
        path = os.path.join(self.output_dir, "for_analysis.csv")
        out.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"✅ 分析全量数据导出: {path} ({len(out)} 条, {len(exist)} 列)")

    def export_feature_description(self) -> None:
        """输出字段说明"""
        lines = ["特征字段说明（供 B 和 C 使用）", "=" * 50, ""]
        for col, desc in self.FIELD_MAP.items():
            if col in self.df.columns:
                lines.append(f"{col:20s} : {desc}")
        lines += [
            "", "省份聚合特征:", "-" * 30,
            "prov_school_count  : 该省份学校总数",
            "prov_count_211     : 该省份211高校数",
            "prov_count_985     : 该省份985高校数",
            "prov_count_dual    : 该省份双一流高校数",
            "prov_count_admissions : 该省份强基计划学校数",
            "prov_avg_view      : 该省份平均访问量",
            "prov_ratio_211     : 该省份211比例",
            "prov_ratio_985     : 该省份985比例",
            "prov_ratio_dual    : 该省份双一流比例",
        ]
        path = os.path.join(self.output_dir, "feature_description.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(f"✅ 字段说明导出: {path}")

    # ── 一键运行 ──────────────────────────────────────
    def run_all(self) -> None:
        print("\n" + "=" * 50)
        print("  A - 特征工程模块开始执行")
        print("=" * 50)

        print("\n📊 1. 数据预处理...")
        self.preprocess()

        print("\n📊 2. 编码学历层次...")
        self.encode_level()

        print("\n📊 3. 编码院校类型...")
        self.encode_type()

        print("\n📊 4. 添加省份聚合特征...")
        self.add_province_features()

        print("\n📊 5. 处理标签特征...")
        self.process_tags()

        print("\n📊 6. 特征归一化...")
        self.normalize_features()

        print("\n📊 7. 导出数据...")
        self.export_for_scoring()
        self.export_for_clustering()
        self.export_analysis_data()
        self.export_feature_description()

        print("\n" + "=" * 50)
        print("  ✅ A 特征工程全部完成！")
        print(f"  📁 输出目录: {self.output_dir}")
        print("=" * 50)


if __name__ == "__main__":
    fe = FeatureEngineer()
    fe.run_all()
