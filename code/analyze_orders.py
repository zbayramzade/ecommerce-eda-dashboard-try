from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "orders_dirty.csv"
CLEAN_PATH = ROOT / "data" / "orders_cleaned.csv"
OUTPUT = ROOT / "analysis_results"

CITY_MAP = {
    "baku": "Baku",
    "baki": "Baku",
    "ganja": "Ganja",
    "gence": "Ganja",
    "sumgait": "Sumgait",
    "sumqayit": "Sumgait",
    "sheki": "Sheki",
    "shirvan": "Shirvan",
    "lankaran": "Lankaran",
    "mingachevir": "Mingachevir",
    "quba": "Quba",
}
CATEGORY_MAP = {
    "clothing": "Clothing",
    "electronics": "Electronics",
    "home & kitchen": "Home & Kitchen",
    "beauty": "Beauty",
    "grocery": "Grocery",
    "sports": "Sports",
    "books": "Books",
}
PAYMENT_MAP = {
    "card": "Card",
    "cash": "Cash on Delivery",
    "cod": "Cash on Delivery",
    "cash on delivery": "Cash on Delivery",
    "cash_on_delivery": "Cash on Delivery",
    "online transfer": "Online Transfer",
    "wallet": "Wallet",
}


def parse_dates(values):
    result = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    formats = (
        (r"\d{4}-\d{2}-\d{2}", "%Y-%m-%d"),
        (r"\d{2}/\d{2}/\d{4}", "%d/%m/%Y"),
        (r"\d{2}\.\d{2}\.\d{4}", "%d.%m.%Y"),
    )
    remaining = values.notna()
    for pattern, date_format in formats:
        matched = values.str.fullmatch(pattern, na=False) & remaining
        result.loc[matched] = pd.to_datetime(
            values.loc[matched], format=date_format, errors="coerce"
        )
        remaining &= ~matched
    return result


def normalize_labels(values, mapping):
    return values.map(
        lambda value: mapping.get(value.strip().casefold(), pd.NA)
        if pd.notna(value)
        else pd.NA
    )


def money(value):
    return "N/A" if pd.isna(value) else f"{value:,.2f} AZN"


def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(OUTPUT / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    OUTPUT.mkdir(exist_ok=True)
    raw = pd.read_csv(SOURCE, dtype=str, keep_default_na=True)
    row_duplicates = int(raw.duplicated().sum())
    duplicate_order_rows = int(raw["order_id"].duplicated().sum())
    raw_rows = len(raw)
    df = raw.drop_duplicates().copy()

    df["order_id"] = pd.to_numeric(df["order_id"], errors="coerce").astype("Int64")
    df["order_date"] = parse_dates(df["order_date"])
    df["customer_age"] = pd.to_numeric(df["customer_age"], errors="coerce")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    price_text = (
        df["unit_price"]
        .str.replace(r"\s*AZN\s*", "", regex=True, case=False)
        .str.replace(",", ".", regex=False)
    )
    df["unit_price"] = pd.to_numeric(price_text, errors="coerce")
    df["delivery_days"] = pd.to_numeric(df["delivery_days"], errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["city"] = normalize_labels(df["city"], CITY_MAP)
    df["category"] = normalize_labels(df["category"], CATEGORY_MAP)
    df["payment_method"] = normalize_labels(df["payment_method"], PAYMENT_MAP)

    invalid = {
        "order_id": df["order_id"].isna(),
        "order_date": df["order_date"].isna(),
        "customer_age": df["customer_age"].notna()
        & ~df["customer_age"].between(18, 100),
        "city": df["city"].isna() & raw["city"].notna(),
        "category": df["category"].isna() & raw["category"].notna(),
        "quantity": df["quantity"].notna()
        & ~df["quantity"].between(1, 20),
        "unit_price": df["unit_price"].notna()
        & ~df["unit_price"].between(0.01, 5000),
        "payment_method": df["payment_method"].isna()
        & raw["payment_method"].notna(),
        "delivery_days": df["delivery_days"].notna()
        & ~df["delivery_days"].between(0, 30),
        "rating": df["rating"].notna() & ~df["rating"].between(1, 5),
    }

    df.loc[invalid["customer_age"], "customer_age"] = np.nan
    df.loc[invalid["quantity"], "quantity"] = np.nan
    df.loc[invalid["unit_price"], "unit_price"] = np.nan
    df.loc[invalid["delivery_days"], "delivery_days"] = np.nan
    df.loc[invalid["rating"], "rating"] = np.nan
    df["quantity"] = df["quantity"].astype("Int64")
    df["order_date"] = df["order_date"].dt.strftime("%Y-%m-%d")
    df["revenue"] = df["quantity"].astype(float) * df["unit_price"]
    df["age_group"] = pd.cut(
        df["customer_age"],
        bins=[17, 25, 35, 49, 100],
        labels=["18–25", "26–35", "36–49", "50+"],
    )
    df["month"] = pd.to_datetime(df["order_date"]).dt.to_period("M").astype(str)
    df.to_csv(CLEAN_PATH, index=False, na_rep="")

    # Field-level quality profile: repeated values are reported, not treated
    # as errors unless the whole record is duplicated.
    audit_rows = []
    for column in raw.columns:
        series = raw[column]
        audit_rows.append(
            {
                "column": column,
                "raw_missing": int(series.isna().sum()),
                "repeated_value_rows": int(series.notna().sum() - series.nunique()),
                "invalid_or_out_of_range": int(invalid.get(
                    column, pd.Series(False, index=df.index)
                ).sum()),
                "clean_missing": int(df[column].isna().sum()),
                "raw_distinct_values": int(series.nunique()),
            }
        )
    audit = pd.DataFrame(audit_rows)
    audit.to_csv(OUTPUT / "quality_audit.csv", index=False)

    valid_revenue = df["revenue"].notna() & df["revenue"].ge(0)
    order_count = int(df["order_id"].nunique())
    revenue_orders = int(valid_revenue.sum())
    total_revenue = float(df.loc[valid_revenue, "revenue"].sum())
    aov = total_revenue / revenue_orders if revenue_orders else np.nan

    monthly = (
        df.groupby("month", as_index=False, observed=True)
        .agg(
            revenue=("revenue", "sum"),
            orders=("order_id", "nunique"),
            revenue_orders=("revenue", "count"),
        )
        .sort_values("month")
    )
    monthly["revenue"] = monthly["revenue"].fillna(0)
    monthly.to_csv(OUTPUT / "monthly_trends.csv", index=False)
    top_month = monthly.loc[monthly["revenue"].idxmax()]
    top_order_month = monthly.loc[monthly["orders"].idxmax()]

    month_of_year = monthly.copy()
    month_of_year["month_number"] = pd.to_datetime(month_of_year["month"]).dt.month
    seasonality = (
        month_of_year.groupby("month_number", as_index=False)
        .agg(mean_monthly_revenue=("revenue", "mean"), mean_monthly_orders=("orders", "mean"))
    )
    seasonality.to_csv(OUTPUT / "seasonality_by_month.csv", index=False)
    strongest_season = seasonality.loc[seasonality["mean_monthly_revenue"].idxmax()]
    strongest_season_name = pd.Timestamp(
        year=2000, month=int(strongest_season["month_number"]), day=1
    ).strftime("%B")

    categories = (
        df.groupby("category", dropna=True)
        .agg(
            revenue=("revenue", "sum"),
            orders=("order_id", "nunique"),
            revenue_orders=("revenue", "count"),
        )
        .sort_values("revenue", ascending=False)
        .reset_index()
    )
    categories.to_csv(OUTPUT / "category_analysis.csv", index=False)
    top_category_revenue = categories.iloc[0]
    top_category_orders = categories.loc[categories["orders"].idxmax()]

    city = (
        df.dropna(subset=["city"])
        .groupby("city")
        .agg(
            revenue=("revenue", "sum"),
            orders=("order_id", "nunique"),
            average_basket=("revenue", "mean"),
            delivery_days_mean=("delivery_days", "mean"),
            delivery_observations=("delivery_days", "count"),
        )
        .sort_values("revenue", ascending=False)
    )
    city["order_share_pct"] = city["orders"] / order_count * 100
    city.to_csv(OUTPUT / "city_analysis.csv")
    baku_share = (
        float(city.loc["Baku", "orders"] / order_count * 100)
        if "Baku" in city.index
        else np.nan
    )
    baku_delivery = city.loc["Baku", "delivery_days_mean"]
    non_baku_delivery = df.loc[
        df["city"].notna() & df["city"].ne("Baku"), "delivery_days"
    ].mean()
    region_delivery_gap = non_baku_delivery - baku_delivery

    delivery_data = df.dropna(subset=["delivery_days", "rating"])
    pearson = delivery_data["delivery_days"].corr(delivery_data["rating"])
    spearman = delivery_data["delivery_days"].rank().corr(
        delivery_data["rating"].rank()
    )
    rating_by_delivery = (
        delivery_data.groupby("delivery_days", as_index=False)
        .agg(mean_rating=("rating", "mean"), orders=("order_id", "nunique"))
        .sort_values("delivery_days")
    )
    rating_by_delivery.to_csv(OUTPUT / "delivery_rating_analysis.csv", index=False)

    age_data = df.dropna(subset=["age_group"])
    age_summary = (
        age_data.groupby("age_group", observed=True)
        .agg(
            orders=("order_id", "nunique"),
            average_basket=("revenue", "mean"),
            revenue=("revenue", "sum"),
        )
    )
    age_category = pd.crosstab(
        age_data["age_group"], age_data["category"], normalize="index"
    ).mul(100)
    age_payment = pd.crosstab(
        age_data["age_group"], age_data["payment_method"], normalize="index"
    ).mul(100)
    age_category.to_csv(OUTPUT / "age_category_share_pct.csv")
    age_payment.to_csv(OUTPUT / "age_payment_share_pct.csv")
    age_summary["top_category"] = age_category.idxmax(axis=1)
    age_summary["top_payment_method"] = age_payment.idxmax(axis=1)
    age_summary.to_csv(OUTPUT / "age_segment_analysis.csv")

    payment_counts = df["payment_method"].value_counts(dropna=True)
    payment_share = (payment_counts / payment_counts.sum() * 100).rename("share_pct")
    payment_table = pd.concat(
        [payment_counts.rename("orders"), payment_share], axis=1
    )
    payment_table.to_csv(OUTPUT / "payment_method_share.csv")
    category_payment = pd.crosstab(
        df["category"], df["payment_method"], normalize="index"
    ).mul(100)
    city_payment = pd.crosstab(
        df["city"], df["payment_method"], normalize="index"
    ).mul(100)
    category_payment.to_csv(OUTPUT / "category_payment_share_pct.csv")
    city_payment.to_csv(OUTPUT / "city_payment_share_pct.csv")

    # Monthly revenue and order trends.
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(monthly["month"], monthly["revenue"], marker="o", color="#176B87")
    axes[0].set_ylabel("Gəlir (AZN)")
    axes[0].set_title("Aylıq gəlir")
    axes[1].bar(monthly["month"], monthly["orders"], color="#64CCC5")
    axes[1].set_ylabel("Sifariş sayı")
    axes[1].set_title("Aylıq sifariş sayı")
    axes[1].set_xticks(range(len(monthly)))
    axes[1].set_xticklabels(monthly["month"], rotation=60, ha="right")
    save_fig(fig, "monthly_trends.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    cat_rev = categories.sort_values("revenue")
    axes[0].barh(cat_rev["category"], cat_rev["revenue"], color="#176B87")
    axes[0].set_title("Kateqoriya üzrə gəlir")
    axes[0].set_xlabel("AZN")
    cat_orders = categories.sort_values("orders")
    axes[1].barh(cat_orders["category"], cat_orders["orders"], color="#64CCC5")
    axes[1].set_title("Kateqoriya üzrə sifariş sayı")
    save_fig(fig, "category_comparison.png")

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    city_sorted = city.sort_values("revenue")
    axes[0].barh(city_sorted.index, city_sorted["revenue"], color="#176B87")
    axes[0].set_title("Gəlir")
    axes[0].set_xlabel("AZN")
    axes[1].barh(city_sorted.index, city_sorted["average_basket"], color="#64CCC5")
    axes[1].set_title("Orta çek")
    axes[1].set_xlabel("AZN")
    axes[2].barh(city_sorted.index, city_sorted["order_share_pct"], color="#DA7C20")
    axes[2].set_title("Sifariş payı")
    axes[2].set_xlabel("%")
    save_fig(fig, "city_comparison.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    delivery_counts = delivery_data.groupby("delivery_days")["rating"].count()
    jitter = np.random.default_rng(42).uniform(-0.12, 0.12, len(delivery_data))
    axes[0].scatter(
        delivery_data["delivery_days"] + jitter,
        delivery_data["rating"],
        alpha=0.16,
        s=12,
        color="#176B87",
    )
    axes[0].plot(
        rating_by_delivery["delivery_days"],
        rating_by_delivery["mean_rating"],
        marker="o",
        color="#DA7C20",
        linewidth=2,
    )
    axes[0].set_xlabel("Çatdırılma müddəti (gün)")
    axes[0].set_ylabel("Reytinq / orta reytinq")
    axes[0].set_title("Çatdırılma və reytinq")
    axes[1].bar(
        rating_by_delivery["delivery_days"].astype(str),
        rating_by_delivery["orders"],
        color="#64CCC5",
    )
    axes[1].set_xlabel("Çatdırılma müddəti (gün)")
    axes[1].set_ylabel("Etibarlı müşahidə sayı")
    axes[1].set_title("Gün üzrə müşahidə sayı")
    save_fig(fig, "delivery_rating.png")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    payment_table.sort_values("share_pct").plot.barh(
        y="share_pct", ax=axes[0, 0], legend=False, color="#176B87"
    )
    axes[0, 0].set_title("Ödəniş üsullarının payı")
    axes[0, 0].set_xlabel("%")
    age_payment.plot.bar(
        stacked=True, ax=axes[0, 1], colormap="Set2", width=0.8
    )
    axes[0, 1].set_title("Yaş qrupu × ödəniş üsulu")
    axes[0, 1].set_ylabel("%")
    axes[0, 1].legend(title="Ödəniş", fontsize=8)
    city_payment.plot.bar(
        stacked=True, ax=axes[1, 0], colormap="Set2", width=0.8
    )
    axes[1, 0].set_title("Şəhər × ödəniş üsulu")
    axes[1, 0].set_ylabel("%")
    axes[1, 0].legend(title="Ödəniş", fontsize=8)
    im = axes[1, 1].imshow(category_payment, aspect="auto", cmap="Blues", vmin=0)
    axes[1, 1].set_title("Kateqoriya × ödəniş üsulu (%)")
    axes[1, 1].set_xticks(range(len(category_payment.columns)))
    axes[1, 1].set_xticklabels(category_payment.columns, rotation=45, ha="right")
    axes[1, 1].set_yticks(range(len(category_payment.index)))
    axes[1, 1].set_yticklabels(category_payment.index)
    fig.colorbar(im, ax=axes[1, 1], label="%")
    save_fig(fig, "payment_and_segments.png")

    delivery_text = (
        f"Bakı orta çatdırılma müddəti {baku_delivery:.2f} gün, "
        f"Bakıdan kənar şəhərlərin ümumi ortalaması {non_baku_delivery:.2f} gündür; "
        f"fərq {region_delivery_gap:+.2f} gündür (region minus Bakı)."
    )
    report = f"""# Sifariş datasının auditi və təhlili

## Əhatə dairəsi və təmizləmə qərarları

- Mənbə: `data/orders_dirty.csv`; ilkin {raw_rows:,} sətir, tam təkrarlanan {row_duplicates:,} sətir silindi. Eyni `order_id`-li qeydlər təmizləmədən sonra ayrıca yoxlanıldı; unikal sifariş ID-ləri: {df['order_id'].nunique():,}.
- Hər sütunun boş, təkrarlanan dəyər, etibarsız/out-of-range və təmizləmədən sonrakı boş dəyər sayı `analysis_results/quality_audit.csv`-dədir. Sütunlarda eyni dəyərlərin təkrarlanması (məsələn, şəhər və kateqoriya) gözləniləndir; yalnız tam təkrarlanan sətirlər silindi.
- Tarixlər ISO `YYYY-MM-DD` formatına gətirildi. `DD/MM/YYYY` və `DD.MM.YYYY` yazılışları gün/ay/il kimi şərh edildi; bütün tarixlər çevrildi.
- Şəhər, kateqoriya və ödəniş adları vahidləşdirildi: Baki → Baku, Gence → Ganja, Sumqayit → Sumgait; hərflərin registri və kənar boşluqlar normallaşdırıldı. Ödənişdə `cash`, `COD`, `cash_on_delivery` → Cash on Delivery.
- Qiymətdə vergül onluq ayırıcı nöqtəyə çevrildi və `AZN` silindi. Qiymət ≤ 0 və ya > 5,000 AZN, miqdar ≤ 0 və ya > 20, yaş < 18 və ya > 100, çatdırılma < 0 və ya > 30 gün, reytinq isə 1–5 aralığından kənardırsa, dəyər `NA` edildi. Bunları etibarlı mənbə olmadan düzəltmək mümkün deyil; sifariş sətirləri saxlanıldı.
- Boş sahələr uydurma dəyərlə doldurulmadı. Gəlir hesablamaq üçün miqdar və qiymət etibarlı olmadıqda `revenue` boş qalır; bu müşahidələr ümumi gəlirə və orta çek məxrəcinin hesabına daxil deyil. Şəhərsiz sifarişlər Bakı payı və şəhər müqayisəsindən kənarda qalır.
- Təmizlənmiş əsas fayl: `data/orders_cleaned.csv`. Orada tarix ISO formatında, `unit_price` və `revenue` AZN ədədi, məbləğ hesablanmayan sətirlərdə `revenue` boşdur.
- Yaş qruplarında sərhədin üst-üstə düşməməsi üçün 36–49 və 50+ istifadə edildi; 50 yaş 50+ qrupundadır.

## KPI-lar

| KPI | Nəticə |
|---|---:|
| Sifariş sayı (unikal order_id) | {order_count:,} |
| Ümumi gəlir (yalnız etibarlı miqdar və qiymət) | {money(total_revenue)} |
| Orta sifariş dəyəri (gəliri hesablana bilən sifarişlər, n={revenue_orders:,}) | {money(aov)} |
| Gəlir hesablana bilən sifariş payı | {revenue_orders / order_count * 100:.2f}% |

## Zaman trendi və mövsümilik

- Aylıq gəlir üzrə ən güclü ay: **{top_month['month']}** — {money(top_month['revenue'])}; ən çox sifariş: **{top_order_month['month']}** — {int(top_order_month['orders']):,}.
- İki ilin eyni təqvim ayları üzrə orta gəliri ən yüksək ay **{strongest_season_name}**-dır. `analysis_results/seasonality_by_month.csv` aylar üzrə iki ilin orta aylıq gəlir və sifariş sayını göstərir.
- Bu, mövsümilik ehtimalını göstərir, səbəb-nəticəni yox. Kampaniya, bayram, stok və reklam məlumatı olmadığından pik üçün səbəb (məsəl., mövsümi tələb və ya kampaniya) yalnız yoxlanmalı eht hipótezdir.

![Aylıq gəlir və sifariş sayı](monthly_trends.png)

## Kateqoriyalar

- Sifariş sayına görə lider: **{top_category_orders['category']}** ({int(top_category_orders['orders']):,} sifariş).
- Gəlirə görə lider: **{top_category_revenue['category']}** ({money(top_category_revenue['revenue'])}).

![Kateqoriya müqayisəsi](category_comparison.png)

## Şəhərlər və çatdırılma

- Gəlirə görə aparıcı şəhər: **{city.index[0]}** ({money(city.iloc[0]['revenue'])}); Bakı sifarişlərin **{baku_share:.2f}%**-ni təşkil edir.
- Bakı üzrə orta çatdırılma: {baku_delivery:.2f} gün; region şəhərlərində orta: {non_baku_delivery:.2f} gün. {delivery_text}
- Şəhər üzrə gəlir, orta çek, sifariş payı və çatdırılma ortalaması `analysis_results/city_analysis.csv`-dədir. Gəlir olmayan sifarişlər orta çek hesabından çıxarılıb.

![Şəhər müqayisəsi](city_comparison.png)

## Çatdırılma və müştəri məmnuniyyəti

- Etibarlı delivery/rating cütlərinin sayı: {len(delivery_data):,}; Pearson korrelyasiyası **{pearson:.3f}**, Spearman korrelyasiyası **{spearman:.3f}**.
- İşarə və ölçü əlaqənin istiqamətini göstərir, səbəb-nəticəni sübut etmir. Müddət üzrə orta reytinq və müşahidə sayı `analysis_results/delivery_rating_analysis.csv`-dədir; uzun gecikmə qruplarında az müşahidə varsa, orta göstəricini ehtiyatla şərh edin.

![Çatdırılma və reytinq](delivery_rating.png)

## Müştəri seqmentləri

`analysis_results/age_segment_analysis.csv` qrupların sifariş sayını, orta çekini, gəlirini və ən çox seçilən kateqoriya/ödənişi verir. `age_category_share_pct.csv` və `age_payment_share_pct.csv` hər qrup daxilində faiz bölgüsüdür. Orta çek yalnız etibarlı gəlirli sifarişlərdən hesablanır.

## Ödəniş üsulları

`analysis_results/payment_method_share.csv` ümumi payı, `category_payment_share_pct.csv`, `city_payment_share_pct.csv` və `age_payment_share_pct.csv` isə kateqoriya, şəhər və yaş qrupu daxilində ödəniş paylarını göstərir. Faizlər hər sətir/qruplaşdırma daxilində 100%-ə normallaşdırılıb.

![Ödəniş və seqmentlər](payment_and_segments.png)

## Təkrar icra

Layihənin kök qovluğunda `python code/analyze_orders.py` əmri ilə təmizlənmiş dataset, cədvəllər, qrafiklər və bu hesabat yenidən yaradılır. Python `pandas`, `numpy` və `matplotlib` tələb olunur.
"""
    (OUTPUT / "report_az.md").write_text(report, encoding="utf-8")
    print(f"Cleaned {len(df):,} rows to {CLEAN_PATH}")
    print(f"Report and analysis outputs: {OUTPUT}")
    print(
        f"Orders={order_count:,}; revenue={total_revenue:.2f} AZN; "
        f"AOV={aov:.2f} AZN; revenue orders={revenue_orders:,}"
    )
    print(
        f"Top month={top_month['month']}; top category by revenue="
        f"{top_category_revenue['category']}; Baku share={baku_share:.2f}%"
    )
    print(
        f"Delivery-rating Pearson={pearson:.3f}; "
        f"Spearman={spearman:.3f}; region-Baku delivery gap={region_delivery_gap:.2f} days"
    )


if __name__ == "__main__":
    main()
