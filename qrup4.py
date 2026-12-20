import argparse, textwrap
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.styles import Font, PatternFill
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error as mae, r2_score as r2
COLUMNS = ["bank", "mehsul_tipi", "muddet_ay", "illik_faiz", "min_mebleg"]
PRODUCTS = {"kredit": "Kredit", "əmanət": "Əmanət"}
TERM, RATE = "12 ay əlavə müddət (faiz bəndi)", "İllik faiz (%)"; plt.switch_backend("Agg")
def aylik_odenis(mebleg, faiz, ay):
    if mebleg < 0 or ay <= 0 or faiz < 0: raise ValueError("Məbləğ və faiz mənfi, müddət isə sıfırdan böyük olmalıdır.")
    r = faiz / 1200
    return mebleg / ay if r == 0 else mebleg * r / (1 - (1 + r) ** -ay)
def emanet_boyume(mebleg, faiz, ay):
    if mebleg < 0 or ay < 0 or faiz < 0: raise ValueError("Məbləğ, müddət və faiz mənfi ola bilməz.")
    for _ in range(ay):
        mebleg *= 1 + faiz / 1200
    return mebleg
def temizle_melumat(ham):
    if missing := sorted(set(COLUMNS) - set(ham.columns)): raise ValueError(f"CSV-də tələb olunan sütun(lar) yoxdur: {missing}")
    data = ham[COLUMNS].copy()
    data["bank"] = data["bank"].astype("string").str.strip()
    data["mehsul_tipi"] = data["mehsul_tipi"].astype("string").str.strip().str.casefold().map(PRODUCTS)
    data[COLUMNS[2:]] = data[COLUMNS[2:]].apply(pd.to_numeric, errors="coerce")
    if (unknown := data["mehsul_tipi"].isna()).any(): raise ValueError(f"Tanınmayan məhsul tipi: {ham.loc[unknown, 'mehsul_tipi'].unique()}")
    duplicates, data = int(data.duplicated().sum()), data.drop_duplicates().copy()
    filled = int(data["min_mebleg"].isna().sum())
    data["min_mebleg"] = data.groupby(["bank", "mehsul_tipi"])["min_mebleg"].transform(lambda v: v.fillna(v.median()))
    bad_rate = (data["illik_faiz"] < 0) | (data["illik_faiz"] > 100)
    bad = data.isna().any(axis=1) | bad_rate | (data["muddet_ay"] <= 0) | (data["min_mebleg"] <= 0)
    data = data[~bad].astype({"muddet_ay": int, "illik_faiz": float, "min_mebleg": float})
    data = data.sort_values(["mehsul_tipi", "bank", "muddet_ay"]).reset_index(drop=True)
    return data, {"duplicates_removed": duplicates, "minimums_filled": filled, "invalid_rates_found": int(bad_rate.sum()), "invalid_rows_removed": int(bad.sum()),
                  "rows_after_cleaning": len(data), "rows_by_product": data["mehsul_tipi"].value_counts().to_dict()}
def muqayise(data, tip, mebleg, ay):  # ən sərfəli təklif birinci sətirdə
    o = data[(data["mehsul_tipi"] == tip) & (data["muddet_ay"] == ay) & (data["min_mebleg"] <= mebleg)].copy()
    if tip == "Kredit":
        o["ayliq_odenis"] = o["illik_faiz"].map(lambda f: aylik_odenis(mebleg, f, ay))
        o["umumi_artiq_odenis"] = o["ayliq_odenis"] * ay - mebleg
        return o.sort_values(["ayliq_odenis", "bank"]).reset_index(drop=True)
    o["yekun_mebleg"] = o["illik_faiz"].map(lambda f: emanet_boyume(mebleg, f, ay))
    o["qazanc"] = o["yekun_mebleg"] - mebleg
    return o.sort_values(["qazanc", "bank"], ascending=[False, True]).reset_index(drop=True)
def tovsiye(data, mebleg, tip, ay):
    if (name := PRODUCTS.get(tip.strip().casefold())) is None: raise ValueError("tip 'Kredit' və ya 'Əmanət' olmalıdır.")
    if (offers := muqayise(data, name, mebleg, ay)).empty: raise ValueError(f"{ay} ay üçün məbləğ şərtinə uyğun {name} təklifi yoxdur.")
    return offers.iloc[0].to_dict()
def neticeler(data):  # 3 qrafik üçün nəticə cümlələri məlumatdan hesablanır
    out = []
    for p in PRODUCTS.values():
        g = data[data["mehsul_tipi"] == p].sort_values("muddet_ay").groupby("bank")["illik_faiz"]
        out.append(f"{p}: ən yüksək faiz {g.mean().idxmax()}, ən aşağı {g.mean().idxmin()} bankındadır; {len(g)} bankın {int((g.last() > g.first()).sum())}-də müddət uzandıqca faiz artır.")
    s = data[(data["mehsul_tipi"] == "Kredit") & (data["muddet_ay"] == 24)].set_index("bank")["illik_faiz"]
    return out + [f"24 ayda ən aşağı kredit faizi {s.idxmin()} ({s.min():.1f}%), ən yüksəyi {s.idxmax()} ({s.max():.1f}%); fərq {s.max() - s.min():.1f} faiz bəndi."]
def model_hesabat(data):
    rows, bank_rows = [], []
    for product in PRODUCTS.values():
        s = data[data["mehsul_tipi"] == product]; x, y = s[["muddet_ay"]], s["illik_faiz"]
        m = LinearRegression().fit(x, y)
        p, base = m.predict(x), [y.mean()] * len(y)
        rows.append({"Məhsul": product, "Sətir sayı": len(s), "Müddət əmsalı (faiz bəndi/ay)": m.coef_[0], TERM: m.coef_[0] * 12, "Model MAE": mae(y, p), "Model R²": r2(y, p),
                     "Baza MAE": mae(y, base), "Baza R²": r2(y, base), "Orta faiz (baza)": y.mean()})
        xb = pd.get_dummies(s[["muddet_ay", "bank"]], columns=["bank"], dtype=float)
        mb = LinearRegression().fit(xb, y)
        bank_rows.append({"Məhsul": product, "Bank + müddət MAE": mae(y, mb.predict(xb)), "Bank + müddət R²": r2(y, mb.predict(xb)),
                          "Müddət əmsalı (faiz bəndi/ay)": mb.coef_[0], TERM: mb.coef_[0] * 12})
    return pd.DataFrame(rows), pd.DataFrame(bank_rows)
def qrafikler(data, folder):
    folder.mkdir(parents=True, exist_ok=True)
    notes = neticeler(data)
    def save(ax, title, xlabel, name, grid, note):
        ax.set(title=title, xlabel=xlabel, ylabel=RATE)
        ax.figure.text(0.5, -0.03, textwrap.fill(note, 95), ha="center", va="top", fontsize=8)
        ax.grid(axis=grid, alpha=0.25)
        ax.figure.savefig(folder / name, dpi=150, bbox_inches="tight")
        plt.close(ax.figure)
    for (product, name), note in zip([("Kredit", "kredit_faizleri.png"), ("Əmanət", "emanet_faizleri.png")], notes):
        ax = data[data["mehsul_tipi"] == product].pivot(index="muddet_ay", columns="bank", values="illik_faiz").plot(marker="o", figsize=(8, 4.5))
        ax.legend(title="Bank", loc="center left", bbox_to_anchor=(1, 0.5))
        save(ax, f"{product} faizləri və müddət", "Müddət (ay)", name, "both", note)
    s = data[(data["mehsul_tipi"] == "Kredit") & (data["muddet_ay"] == 24)].sort_values("bank")
    ax = s.plot.bar(x="bank", y="illik_faiz", legend=False, figsize=(8, 4.5), color="#6f42c1")
    save(ax, "24 aylıq kredit faizləri", "Bank", "24_ay_kredit_bar.png", "y", notes[2])
def add_chart(sheet, chart, title, xlabel, anchor, first, last, max_col):
    chart.title, chart.x_axis.title, chart.y_axis.title = title, xlabel, RATE
    chart.add_data(Reference(sheet, min_col=2, max_col=max_col, min_row=first, max_row=last), titles_from_data=True)
    chart.set_categories(Reference(sheet, min_col=1, min_row=first + 1, max_row=last))
    sheet.add_chart(chart, anchor)
def excel_hesabat(clean, credits, deposits, metrics, bank_metrics, path):
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        rates = [(f"{p} faizləri", clean[clean["mehsul_tipi"] == p].pivot(
            index="muddet_ay", columns="bank", values="illik_faiz").reset_index()) for p in PRODUCTS.values()]
        for name, df in [("Təmiz məlumat", clean), *rates, ("Kredit müqayisəsi", credits), ("Əmanət müqayisəsi", deposits), ("Model", metrics)]:
            df.to_excel(writer, sheet_name=name, index=False)
        bank_metrics.to_excel(writer, sheet_name="Model", index=False, startrow=len(metrics) + 3)
        for p in PRODUCTS.values():
            sh = writer.book[f"{p} faizləri"]
            sh.freeze_panes = "B2"
            add_chart(sh, LineChart(), f"{p} faizləri və müddət", "Müddət (ay)", "I2", 1, sh.max_row, sh.max_column)
        sh = writer.book["Kredit faizləri"]; start = sh.max_row + 3
        bars = clean[(clean["mehsul_tipi"] == "Kredit") & (clean["muddet_ay"] == 24)]
        bars[["bank", "illik_faiz"]].set_axis(["Bank", "24 ay faiz (%)"], axis=1).to_excel(writer, sheet_name="Kredit faizləri", index=False, startrow=start - 1)
        add_chart(sh, BarChart(), "24 aylıq kredit faizləri", "Bank", "I20", start, start + len(bars), 2)
        for sh in writer.book.worksheets:
            sh.freeze_panes = sh.freeze_panes or "A2"
            sh.auto_filter.ref = sh.dimensions
            for cell in sh[1]:
                cell.font, cell.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="172554")
            for cells in sh.columns:
                sh.column_dimensions[cells[0].column_letter].width = min(max(len(str(c.value or "")) for c in cells) + 2, 32)
def metn_hesabat(total, audit, credits, deposits, metrics, bank_metrics, notes, path):
    c, d, count = credits.iloc[0], deposits.iloc[0], audit["rows_by_product"]
    m, b = metrics.set_index("Məhsul"), bank_metrics.set_index("Məhsul")["Bank + müddət MAE"]; k, e = m.loc["Kredit"], m.loc["Əmanət"]
    p12, p48 = aylik_odenis(5000, 10.5, 12), aylik_odenis(5000, 10.5, 48)
    path.write_text(f"""QRUP 4 — KREDİT VƏ ƏMANƏT MÜQAYİSƏSİ

1. Məqsəd və məlumat: {total} ilkin qeyd, 6 uydurma bank; rəqəmlər real banklara aid deyil və maliyyə məsləhəti deyil.
2. Yoxlama və təmizləmə: {audit['duplicates_removed']} təkrar silindi; məhsul yazılışları normallaşdırıldı; {audit['minimums_filled']} boş minimum eyni bank/məhsulun medianı ilə dolduruldu; {audit['invalid_rates_found']} qeyri-real faizli sətir tapıldı, cəmi {audit['invalid_rows_removed']} yararsız sətir çıxarıldı. Təmiz məlumat: {audit['rows_after_cleaning']} sətir; kredit {count.get('Kredit', 0)}, əmanət {count.get('Əmanət', 0)}.
3. 5000 AZN, 24 ay kredit: ən aşağı aylıq ödəniş {c['bank']} — illik {c['illik_faiz']:.2f}%, ayda {c['ayliq_odenis']:.2f} AZN, ümumi artıq ödəniş {c['umumi_artiq_odenis']:.2f} AZN. Müqayisəyə yalnız 5000 AZN-i minimum şərtinə uyğun banklar daxildir.
4. 3000 AZN, 12 ay əmanət: ən yüksək qazanc {d['bank']} — illik {d['illik_faiz']:.2f}%, qazanc {d['qazanc']:.2f} AZN, yekun məbləğ {d['yekun_mebleg']:.2f} AZN. Faiz aylıq kapitallaşdırılıb.
5. Müddət və ümumi xərc: eyni 10.5% illik faizdə 5000 AZN kreditin aylıq ödənişi 12 ayda {p12:.2f} AZN, 48 ayda {p48:.2f} AZN-dir; artıq ödəniş müvafiq olaraq {p12 * 12 - 5000:.2f} və {p48 * 48 - 5000:.2f} AZN olur. Müddət uzandıqca aylıq ödəniş azalır, lakin ümumi faiz xərci artır.
6. Sadə model (bütün təmiz sətirlər, təlim nəticələri): +12 ay kredit faizini {k[TERM]:+.3f}, əmanət faizini {e[TERM]:+.3f} faiz bəndi dəyişdirir. Kredit MAE/R² {k['Model MAE']:.3f}/{k['Model R²']:.3f} (orta-faiz bazası MAE {k['Baza MAE']:.3f}); əmanət {e['Model MAE']:.3f}/{e['Model R²']:.3f} (baza MAE {e['Baza MAE']:.3f}). Yəni müddət kredit faizinin dəyişkənliyinin {k['Model R²']:.0%}, əmanətin {e['Model R²']:.0%} hissəsini izah edir; qalanı banklar arasındakı fərqdir (bənd 7-də bank əlavə olunur).
7. Məhdudiyyətlər: təmiz sətirlər kredit/əmanət üçün {k['Sətir sayı']:.0f}/{e['Sətir sayı']:.0f}; nümunə kiçikdir və nəticələr ümumiləşdirilə bilməz. Bank one-hot əlavə ediləndə MAE kreditdə {k['Model MAE']:.3f}-dən {b['Kredit']:.3f}-ə, əmanətdə {e['Model MAE']:.3f}-dən {b['Əmanət']:.3f}-ə düşür: bank kimliyi əlavə izah verir, amma bu nümunə onun müddətdən vacib olduğunu sübut etmir. Yüksək faizli əmanət hər müddət/məbləğ üçün ən yaxşı deyil. Annuitet və aylıq kapitalizasiya sadələşdirilib; komissiya, vergi, əlavə ödəniş və erkən bağlanma nəzərə alınmayıb.

Qrafiklərin nəticələri: {' '.join(notes)}

İstifadə: Python kitabının 6–13, 17, 19, 21-ci fəsilləri; pandas documentation (pandas.pydata.org); scikit-learn LinearRegression documentation (scikit-learn.org).
AI alətindən istifadə: Copilot layihə kodunun ilkin qurulması, təmizləmə və hesabatın avtomatlaşdırılmasında istifadə edilib; nəticələr skriptlə hesablanıb.
""", encoding="utf-8")
def run_analysis(csv_path=None, output_dir=None):
    here = Path(__file__).resolve().parent; out = Path(output_dir or here); out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(csv_path or here / "qrup4_banklar.csv"); clean, audit = temizle_melumat(raw)
    clean.to_csv(out / "temiz_melumat.csv", index=False, encoding="utf-8-sig")
    credits, deposits = muqayise(clean, "Kredit", 5000, 24), muqayise(clean, "Əmanət", 3000, 12)
    metrics, bank_metrics = model_hesabat(clean)
    qrafikler(clean, out / "qrafikler")
    excel_hesabat(clean, credits, deposits, metrics, bank_metrics, out / "Qrup4_hesabat.xlsx")
    metn_hesabat(len(raw), audit, credits, deposits, metrics, bank_metrics, neticeler(clean), out / "Qrup4_1_sehife_hesabat.txt")
    print(raw.dtypes, raw.isna().sum(), raw["illik_faiz"].describe(), raw["mehsul_tipi"].unique(), sep="\n")
    print(f"İlkin ölçü: {raw.shape}; dublikat: {raw.duplicated().sum()}; təmizləmə: {audit}")
    for title, df, cols in [("5000 AZN / 24 ay kredit", credits, ["ayliq_odenis", "umumi_artiq_odenis"]), ("3000 AZN / 12 ay əmanət", deposits, ["qazanc", "yekun_mebleg"])]:
        print(f"\n{title}:\n{df[['bank', 'illik_faiz', *cols]].to_string(index=False)}")
    print("Tövsiyə:", tovsiye(clean, 5000, "Kredit", 24)["bank"], "(kredit),", tovsiye(clean, 3000, "Əmanət", 12)["bank"], "(əmanət)")
    print(f"\nModel:\n{metrics.to_string(index=False)}\n\nHesabat yaradıldı: {out / 'Qrup4_hesabat.xlsx'}")
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Qrup 4 bank təkliflərini təhlil et.")
    p.add_argument("--csv", type=Path, help="Giriş CSV faylı"); p.add_argument("--output", type=Path, help="Nəticə qovluğu")
    a = p.parse_args(); run_analysis(a.csv, a.output)