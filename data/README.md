# Data Directory — Expected File Formats

This directory holds input data for secondary data analysis.
**No data is included in the repository** — all data must be sourced independently
by the researcher and placed in the appropriate sub-folder.

## data/wvs_2017_trust.csv

**Source:** World Values Survey Wave 7 (2017–2022), Turkey module.
**Download:** https://www.worldvaluessurvey.org/WVSDocumentationWV7.jsp
**Access:** Free registration required.
**Official Turkey N:** 2415 respondents (verified at model startup via log output).

### Real File Format (as provided by researcher)

- **Separator:** semicolon (`;`)
- **Header:** row 0 with full column labels
- **Rows:** 2415 data rows in the raw WVS Wave 7 Turkey official sample.
  **Note:** the file actually shipped in this repository is the
  researcher-cleaned version with **2340 rows** (invalid/missing codes on the
  six model items already dropped). The paper reports both numbers
  (raw N = 2415, cleaned N = 2340); the loader's own missing-value filter is a
  no-op on the cleaned file.

Example header and first two rows:
```
Id;Q108: Government's vs individual's responsibility;Q110: Success: hard work vs luck;Q260: Sex;Q262: Age;Q275: Highest educational level: Respondent [ISCED 2011];Q279: Employment status
1;7;5;2;25;6;5
2;2;1;1;26;2;1
```

### Columns Used by the Model

The loader matches columns by **Q-number prefix** (e.g. `"Q110"` matches
`"Q110: Success: hard work vs luck"`), so full label text does not need to
match exactly.

| Q-number | WVS Wave 7 Label | Scale | β Mapping | Interpretation |
|----------|-----------------|-------|-----------|----------------|
| **Q110** (default) | "Success: hard work vs luck" | 1 = hard work brings success … 10 = luck/connections decide | `trust_score = (10 − Q110) / 9` | Low Q110 (meritocracy belief) → high trust_score → high β → agent anchors on personal judgment |
| **Q108** (sensitivity) | "Government's vs individual's responsibility" | 1 = government more responsible … 10 = individuals more responsible | `trust_score = (Q108 − 1) / 9` | High Q108 (individual responsibility) → high trust_score → high β |

**Missing-value codes:** WVS codes −1, −2, −4, −5 and 0 are treated as invalid
and dropped before sampling. The drop count and remaining N are logged at model
startup.

**β generation:** `n_agents` β values are drawn **with replacement** from the
empirical trust_score distribution (equal weights — design weights not in this
extract). `β_i = trust_score_i × beta_scale` (default `beta_scale = 5.0`).

**Theoretical grounding:** Low institutional trust in Turkey (WVS7 Turkey ranks
below OECD average on institutional confidence) translates to low β, making
agents more susceptible to conformity pressure — consistent with the
"düşük güven → sürü psikolojisi" mechanism in CLAUDE.md §1.

### Sensitivity Analysis

The `wvs_item` parameter in `BASE_PARAMS` (run_experiment.py, run_pilot.py)
controls which Q-item is used. Both Q110 and Q108 should be run and compared
before finalising results.

### If File Is Absent

The model uses a **Beta(2, 5) synthetic placeholder** (mean ≈ 0.286,
right-skewed to approximate Turkey's low-trust profile). A warning is logged
at startup. Results produced without the real WVS data **must not be reported
as calibrated findings**.

---

## data/raw/

Place raw input files here (WVS exports, OECD automation risk tables, etc.).
Do not pre-process files — keep them as downloaded.

## data/processed/

Simulation output files are written here by `run_experiment.py` and `run_pilot.py`.
- `experiment_results.csv` — full panel of per-step metrics across all scenarios
- `pilot_results.csv` — per-step metrics from the pilot run (T=300, seed=0, SBM)

---

## OECD Automation Risk Reference

**Parameter:** `shock_target_share = 0.27` (27% of agents directly shocked)
**Source (locked decision, 2026-07-04, see CLAUDE.md "Zemin Verileri"):**
OECD Employment Outlook 2023 — share of employment at high risk of automation
in Türkiye (~27%). Used as task-based *exposure*, not net displacement; swept
0.20–0.35 in sensitivity analysis.
**TODO:** Researcher must add the exact indicator/table and page reference from
OECD Employment Outlook 2023 to the manuscript footnote and references before
submission. (An earlier note here cited "Going Digital in Türkiye"; that
reference is superseded by the locked decision.)

## Ipsos Social Anxiety Reference

**Role:** motivational context only — NOT a parameter calibration.
**Source (locked decision, 2026-07-04):** Ipsos Global Trends 2025 — 56% of
Turkish respondents report fear of technological progress (technological
fatalism). This motivates the post-shock rise in conformity pressure
(`d_post`), which is *sensitivity-swept* over {0.9, 1.2, 1.5}, not point
calibrated. (Earlier notes citing "Ipsos 2023, 63%, d_post calibration target
≈ 0.63" are superseded by the locked decision.)
**TODO:** Researcher must add the exact Ipsos Global Trends 2025 indicator
reference to the manuscript before submission.

---

## Study 2 Veri Sözleşmesi (Data Dictionary)

### Dosya ve Şema

**Kanonik dosya:** `data/wvs_2017_full.csv`
**Fallback:** `data/wvs_2017_trust.csv` (aynı şema — yoksa log uyarısı verilir)
**Beklenen N:** 2340 (araştırmacı tarafından eksik-değerlerden ön-temizlenmiş)
**Ayraç:** `;` (noktalı virgül)
**Kolon eşleşmesi:** Q-önekiyle (`startswith`), tam etiket metni önemli değil

### Kullanılan Kolonlar ve Eşleme Tablosu

| Q-No | WVS Etiketi (kısa) | Ölçek | Study 2 Kullanımı | Eşleme Formülü |
|------|---------------------|-------|-------------------|----------------|
| **Q110** (β birincil) | "Başarı: çalışkanlık mı şans mı" | 1=çalışkanlık … 10=şans/torpil | β çapası (default) | `trust = (10 − Q110) / 9` → `β = trust × beta_scale` |
| **Q108** (β alternatif) | "Devlet mi birey mi sorumlu" | 1=devlet … 10=birey | β duyarlılık testi | `trust = (Q108 − 1) / 9` → `β = trust × beta_scale` |
| **Q260** | Cinsiyet | 1=Erkek, 2=Kadın | Betimsel (alt-grup P(high)) | Ham kod saklanır; blok yapısında kullanılmaz |
| **Q262** | Yaş | Tam sayı (yıl) | Kohort etiketi türetme | Bkz. Kohort Sınırları |
| **Q275** | Eğitim düzeyi [ISCED 2011] | 0–8 (ISCED basamakları) | edu_class ve risk_pool maskesi | ISCED ≤3 → "low_mid"; ≥6 → "high" |
| **Q279** | İstihdam durumu | 1=Tam, 2=Yarı, 3=Kendi hesabına, 7=İşsiz, … | risk_pool maskesi | Bkz. Hedefli Şok Maskesi |

### Eksik-Değer Kuralı

WVS konvansiyonu: negatif kodlar (−1, −2, −4, −5) ve 0 geçersizdir.
Yukarıdaki beş kolonun **herhangi birinde** geçersiz kod olan satırlar örneklemeden ÖNCE düşürülür.
Düşürülen satır sayısı ve kalan N log'a yazılır.

### Hedefli Şok Maskesi (risk_pool)

```
risk_pool = True  ←→  Q279 ∈ {1, 2, 3}  VE  Q275 ≤ 3
```

- Çalışan (tam/yarı/kendi hesabına) + düşük-orta eğitim → OECD yapısal otomasyon riskiyle eşleşen profil
- **İşsizler (Q279=7) kesinlikle risk_pool=False** — şoku yalnızca ağ üzerinden sosyal bulaşmayla alabilirler
- Ampirik hedef pay: ~%44 (WVS7 Türkiye örnekleminde; duyarlılık ±0.06)
- Demografik hedefleme (`shock_targeting="demographic"`) bu havuzdan `round(0.27 × N)` ajan seçer
- Havuz yetersizse `ValueError` fırlatılır (sessiz daralma yasaktır)

### Kohort Sınırları (parametrik)

Varsayılan: `cohort_bins=(30, 50)`

| Etiket | Yaş Aralığı |
|--------|-------------|
| "18-29" | Q262 < 30 |
| "30-49" | 30 ≤ Q262 < 50 |
| "50+"  | Q262 ≥ 50 |

`cohort_bins` parametresi `AnxietyModel` ve `load_agent_attributes`'a geçilebilir.

### Demografik Blok Yapısı

Eğitim-sınıfı × Yaş-kohortu çarpımı → en fazla **6 blok**:

| Blok | edu_class | cohort |
|------|-----------|--------|
| 0 | high    | 18-29 |
| 1 | high    | 30-49 |
| 2 | high    | 50+   |
| 3 | low_mid | 18-29 |
| 4 | low_mid | 30-49 |
| 5 | low_mid | 50+   |

Blok boyutları veri-güdümlüdür (eşit değil). Blok sıralama `sorted(edu_class + "|" + cohort)` ile deterministik.

### Joint Örnekleme

`load_agent_attributes(n_agents, rng, ...)` yerine-koyarak **satır bazında** örnekler:
- Her ajan tek bir WVS katılımcı satırına karşılık gelir
- Q110/Q108 × Q262 × Q275 × Q279 kovaryansı korunur (marjinal örneklemede kaybolurdu)
- Başlangıç fikirleri WVS satırından değil, ağ bloklarından gelir (kaygı maddesi WVS'de yok)
- Fikir bantları bloklara **seed'li rastgele permütasyon** ile eşlenir: eğitim → başlangıç kaygısı sistematik bağlantısı kırılır (CLAUDE.md S2.2)

### Cinsiyet (Q260) — Yapısal Değil, Betimsel

Cinsiyet değişkeni blok yapısına dahil edilmemiştir:
1. Şok değişkeni eğitim blok yapısında zorunludur (kümelenme mekanizması)
2. N=200'de cinsiyet çaprazı blokları istatistiksel açıdan inceltir
3. Cinsiyet alt-grup P(high) analizi post-simülasyon `get_agent_attributes_df()` ile yapılır
