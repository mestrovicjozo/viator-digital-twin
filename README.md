# Viator Digital Twin — Simulacija potražnje

Agent-based simulacija (digitalni blizanac) koja iz povijesti ugovora i stanja
gospodarstva predviđa buduću potražnju za vozilima — broj novih ugovora i veličinu
flote — te uspoređuje scenarije (recesija, turistički procvat…).

> ⚠️ **Napomena o podacima:** Ovaj repozitorij sadrži **samo kod i javne
> Eurostat/DZS podatke**. Viatorovi proprietarni podaci (ugovori, servisi)
> **nisu uključeni** i ne smiju se commitati (vidi `.gitignore`). Kod očekuje
> `UGOVORI VD.xlsx` lokalno u rootu projekta da bi se pokrenuo.

---

## Što radi

Svaki klijent postaje **agent** u simulaciji koji se ponaša kao u stvarnosti —
obnavlja ugovor, mijenja vozilo ili odlazi. Simulacija "odigra" iduće mjesece
**stotine puta** (Monte Carlo) uz stanje gospodarstva, pa iz distribucije ishoda
čita medijan (P50) i raspon nesigurnosti (P10–P90).

```
PODACI                MODELI (uče iz povijesti)            SIMULACIJA          REZULTAT
UGOVORI VD   ─┐   ┌─ Arhetipovi (K-means)            ─┐
              ├──▶│  Ponašanje (log. regresija)       ├──▶ Monte Carlo ──▶ P10/P50/P90
Eurostat ×7  ─┘   └─ Dolasci (Poisson / Neg. binomna) ┘    (200 prolaza)    scenariji
```

---

## Rezultati

### Što pokreće potražnju (korelacija s dolascima novih klijenata)

| Pokazatelj | Korelacija | |
|---|---|---|
| Maloprodaja | **+0.74** | najjača |
| Nezaposlenost | **−0.74** | najjača (obrnuta) |
| Nove registracije auta | +0.59 | |
| Industrijska proizvodnja | +0.33 | |
| Potrošačko povjerenje | +0.27 | |
| Turizam | ≈ 0 | *protuintuitivan nalaz* |
| Inflacija | ≈ 0 | |

**Ključni nalaz:** Viatorovu potražnju pokreće **opća kupovna moć**
(maloprodaja + zaposlenost), **ne turizam** — iako je Hrvatska turistička zemlja.
Posljedica: prvi znak pada vidi se u državnoj maloprodaji prije nego u vlastitim brojkama.

### Scenariji (očekivani ugovori, 12 mjeseci)

| Scenarij | Δ vs baseline |
|---|---|
| Recesija | **−63 %** |
| Baseline (kao danas) | ~400 ugovora |
| Turistički procvat | **+18 %** |
| EV push | ~−1 % |
| Fuel crisis | ~+1 % |

### Validacija (backtest: trening do kraja 2024., prognoza 2025.–2026.)

| Rezolucija | MAPE (P50) | Coverage P10–P90 |
|---|---|---|
| Mjesečno | ~65 % | ~12 % |
| **Kvartalno** | **~21 %** | **~83 %** (cilj 80 %) |
| **Kumulativno (17 mj)** | **~10 %** | — |

Mjesečna preciznost je niska jer su obnove **strukturno lumpave** (ugovori se
potpisuju u serijama pa istječu u serijama) — to nijedan mjesečni model ne može
tempirati. Model je **kalibriran i točan na kvartalnoj/godišnjoj razini**, što je
relevantna rezolucija za planiranje flote i budžeta.

#### Konvergencija: 200 vs 1000 Monte Carlo prolaza

Default broj prolaza je **1000**. Usporedba s 200 prolaza pokazuje da je razlika
zanemariva — rezultati su konvergirali, tj. nisu artefakt premalog broja simulacija:

| Metrika | 200 prolaza | 1000 prolaza |
|---|---|---|
| Kvartalni MAPE | 20.9 % | 21.3 % |
| Kvartalni coverage | 83 % | 83 % |
| Kumulativna greška (17 mj) | 9.7 % | 9.6 % |

Razlike su unutar granica nasumičnog šuma — zaključci su stabilni neovisno o broju prolaza.

### Arhetipovi klijenata (K-means, 5 grupa)

`B2B Fleet Rotator` · `Utility Operator` · `Premium Single-Shot` ·
`Long-Term Standard` · `Standard Cycler`

---

## Struktura

```
digital_twin/            # glavni paket (simulacija)
├── config.py            # konstante
├── data_loader.py       # učitavanje + obogaćivanje ugovora
├── dzs_fetcher.py       # povlačenje Eurostat podataka → data/dzs/
├── macro.py             # slaganje makro tablice
├── archetypes.py        # FAZA 1 — K-means tipovi klijenata
├── behavior.py          # FAZA 2 — modeli ponašanja (log. regresija)
├── arrivals.py          # FAZA 3 — model dolazaka (Poisson / Neg. binomna)
├── agent.py             # FAZA 4 — definicija agenta
├── simulator.py         # FAZA 4 — Monte Carlo petlja
├── scenarios.py         # FAZA 5 — preset scenariji
└── backtest.py          # FAZA 6 — validacija
fleet_mood_ring/         # bazna priprema podataka + segmentacija (dependency)
data/dzs/                # 7 javnih Eurostat/DZS serija (CSV)
twin_app.py              # Streamlit dashboard
make_report.py           # generator vizualnog izvještaja
```

---

## Pokretanje

```bash
pip install -r requirements.txt

# (potrebno lokalno, NIJE u repou): UGOVORI VD.xlsx u rootu projekta

python -m digital_twin.dzs_fetcher   # osvježi javne Eurostat podatke
python -m digital_twin.backtest      # validacija
streamlit run twin_app.py            # interaktivni dashboard
```

### Tehnike i zašto

| Korak | Tehnika | Zašto |
|---|---|---|
| Tipovi klijenata | K-means clustering | grupira slične klijente bez ručnih pravila |
| Odluke (obnova/odlazak) | Logistička regresija | daje vjerojatnost kategorije za stohastičku simulaciju |
| Dolasci novih klijenata | Poisson / Negativna binomna GLM | model za brojanje događaja u vremenu |
| Prognoza | Agent-based Monte Carlo | modelira ponašanje pojedinaca + nesigurnost |
| Provjera | Backtest (cutoff kraj 2024.) | testira model na podacima koje nije vidio |

Jednostavne, provjerene i objašnjive tehnike — namjerno, jer je skup podataka
skroman (327 klijenata) i interpretabilnost je važnija od kompleksnosti.

---

## Ograničenja

- Ne pogađa pojedini **mjesec** (lumpave obnove) — koristiti na kvartalu/godini.
- Ne predviđa događaje **bez presedana** (nova regulativa, novi konkurent).
- Ne računa **maržu/prihod** — nema cijena u izvornim podacima.
