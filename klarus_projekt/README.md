# VMM projekt – Úspěšnost studentů (finální verze, větev `klarus`)

> **Pro AI agenty i pro členky týmu.** Tenhle soubor je hlavní zdroj kontextu: co jsme dělaly,
> jaká rozhodnutí padla, jaká vyšla čísla, co je na kterém slidu a co říkat na obhajobě.
> Než cokoli změníš nebo poradíš, přečti si sekci **„Pravidla pro AI agenty“**.

Tým: Nikola Čechová, Michaela Roušová, Klára Selingrová · předmět VMM (vícerozměrné metody)

---

## 0. Rychlý přehled

Hlavní výklad přeskočí korelační matici, PCA biplot, dendrogram s profily a mapu t-SNE. V PowerPointu jsou to záložní slidy 5, 9, 11 a 13.

| Co | Kde |
|---|---|
| **Finální prezentace** (13 slidů pro výklad a 4 skryté záložní slidy, s poznámkami) | [`report/prezentace.pptx`](report/prezentace.pptx) |
| **Celý report** se všemi testy, H0/H1, p-hodnotami a interpretací | [`report/report.html`](report/report.html). [PDF](report/report.pdf) je původní export z větve klarus. |
| Všechny grafy reportu jako PNG | [`report/figures/`](report/figures/) |
| Skript, který počítá **všechno** (zdroj pravdy pro čísla) | [`report/generate_report.py`](report/generate_report.py) |
| Surová data | [`student_performance_Final.csv`](student_performance_Final.csv) (totéž co `data/raw/` v kořeni repa) |
| Vtipné obrázky na konec prezentace | [`memes/hotove/`](memes/hotove/) |
| Starší průzkumné skripty a grafy (překonané, jen pro historii) | `step*.py`, `step*.png`, `analysis/`, `plots/`, `clean_data.py`, `step0_data_preparation.py` |

---

## 1. Obhajoba – logistika

- **Kdy a kde:** 10. 12. od 11:00, místnost **SE3.145**, přijít 5–10 min před svým termínem.
  Jedna členka týmu musí tým **zaregistrovat na termín** (Moodle).
- **Formát:** **10 min prezentace** (čas se striktně hlídá) + **5 min diskuze**.
  Každá členka mluví přibližně stejně dlouho, tedy ~6 slidů na osobu.
- **Odevzdání:** podle Moodlu poslat prezentaci **e-mailem vyučující nejpozději 9. 12.**
  (adresa je na Moodlu), nebo ji přinést na USB. PDF zadání navíc uvádělo nahrání slidů
  (.pptx/.pdf) **do ISu do 7. 12. 15:00**. Ověřte, že v ISu něco nahrané je. Finální verzi stejně
  pošlete e-mailem nebo přineste na USB.
- Písemný report se podle zadání **neodevzdává**, odevzdávají se jen slidy.
  `report.html` je náš podklad a „tahák“ pro otázky.

---

## 2. Pravidla pro AI agenty (důležité)

1. **Finální prezentace je `report/prezentace.pptx`** a byla po vygenerování hodně ručně upravovaná
   (texty, barvy, opravy, poznámky). `report/generate_pptx.py` ukládá jen do
   `prezentace_vygenerovana.pptx`, takže ji nepřepíše. Vygenerovanou verzi ale **nepoužívej místo
   finální**, chybí v ní všechny ruční úpravy.
2. Prezentaci upravuj **jen přímo** (PowerPoint nebo `python-pptx` na konkrétní tvary)
   a **předtím si udělej zálohu**. Soubor nesmí být otevřený v PowerPointu (pozná se podle
   souboru `~$prezentace.pptx`).
3. **Čísla neměň „od oka“.** Každé číslo na slidech pochází z `generate_report.py` / `report.html`.
   Když si nejsi jistý, najdi ho v `report.html`.
4. `generate_report.py` lze spustit znovu (≈ 2 min, `random_state = 42`, výsledky jsou
   reprodukovatelné). Přegeneruje `report.html`, `report.pdf`, `figures/` a `pptx_data.json`,
   ale **ne** prezentaci.
5. Starší skripty v kořeni této složky (`step*.py`, `analysis/`, …) jsou **překonaný průzkum**.
   Mají jiné předzpracování a jiná čísla. Pro obhajobu platí jen `report/`.
6. Odpovídej členkám týmu **jednoduše**. Ne všechny jsou ze statistiky jisté.
   Stručné odrážky jsou lepší než odborné věty.

---

## 3. Data

- **UCI Student Performance** (Cortez & Silva, 2008), upravená verze od vyučujících
  (`student_performance_Final.csv`, s uměle přidanými chybami).
- **649 studentů** ze dvou portugalských středních škol: **GP = Gabriel Pereira**, **MS = Mousinho da Silveira**.
  Počet 649 odpovídá souboru z **kurzu portugalštiny**.
- **33 proměnných:**
  - 30 popisných: rodina, škola, životní styl, studium
  - 3 známky **G1, G2, G3** (škála 0–20, G3 = finální známka = hlavní sledovaná proměnná)
- Typy popisných proměnných:
  - 13 binárních (0/1)
  - 11 ordinálních (škály 1–4 / 1–5, vzdělání rodičů 0–4)
  - 2 numerické (věk, absence)
  - **4 nominální** (Mjob, Fjob, reason, guardian)
- **Známky nejsou normálně rozdělené** (Shapiro–Wilk zamítá u G1, G2 i G3).
  → **Všude používáme neparametrické testy** (Spearman, Kruskal–Wallis, Mann–Whitney).

---

## 4. Předzpracování (rozhodnutí, která je potřeba umět obhájit)

| Problém | Počet | Řešení |
|---|---|---|
| absence = −1 (nevalidní) | 218 | → chybějící hodnota |
| věk = 0 (nevalidní) | 56 | → chybějící hodnota |
| internet chybí | 168 | ponecháno jako chybějící |
| pohlaví chybí | 98 | ponecháno jako chybějící |
| Mjob, Fjob, reason, guardian chybí (vždy u stejných studentů) | 49 | ponecháno jako chybějící |
| **G3 = 0** | **15** | možné nedokončení předmětu → v hlavních analýzách G3 použito G3 > 0 |

Všechny ostatní proměnné jsou v povolených rozsazích a nejsou tam duplicity.
Velké absence (max. 32) jsou reálně možné (rozsah 0–93), proto se **nemažou**.

- **Chybějící hodnoty:**
  - Jedno- a dvourozměrné testy počítají s dostupnými hodnotami (pairwise).
  - Pro PCA, FA a shluky se doplňují **KNN imputací (k = 5)**. Proměnné se předtím škálují na 0–1, aby věk a absence nepřebily ostatní, nominální jdou přes dummy kódování.
  - V prediktivním modelu je imputace uvnitř pipeline, takže se učí **jen na trénovacích datech**.
- **4 nominální proměnné** (povolání matky a otce, důvod výběru školy, zástupce) nemají pořadí. Proto **nejsou** v korelacích, PCA, FA ani shlucích. Do regrese vstupují přes one-hot kódování.
  → Proto „26 proměnných“ (30 popisných − 4 nominální) a korelační matice 29 × 29 (26 + G1, G2, G3).
- **Proč analyzujeme G3 = 0 samostatně:**
  - Všech 15 studentů má nenulovou G1 (4–11 bodů), 7 z nich má nulu už v G2.
  - 14 z 15 je ze školy MS (Fisherův test p < 0,001).
  - Všichni mají 0 nebo −1 absencí.
  - V histogramu tvoří nuly samostatný sloupec. UCI eviduje nulu v rozsahu známek 0–20. Předčasné ukončení je možné vysvětlení, které z dat nelze potvrdit.
- **Dva soubory:**
  - **n = 649** (všichni): popis dat, PCA, FA, shlukování, t-SNE. G3 do nich nevstupuje.
  - **n = 634** (bez G3 = 0): vše, kde je G3 cílová nebo srovnávaná proměnná (korelace s G3, srovnání skupin, Hotelling, regrese, model).
  - Report v kapitole 7 ukazuje analýzu citlivosti s nulami. Hlavní závěry se nemění.
- Před PCA, FA, k-means a lineárními modely se data **standardizují (z-skóre)**.
- Hladina **α = 0,05**. Při více testech najednou se používá **Holmova korekce**.

---

## 5. Výsledky (čísla, která je dobré znát)

### Vztahy s G3 (Spearman, n = 634, Holm)
- **15 z 26** proměnných významně souvisí s G3. Vztahy jsou slabé až středně silné.
- Nejsilnější:
  - dřívější neúspěchy **−0,43**
  - chce na VŠ **+0,35**
  - vzdělání matky **+0,29**
  - čas na studium **+0,26**
  - škola MS **−0,25**
  - vzdělání otce **+0,22**
- Alkohol: všední dny **−0,20**, víkend **−0,17** (slabé).
- Korelační matice: **66 z 406** dvojic významných po Holmově korekci. Silné bloky jsou G1–G2–G3, alkohol všední dny × víkend a vzdělání matky × otce.

### Srovnání skupin
- **Neúspěchy** (Kruskal–Wallis p < 0,001): už **1 neúspěch** znamená výrazně horší G3. Post-hoc se liší 0 vs 1, 0 vs 2 a 0 vs 3, mezi 1, 2 a 3 už ne.
- **Chce na VŠ** (Mann–Whitney p < 0,001): ti, co chtějí, mají lepší G3.
- **Školy** (Hotellingův T² na G1, G2, G3, n = 634: T² = 45,2, F = 15,0, p < 0,001):
  - MS je horší ve všech třech známkách. Průměry GP vs MS: G1 12,0 vs 10,5 · G2 12,2 vs 11,0 · G3 12,6 vs 11,4.
  - Simultánní F-testy jsou významné pro každou známku (14,8 / 10,0 / 10,7 > kritická hodnota 2,62).
  - **Ověřeno i Mann–Whitney** pro každou známku zvlášť, všude p < 0,001.

### PCA (26 proměnných, n = 649, standardizováno)
- KMO **0,64**, Bartlett p < 0,001 → PCA má smysl.
- PC1 vysvětlí jen **10,7 %**, PC2 9,0 %. Na **50 %** je potřeba **8 komponent** → informace je rozprostřená.
- Biplot ukazuje:
  - vpravo vzdělaní rodiče a zájem o VŠ (vyšší G3),
  - nahoru doleva alkohol, chození ven a muži,
  - dolů doleva škola MS a dlouhá cesta do školy.

### Faktorová analýza (ML, varimax, 4 faktory)
- **F1 Životní styl** (alkohol, chození ven)
- **F2 Vzdělání rodičů** (matka, otec)
- **F3 Škola a bydliště** (město/vesnice, MS, dojíždění)
- **F4 Motivace a studijní historie** (chce na VŠ, neúspěchy, věk)
- Test věrohodnostním poměrem p < 0,001 → **4 faktory formálně NESTAČÍ**.
  - Ponecháváme je kvůli interpretovatelnosti: test je při velkém n přecitlivělý a data nejsou normální.
  - Další faktory by byly slabé a nedaly by se pojmenovat. Faktory chápeme jako popisné souhrny.

### Shluková analýza (n = 649)
- **k-means** (profily, heatmapa) a **Ward** (dendrogram) jsou **dvě různé metody**. Shoda mezi nimi je jen částečná (**ARI = 0,27**). Barvy větví dendrogramu **neodpovídají** S1–S3.
- Silueta je nízká pro všechna k:
  - k = 2: **0,087** (nejlepší)
  - k = 4: 0,083
  - k = 6: 0,072
  - **k = 3: 0,071**
  - k = 5: 0,064
- **k = 3 NENÍ nejlepší podle siluety.** Zvolili jsme ho kvůli interpretovatelnosti, rozdíly v siluetě jsou zanedbatelné. Metoda lokte nemá zlom.
- Permutační test: každý sloupec se zvlášť náhodně zamíchá (tím se zničí vztahy mezi proměnnými), 30 permutací, statistika = silueta k-means (k = 3). Vyšlo **p = 0,19** → struktura není silnější než u náhodných dat.
  - **Závěr: přirozené skupiny nejsou, shluky slouží jen jako segmentace.**
- Shluky a G3 (jen G3 > 0, n = 634):

  | Shluk | Popis | n (s G3 > 0) | n (celkem) | Průměr G3 |
  |---|---|---|---|---|
  | S1 | alkohol, muži, neúspěchy | 126 | 133 | **10,4** |
  | S2 | nižší vzdělání rodičů, častěji MS | 190 | 197 | **11,7** |
  | S3 | vzdělaní rodiče | 318 | 319 | **13,2** |

  - Kruskal–Wallis H = 118,6, p < 0,001, ε² = 0,19.
  - Post-hoc Mann–Whitney s Holmovou korekcí: **všechny 3 dvojice** p < 0,001.
  - Pointa: známky do shlukování nevstupovaly, a skupiny se ve známkách přesto liší.

### t-SNE (n = 649, perplexita 30)
- Mapa, na které jsou si blízcí studenti podobní. Známky do ní nevstupují.
- Permutační test (999×): statistika = Spearmanova korelace mezi G3 studenta a průměrnou G3 jeho **10 nejbližších sousedů** v mapě.
  - Skutečně vyšlo **ρ = 0,46**, při zamíchaných známkách ρ ≈ 0 (max. 0,16) → **p = 0,001** (nejmenší možné při 999 permutacích).
  - → Studenti s podobným profilem mají podobné známky.
- Vzdálenosti mezi vzdálenými skupinami a velikosti shluků v t-SNE nejsou interpretovatelné.

### Predikce G3 (n = 634)
- 4 modely: lineární regrese, Ridge, Lasso, Random Forest. Rozdělení 80 % trénink / 20 % test (n = 127).
- **R² je z křížové validace** (5 × 5 opakování na trénovací části), **ne** z trénovacích dat.
- **S G1 a G2:** R² ≈ **0,87**, chyba ≈ 0,7 bodu. 98 % důležitosti připadá na G1 a G2, model v podstatě „opisuje“ G2.
- **Bez G1 a G2:** R² ≈ **0,30**, chyba ≈ 2 body z 20 → popis studenta vysvětlí jen asi třetinu rozdílů.
- Všechny modely vyšly podobně, Random Forest nepomohl (korigovaný t-test Nadeau–Bengio).
- Nejdůležitější proměnné bez G1 a G2 (oba modely shodně): **dřívější neúspěchy** a **zájem o VŠ**.
  - V regresi jsou po Holmovi významné: neúspěchy, chce na VŠ, podpora školy, věk.
- **Podpora školy má záporný koeficient (−0,35).** Neznamená to, že škodí. Podporu dostávají slabší studenti (selekce, opačná příčinnost).

### Závěr celkově
- **Souvislosti, ne příčiny** (observační data).

---

## 6. Prezentace slide po slidu (co říkat)

Stejné poznámky jsou přímo v `prezentace.pptx` v poznámkách pod každým slidem
(v PowerPointu Zobrazení → Poznámky; v režimu prezentujícího je vidí jen řečník).

| # | Slide | Co říct (stručně) |
|---|---|---|
| 1 | Úspěšnost studentů | téma: co souvisí s výslednou známkou G3; představit se |
| 2 | Popis dat | 649 studentů, 2 portugalské školy (GP, MS), kurz portugalštiny; 33 proměnných; G3 = finální známka 0–20; **známky nejsou normální → neparametrické testy** |
| 3 | Předzpracování | věk 0 a absence −1 → chybějící; chybějící → KNN (5 nejpodobnějších, škálováno 0–1); 4 nominální mimo korelace/PCA/FA/shluky; G3 = 0 (15) naznačuje možné nedokončení → hlavní analýzy G3 > 0; 649 vs 634 |
| 4 | Co koreluje s G3 | Spearman (nenormální a pořadová data); Holm = oprava za 26 testů; 15 z 26 významných, nejsilnější neúspěchy −0,43; alkohol jen −0,20 / −0,17 |
| 5 | Korelační matice | 29 proměnných, 66 z 406 dvojic významných; bloky: známky, alkohol, vzdělání rodičů; jinak slabé |
| 6 | Neúspěchy a VŠ | Kruskal–Wallis = neparametrická ANOVA, Mann–Whitney = neparametrický t-test; už 1 neúspěch = horší G3; kdo chce na VŠ = lepší G3 |
| 7 | Školy | Hotelling = všechny 3 známky najednou; MS horší ve všech; **dotaz na normalitu**: velké n → robustní + ověřeno Mann–Whitney |
| 8 | PCA | standardizováno; KMO 0,64; PC1 10,7 %, 8 komponent = 50 % → informace rozprostřená |
| 9 | PCA biplot | bod = student, barva = G3, × = G3 = 0; šipky = proměnné; jeden mrak, ne skupiny; vpravo vzdělaní rodiče a VŠ = vyšší G3 |
| 10 | Faktorová analýza | 4 faktory (styl, rodiče, škola, motivace); varimax; **test: 4 faktory formálně nestačí** → přesto kvůli interpretaci |
| 11 | Shluková analýza | **Ward ≠ k-means**; silueta 0,07; k = 3 není nejlepší podle siluety; permutace p = 0,19 → jen segmentace |
| 12 | Shluky a známky | n jen s G3 > 0; S1 10,4 < S2 11,7 < S3 13,2; liší se všechny dvojice; známky do shlukování nevstupovaly |
| 13 | t-SNE | blízko = podobný student; ρ = 0,46 se sousedy vs ≈ 0 po zamíchání → p = 0,001 |
| 14 | Predikce | 4 modely, 80/20, R² z křížové validace; s G1/G2 0,87 (opisuje G2), bez nich 0,30 (chyba ~2 body); modely podobné |
| 15 | Co ovlivňuje G3 | neúspěchy a VŠ v obou modelech; podpora školy záporně = selekce, ne škodlivost |
| 16 | Závěry | každý bod jednou větou; 30 % → zbytek mimo data; souvislosti, ne příčiny |
| 17 | Děkujeme | otázky; na slidu jsou meme obrázky |

---

## 7. Pravděpodobné otázky na obhajobě a odpovědi

Část z nich vznesl nezávislý pozorovatel, který prezentaci kontroloval předem.

- **Proč je 33 proměnných, ale korelací jen 26?**
  4 nominální proměnné (povolání rodičů, důvod, zástupce) nemají pořadí, takže nejdou do Spearmana, PCA, FA ani shluků. 30 − 4 = 26, matice má 26 + 3 známky = 29.
- **Hotelling předpokládá normalitu, kterou jste zamítly?**
  Při n = 634 je test vektoru průměrů robustní (centrální limitní věta). Ověřeno neparametricky Mann–Whitneyem pro G1, G2 i G3 zvlášť, všude p < 0,001. Simultánní testy potvrzují rozdíl u každé známky.
- **Proč na slidu 12 není 649 studentů?**
  Test G3 běží jen na studentech s G3 > 0 (634). Celé shluky mají 133 / 197 / 319.
- **Dendrogram a heatmapa jsou stejné shluky?**
  Ne. Dendrogram je Ward, profily jsou z k-means. Shoda je jen částečná (ARI 0,27), což potvrzuje, že přirozené skupiny nejsou.
- **Proč k = 3, když k = 2 má lepší siluetu?**
  Silueta je pod 0,1 pro všechna k a rozdíly jsou zanedbatelné. k = 3 dává interpretovatelné profily, které se liší ve známkách. Proto mluvíme o segmentaci.
- **Co se permutovalo v permutačních testech?**
  - Shluky: každý sloupec dat zvlášť, statistika silueta (30×).
  - t-SNE: známky mezi studenty, statistika Spearman G3 × průměr G3 10 sousedů (999×).
- **Proč 4 faktory, když test zamítá?**
  χ² test je při velkém n přecitlivělý a data nejsou normální. Další faktory by zachytily jen slabé rozptýlené korelace a nedaly by se interpretovat. KMO 0,64 a Bartlett p < 0,001 byly zkontrolované.
- **Byla korekce na mnohonásobné testování?**
  Ano, Holm, všude kde je víc testů najednou (korelace s G3, matice, post-hoc testy, regrese, profily shluků).
- **Byla data před KNN standardizovaná?**
  Ano, škálovaná na 0–1. Nominální proměnné šly přes dummy kódování.
- **Binární proměnné ve Spearmanovi / PCA / k-means?**
  Spearman s 0/1 proměnnou odpovídá srovnání pořadí dvou skupin. V PCA a k-means jsou standardizované jako ostatní. Bereme to jako explorativní analýzu.
- **R² je z trénovacích dat?**
  Ne, z křížové validace (5 × 5) a navíc ověřeno na testovací množině.
- **Podpora školy zhoršuje známky?**
  Ne. Dostávají ji slabší studenti, je to selekční efekt.
- **Kolik přesně je korelace alkoholu s G3?**
  Všední dny −0,20, víkend −0,17.
- **Odkud data jsou, co je GP / MS?**
  UCI Student Performance, portugalské střední školy Gabriel Pereira a Mousinho da Silveira, kurz portugalštiny.

---

## 8. Známá slabá místa (být připravená, nezakrývat)

- Všechny vztahy jsou **slabé až středně silné**, popis studenta vysvětlí jen ~30 % rozdílů v G3.
- **Shluky nejsou přirozené** (silueta 0,07, permutace p = 0,19). Prezentujeme je jen jako segmentaci.
- **4 faktory formálně nestačí** (LR test).
- Hotelling je parametrický na nenormálních datech. Proto je doplněný Mann–Whitney.
- Data jsou **observační** → jen souvislosti, ne příčiny.

---

## 9. Jak to spustit

Všechno potřebné (data, skripty, meme šablony) je v repu. Nic se nestahuje a nic nesahá na lokální cesty.
Všechny skripty hledají soubory relativně ke svému umístění, takže je lze spouštět odkudkoli.

```bash
git clone -b klarus https://github.com/klaraseli/VMM-projekt
cd VMM-projekt/klarus_projekt
pip install -r requirements.txt

python spustit_vse.py          # hlavní report: report/report.html, report.pdf, figures/, pptx_data.json (≈ 2 min)
python spustit_vse.py --vse    # + starší průzkum (step0–4, analysis/), memy a vygenerovaná prezentace (≈ 5–10 min)
```

Jednotlivě:

| Příkaz | Výstup |
|---|---|
| `python report/generate_report.py` | **finální report** `report/report.html` + `report.pdf` + `report/figures/` + `report/pptx_data.json` |
| `python report/generate_pptx.py` | `report/prezentace_vygenerovana.pptx`: čistě vygenerovaná prezentace bez ručních úprav. **Finální `prezentace.pptx` se nepřepisuje.** |
| `python step0_data_preparation.py` … `step4_storytelling.py` | starší průzkum: `student_cleaned.csv`, `step*.png`, `step*.csv` |
| `python analysis/run_all.py` | starší anglický report `report.html` v kořeni + `plots/` |
| `python memes/make_real_memes.py` | `memes/hotove/*.jpg` ze šablon v `memes/templates/` |
| `python memes/make_memes.py` | grafové vtipy `memes/meme_*.png` |

Poznámky:
- PDF se tvoří přes headless Edge/Chrome, pokud je v systému. Jinak vznikne jen HTML (Tisk → Uložit jako PDF).
- Výsledky jsou reprodukovatelné (`random_state = 42`). Drobné rozdíly v desetinných místech
  mohou vzniknout jen u jiných verzí knihoven (t-SNE, k-means).
- Memy: Windows/macOS použijí Impact/Arial, Linux bez nich DejaVu Sans (jiný vzhled písma, stejný obsah).

---

## 10. Mapa souborů

```
klarus_projekt/
├── README.md                      ← tento průvodce
├── requirements.txt               ← potřebné knihovny
├── spustit_vse.py                 ← spustí všechno (python spustit_vse.py [--vse])
├── student_performance_Final.csv  ← surová data (vstup reportu)
├── report/                        ← FINÁLNÍ VÝSTUPY
│   ├── prezentace.pptx            ← finální prezentace (ručně upravená, s poznámkami)
│   ├── report.html / report.pdf   ← kompletní report (zdroj pravdy pro čísla a testy)
│   ├── figures/                   ← obrázky reportu (01–38)
│   ├── generate_report.py         ← výpočet všeho
│   ├── generate_pptx.py           ← původní generátor → prezentace_vygenerovana.pptx (finální nepřepisuje)
│   ├── pptx_data.json             ← čísla pro prezentaci
│   └── README.md                  ← technický popis reportu (počet slidů tam už neplatí)
├── konzultace.pptx / .pdf         ← podklady z konzultace (+ šablona vzhledu prezentace)
├── memes/                         ← vtipné obrázky na konec
├── dataset_description.md, project_overview.md, ai_instructions.md  ← původní zadání pro AI (průzkum)
└── step*.py/png, analysis/, plots/, clean_data.py, step0_data_preparation.py, viz_style.py,
    student_cleaned.csv, report.html (v kořeni)  ← STARŠÍ PRŮZKUM, překonaný složkou report/
```
