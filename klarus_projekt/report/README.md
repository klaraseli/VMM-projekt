> **Pozor:** popis níže je technický popis generátorů. Finální `prezentace.pptx` byla po vygenerování
> ručně upravená (17 slidů, s poznámkami). `generate_pptx.py` teď ukládá do `prezentace_vygenerovana.pptx`
> a finální prezentaci nepřepisuje.
> Hlavní průvodce je v [`../README.md`](../README.md).

# Report – Úspěšnost studentů (VMM)

Celý report se generuje jedním skriptem ze surových dat `../student_performance_Final.csv`.

```bash
python report/generate_report.py
```

Výstupy (vše v této složce):

| soubor | obsah |
|---|---|
| `report.html` | samostatný HTML report v češtině (obrázky jsou vložené v souboru, stačí ho otevřít v prohlížeči) |
| `report.pdf` | stejný report jako PDF (vytváří se automaticky přes Microsoft Edge / Chrome v headless režimu) |
| `figures/*.png` | všechny obrázky zvlášť (např. pro prezentaci) |
| `pptx_data.json` | spočítaná čísla a texty pro prezentaci |
| `prezentace.pptx` | **finální** prezentace (ručně upravená) |
| `prezentace_vygenerovana.pptx` | čistě vygenerovaná verze z `generate_pptx.py` (bez ručních úprav) |

Prezentace (spustit až po `generate_report.py`):

```bash
python report/generate_pptx.py
```

Prezentace přebírá vzhled ze souboru `../konzultace.pptx` a dá se celá upravovat:
- jednoduché grafy jsou nativní grafy PowerPointu (pravé tlačítko → Upravit data / Formát datové řady),
- tabulka je nativní tabulka,
- složitější grafy (heatmapy, biplot, dendrogram, t-SNE, hustotní mapy) jsou obrázky z `figures/`,
- poznámky řečníka se nepřidávají (lze zapnout přes `SPEAKER_NOTES = True` ve skriptu).

Potřebná knihovna navíc: `python-pptx`.

Struktura reportu: úvod a popis dat → předzpracování → popisná statistika → vztahy mezi
proměnnými (korelace, srovnání skupin) → vícerozměrné metody (PCA, FA, shlukování, t-SNE) →
kontrola G1/G2/G3 → prediktivní model (regrese s G1/G2 a bez nich) → shrnutí.
Pod každým obrázkem je vysvětlení, hypotéza H0/H1, použitý test a důvod jeho volby,
p-hodnota a závěr (α = 0,05, při více testech Holmova korekce).

Hlavní rozhodnutí:
- G3 je spojitá cílová proměnná (regrese). Studenti se nedělí do skupin podle známek.
- Věk 0 a absence −1 jsou nevalidní, a proto se převádějí na chybějící hodnoty.
- Hlavní analýzy G3 používají 634 studentů s G3 > 0. Profil 15 studentů s G3 = 0 naznačuje možné nedokončení předmětu. Analýza citlivosti zahrnuje všech 649 studentů.
  (korelace s G3, srovnání skupin, regrese, model; n = 634). V popisu proměnných a ve vícerozměrných
  metodách (PCA, FA, shlukování, t-SNE) zůstávají (n = 649). Tito studenti jsou popsaní zvlášť
  a analýza citlivosti v kap. 7 ukazuje výsledky i s nimi.
- Pro vícerozměrné metody se používá KNN imputace. V modelu je imputace uvnitř pipeline (fit jen na trénovacích datech).

Potřebné knihovny: numpy, pandas, scipy, scikit-learn, matplotlib, seaborn.
Běh trvá asi 2 minuty (opakovaná křížová validace a permutační testy). Všechna náhodná
semínka jsou nastavená na 42, takže výsledky jsou reprodukovatelné.
