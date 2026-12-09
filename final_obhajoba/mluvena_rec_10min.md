# Mluvená řeč k obhajobě — 10 minut

Podklad: `report/prezentace.pptx` (17 slidů, z toho 4 skryté) — verze na větvi `nikus`.
Řeč je rozdělená **po slidech, bez jmen mluvčích** — rozdělení určí učitel na místě.
Každý slide otevírá vlastní větou, takže na něj naváže kdokoli.

**Tempo pro výpočet času:** 130 slov / min. Čas slidu = počet slov ÷ 130 × 60.

---

## HLAVNÍ ŘEČ (viditelné slidy)

### Slide 1 — ÚSPĚŠNOST STUDENTŮ *(20 s)*

*hesla: G3 jako cílová proměnná · 2 portugalské školy · rodinné zázemí, životní styl a studijní návyky*

Dnes vám představíme analýzu úspěšnosti studentů středních škol. Zajímalo nás, co nejvíce ovlivňuje jejich výslednou známku, která je v datech značená zkratkou G3. Data pocházejí ze dvou portugalských škol a kromě samotných známek obsahují i informace o rodinném zázemí, životním stylu a studijních návycích.

### Slide 2 — Popis dat *(50 s)*

*hesla: 649 studentů × 33 proměnných · G1, G2, G3 na škále 0–20 · normalita zamítnuta → neparametrické testy*

Dataset obsahuje záznamy o 649 studentech a celkem 33 proměnných. Tři z nich jsou známky: G1 a G2 z předchozích pololetí a G3 je výsledná známka. Všechny se hodnotí na portugalské škále od nuly do dvaceti, kde dvacet představuje nejlepší výsledek. Zbývající proměnné popisují například věk, školu, rodinné zázemí, dojíždění, konzumaci alkoholu nebo čas věnovaný studiu. Na grafech je vidět, že rozdělení známek je zešikmené doleva – většina studentů dosahuje spíše vyšších známek a jen menší část propadá. Normalitu jsme proto ve všech třech Shapiro–Wilkových testech zamítly. Z toho vychází i naše metodika: používáme především neparametrické testy, jako jsou Spearmanovy korelace, Kruskal–Wallisův nebo Mann–Whitneyho test, které předpoklad normality nevyžadují.

### Slide 3 — Předzpracování dat *(65 s)*

*hesla: nevalidní hodnoty → chybějící, KNN imputace k = 5 · 15 × G3 = 0, důvod v datech chybí · 649 vs. 634 podle analýzy*

Než jsme začaly s analýzou, musely jsme data vyčistit. Graf ukazuje, že u části studentů chybí údaje o internetu nebo pohlaví a u věku a absencí se objevují nesmyslné hodnoty – věk nula a absence minus jedna. Nevalidní i chybějící hodnoty jsme doplnily KNN imputací na základě pěti nejpodobnějších studentů, přičemž jsme data nejprve naškálovaly, aby věk a absence nepřevažovaly. Čtyři nominální proměnné bez pořadí, například povolání rodičů, zůstaly stranou. Důležitým nálezem bylo patnáct studentů s nulovou známkou G3. Všichni měli G1 mezi čtyřmi a jedenácti body a čtrnáct z nich je ze školy MS, tedy Mousinho da Silveira. Jejich profil naznačuje možné nedokončení předmětu, ale přesný důvod v datech chybí. Pracujeme proto se dvěma soubory: se všemi 649 studenty pro popis, PCA, faktory a shluky, a s 634 studenty s kladnou G3 pro analýzy výsledné známky.

### Slide 4 — Co koreluje s finální známkou? *(47 s)*

*hesla: Spearmanovo ρ + Holmova korekce · 15 z 26 významných · neúspěchy −0,43, VŠ +0,35*

Jako první jsme zkoumaly, které z dvaceti šesti popisných proměnných s konečnou známkou skutečně souvisí. Použily jsme Spearmanův korelační koeficient, který pracuje s pořadím a nevyžaduje normalitu. Protože jsme testovaly dvacet šest vztahů najednou, přidaly jsme Holmovu korekci proti falešně významným výsledkům. Významná souvislost vyšla u patnácti proměnných. Nejsilnější jsou dřívější neúspěchy s hodnotou minus 0,43, dále zájem o vysokou školu s plus 0,35, vzdělání matky, čas na studium a škola. Jde ale jen o slabé až středně silné vztahy, žádná proměnná s velmi silnou souvislostí tu není. (Ani alkohol nehraje zásadní roli: korelace je minus 0,20 ve všední dny a minus 0,17 o víkendu.)

### Slide 6 — G3 podle neúspěchů a zájmu o studium na VŠ *(45 s)*

*hesla: Kruskal–Wallis p < 0,001 · liší se 0 od 1, 2, 3, dál už ne · kdo chce na VŠ, má lepší G3*

Dva nejsilnější vztahy jsme si prohlédly podrobněji. Vlevo jsou krabicové grafy výsledné známky podle počtu dřívějších neúspěchů a vpravo houslové grafy podle zájmu o vysokou školu. Studenti bez předchozího neúspěchu mají zřetelně nejlepší známky, zatímco skupiny s jedním, dvěma a třemi neúspěchy už se mezi sebou neliší. Zlomový je tedy už první neúspěch; další neúspěchy známku dál prokazatelně nezhoršují. Rozdíl potvrdil Kruskal–Wallisův test s p menším než 0,001. Na pravém grafu širší část značí větší koncentraci studentů. Skupina, která chce na vysokou školu, je posunutá zřetelně nahoru, což potvrdil i Mann–Whitneyho test s p menším než 0,001.

### Slide 7 — Liší se školy ve všech třech známkách? *(56 s)*

*hesla: Hotellingův T², n = 634, p < 0,001 · MS nižší v G1, G2 i G3 · robustnost + Mann–Whitney pro každou známku*

Zajímalo nás, zda je rozdíl mezi školami jen náhodný, nebo systematický ve všech třech známkách. Krabicové grafy ukazují rozdělení známek a v průměru má škola Mousinho da Silveira nižší výsledky v celém průběhu – 10,5 proti 12,0 v G1, 11,0 proti 12,2 v G2 a 11,4 proti 12,6 v G3. Pro společné vyhodnocení všech tří známek jsme použily Hotellingův T² test, tedy vícerozměrnou obdobu t-testu. Vyšel s p menším než 0,001 a simultánní testy potvrdily rozdíl u každé známky zvlášť. (Přestože data nesplňují předpoklad normality, je Hotellingův test při rozsahu 634 studentů díky centrální limitní větě robustní. Výsledek jsme navíc potvrdily neparametrickým Mann–Whitneyho testem pro každou známku zvlášť, pokaždé s p menším než 0,001.)

### Slide 8 — PCA *(50 s)*

*hesla: KMO 0,64 + Bartlett p < 0,001 · PC1 jen 10,7 % · 50 % rozptylu až po 8 komponentách*

Dále jsme zjišťovaly, jestli lze dvacet šest popisných proměnných smysluplně shrnout do menšího počtu rozměrů pomocí analýzy hlavních komponent. Nejprve jsme ověřily vhodnost dat: Bartlettův test kulovitosti vyšel s p menším než 0,001 a KMO míra dosáhla hodnoty 0,64, takže proměnné spolu dostatečně souvisí. Před výpočtem jsme data standardizovaly na z-skóre, aby nehrály roli rozdílné jednotky. Graf ukazuje podíl vysvětleného rozptylu: první komponenta zachytí pouhých 10,7 procenta a padesáti procent dosáhneme až s prvními osmi komponentami. Informace je tedy rozprostřená do mnoha směrů a žádný jeden dominantní faktor studenty jasně nerozlišuje. PCA proto bereme jen jako pohled do struktury dat a v dalších analýzách jsme pokračovaly s původními proměnnými.

### Slide 10 — Faktorová analýza, 4 skryté faktory *(53 s)*

*hesla: 4 faktory po varimax rotaci · LR test p < 0,001 = 4 faktory nestačí · bereme je jako popisné shrnutí*

Faktorovou analýzou jsme zkoumaly, jaké skryté rozměry za korelacemi proměnných stojí. Po varimax rotaci, která usnadňuje interpretaci přiřazením proměnných co nejjasněji k jednotlivým faktorům, se rýsují čtyři smysluplné oblasti: životní styl spojený s alkoholem a chozením ven, vzdělání obou rodičů, dále škola a bydliště včetně dojíždění, a nakonec motivace se studijní historií, tedy zájem o vysokou školu, neúspěchy a věk. Test věrohodnostním poměrem sice formálně ukázal, že čtyři faktory k plnému vysvětlení korelací nestačí, to je ale u většího vzorku a nenormálních dat očekávatelné, protože test je velmi citlivý. (Další faktory by se už obtížně interpretovaly, takže tyto čtyři bereme jako přehledné popisné shrnutí, nikoli jako přesný statistický model.)

### Slide 12 — Liší se shluky ve známkách? *(50 s)*

*hesla: S1 10,4 · S2 11,7 · S3 13,2 · Kruskal–Wallis + Mann–Whitney po Holmovi · silueta 0,07 = překrývání*

Shlukovou analýzou jsme studenty rozdělily do tří profilů pouze podle popisných charakteristik – známky do výpočtu nevstupovaly. První skupinu 126 studentů tvoří častěji chlapci, kteří pijí alkohol, chodí ven a mají dřívější neúspěchy. Druhých 190 studentů má rodiče s nižším vzděláním a častěji chodí na školu Mousinho. Třetí, nejpočetnější skupina 318 studentů se vyznačuje vyšším vzděláním rodičů. Sloupce ukazují průměrnou kladnou známku G3: 10,4, 11,7 a 13,2. Kruskal–Wallisův i párové Mann–Whitneyho testy s Holmovou korekcí potvrdily významný rozdíl mezi všemi dvojicemi s p menším než 0,001. Silueta shlukování je však jen 0,07, takže se profily v popisech překrývají. Bereme je proto jako orientační segmenty, ne jako přirozeně oddělené skupiny.

### Slide 14 — Dá se G3 předpovědět? *(57 s)*

*hesla: R² 0,87 vs. 0,30 (křížová validace 5 × 5) · 98 % důležitosti má G1 a G2 · stačí jednoduchý lineární model s regularizací*

Závěrečnou otázkou bylo, nakolik lze konečnou známku předpovědět. Data jsme rozdělily v poměru 80 ku 20 a R² vyhodnocujeme opakovanou křížovou validací pět krát pět, nikoli na trénovacích datech. Modré sloupce představují modely využívající předchozí známky G1 a G2, kde R² dosahuje zhruba 0,87. U oranžových modelů bez předchozích známek klesá na 0,30. G1 a G2 totiž nesou 98 procent důležitosti, takže model hlavně navazuje na výsledky z pololetí. Bez nich popis studenta vysvětlí asi třetinu rozdílů s chybou kolem dvou bodů z dvaceti. Všechny čtyři testované modely přitom vycházejí velmi podobně: s G1 a G2 bylo nejlepší Lasso na 0,87, bez nich Ridge na 0,30 oproti 0,27 u běžné lineární regrese. Random Forest přesnost nezlepšil, stačí tedy jednoduchý lineární model s regularizací.

### Slide 15 — Co souvisí s G3 bez předchozích známek? *(52 s)*

*hesla: Random Forest i regrese ukazují totéž · neúspěchy a VŠ dominují · podpora školy = selekční zkreslení*

Právě slabší model bez předchozích známek jsme rozebraly podrobněji, protože lépe ukazuje vliv zázemí a návyků. Vlevo vidíte permutační důležitost z Random Forestu, tedy o kolik klesne přesnost modelu, když hodnoty dané proměnné náhodně promícháme. Vpravo jsou standardizované koeficienty lineární regrese, které lze přímo porovnávat – kladné znaménko souvisí s vyšší známkou G3, záporné s nižší. Oba přístupy se shodují: dominují dřívější neúspěchy a zájem o vysokou školu, následované časem na studium, věkem a vzděláním matky. Specifickou interpretaci vyžaduje podpora školy, která vychází se záporným znaménkem. Neznamená to, že by podpora studentům škodila – dostávají ji totiž především studenti, kteří už mají potíže. Jde tedy o selekční zkreslení, nikoli o negativní účinek podpory.

*Poznámka pro prezentující:* v pravém grafu barvy sloupců s legendou „vyšší / nižší G3“ nesedí (většina záporných koeficientů je zeleně). **Neodkazujte na barvy**, mluvte o znaménku koeficientu — a až budete prezentaci upravovat, sloupce přebarvěte podle znaménka.

### Slide 16 — Závěry *(51 s)*

*hesla: 4 nejsilnější souvislosti + škola MS · profily se překrývají, ve známkách se liší · třetina rozdílů a observační povaha dat*

Na závěr bychom řekly, že s výslednou známkou nejsilněji souvisí dřívější neúspěchy záporně a zájem o vysokou školu, vzdělání rodičů a čas na studium kladně. Už jeden neúspěch znamená výrazně horší známku, další neúspěchy už rozdíl prokazatelně nezvětšují. Škola Mousinho má nižší výsledky ve všech třech známkách a vliv alkoholu je jen slabý. Ve struktuře dat jsme identifikovaly čtyři faktory: životní styl, vzdělání rodičů, školu s bydlištěm a motivaci. Profily studentů se podle vstupních znaků překrývají se siluetou 0,07, přesto se v G3 významně liší. Bez předchozích známek vysvětlí popis studenta zhruba třetinu rozdílů; zbytek tvoří faktory mimo data, třeba kvalita výuky. 

### Slide 17 — Děkujeme za pozornost *(6 s)*

*hesla: poděkování · prostor pro otázky*

Děkujeme za pozornost.

---

## Záložní slidy (skryté)

Použijte jen na vyzvání nebo jako reakci na dotaz. Časy jsou **navíc** k hlavním deseti minutám.

### Slide 5 — Korelační matice *(44 s)* — dotaz: „Které proměnné souvisí navzájem? / Proč tolik korelací?“

*hesla: 29 proměnných, 406 dvojic · významných 66 po Holmovi · tři silné bloky, jinak slabé*

Proměnné jsme zkoumaly i navzájem, nejen ve vztahu ke konečné známce. Matice zahrnuje všech 29 proměnných, tedy 26 popisných a tři známky, což dává 406 dvojic. Po Holmově korekci, která je u tolika současných testů nutná, vyšlo významných 66 dvojic. Silné korelace ale tvoří prakticky jen tři tmavé bloky: známky G1, G2 a G3 mezi sebou, konzumace alkoholu ve všední dny a o víkendu a vzdělání matky se vzděláním otce. Všechny ostatní vztahy jsou slabé. To odpovídá i výsledkům faktorové analýzy – proměnné nevytvářejí žádnou velkou provázanou skupinu, kterou by šlo jednoduše shrnout do jediného rozměru.

### Slide 9 — PCA biplot *(47 s)* — dotaz: „Jak PCA vypadá? / Co je vidět na prvních dvou komponentách?“

*hesla: bod = student, křížek = G3 = 0 · šipky stejným směrem = korelují · jeden mrak, žádné skupiny*

Strukturu z analýzy hlavních komponent ukazuje i tento biplot. Každý bod představuje jednoho studenta, barva vyjadřuje výslednou známku G3 a křížky označují patnáct studentů s nulovou hodnotou. Šipky odpovídají proměnným – čím podobnějším směrem míří, tím silněji spolu kladně korelují. Z grafu je dobře vidět, že studenti tvoří jeden spojitý mrak bez oddělených shluků, což odpovídá i nízké siluetě. Vpravo, kam směřuje vzdělání rodičů a zájem o vysokou školu, převažují červené body s lepšími známkami. Vlevo nahoře se naopak soustředí alkohol, chození ven a chlapci, vlevo dole pak škola Mousinho a delší dojíždění. Protože známky do výpočtu komponent nevstupovaly, jde o nezávislé srovnání.

*Poznámka pro prezentující:* legenda v obrázku stále označuje křížky starým textem „nedokončený kurz“ — **nečtěte ji**, řekněte jen „křížky označují studenty s nulovou hodnotou G3“.

### Slide 11 — Shluková analýza, k-means a Ward *(55 s)* — dotaz: „Jak jste zvolily počet shluků? / Jsou ty shluky reálné?“

*hesla: dendrogram Ward × k-means, shoda jen ARI 0,27 · silueta 0,07, nejlepší k = 2: 0,087 · permutační test p = 0,19*

Tento slide ukazuje podrobnější postup shlukové analýzy. Vlevo je dendrogram hierarchické Wardovy metody, vpravo profily tří shluků z metody k-means. Jde o dvě odlišné metody, takže barevné větve dendrogramu neodpovídají profilům S1 až S3 a shoda mezi oběma řešeními je jen částečná, s upraveným Randovým indexem 0,27. Počet shluků jsme posuzovaly podle siluety, která ale zůstala nízká pro všechny varianty: nejvyšší hodnota 0,087 vyšla pro dva shluky, zatímco u tří klesla na 0,07. Rozdíl je minimální, a proto jsme zvolily tři shluky kvůli přehlednější interpretaci. Navíc jsme provedly permutační test – třicetkrát jsme nezávisle promíchaly jednotlivé sloupce a siluetu přepočítaly. Výsledek se od náhodných dat významně nelišil, p vyšlo 0,19. Shluky proto bereme jen jako orientační profily, nikoli jako přirozené skupiny.

### Slide 13 — t-SNE *(51 s)* — dotaz: „Jsou v datech vůbec nějaké skupiny? / Drží podobní studenti u sebe?“

*hesla: mapa, známky do ní nevstupují · ρ = 0,46 s G3 deseti sousedů · permutační test p = 0,001*

Jako poslední nelineární pohled na strukturu dat jsme použily projekci t-SNE, která umisťuje podobné studenty blízko k sobě. Do výpočtu mapy vstoupily pouze popisné znaky bez známek, takže barvy podle G3 na pravém grafu slouží jako nezávislé srovnání. U t-SNE přitom nelze interpretovat velké vzdálenosti mezi vzdálenými oblastmi, hodnotí se pouze lokální sousedství. Ověřovaly jsme proto, zda mají sousední studenti na mapě i podobné výsledky. Pro každého studenta jsme spočítaly průměrnou G3 jeho deseti nejbližších sousedů a porovnaly ji s jeho vlastní známkou – Spearmanova korelace vyšla 0,46. Při 999 náhodných permutacích známek tato shoda zmizela, s p rovným 0,001. Studenti s podobným zázemím a návyky tedy mívají i podobné známky.

**Záložní slidy dohromady: 427 slov = 197 s = 3:17** — počítá se s nimi nad rámec 10 minut.
