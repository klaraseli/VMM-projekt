# Mluvená řeč k obhajobě

Podklad je [prezentace](prezentace.pptx) na větvi `nikus`. Čísla odpovídají pozicím slidů v souboru. V režimu promítání se čtyři záložní slidy přeskočí.

Hlavní výklad je určený k přednesu. Má přibližně 830 slov (7:32 při 110 slovech za minutu), bez pauz a střídání. Otázky na konci slouží k přípravě a při promítání se nečtou.

## Hlavní řeč

### Slide 1 · Úspěšnost studentů

Zajímalo nás, co souvisí s konečnou známkou a jak dobře ji umíme odhadnout bez předchozích známek. Pracovaly jsme s výsledky z portugalštiny ze dvou středních škol. Nejdřív se podíváme na jednotlivé souvislosti, potom na strukturu dat a nakonec na predikci.

### Slide 2 · Popis dat

Máme 649 studentů a 33 proměnných. G1 a G2 jsou známky z prvního a druhého hodnoticího období. G3 je konečná známka. Všechny jsou na škále od nuly do dvaceti. Na vodorovné ose jsou body, na svislé počet studentů. Většina známek leží uprostřed škály a u konečné známky je navíc vidět samostatný sloupec u nuly. Normalitu u všech tří zamítl Shapirův–Wilkův test. Pro porovnávání skupin proto často používáme metody založené na pořadí.

### Slide 3 · Předzpracování dat

V grafu vidíte, kolik údajů chybělo nebo bylo neplatných. Věk nula a absence minus jedna jsme převedly na chybějící hodnoty. U jednoduchých statistických testů jsme počítaly s dostupnými údaji. Pro PCA, faktorovou analýzu a shlukování jsme chybějící hodnoty doplnily podle pěti nejpodobnějších studentů, bez použití známek. Před hledáním sousedů jsme proměnné převedly na srovnatelnou škálu, aby třeba počet absencí nepřevážil nad ostatními znaky.

Patnáct studentů má konečnou známku nula. Všichni předtím dostali nenulovou G1 a čtrnáct jich je ze školy MS. Sedm z nich mělo nulu už ve druhém období. Profil naznačuje možné nedokončení předmětu. Přesný důvod nuly neznáme. Popis a vícerozměrné metody proto zahrnují všech 649 studentů. Hlavní analýzy známky mají 634 studentů s kladnou G3. V reportu ukazujeme i citlivost na zahrnutí nul.

### Slide 4 · Co koreluje s finální známkou?

Spearmanův koeficient ukazuje, zda vyšší hodnoty jednoho znaku obvykle doprovázejí vyšší nebo nižší známky. Zkoumaly jsme dvacet šest souvislostí, proto jsme upravily p-hodnoty Holmovou korekcí. Významných jich vyšlo patnáct. Nejsilnější záporná souvislost je u dřívějších neúspěchů, minus 0,43. Nejsilnější kladná je u zájmu o vysokou školu, plus 0,35. V grafu znamená delší sloupec silnější vztah. Vpravo jsou kladné souvislosti, například čas na studium, vlevo záporné. Ani nejsilnější z nich sama o sobě nestačí k přesnému odhadu známky.

### Slide 6 · Neúspěchy a zájem o VŠ

Vlevo ukazují krabicové grafy, že studenti bez předchozího neúspěchu mají vyšší známky. Čára uvnitř krabice je medián a krabice obsahuje prostřední polovinu známek. Rozdíl se prokázal mezi nulou a každou ze skupin s neúspěchem. Mezi jedním, dvěma a třemi neúspěchy se v datech další rozdíl neprokázal. V pravém grafu značí širší část více podobných známek. Studenti se zájmem o vysokou školu mají rozdělení posunuté výš.

### Slide 7 · Srovnání škol

Škola MS má v našem vzorku nižší průměr ve všech třech obdobích. U konečné známky je to 11,4 bodu oproti 12,6 ve škole GP. Hotellingovým testem jsme porovnaly všechny tři známky společně. Rozdíl vyšel významný. Každou známku jsme ověřily ještě zvlášť Mannovým–Whitneyho testem. Srovnáváme dvě konkrétní školy. Rozdíl může souviset i s tím, jací studenti do nich chodí.

### Slide 8 · PCA

Analýzou hlavních komponent jsme zkusily shrnout 26 popisných znaků do menšího počtu kombinací. Na vodorovné ose je počet komponent. Svislá osa ukazuje, kolik rozptylu vysvětlí dohromady. První komponenta zachytí asi jedenáct procent a na polovinu potřebujeme osm komponent. Jeden převládající směr tedy v datech nevidíme. Kdybychom ukázaly jen první dvě komponenty, zachytily bychom zhruba pětinu rozptylu.

### Slide 10 · Faktorová analýza

PCA shrnuje rozptyl znaků. Faktorová analýza se ptá, jestli jejich vzájemné souvislosti můžeme vysvětlit několika společnými faktory. V barevné tabulce například vidíte, že vzdělání matky a otce má velké zátěže u stejného faktoru. Podobně vycházejí životní styl, škola s bydlištěm a motivace se studijní historií. Čtyři faktory podle testu k vysvětlení celé korelační struktury nestačí. Bereme je jako popisné shrnutí.

### Slide 12 · Shluky a známky

Shluky jsme vytvořily z popisných znaků. Známky jsme k nim přidaly až potom. Rozdělení do profilů tedy vzniklo bez znalosti výsledné známky. Sloupce ukazují průměry kladné G3: 10,4, 11,7 a 13,2 bodu. První profil má častěji dřívější neúspěchy, ve třetím je častější vyšší vzdělání rodičů. Druhý profil je mezi nimi podle výsledků a častěji v něm najdeme studenty školy MS. Rozdělení známek mezi skupinami se liší. Silueta 0,07 ale ukazuje, že se skupiny v popisných znacích hodně překrývají.

### Slide 14 · Predikce G3

Zelené sloupce ukazují modely s předchozími známkami, fialové bez nich. Výšku sloupců jsme získaly opakovanou křížovou validací uvnitř trénovací části. V každém kole se model učil na části dat a hodnotil na odloženém dílu. Zbývajících dvacet procent dat jsme držely pro závěrečný test. R² říká, jak dobře model zachycuje rozdíly ve známkách při srovnání s odhadem průměrem. S G1 a G2 je kolem 0,87. Bez nich klesne přibližně na 0,30 a chyba je kolem dvou bodů z dvaceti. V tomto srovnání má jednoduchá regrese podobnou přesnost jako složitější modely.

### Slide 15 · Znaky spojené s G3

Vlevo ukazuje délka sloupce, o kolik vzroste chyba modelu, když jeden znak náhodně promícháme. Dlouhý sloupec vlevo znamená, že danou informaci model využívá. Vpravo znaménko koeficientu ukazuje směr souvislosti při stejných hodnotách ostatních znaků v modelu. V obou grafech vystupují dřívější neúspěchy a zájem o vysokou školu. Školní podpora souvisí s nižší známkou. Je možné, že podporu častěji dostávají studenti, kteří už mají potíže. Příčinu z těchto dat neurčíme.

### Slide 16 · Závěr

S konečnou známkou nejvíc souvisejí předchozí neúspěchy a zájem o další studium. Shluky ukazují rozdílné průměrné známky, ale profily studentů se překrývají. Bez předchozích známek model vysvětlí přibližně třetinu variability G3. Výsledky popisují souvislosti ve dvou školách.

### Slide 17 · Poděkování

Děkujeme za pozornost.

## Záložní slidy (skryté)

Použijte při dotazech.

### Slide 5 — Korelační matice — dotaz: „Které proměnné souvisí navzájem? / Proč tolik korelací?“

*hesla: 29 proměnných, 406 dvojic · významných 66 po Holmovi · tři silné bloky, jinak slabé*

Proměnné jsme zkoumaly i navzájem, nejen ve vztahu ke konečné známce. Matice zahrnuje všech 29 proměnných, tedy 26 popisných a tři známky, což dává 406 dvojic. Po Holmově korekci, která je u tolika současných testů nutná, vyšlo významných 66 dvojic. Silné korelace ale tvoří prakticky jen tři tmavé bloky: známky G1, G2 a G3 mezi sebou, konzumace alkoholu ve všední dny a o víkendu a vzdělání matky se vzděláním otce. Všechny ostatní vztahy jsou slabé. To odpovídá i výsledkům faktorové analýzy – proměnné nevytvářejí žádnou velkou provázanou skupinu, kterou by šlo jednoduše shrnout do jediného rozměru.

### Slide 9 — PCA biplot — dotaz: „Jak PCA vypadá? / Co je vidět na prvních dvou komponentách?“

*hesla: bod = student, křížek = G3 = 0 · šipky stejným směrem = korelují · jeden mrak, žádné skupiny*

Strukturu z analýzy hlavních komponent ukazuje i tento biplot. Každý bod představuje jednoho studenta, barva vyjadřuje výslednou známku G3 a křížky označují patnáct studentů s nulovou hodnotou. Šipky odpovídají proměnným – čím podobnějším směrem míří, tím silněji spolu kladně korelují. Z grafu je dobře vidět, že studenti tvoří jeden spojitý mrak bez oddělených shluků, což odpovídá i nízké siluetě. Vpravo, kam směřuje vzdělání rodičů a zájem o vysokou školu, převažují červené body s lepšími známkami. Vlevo nahoře se naopak soustředí alkohol, chození ven a chlapci, vlevo dole pak škola Mousinho a delší dojíždění. Protože známky do výpočtu komponent nevstupovaly, známky slouží k dodatečnému popisu mapy.

### Slide 11 — Shluková analýza, k-means a Ward — dotaz: „Jak jste zvolily počet shluků? / Jsou ty shluky reálné?“

*hesla: dendrogram Ward × k-means, shoda jen ARI 0,27 · silueta 0,07, nejlepší k = 2: 0,087 · permutační test p = 0,19*

Tento slide ukazuje podrobnější postup shlukové analýzy. Vlevo je dendrogram hierarchické Wardovy metody, vpravo profily tří shluků z metody k-means. Jde o dvě odlišné metody, takže barevné větve dendrogramu neodpovídají profilům S1 až S3 a shoda mezi oběma řešeními je jen částečná, s upraveným Randovým indexem 0,27. Počet shluků jsme posuzovaly podle siluety, která ale zůstala nízká pro všechny varianty: nejvyšší hodnota 0,087 vyšla pro dva shluky, zatímco u tří klesla na 0,07. Rozdíl je minimální, a proto jsme zvolily tři shluky kvůli přehlednější interpretaci. Navíc jsme provedly permutační test – třicetkrát jsme nezávisle promíchaly jednotlivé sloupce a siluetu přepočítaly. Výsledek se od náhodných dat významně nelišil, p vyšlo 0,19. Shluky proto bereme jen jako orientační profily, nikoli jako přirozené skupiny.

### Slide 13 — t-SNE — dotaz: „Jsou v datech vůbec nějaké skupiny? / Drží podobní studenti u sebe?“

*hesla: mapa, známky do ní nevstupují · ρ = 0,46 s G3 deseti sousedů · permutační test p = 0,001*

Jako poslední nelineární pohled na strukturu dat jsme použily projekci t-SNE, která umisťuje podobné studenty blízko k sobě. Do výpočtu mapy vstoupily pouze popisné znaky bez známek, takže barvy podle G3 na pravém grafu slouží k dodatečnému popisu mapy. U t-SNE přitom nelze interpretovat velké vzdálenosti mezi vzdálenými oblastmi, hodnotí se pouze lokální sousedství. Ověřovaly jsme proto, zda mají sousední studenti na mapě i podobné výsledky. Pro každého studenta jsme spočítaly průměrnou G3 jeho deseti nejbližších sousedů a porovnaly ji s jeho vlastní známkou – Spearmanova korelace vyšla 0,46. Při 999 náhodných permutacích známek tato shoda zmizela, s p rovným 0,001. Studenti s podobným zázemím a návyky tedy mívají i podobné známky.

## Otázky k procvičení

- **Proč jste vyřadily nuly z části analýz?** U těchto 15 studentů se opakuje zvláštní průběh známek. Možné nedokončení předmětu je hypotéza. Hlavní regresi proto čteme jako výsledek pro kladné G3 a v reportu ukazujeme citlivost při zahrnutí všech studentů.
- **Co znamená 15 významných korelací?** Po korekci máme statistickou oporu pro 15 souvislostí. Sílu vztahu čteme z koeficientu. Příčinu z korelace samotné neurčíme.
- **Jak se může lišit průměrná G3, když je silueta skoro nula?** Silueta měří oddělení profilů podle znaků, ze kterých vznikly. Rozdílné průměrné známky mohou mít i skupiny, které se v těchto znacích překrývají.
- **Proč model s G1 a G2 vychází lépe?** Jsou to dřívější výsledky ze stejného předmětu. Model bez nich odpovídá na otázku, kolik se dá odhadnout z dostupných popisných znaků bez znalosti známek.
- **Proč jsou v prezentaci dva grafy důležitosti?** Promíchání znaku ukáže, o kolik se zhorší predikce Random Forestu. Koeficient lineární regrese ukáže směr souvislosti při zohlednění ostatních proměnných.

## Co je v přednáškách

- **VMM-2, str. 52:** Hotellingův test. **VMM-3, str. 23–24:** práce s chybějícími hodnotami. **VMM-4, str. 25 a 32–35:** lineární regrese a Spearmanova korelace.
- **VMM-5:** Wardova metoda, k-means a silueta (str. 41). **VMM-6:** PCA, Bartlettův test a biplot. **VMM-9:** faktorová analýza a Varimax. **VMM-10:** t-SNE. **VMM-7, str. 29:** zmínka o křížové validaci.
- **Doplňky projektu:** v dodaných přednáškách jsme nenašly výklad KNN imputace, Shapirova–Wilkova, Kruskalova–Wallisova a Mannova–Whitneyho testu, Holmovy korekce ani konkrétního testu počtu faktorů. Random Forest se v přednášce 3 zmiňuje. Ridge, Lasso, permutační důležitost a naše permutační testy jsou doplňkové postupy. Stačí umět říct, k čemu v projektu slouží.
