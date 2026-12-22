# Prezentacija projekta — plan i handoff

Pisano 2026-12-22. Ovaj fajl je polazna tačka za svaku narednu sesiju koja radi na prezentaciji:
šta se traži, kako je zamišljena, odakle su brojevi, šta još treba proveriti i šta je otvoreno.
Ažurira se kako rad napreduje.

**Status (2026-12-22, uveče):** prezentacija je napravljena u LaTeX-u (`prezentacija.tex`) i
**rezultati su upisani** u `rezultati.tex` iz evaluacije na ovom računaru (sek. 6, „Konačna
evaluacija“). Crvenog **DODAJ** više nema: predmet, nastavnik i datum su uklonjeni sa naslovnog slajda (Danilo: nebitno).
Stanje izrade: **sek. 13**. Sek. 1–12 su plan, po kome je prezentacija rađena.

---

## 1. Zadatak (od Danila)

- Prezentacija o projektu, **oko 15 minuta**.
- **KST, prostor znanja i relacija preduslova:** ukratko, **najviše 2 slajda**.
- **IITA i BLIM:** ukratko, **najviše 2 slajda**.
- Bez istorijata. Projekat se predstavlja kao **aktuelno rešenje u razvoju**, sa budućim
  koracima.
- Obavezno: **odakle su podaci** i **kako je problem postavljen kao ML zadatak**.
- „I sve ostalo što se podrazumeva“ (arhitektura, evaluacija, rezultati, ograničenja).

---

## 2. Publika i ton (pretpostavka, potvrditi)

- Predmet na masteru je KST, pa publiku čine predmetni profesor i kolege. Python biblioteka
  `learning_spaces` (simu, iita), koju koristimo, potiče od prof. Segedinca
  (`github.com/milansegedinac/kst`).
- **Posledica:** KST, IITA i BLIM publika zna bolje od ML dela. Ti slajdovi treba da budu kratki
  i **formalno tačni** (stručna publika primećuje nepreciznost). Vreme ide na ML deo: postavku,
  podatke, arhitekturu i rezultate.
- Most između dva sveta je jedna rečenica koju treba izgovoriti glasno: **model računa iste
  statistike parova pitanja koje broji IITA (kontraprimere), ali uči kako da ih kombinuje.**

---

## 3. Ključna poruka i narativ

**Jedna rečenica:** transformer koji ispitanike tretira kao skup i radi nad statistikama parova
pitanja u jednom prolazu izvodi relaciju preduslova iz matrice odgovora. Na sintetičkim BLIM
podacima to radi tačnije i brže od sve tri varijante IITA, za proizvoljan broj ispitanika.

**Luk priče (5 koraka):**

1. **Problem:** iz odgovora ispitanika izvesti relaciju preduslova. Po Birkhofovoj teoremi to
   je isto što i izvesti prostor znanja.
2. **Kako se danas radi:** IITA je eksploratorna metoda nad kontraprimerima. Iterativno gradi
   kandidate, a za svaki računa meru slaganja.
3. **Naša postavka:** generativni model (BLIM) je poznat, pa možemo da napravimo neograničeno
   parova (odgovori, tačna relacija) i naučimo direktno preslikavanje. Skupo je jednom
   (obučavanje), a posle je jedan prolaz.
4. **Rešenje:** model sa ugrađenim simetrijama problema. Ispitanici su skup, pitanja su skup,
   a veza između pitanja se računa po paru.
5. **Gde smo i kuda dalje:** radi za 50–1600 ispitanika i do 10 pitanja. Sledeći koraci su
   nedostajući odgovori, šum po pitanju, više pitanja, spoljni i stvarni podaci.

---

## 4. Pitanja na koja prezentacija mora da odgovori

| # | pitanje | gde |
|---|---|---|
| 1 | Šta je stanje znanja, struktura i prostor znanja? | sl. 2 |
| 2 | Šta je relacija preduslova i zašto je dovoljno izvesti nju? (Birkhof) | sl. 3 |
| 3 | Kako nastaju odgovori iz stanja znanja, i zašto odgovori nisu stanja? (BLIM, β, η) | sl. 4 |
| 4 | Kako se relacija danas izvodi iz podataka i šta to košta? (IITA) | sl. 5 |
| 5 | Kako je ovo postavljeno kao ML problem: ulaz, izlaz, gubitak, šta je tačan izlaz? | sl. 6 |
| 6 | Odakle podaci, koliko ih je i koliko liče na stvarne? | sl. 7 |
| 7 | Zašto baš ova arhitektura, šta model „vidi“? (simetrije, statistike parova) | sl. 6, 8, 9 |
| 8 | Kako merimo uspeh i u odnosu na šta? | sl. 10 |
| 9 | Koliko je dobro i koliko brzo? | sl. 11 |
| 10 | Kako zavisi od broja ispitanika? | sl. 12 |
| 11 | Gde model staje i šta nije pokazano? | sl. 13 |
| 12 | Šta je sledeće? | sl. 14 |

---

## 5. Predlog strukture (slajd po slajd)

Ukupno oko 15 minuta: 14 sadržajnih slajdova, plus naslovni, „Hvala“ i rezervni slajdovi za
pitanja. Minutaža je okvirna. Ako se probija vreme, prvi kandidati za skraćivanje su sl. 10
(spaja se sa 9) i sl. 13 (svodi se na 3 stavke).

### Sl. 1 — Naslov
Predlozi naslova (izabrati, vidi sek. 11):
- „Učenje relacije preduslova iz odgovora ispitanika transformer modelom“
- „Transformer model za izvođenje relacije preduslova u teoriji prostora znanja“
- „Neuronsko izvođenje kvazi-poretka iz matrice odgovora“

### Sl. 2 — Teorija prostora znanja (≈1:00) [KST 1/2]
- Domen $Q$: skup pitanja. **Stanje znanja** $K \subseteq Q$: pitanja koja je ispitanik
  savladao.
- **Struktura znanja** $\mathcal{K}$: sva moguća stanja, uz $\emptyset$ i $Q$. Nisu sve
  kombinacije moguće.
- Primer sa 4 pitanja: od 16 podskupova moguće je 7 stanja (već postoji tikz slika
  `struktura.tex`).
- Poruka: znanje se opisuje **skupom savladanih pitanja**, ne brojem tačnih odgovora.

### Sl. 3 — Relacija preduslova (≈1:00) [KST 2/2]
- $i \sqsubseteq j$: ko je savladao $j$, savladao je i $i$. U literaturi se zove i
  *surmise relation*. To pomenuti **jednom**, kao napomenu.
- **Kvazi-poredak** (refleksivan, tranzitivan). Ekvivalentna pitanja su dozvoljena
  ($i \sqsubseteq j$ i $j \sqsubseteq i$).
- **Birkhof:** kvazi-poreci na $Q$ i prostori znanja zatvoreni za uniju i presek su u 1-1
  korespondenciji. $K$ je stanje akko za svaki par $(i, j)$ iz relacije važi
  $j \in K \Rightarrow i \in K$.
- Poruka: **dovoljno je izvesti relaciju**, prostor znanja sledi iz nje.
- Vizuel: Hasse dijagram (`hasse.tex`, ponovo upotrebiti) pored strukture sa sl. 2. Ili spojiti
  sl. 2 i 3 vizuelno: levo relacija, desno struktura.

### Sl. 4 — BLIM (≈1:00) [IITA/BLIM 1/2]
- Odgovori nisu stanja. Ispitanik u stanju $K$ daje obrazac odgovora $R$ sa šumom:
  $$P(R \mid K) = \prod_{q \in K \setminus R} \beta_q \prod_{q \in K \cap R} (1-\beta_q)
    \prod_{q \in R \setminus K} \eta_q \prod_{q \in Q \setminus (R \cup K)} (1-\eta_q)$$
  $$P(R) = \sum_{K \in \mathcal{K}} P(R \mid K)\, \pi(K)$$
- $\beta_q$ je **nepažljiva greška** (savladao je, a odgovorio netačno), $\eta_q$ je
  **srećno pogađanje** (nije savladao, a odgovorio tačno). Lokalna nezavisnost: za dato stanje,
  odgovori na pitanja su nezavisni.
- Za nas je BLIM **generativni model podataka**: tako simuliramo ispitanike (sl. 7). Koristimo
  poseban slučaj $\beta_q = \eta_q = \tau$ za sva pitanja i $\pi(K) = 1/|\mathcal{K}|$ (tako radi
  `simu`, kao i DAKS).
- Paziti na glagole: latentno je „savladati“, manifestno je „tačno odgovoriti“. Ne „rešiti“
  (`TERMINI.md`).
- Formula je iz `pisanje diplomskog/materijali/IZVODI.md` (DAKS, Sargin 2010). Proveriti
  oznake pre upotrebe.

### Sl. 5 — IITA (≈1:15) [IITA/BLIM 2/2]
- Ulaz: matrica odgovora. Izlaz: kvazi-poredak.
- **Kontraprimeri:** $b_{ij} = |\{R : i \notin R,\ j \in R\}|$, odnosno broj ispitanika koji su
  tačno odgovorili na $j$, a na $i$ nisu.
- **Kandidati:** niz kvazi-poredaka $\sqsubseteq_L$, $L = 0, 1, \dots$. U $\sqsubseteq_L$
  ulaze parovi sa najviše $L$ kontraprimera. Netranzitivnosti se iterativno uklanjaju.
- **Izbor:** kandidat sa najmanjim
  $\mathrm{diff} = \frac{1}{m(m-1)}\sum_{i\neq j}(b_{ij} - b^*_{ij})^2$. Varijante se razlikuju
  po procenitelju $b^*_{ij}$: originalna ($v=3$), korigovana ($v=2$) i minimizovana korigovana
  ($v=1$, najtačnija i najsporija).
- **Cena:** `diff` za svakog kandidata nad svih $m(m-1)$ parova. Broj prolaza nije unapred
  poznat. $v=1$ još radi i minimizaciju po $\gamma$.
- Poruka za prelaz: **IITA radi nad 2×2 statistikama parova pitanja**. Na tome gradimo i mi.
- Izvor: `IZVODI.md`, sekcija „Mehanika algoritma“. Ista struktura je bila na slajdu sa odbrane
  (`pisanje diplomskog/prezentacija/prezentacija.tex`, okvir „IITA algoritam“).

### Sl. 6 — Problem kao ML zadatak (≈1:45)
- **Ulaz:** matrica odgovora $X \in \{0, 1\}^{N \times n}$ ($N$ ispitanika, $n$ pitanja).
  Vrednost $-1$ znači „nema odgovora“ i koristi se i za dopunu do najvećeg $N$ u *batch* obradi.
- **Izlaz:** $\hat Y \in [0,1]^{n \times n}$, gde je $\hat Y_{ij}$ verovatnoća da je
  $i \sqsubseteq j$. To je **binarna klasifikacija svakog uređenog para** $i \neq j$.
- **Tačan izlaz:** puno tranzitivno zatvorenje relacije (kvazi-poredak bez dijagonale). Zašto
  ne Hasse dijagram: nije jednoznačan kad postoje ekvivalentna pitanja, a zatvorenje jeste.
  IITA takođe vraća zatvorenu relaciju, pa se oba izlaza porede direktno.
- **Gubitak:** BCE po ćeliji. Maskiraju se dijagonala i dopunjena pitanja.
  `pos_weight` = (broj nula) / (broj jedinica) u skupu za obučavanje.
- **Nadgledano učenje na sintetičkim podacima:** generator zna tačnu relaciju (sl. 7). Ovo je
  *amortizovana inferencija*: cena se plaća jednom, pri obučavanju, a posle je inferencija jedan
  prolaz kroz mrežu.
- **Simetrije koje model mora da poštuje** (prelaz na arhitekturu):
  - permutacija ispitanika ne menja izlaz (**invarijantnost**);
  - permutacija pitanja samo permutuje izlaz (**ekvivarijantnost**);
  - proizvoljan $N$ i proizvoljan $n$.
  Ni IITA ne koristi redosled ispitanika ni pitanja.
- Vizuel: šema $X \to$ model $\to \hat Y$ sa malom matricom odgovora i matricom relacije.

### Sl. 7 — Podaci: odakle (≈1:30)
- **Zašto sintetika:** za stvarne podatke tačna relacija nije poznata. Za evaluaciju i
  obučavanje treba nam tačan izlaz.
- **Recept po uzorku** (`src/util/generate_dataset_util.py`, `generate_dataset`):
  1. broj pitanja $n \in \{2, \dots, 10\}$, sa težinama proporcionalnim $1, 2, \dots$ (više
     velikih testova);
  2. relacija po **normalnoj šemi** (Sargin & Ünlü 2009a): $\delta \sim \mathcal{N}(0.16, 0.06)$
     odsečeno na $[0, 0.3]$, svaki uređeni par ulazi sa verovatnoćom $\delta$, pa tranzitivno
     zatvorenje. Rezultat je kvazi-poredak;
  3. šum $\tau \in \{0.03, 0.05, 0.08, 0.10, 0.15, 0.20\}$, uniformno, $\beta = \eta = \tau$;
  4. broj ispitanika $N \in \{50, 100, 200, 400, 800, 1600\}$, uniformno (iste vrednosti kao u
     Sarginovoj studiji, bez 6400);
  5. `simu` iz `learning_spaces`: stanja iz Birkhofove korespondencije, uniformno izabrano
     stanje, pa BLIM šum.
- **Obim:** 80 000 uzoraka, podela 70 : 20 : 10 (56 000 / 16 000 / 8 000), seme 42. Oko 1 330
  test uzoraka po svakom $N$.
- **Kakve su relacije** (kartica dataseta): kod 10 pitanja prosečno 42,5 od 90 parova; 75%
  relacija ima ekvivalentna pitanja. Kod 2 pitanja 69% relacija je prazno. To je osobina šeme,
  koja je kalibrisana za 9 pitanja (sl. 13).
- **Sledeći izvori:** spoljni sintetički benchmark (BLIM sa $\beta_q, \eta_q$ po pitanju i
  nedostajućim odgovorima) i stvarni podaci. Samo najaviti, detalji su na sl. 14.
- Vizuel: tok generatora u 4 kutije (relacija → stanja → odgovori → (X, Y)), plus mala tabela
  ili histogram statistike.

### Sl. 8 — Model: od odgovora do parova (≈1:30) ← **ključni slajd**
- Ispitanici su skup, pa se agregira **prosekom preko ispitanika**. Prosek ne zavisi ni od
  redosleda ni od broja ispitanika (DeepSets ideja). Zbir bi rastao sa $N$.
- Zamka: prosek po pitanju daje samo težinu pitanja. Informacija o vezi je u tome šta je **isti
  ispitanik** uradio na oba pitanja. Zato se statistika računa **po paru**:
  $$P_{ij}(a,b) = \frac{\#\{s : x_{si}=a,\ x_{sj}=b\}}{\#\{s : x_{si}\neq -1,\ x_{sj}\neq -1\}},
    \quad a,b \in \{0,1\}$$
- Po attention glavi $h$, naučena 2×2 matrica $c^{(h)}$:
  $S^{(h)}_{ij} = \sum_{a,b} P_{ij}(a,b)\, c^{(h)}_{ab}$.
- **Most ka IITA:** za $c_{01} = -1$ i ostalo 0 dobija se $S_{ij} = -P_{ij}(0,1) = -b_{ij}/N$,
  dakle **stopa IITA kontraprimera**. Model polazi od iste statistike, ali uči kako da je
  kombinuje.
- Tokeni pitanja: $t_i = \sum_a P_i(a)\, E[a]$ (težina pitanja).
- Imenilac broji samo postojeće odgovore, pa ista formula već pokriva nedostajuće odgovore
  (sledeći korak).
- Veza sa literaturom (jedna stavka, sitno): tied row attention iz MSA Transformer-a (Rao et
  al., 2021). Provereno, vidi `notes/CONTEXT.md`. AlphaFold2 Evoformer **ne pominjati**, nije
  provereno.
- Vizuel: matrica odgovora → istaknuta dva stupca $i, j$ → 2×2 tabela → $S_{ij}$.

### Sl. 9 — Model: tok i obučavanje (≈1:00)
- $X$ → tokeni $t_i$ i matrice $S^{(h)}$ → 3 enkoderska sloja (*self-attention*, $d = 256$,
  8 glava, FF 256), sa $S^{(h)}$ kao **bias na attention logite** → $h_i$ → glava nad parovima
  MLP$([h_i, h_j, S_{ij}])$ → logit$_{ij}$.
- **Bez pozicionog kodiranja**: model je ekvivarijantan po pitanjima i prima proizvoljan $n$.
- $S$ ide na dva mesta (bias i glava). Ako svi tokeni izgledaju isto, samo $S_{ij}$ u glavi
  razlikuje parove. Detalj ostaviti za pitanja (rezervni slajd R1).
- 1 321 505 parametara. Ulazni deo ima samo $2 \cdot 256 + 8 \cdot 4 = 544$.
- Obučavanje: Adam, lr $6{,}62 \cdot 10^{-4}$, *batch* 128, dropout 0,1, 200 epoha. Čuva se
  model sa najmanjim gubitkom na validaciji (epoha 99).
- Vizuel: dijagram arhitekture (novi tikz). Slika sa odbrane (`arhitektura.tex`) je za stari
  ulaz i ne može direktno da se upotrebi.

### Sl. 10 — Evaluacija (≈0:45)
- Test skup: 8 000 uzoraka koje model nije video. IITA $v = 1, 2, 3$ (`learning_spaces`) na
  **istim** uzorcima. IITA dobija samo stvarne redove ($X[:N, :n]$).
- Metrike: **F1** i **Hamingov gubitak** prema punom zatvorenju, po uzorku, pa makro prosek.
- Oba postupka rade na procesoru, pa je poređenje vremena fer. Napomena za domet: IITA je
  Python implementacija, a model koristi PyTorch rutine.
- IITA $v=2$ i $v=3$ padaju na malim $N$ kad nijedan ispitanik nije tačno odgovorio na neko
  pitanje. Takvi uzorci se preskaču i broje. Pomenuti samo ako bude pitanja.
- Može da se spoji sa sl. 9 ako vreme tesno.

### Sl. 11 — Rezultati: ukupno (≈1:15)
Tabela, F1 / Hamming / vreme. **Brojeve uzeti tek posle provera P2 i P3 (sek. 7).** Sadašnje
vrednosti su u sek. 6.
- Idealno: **isti model** (promenljivo $N$) na dva test skupa, $N \in$ 50–1600 i $N = 500$. Tako
  se ne mešaju dva modela.
- Poruka: model prelazi najbolju varijantu IITA za oko 0,12 F1, i to je red veličine brže.
- Opciono, jedan red „drugi generator relacija“ (parcijalni poreci, bez ekvivalentnih
  pitanja): F1 0,992 za model obučen na DAKS šemi. Pokazuje da model ne pamti generator. Brojka
  je trenutno za model sa $N = 500$; za model sa promenljivim N treba je izmeriti.

### Sl. 12 — Rezultati: po broju ispitanika (≈1:00)
- Grafik F1 u zavisnosti od $N$ (log osa): IITA $v=1$ i model. Opciono $v=2$ i $v=3$.
- Poruka:
  - prednost je oko 0,12 na celom opsegu;
  - IITA se zaustavlja oko 0,88, a model ide ka 0,998;
  - najteže je kod $N = 50$ (0,864): tu je manje kontraprimera, a šum ostaje isti.
- Crtati pgfplots-om iz `by_students.csv`. Postojeći PNG mešaju jezike („F1 score“, „KST
  Transformer“, „studenata“) i nisu u stilu prezentacije.

### Sl. 13 — Ograničenja (≈1:00)
Birati 4–5:
- **Samo sintetički podaci** iz poznatog generatora. Na stvarnim podacima ništa nije pokazano.
- **Šum:** jedan $\tau \le 0{,}20$ za sva pitanja. Spoljni benchmark ima $\beta_q$ po pitanju i
  znatno veće.
- **Do 10 pitanja u obučavanju.** Arhitektura prima više, ali `simu` nabraja sva stanja (do
  $2^n$), pa je usko grlo generator.
- **Šema relacija:** kod većih testova precenjuje velike kvazi-poretke (75% ima ekvivalentna
  pitanja). Ni literatura je ne smatra reprezentativnom (Schrepp & Ünlü 2015).
- **Izlaz nije po konstrukciji kvazi-poredak**, a kod IITA jeste. Proveriti koliko često jeste
  (P4).
- Jedno seme. Hiperparametri nisu posebno podešavani za ovaj model.

### Sl. 14 — Sledeći koraci (≈1:15)
Redosled po planu rada:
1. **Broj ispitanika kao ulaz** ($\log N$ na token pitanja): iz udela se ne vidi pouzdanost
   (4% od 50 su 2 ispitanika). Trening je spreman, poređenje po $N$ je u toku.
2. **Nedostajući odgovori:** enkoder ih već podržava (imenilac po paru). Treba ih uvesti u
   generator i obučavanje. IITA ih ne podržava.
3. **Pun BLIM:** $\beta_q, \eta_q$ po pitanju i jači šum.
4. **Više pitanja (30):** generator bez nabrajanja svih stanja.
5. **Kompleksnost strukture:** mera (kandidat $\log_2 |\mathcal{K}|$) i raspodela dataseta po
   njoj; reprezentativnije uzorkovanje kvazi-poredaka.
6. **Spoljni benchmark i stvarni podaci:** stvarna provera primenljivosti.

### Sl. 15 — Zaključak (≈0:30)
- Tri rečenice:
  1. Model sa ugrađenim simetrijama uči relaciju preduslova iz statistika parova.
  2. Na sintetičkim BLIM podacima prelazi IITA po tačnosti i brzini, za 50–1600 ispitanika.
  3. Stvarna primena čeka nedostajuće odgovore, pun BLIM šum i stvarne podatke.
- Zatim slajd „Hvala na pažnji“.

### Rezervni slajdovi (posle „Hvala“, samo za pitanja)
- **R1: zašto ne prosek po ispitaniku pa self-attention.** Kontraprimer sa 4 pitanja: X =
  `[1,1,0,0]`/`[0,0,1,1]` naspram Y = `[1,0,1,0]`/`[0,1,0,1]`. Svi tokeni su isti, a relacije
  različite. Izvor: `notes/CONTEXT.md`, „Odbaceno - dizajn B“; test u `tests/test_model.py`.
- **R2: naivni ulaz** (linearna projekcija sa težinom po ispitaniku): fiksan $N$, zavisi od
  redosleda, 128 000 ulaznih parametara, preprilagođava. Na istom datasetu ($N = 500$, drugi
  generator): F1 0,971 / 0,964 (bez PE) naspram 0,998. Formulisati kao **ablaciju**, ne kao
  „stari model“.
- **R3: F1 po broju pitanja** (`f1_by_items.png` ili pgfplots).
- **R4: krive obučavanja:** val loss blago raste posle epohe ~100; čuva se epoha 99.
- **R5: generalizacija:** 15 pitanja (više nego u obučavanju) i drugi $N$ (demo, dnevnik 1.6).
  Na 2000 ispitanika bez greške. Jedno pokretanje na jednom grafu, pa samo kao ilustracija.
- **R6: statistika dataseta** po broju pitanja (tabela iz kartice).

---

## 6. Brojevi (provereno 2026-12-22, sa izvorom)

Sve F1 i Hamming vrednosti su prema punom tranzitivnom zatvorenju, makro prosek. U
prezentaciji pisati **decimalni zarez** (0,963), kao na odbrani.

**Konačna evaluacija** (ovaj računar, 2026-12-22, procesor, ceo test skup od 8 000 uzoraka;
model iz `checkpoints/10items_closure_set_encoder_daks_variable_n/`). **Ovo je u slajdovima.**
Dataset je ponovo generisan (seme 42); kartica se od one iz `b991825` razlikuje samo u
`generated_at` i `git_commit`. Metrike su do 4. decimale iste kao u commitovanom `eval/` sa
drugog računara, pa je i tamo bilo 8 000 uzoraka; razlikuje se samo vreme.

| test skup | IITA v=1 | IITA v=2 | IITA v=3 | model | vreme IITA v1 / model (s) | folder |
|---|---|---|---|---|---|---|
| promenljiv N (50–1600), DAKS | 0.8380 / 0.0916 | 0.8371 / 0.0900 | 0.6899 / 0.1790 | **0.9631 / 0.0146** | 155.2 / 3.4 | `eval_8000` |
| drugi generator (parcijalni poreci, β≠η), N = 500 | 0.9106 / 0.0323 | 0.9084 / 0.0332 | 0.7335 / 0.1438 | **0.9916 / 0.0047** | 189.6 / 3.1 | `eval_ood_legacy_dataset` |
| DAKS, N = 500 | 0.8671 / 0.0791 | 0.8662 / 0.0779 | 0.7013 / 0.1716 | **0.9943 / 0.0027** | 172.3 / 3.9 | `eval_daks_500` |

(F1 / Hamming.) Vreme IITA v=2 i v=3 na glavnom skupu: 142.1 i 136.7 s. Po N: isto kao tabela
ispod (identično). Poređenje sa specijalizovanim modelom (obučen samo na N = 500, DAKS): na
DAKS N = 500 ima 0.9958 / 0.0019, a na drugom generatoru 0.9917 / 0.0039. **Opšti model gotovo
ništa ne gubi** na N = 500 (0.994 prema 0.996).

**Isti uzorci i P4** (skripta `provera_rezultata.py` u scratchpad-u sesije od 2026-12-22, nije
u repou; glavni test skup):
- IITA v=1 ne pada nijednom. **v=2 i v=3 padaju na 7 od 8 000 uzoraka, svi sa N = 50**
  (`corr_iita`/`orig_iita` zovu `sys.exit` kad za neko pitanje nema nijednog kontraprimera,
  `b.sum(axis=0) == 0`). `eval_iita.py` ih izbacuje iz proseka te varijante. Model na istom
  podskupu: F1 0.9631, Hamming 0.0145, dakle isto. Napomena je na sl. 11 (`ukupno/napomena`).
- **P4: 92,7 % izlaza modela su kvazi-poreci** (tranzitivni van dijagonale). Po N: 79,1 %
  (50), 88,1 % (100), 93,8 % (200), 97,7 % (400), 98,4 % (800), 99,2 % (1600). Po broju pitanja:
  100 % za n ≤ 3, pa opada do 86,0 % za n = 10.
- **Tranzitivno zatvaranje izlaza ne pomaže:** F1 0.9626 / Hamming 0.0153 (prema 0.9631 /
  0.0146 bez zatvaranja). Pri N ≥ 400 je praktično isto; pri malom N je malo gore, jer
  zatvaranje umnoži lažne veze.

Hipoteza iz P2 o vremenu je odbačena: model na promenljivom N nije sporiji nego na N = 500
(3,4 s prema 3,9 s), a razlika u odnosu vremena je bila od računara (IITA v1 93 s tamo, 155 s
ovde).

**Model sa promenljivim N, merenje sa drugog računara** (`eval/`, commit `b991825`):

| metod | F1 | Hamming | vreme (s) |
|---|---|---|---|
| IITA v=1 | 0.8380 | 0.0916 | 93.4 |
| IITA v=2 | 0.8371 | 0.0900 | 94.5 |
| IITA v=3 | 0.6899 | 0.1790 | 86.5 |
| model | **0.9631** | **0.0146** | 3.9 |

Mereno na drugom računaru; metrike su iste kao u konačnoj evaluaciji iznad, vreme nije.

Po broju ispitanika (`eval/by_students.csv`), F1:

| N | 50 | 100 | 200 | 400 | 800 | 1600 |
|---|---|---|---|---|---|---|
| IITA v=1 | 0.750 | 0.803 | 0.856 | 0.873 | 0.867 | 0.882 |
| model | 0.864 | 0.944 | 0.980 | 0.994 | 0.997 | 0.998 |

Checkpoint: epoha 99, val_loss 0.0494, val F1 0.980, 1 321 505 parametara.

**Model sa N = 500, DAKS šema** (`checkpoints/10items_closure_set_encoder_daks/`):

| test skup | IITA v=1 | IITA v=2 | IITA v=3 | model | vreme IITA v1 / model (s) |
|---|---|---|---|---|---|
| DAKS, N = 500 | 0.867 | 0.866 | 0.701 | **0.996** | 168.2 / 3.0 |
| drugi generator (parcijalni poreci), N = 500 | 0.911 | 0.908 | 0.734 | **0.992** | 193.4 / 2.9 |

Isti model, prvih $N$ ispitanika iz istog test skupa, 1000 uzoraka
(`notes/dataset_variable_N_students.md`): F1 0,840 kod $N = 50$, 0,922 kod 100, 0,977 kod 200.
Model obučen na promenljivom $N$ ima na 50 ispitanika 0,864 (+0,024).

**Ablacija ulaza** (drugi generator, N = 500, 8 000 uzoraka; dnevnik 1.6):
linearni ulaz sa PE 0.971, bez PE 0.964, `set` 0.998. Vreme 3,5 / 3,7 / 3,0 s naspram IITA v1
oko 190 s.

**Dataset sa promenljivim N** (kartica
`data/kst_dataset_2-10items_50-1600students_80k_weighted_daks.md`): 80 000 uzoraka, oko 16,7% po
svakom N i svakom τ, pitanja od 2 (2,3%) do 10 (20,1%).

---

## 7. Provere i merenja pre izrade slajdova

Po prioritetu. Kod se ne menja bez Danilovog odobrenja. P4 i P5 su skripte u scratchpad-u, bez
izmene repoa.

- **P1 — dataset na ovom računaru.** `.npz` za 50–1600 nije ovde, postoji samo kartica.
  Generisanje traje oko pola sata, a isti seed daje isti dataset:
  `python scripts/generate_dataset.py --num-samples 80000 --min-items 2 --max-items 10 --size 50 100 200 400 800 1600 --weighted`
  Proveriti da ime izlaza odgovara config-u (`..._50-1600students_80k_weighted_daks.npz`).
- **P2 — ponoviti evaluaciju modela A ovde**, ceo test skup, procesor:
  `python scripts/eval_iita.py --data kst_dataset_2-10items_50-1600students_80k_weighted_daks.npz --checkpoint checkpoints/10items_closure_set_encoder_daks_variable_n/best_10items_50-1600students_80k_weighted_daks_200epochs_closure_set_encoder.pt --num-samples 8000 --output-dir <novi folder>`
  Daje brojeve i vreme sa jednog računara. Hipoteza za manji odnos vremena (93 s naspram 3,9 s,
  a za N = 500 168 s naspram 3,0 s): IITA je brža za malo ispitanika, a model obrađuje svih
  1600 redova, i dopunjene. **Neprovereno**, a P2 to rešava.
- **P3 — model A na DAKS test skupu sa N = 500** (korak 6 iz
  `notes/dataset_variable_N_students.md`): da li opšti model gubi u odnosu na specijalizovani
  (0,996). Ako ne gubi, sl. 11 prikazuje samo jedan model. Dataset
  `kst_dataset_2-10items_80k_weighted_daks.npz` postoji ovde.
- **P4 — koliko izlaza su kvazi-poreci:** za model A na test skupu, udeo predikcija koje su
  tranzitivne (predikcija = njeno zatvorenje), i F1 posle zatvaranja predikcije
  (`metrics_closure_pred` u `src/util/metrics.py`). Treba za sl. 13 i za očekivano pitanje.
- **P5 — udeo pozitivne klase / `pos_weight`** na datasetu sa promenljivim N. MLflow zapis je
  na drugom računaru. Za sl. 6, jedna brojka.
- **P6 (opciono) — trening B** (`configs/closure_set_encoder_daks_variable_n_student_count.toml`)
  i evaluacija. Ako stigne pre prezentacije, sl. 12 dobija treću krivu, a stavka 1 na sl. 14
  postaje rezultat. Ako ne stigne, ostaje „u toku“.
- **P7 (opciono) — F1 po stopi šuma τ.** `error_rates` postoji u `.npz`, ali `eval_iita.py`
  nema grupisanje po τ. Zahteva izmenu skripte, pa tražiti odobrenje. Dobar rezervni slajd za
  pitanje o robusnosti na šum.

---

## 8. Format i tehnika

- **Odluka (Danilo, 2026-12-22): prezentacija je u LaTeX-u.** Klasa je Beamer, kao na odbrani.
  Preambula i stil se uzimaju iz
  `D:\skola\diplomski\pisanje diplomskog\prezentacija\prezentacija.tex`: 16:9, 11pt, default
  tema, broj slajda u podnožju, fix za crni ekran pri prelazu (`pdfpagetransition`),
  booktabs, tikz, pgfplots.
- Ponovo upotrebljivo iz `.../prezentacija/slike/`: `hasse.tex` i `struktura.tex` (primer
  $Q = \{a,b,c,d\}$, 7 stanja), `krive.tex` kao obrazac za pgfplots krive. `arhitektura.tex`
  je za stari ulaz i treba novu.
- Prevođenje: `pdflatex prezentacija.tex` dvaput. MiKTeX je instaliran (`pdflatex` na PATH-u).
- Predlog rasporeda u repou: `presentation/prezentacija.tex`, `presentation/slike/*.tex`,
  `presentation/podaci/*.csv` (kopije `summary.csv` i `by_students.csv` iz kojih pgfplots crta).
  Pomoćni LaTeX fajlovi (`.aux`, `.log`, `.nav`, `.snm`, `.toc`, `.out`, `.synctex.gz`) ne treba
  da idu u git. Danilo odlučuje o `.gitignore`.
- **Grafici se crtaju iz CSV-a (pgfplots)**, ne kao PNG iz `eval_iita.py`: jedan jezik, jedan
  stil, decimalni zarez.
- **Jezik:** srpski, latinica sa dijakriticima, kao na odbrani. Termini po
  `pisanje diplomskog/materijali/TERMINI.md`, u latinici:
  - „ispitanik“, ne „student“ (kod i PNG-ovi kažu „studenti“);
  - pitanje, stanje znanja, struktura znanja, prostor znanja;
  - relacija preduslova („surmise relation“ samo jednom), kvazi-poredak, tranzitivno zatvorenje;
  - nepažljiva greška ($\beta$), srećno pogađanje ($\eta$), tačan izlaz, matrica odgovora;
  - engleski termini u kurzivu kao nepromenljiva odredba: *self-attention* sloj, *embedding*
    vektor, *batch* obrada.

---

## 9. Zamke

- **Bez istorijata.** Ne pisati „na diplomskom“, „stari model“, „prvo smo… pa smo…“. Linearni
  ulaz se pojavljuje samo kao ablacija (R2). Raniji generator se pojavljuje samo kao „drugi
  generator relacija“ za test generalizacije.
- **Ne mešati brojeve sa različitih računara** u istoj tabeli vremena (P2).
- **Ne prikazivati rezultat na spoljnom benchmark-u kao rezultat.** Primer `10020` ima
  neusaglašene fajlove (`surmise.csv` se ne slaže sa `knowledge_space.csv`), a nije jasno šta je
  tačan izlaz. Može se pomenuti samo kao „sledeći korak“, bez brojeva.
- **Ne tvrditi da je izlaz kvazi-poredak** dok se ne proveri (P4). Na odbrani je to bilo
  pokazano za drugi model.
- **Ne tvrditi brzinu bez domašaja:** Python IITA naspram PyTorch. Isti procesor, i to reći.
- Ne izmišljati tvrdnje o rastu broja stanja. Važi samo ono što izvori kažu (pravilo iz pisanja
  rada): „više implikacija znači manje stanja“ sledi iz definicije; prazna relacija ima $2^n$
  stanja.
- `train.py` uvek piše `best.pt` u `--checkpoint-dir`. Uvek proslediti `--checkpoint-dir`.
  `eval_iita.py` ima podrazumevani `--data` za drugi (stari) dataset, pa ga uvek proslediti
  eksplicitno.

---

## 10. Očekivana pitanja i kratki odgovori

| pitanje | odgovor (skica) |
|---|---|
| Zašto ne proceniti BLIM direktno (ML procena)? | Broj parametara je $2|Q| + |\mathcal{K}| - 1$, a $|\mathcal{K}|$ je nepoznat i može biti ogroman. Zato postoje eksploratorne metode kao IITA, a mi učimo preslikavanje iz podataka u relaciju. |
| Da li model samo pamti generator? | Delimičan odgovor: na drugom generatoru relacija (parcijalni poreci, β≠η) F1 0,992 prema 0,911 za IITA (R3). Pravi odgovor daju spoljni i stvarni podaci (sledeći koraci). |
| Da li opšti model gubi u odnosu na model obučen samo na N = 500? | Gotovo ne: na DAKS N = 500 ima F1 0,994, specijalizovani 0,996, IITA v=1 0,867. Na drugom generatoru oba 0,992. |
| Da li IITA i model gledaju iste uzorke? | Da, osim 7 od 8 000 (svi N = 50) na kojima IITA v=2 i v=3 ne daju izlaz; bez njih model ima iste brojeve (napomena na sl. 11). |
| Šta na stvarnim podacima, gde nema tačnog izlaza? | Isto što i IITA: meri se slaganje sa podacima (npr. `diff`), ili poređenje sa ekspertskom relacijom. Otvoreno. |
| Da li je izlaz uvek kvazi-poredak? | Po konstrukciji nije. U 92,7 % uzoraka jeste (79 % pri N = 50, 99 % pri N = 1600; manje za više pitanja). Tranzitivno zatvaranje izlaza ne menja F1 (0,9626 prema 0,9631). |
| Zašto F1 a ne `diff`? | Na sintetici znamo tačnu relaciju, pa merimo direktno. `diff` meri slaganje sa podacima, ne tačnost. |
| Zašto je IITA na 1600 ispitanika samo ~0,88? | Šum do 0,20 i mnogo ekvivalentnih pitanja u ovoj šemi. Kontraprimeri od šuma i od odsustva veze izgledaju isto. Hipoteza, nije posebno analizirano. |
| Šta se dešava sa više od 10 pitanja? | Arhitektura prima proizvoljan $n$. Demo na 15 pitanja radi (`scripts/demo.py`; rezervni slajd za to je izbačen), ali sistematski nije mereno. |
| Kako se tretiraju ekvivalentna pitanja? | U tačnom izlazu imaju vezu u oba smera. Model predviđa svaki uređeni par posebno. |
| Zašto transformer, a ne GNN ili nešto drugo? | Ulaz je skup pitanja sa vezom po paru. *Self-attention* sa bias-om po paru je prirodan oblik, ekvivarijantan po pitanjima. Poređenje sa drugim arhitekturama nije rađeno. |
| Koliko traje obučavanje? | Oko pola sata za 200 epoha na GTX 1660 SUPER, za $N = 500$. Za promenljivo N nije zabeleženo (drugi računar). Proveriti ako treba. |
| Zašto baš ti hiperparametri? | Preuzeti iz pretrage za model sa linearnim ulazom. Za ovaj model nisu posebno podešavani. |

---

## 11. Otvorene odluke (za Danila)

1. ~~**Format**~~ **Rešeno 2026-12-22:** LaTeX (Beamer), vidi sek. 8.
2. **Naslov:** podrazumevano je izabran prvi predlog (sek. 13). Promeniti ako ne odgovara.
3. **Publika:** samo predmetni profesor i kolege sa predmeta KST? Od toga zavisi koliko formalni
   smeju da budu slajdovi 2–5.
4. **Datum prezentacije:** stiže li P7 (F1 po τ)? Trening konačnog modela je odlučen
   (sek. 13).
5. **Provere P1–P5:** da li ih radim ja (komande pokreće Danilo ili ja, po dogovoru)? P4 i P5 su
   skripte bez izmene repoa.
6. **Rezervni slajdovi:** koliko ih treba?
7. ~~**Ime i titula na naslovnom slajdu, predmet, profesor**~~ **Rešeno 2026-12-22:** predmet, nastavnik i datum se ne navode (Danilo); ostaju naslov, ime i fakultet.

---

## 12. Mapa izvora

| šta | gde |
|---|---|
| stanje projekta, dizajn `set` enkodera, odbačeni dizajn B, literatura | `notes/CONTEXT.md` (gitignorovan) |
| generator relacija, DAKS, Sargin, Birkhof | `notes/dataset_complexity.md` |
| promenljiv N: plan, literatura, komande | `notes/dataset_variable_N_students.md` |
| dnevnik rada (formule, rezultati, odluke) | `report material/dnevnik.md` (staje na 2.5; nema promenljivog N) |
| model | `src/kst/model.py` (`encode_set`, `forward`) |
| generator | `src/util/generate_dataset_util.py` (`random_quasi_order`, `generate_dataset`) |
| evaluacija | `scripts/eval_iita.py`; rezultati u `checkpoints/*/eval*/` |
| kartice dataseta | `data/*.md` |
| prezentacija sa odbrane (stil, tikz slike) | `D:\skola\diplomski\pisanje diplomskog\prezentacija\` |
| BLIM, IITA formule i izvori | `D:\skola\diplomski\pisanje diplomskog\materijali\IZVODI.md` |
| srpski termini | `D:\skola\diplomski\pisanje diplomskog\materijali\TERMINI.md` |
| literatura (DAKS, Sargin disertacija, Learning Spaces) | `notes/learning spaces learning material/` |
| spoljni benchmark, primer | `10020.zip` (u korenu, nije u gitu) |

---

## 13. Izrada (2026-12-22)

### Odluke

- **Format: LaTeX, Beamer** (Danilo). Preambula je preuzeta sa odbrane.
- **Rezultati se ne pišu sada** (Danilo). Konačni model sa promenljivim brojem ispitanika
  biće ponovo obučen. Na drugom računaru je već bio obučen: gubitak na validaciji je lepo
  opadao, metrike su bile visoke i prelazio je IITA na tom skupu. **Tekst slajdova je namerno
  neutralan prema rezultatima**: ništa u tekstu ne tvrdi koliko je model bolji. Sve što zavisi
  od brojeva je u `rezultati.tex`.
- **Konačni model = model iz commita `b991825`**: promenljiv broj ispitanika (50–1600),
  **bez** broja ispitanika kao ulaza (`student_count_input = False`, provereno u
  checkpointu). Checkpoint:
  `checkpoints/10items_closure_set_encoder_daks_variable_n/best_10items_50-1600students_80k_weighted_daks_200epochs_closure_set_encoder.pt`
  (epoha 99, 1 321 505 parametara). Model se **ne obučava ponovo**: ponavlja se samo
  evaluacija na ovom računaru. Model sa $\log N$ nije obučavan i na sl. 14 je prva stavka među
  sledećim koracima. (Prvo je bilo pogrešno pretpostavljeno da je konačni model onaj sa
  $\log N$; Danilo je to ispravio.)
- **Naslov** (podrazumevano, menja se u preambuli): „Transformer model za izvođenje relacije
  preduslova iz odgovora ispitanika“.
- Brojevi modela A u sek. 6 su sa drugog računara i **ne ulaze** u slajdove. U slajdove ulaze
  tek brojevi iz nove evaluacije (dole, „Komande“).

### Fajlovi (`presentation/`)

| fajl | sadržaj |
|---|---|
| `prezentacija.tex` | svi slajdovi; preambula sa makroima za rezultate i bojama metoda |
| `rezultati.tex` | **jedino mesto za brojeve rezultata**; svi ključevi su navedeni i zakomentarisani |
| `slike/hasse.tex`, `slike/struktura.tex` | preuzeto sa odbrane (primer $Q=\{a,b,c,d\}$) |
| `slike/formulacija.tex` | $X \to$ model $\to \hat Y$ (sl. 6) |
| `slike/generator.tex` | tok generatora u 4 koraka (sl. 7) |
| `slike/parovi.tex` | kolone $i, j$ → 2×2 tabela → $S^{(h)}_{ij}$ (sl. 8) |
| `slike/arhitektura.tex` | tok kroz model (sl. 9) |
| `slike/krive_obucavanja.png` | levi panel (gubitak) iz `training_curves_..._variable_n.png` iz commita `b991825`, za R4; MLflow zapis tog obučavanja je na drugom računaru |

Prevođenje: u `presentation/`, `pdflatex prezentacija.tex` dvaput. Pomoćni fajlovi (`.aux`,
`.log`, `.nav`, `.out`, `.snm`, `.toc`) i PDF su tu posle prevođenja. Danilo odlučuje šta ide u
git. Predlog za `.gitignore`: `presentation/*.aux`, `*.log`, `*.nav`, `*.out`, `*.snm`, `*.toc`.

### Slajdovi (16 + 5 rezervnih)

1. naslov · 2. KST · 3. relacija preduslova · 4. BLIM · 5. IITA · 6. ML postavka ·
7. podaci · 8. model: parovi · 9. model: arhitektura i obučavanje · 10. evaluacija ·
11. **rezultati: tabela** · 12. **rezultati po N: dva grafika** · 13. ograničenja ·
14. sledeći koraci · 15. zaključak · 16. hvala.

Rezervni slajdovi (posle `\appendix`, ne ulaze u broj slajdova):
- R1: zašto statistika po paru;
- R2: ablacija ulaza, **pravi brojevi** iz dnevnika 1.6, za modele koji se neće menjati;
- R3: drugi generator relacija;
- R4: krive obučavanja;
- R5: statistika generatora, iz kartice dataseta.

Odstupanja od plana iz sek. 5: F1 po broju pitanja izbačen je iz rezervnih slajdova, jer
`eval_iita.py` taj podatak crta, ali ne piše u CSV. Rezervni slajd sa demo primerom na 15
pitanja je izbačen.

### Upis rezultata

`rezultati.tex`: skinuti `%` sa linije i upisati vrednost. Tabele primaju decimalni **zarez**
(`{0,963}`), a grafici koordinate sa **tačkom** (`{(50,0.864) (100,0.944) ...}`). Ključevi:
- `eval/uzorci`;
- `ukupno/<iita1|iita2|iita3|model>/<f1|ham|s|ms>`, `ukupno/poruka`;
- `poN/<f1|ham>/<iita1|iita2|iita3|model>`, `poN/poruka`;
- `zakljucak/rezultat`;
- `gen/...`;
- `krive/epoha`.

Grafik po N se crta čim postoji `poN/f1/model`, a ostale krive su opcione. Mehanizam je
proveren probnim popunjavanjem (kopija u scratchpad-u, brojevi modela A): tabela, oba grafika
sa legendom i krive obučavanja se iscrtavaju. Od 2026-12-22 uveče `rezultati.tex` je popunjen.

### Komande (pokreće Danilo, iz korena repoa, sa aktiviranim venv-om)

```
# 1. dataset (oko pola sata); prepisuje i karticu data/..._50-1600students_80k_weighted_daks.md
python scripts/generate_dataset.py --num-samples 80000 --min-items 2 --max-items 10 --size 50 100 200 400 800 1600 --weighted

# 2. glavna evaluacija: ceo test skup (8 000), procesor -> sl. 10-12, zakljucak
python scripts/eval_iita.py --data kst_dataset_2-10items_50-1600students_80k_weighted_daks.npz --checkpoint checkpoints/10items_closure_set_encoder_daks_variable_n/best_10items_50-1600students_80k_weighted_daks_200epochs_closure_set_encoder.pt --num-samples 8000 --output-dir checkpoints/10items_closure_set_encoder_daks_variable_n/eval_8000

# 3. drugi generator relacija (parcijalni poreci, N = 500) -> rezervni sl. R3
python scripts/eval_iita.py --data kst_dataset_2-10items_80k_weighted.npz --checkpoint checkpoints/10items_closure_set_encoder_daks_variable_n/best_10items_50-1600students_80k_weighted_daks_200epochs_closure_set_encoder.pt --num-samples 8000 --output-dir checkpoints/10items_closure_set_encoder_daks_variable_n/eval_ood_legacy_dataset

# 4. (opciono) DAKS test skup sa N = 500 -> samo za pitanja: da li opsti model gubi na N = 500
python scripts/eval_iita.py --data kst_dataset_2-10items_80k_weighted_daks.npz --checkpoint checkpoints/10items_closure_set_encoder_daks_variable_n/best_10items_50-1600students_80k_weighted_daks_200epochs_closure_set_encoder.pt --num-samples 8000 --output-dir checkpoints/10items_closure_set_encoder_daks_variable_n/eval_daks_500
```

Kad Danilo javi da je gotovo, ja (asistent):
- proverim da je dataset isti kao na drugom računaru: `git diff data/`, gde smeju da se
  razlikuju samo `generated_at` i `git_commit`;
- upišem `rezultati.tex` iz `summary.csv` i `by_students.csv`;
- uradim P4 (skripta u scratchpad-u);
- napravim R4 od postojećeg PNG-a sa krivama iz commita `b991825`, uz epohu 99;
- ponovo prevedem prezentaciju i pregledam slajdove.

### Urađeno 2026-12-22 (uveče)

- Danilo je pokrenuo komande 1–4. Dataset je isti (kartica se razlikuje samo u
  `generated_at` i `git_commit`); izlazi su u `eval_8000/`, `eval_ood_legacy_dataset/` i
  `eval_daks_500/`.
- `rezultati.tex` je popunjen, uključujući poruke (`ukupno/poruka`, `poN/poruka`,
  `zakljucak/rezultat`) i novi ključ `ukupno/napomena` (7 uzoraka bez izlaza IITA v=2/v=3).
  Poruke je napisao asistent; Danilo ih menja po želji, samo u `rezultati.tex`.
- P4 i provera istih uzoraka: sek. 6.
- R3: dodato da drugi generator ima i drugačiji šum (β ≈ 0,10, η ≈ 0,05, po uzorku).
- R4: slika `slike/krive_obucavanja.png` (levi panel PNG-a iz `b991825`) umesto grafika iz CSV-a;
  epoha 99. Folder `podaci/` i boje/stilovi za krive iz CSV-a su uklonjeni.
- Sl. 12: grafici spušteni na 2,8 cm da poruka stane.
- Prevođenje: bez grešaka; ostaje samo stari višak od 2,3 pt na sl. 4 (BLIM), nevidljiv.

### Šta ostaje

1. ~~Naslovni slajd: predmet, nastavnik, datum~~ uklonjeno (Danilo: nebitno).
2. Pregledati poruke u `rezultati.tex` i promeniti ako treba.
3. Po želji: P4 na sl. 13 (stavka „Izlaz nije kvazi-poredak po konstrukciji“ bi dobila
   „u 93 % uzoraka jeste“). Sada je samo u odgovorima na pitanja (sek. 10).
4. Git: šta od `presentation/` i novih `eval_*` foldera ide u commit (Danilo).
5. Proba naglas sa merenjem vremena. Plan predviđa oko 15 minuta, a najgušći slajdovi su
   6, 8 i 9.
