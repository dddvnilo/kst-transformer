---
dataset_name: kst_dataset_2-10items_50-1600students_80k_weighted_daks
generated_by: scripts/generate_dataset.py
generated_at: '2026-12-20 13:02:33'
generator_args:
  num_samples: 80000
  max_items: 10
  min_items: 2
  size:
  - 50
  - 100
  - 200
  - 400
  - 800
  - 1600
  output: kst_dataset_2-10items_50-1600students_80k_weighted_daks.npz
  seed: 42
  weighted: true
git_commit: a0d521c0cd7833bd9d644f0e0a1e0c1f176a1d21
---

# kst_dataset_2-10items_50-1600students_80k_weighted_daks

## Summary
Sinteticki dataset za KST Transformer - simulirani odgovori studenata, generisani sa `scripts/generate_dataset.py`.

## Generator
- Grafovi: normalna sema (Sargin & Unlu, 2009a) - delta ~ N(0.16, 0.06), odseceno na [0, 0.3]; svaki par (i, j), i != j, ulazi sa verovatnocom delta; pa tranzitivno zatvorenje. Rezultat je kvazi-poredak (moguca ekvivalentna pitanja).
- Sum: careless error = lucky guess = tau, tau uniformno iz [0.03, 0.05, 0.08, 0.1, 0.15, 0.2] po uzorku.
- Broj studenata: uniformno iz [50, 100, 200, 400, 800, 1600] po uzorku.
- Izvor: Sargin (2009), disertacija, sek. 3.4.1 (`notes/learning spaces learning material/35097045.pdf`).

## Structure
- `X`: (N, 1600, 10) int8 - response matrica (0/1); pitanja su paddovana nulama, a studenti redovima vrednosti -1
- `Y`: (N, 10, 10) int8 - PUNO TRANZITIVNO ZATVORENJE (kvazi-poredak; ekvivalentna pitanja imaju veze u oba smera), dijagonala = 0
- `item_counts`: (N,) int64 - stvarni broj pitanja po uzorku
- `student_counts`: (N,) int64 - stvarni broj studenata po uzorku
- `error_rates`: (N,) float32 - stopa greske tau po uzorku

## Distribucija broja pitanja
| items | count | % |
|---|---|---|
| 2 | 1807 | 2.3% |
| 3 | 3543 | 4.4% |
| 4 | 5275 | 6.6% |
| 5 | 7180 | 9.0% |
| 6 | 8802 | 11.0% |
| 7 | 10635 | 13.3% |
| 8 | 12506 | 15.6% |
| 9 | 14199 | 17.7% |
| 10 | 16053 | 20.1% |

## Distribucija broja studenata
| studenti | count | % |
|---|---|---|
| 50 | 13483 | 16.9% |
| 100 | 13345 | 16.7% |
| 200 | 13331 | 16.7% |
| 400 | 13399 | 16.7% |
| 800 | 13231 | 16.5% |
| 1600 | 13211 | 16.5% |

## Distribucija stope greske tau
| tau | count | % |
|---|---|---|
| 0.03 | 13399 | 16.7% |
| 0.05 | 13279 | 16.6% |
| 0.08 | 13312 | 16.6% |
| 0.10 | 13420 | 16.8% |
| 0.15 | 13384 | 16.7% |
| 0.20 | 13206 | 16.5% |

## Grafovi po broju pitanja
| items | prosecno implikacija / max | prazna relacija | sa ekvivalentnim pitanjima |
|---|---|---|---|
| 2 | 0.3 / 2 | 69.3% | 3.1% |
| 3 | 1.1 / 6 | 37.6% | 8.3% |
| 4 | 2.5 / 12 | 16.4% | 18.1% |
| 5 | 4.9 / 20 | 7.1% | 27.7% |
| 6 | 8.5 / 30 | 3.5% | 40.1% |
| 7 | 13.7 / 42 | 2.1% | 51.3% |
| 8 | 21.0 / 56 | 1.0% | 61.8% |
| 9 | 30.4 / 72 | 1.1% | 69.0% |
| 10 | 42.5 / 90 | 0.7% | 75.4% |
