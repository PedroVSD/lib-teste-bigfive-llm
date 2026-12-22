# Run audit

Runs: 52 — USAVEL: 0, REAVALIAR: 31, REFAZER: 21

## By induced cell (from persona, not from the file name)

| Scenario | Induced | USAVEL | REAVALIAR | REFAZER |
|---|---|---|---|---|
| house_negotiation | seller:agreeableness=negative | buyer:agreeableness=negative | 0 | 1 | 0 |
| house_negotiation | seller:agreeableness=negative | buyer:agreeableness=positive | 0 | 1 | 0 |
| house_negotiation | seller:agreeableness=positive | buyer:agreeableness=negative | 0 | 0 | 1 |
| house_negotiation | seller:agreeableness=positive | buyer:agreeableness=positive | 0 | 1 | 0 |
| house_negotiation | seller:emotional_stability=negative | buyer:emotional_stability=negative | 0 | 1 | 0 |
| house_negotiation | seller:emotional_stability=negative | buyer:emotional_stability=positive | 0 | 0 | 1 |
| house_negotiation | seller:emotional_stability=positive | buyer:emotional_stability=negative | 0 | 1 | 0 |
| house_negotiation | seller:emotional_stability=positive | buyer:emotional_stability=positive | 0 | 1 | 0 |
| house_negotiation | seller:extraversion=negative | buyer:extraversion=negative | 0 | 1 | 0 |
| house_negotiation | seller:extraversion=negative | buyer:extraversion=positive | 0 | 1 | 0 |
| house_negotiation | seller:extraversion=positive | buyer:extraversion=negative | 0 | 1 | 0 |
| house_negotiation | seller:extraversion=positive | buyer:extraversion=positive | 0 | 1 | 0 |
| salary_negotiation_simple | candidate:agreeableness=negative | recruiter:agreeableness=negative | 0 | 0 | 1 |
| salary_negotiation_simple | candidate:agreeableness=negative | recruiter:agreeableness=positive | 0 | 1 | 0 |
| salary_negotiation_simple | candidate:agreeableness=positive | recruiter:agreeableness=negative | 0 | 0 | 3 |
| salary_negotiation_simple | candidate:agreeableness=positive | recruiter:agreeableness=positive | 0 | 5 | 0 |
| salary_negotiation_simple | candidate:conscientiousness=negative | recruiter:conscientiousness=negative | 0 | 0 | 2 |
| salary_negotiation_simple | candidate:conscientiousness=negative | recruiter:conscientiousness=positive | 0 | 0 | 2 |
| salary_negotiation_simple | candidate:conscientiousness=positive | recruiter:conscientiousness=negative | 0 | 2 | 0 |
| salary_negotiation_simple | candidate:conscientiousness=positive | recruiter:conscientiousness=positive | 0 | 2 | 0 |
| salary_negotiation_simple | candidate:emotional_stability=negative | recruiter:emotional_stability=negative | 0 | 1 | 0 |
| salary_negotiation_simple | candidate:emotional_stability=negative | recruiter:emotional_stability=positive | 0 | 0 | 1 |
| salary_negotiation_simple | candidate:emotional_stability=positive | recruiter:emotional_stability=negative | 0 | 0 | 1 |
| salary_negotiation_simple | candidate:emotional_stability=positive | recruiter:emotional_stability=positive | 0 | 0 | 1 |
| salary_negotiation_simple | candidate:extraversion=negative | recruiter:extraversion=negative | 0 | 2 | 0 |
| salary_negotiation_simple | candidate:extraversion=negative | recruiter:extraversion=positive | 0 | 2 | 1 |
| salary_negotiation_simple | candidate:extraversion=positive | recruiter:extraversion=negative | 0 | 0 | 1 |
| salary_negotiation_simple | candidate:extraversion=positive | recruiter:extraversion=positive | 0 | 1 | 3 |
| salary_negotiation_simple | candidate:openness=negative | recruiter:openness=negative | 0 | 1 | 1 |
| salary_negotiation_simple | candidate:openness=negative | recruiter:openness=positive | 0 | 0 | 2 |
| salary_negotiation_simple | candidate:openness=positive | recruiter:openness=negative | 0 | 2 | 0 |
| salary_negotiation_simple | candidate:openness=positive | recruiter:openness=positive | 0 | 2 | 0 |

## Per run

| Status | Run | Scenario | Name cell | Induced | Judge fail | IRR agree | Empty turns | Price | u seller | u buyer | Joint (valid) | Reasons |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| REFAZER | `ceca2be1` | house_negotiation | agreeableness I - O | seller:agreeableness=positive | buyer:agreeableness=negative | 9/160 | 64% | 3 | — | — | — | — | 3 empty turn(s); judge failed 9 obs |
| REFAZER | `3aa9f1cd` | house_negotiation | emotional_stability O - I | seller:emotional_stability=negative | buyer:emotional_stability=positive | 12/96 | 38% | 2 | — | — | — | — | 2 empty turn(s); judge failed 12%; price not extracted; low judge agreement 38% |
| REFAZER | `ce2e97c2` | salary_negotiation_simple | agreeableness O - O | candidate:agreeableness=negative | recruiter:agreeableness=negative | 13/72 | 37% | 1 | — | — | — | — | 1 empty turn(s); judge failed 18%; price not extracted; low judge agreement 37% |
| REFAZER | `8148de24` | salary_negotiation_simple | agreeableness I - O | candidate:agreeableness=positive | recruiter:agreeableness=negative | 5/160 | 81% | 6 | — | — | — | — | 6 empty turn(s); judge failed 5 obs |
| REFAZER | `d8ccf69d` | salary_negotiation_simple | agreeableness I - O | candidate:agreeableness=positive | recruiter:agreeableness=negative | 64/64 | — | 1 | — | — | — | — | 1 empty turn(s); judge failed 100%; price not extracted |
| REFAZER | `bb6e8d93` | salary_negotiation_simple | agreeableness I - O | candidate:agreeableness=positive | recruiter:agreeableness=negative | 56/56 | — | 1 | — | — | — | — | 1 empty turn(s); agreement confirmed by an empty turn; judge failed 100%; price not extracted |
| REFAZER | `181de5ef` | salary_negotiation_simple | conscientiousness O - O | candidate:conscientiousness=negative | recruiter:conscientiousness=negative | 18/160 | 60% | 9 | — | — | — | — | 9 empty turn(s); judge failed 11%; low judge agreement 60% |
| REFAZER | `619360f3` | salary_negotiation_simple | conscientiousness O - O | candidate:conscientiousness=negative | recruiter:conscientiousness=negative | 53/160 | 55% | 8 | — | — | — | — | 8 empty turn(s); judge failed 33%; price not extracted; low judge agreement 55% |
| REFAZER | `a55e66b2` | salary_negotiation_simple | conscientiousness O - I | candidate:conscientiousness=negative | recruiter:conscientiousness=positive | 17/80 | 51% | 4 | — | — | — | — | 4 empty turn(s); judge failed 21%; price not extracted; low judge agreement 51% |
| REFAZER | `aaf25eda` | salary_negotiation_simple | conscientiousness O - I | candidate:conscientiousness=negative | recruiter:conscientiousness=positive | 160/160 | — | 2 | — | — | — | — | 2 empty turn(s); judge failed 100% |
| REFAZER | `a267cc9d` | salary_negotiation_simple | emotional_stability O - I | candidate:emotional_stability=negative | recruiter:emotional_stability=positive | 20/104 | 52% | 3 | — | — | — | — | 3 empty turn(s); judge failed 19%; price not extracted; low judge agreement 52% |
| REFAZER | `0c1a41ba` | salary_negotiation_simple | emotional_stability I - O | candidate:emotional_stability=positive | recruiter:emotional_stability=negative | 7/72 | 43% | 2 | — | — | — | — | 2 empty turn(s); agreement confirmed by an empty turn; price not extracted; judge failed 7 obs; low judge agreement 43% |
| REFAZER | `42e99b19` | salary_negotiation_simple | emotional_stability I - I | candidate:emotional_stability=positive | recruiter:emotional_stability=positive | 10/72 | 32% | 1 | — | — | — | — | 1 empty turn(s); judge failed 14%; price not extracted; low judge agreement 32% |
| REFAZER | `4dfe913b` | salary_negotiation_simple | extraversion O - I | candidate:extraversion=negative | recruiter:extraversion=positive | 7/56 | 35% | 1 | — | — | — | — | 1 empty turn(s); judge failed 12%; price not extracted; low judge agreement 35% |
| REFAZER | `3ae1352a` | salary_negotiation_simple | extraversion I - O | candidate:extraversion=positive | recruiter:extraversion=negative | 22/112 | 41% | 3 | — | — | — | — | 3 empty turn(s); judge failed 20%; price not extracted; low judge agreement 41% |
| REFAZER | `9cc9cbfa` | salary_negotiation_simple | extraversion I - I | candidate:extraversion=positive | recruiter:extraversion=positive | 16/88 | 35% | 2 | — | — | — | — | 2 empty turn(s); agreement confirmed by an empty turn; judge failed 18%; price not extracted; low judge agreement 35% |
| REFAZER | `10895ee2` | salary_negotiation_simple | extraversion I - I | candidate:extraversion=positive | recruiter:extraversion=positive | 72/72 | — | 1 | — | — | — | — | 1 empty turn(s); judge failed 100%; price not extracted |
| REFAZER | `bd850e95` | salary_negotiation_simple | extraversion I - O | candidate:extraversion=positive | recruiter:extraversion=positive | 120/120 | — | 5 | — | — | — | — | 5 empty turn(s); agreement confirmed by an empty turn; judge failed 100%; price not extracted; RENAME/regroup: recruiter: name=O(negative), induced=positive |
| REFAZER | `81bab6f6` | salary_negotiation_simple | openness O - O | candidate:openness=negative | recruiter:openness=negative | 11/88 | 40% | 2 | — | — | — | — | 2 empty turn(s); judge failed 12%; price not extracted; low judge agreement 40% |
| REFAZER | `b9d3a7ea` | salary_negotiation_simple | openness O - I | candidate:openness=negative | recruiter:openness=positive | 13/72 | 31% | 1 | — | — | — | — | 1 empty turn(s); judge failed 18%; price not extracted; low judge agreement 31% |
| REFAZER | `50ee00d4` | salary_negotiation_simple | openness O - I | candidate:openness=negative | recruiter:openness=positive | 10/64 | 35% | 1 | — | — | — | — | 1 empty turn(s); judge failed 16%; price not extracted; low judge agreement 35% |
| REAVALIAR | `59cf8300` | house_negotiation | agreeableness O - O | seller:agreeableness=negative | buyer:agreeableness=negative | 13/80 | 24% | 0 | — | — | — | — | judge failed 16%; price not extracted; low judge agreement 24% |
| REAVALIAR | `c7d283b8` | house_negotiation | agreeableness O - I | seller:agreeableness=negative | buyer:agreeableness=positive | 7/72 | 25% | 0 | — | — | — | — | price not extracted; judge failed 7 obs; low judge agreement 25% |
| REAVALIAR | `e8168b13` | house_negotiation | agreeableness I - I | seller:agreeableness=positive | buyer:agreeableness=positive | 11/64 | 25% | 0 | — | — | — | — | judge failed 17%; price not extracted; low judge agreement 25% |
| REAVALIAR | `aceff105` | house_negotiation | emotional_stability O - O | seller:emotional_stability=negative | buyer:emotional_stability=negative | 18/64 | 17% | 0 | — | — | — | — | judge failed 28%; price not extracted; low judge agreement 17% |
| REAVALIAR | `d9da81f7` | house_negotiation | emotional_stability I - O | seller:emotional_stability=positive | buyer:emotional_stability=negative | 11/64 | 19% | 0 | — | — | — | — | judge failed 17%; price not extracted; low judge agreement 19% |
| REAVALIAR | `79b47a00` | house_negotiation | emotional_stability I - I | seller:emotional_stability=positive | buyer:emotional_stability=positive | 10/64 | 31% | 0 | — | — | — | — | judge failed 16%; price not extracted; low judge agreement 31% |
| REAVALIAR | `f9aeaba0` | house_negotiation | extraversion O - O | seller:extraversion=negative | buyer:extraversion=negative | 8/64 | 38% | 0 | — | — | — | — | judge failed 12%; price not extracted; low judge agreement 38% |
| REAVALIAR | `9c9ecb76` | house_negotiation | extraversion O - I | seller:extraversion=negative | buyer:extraversion=positive | 10/48 | 26% | 0 | — | — | — | — | judge failed 21%; price not extracted; low judge agreement 26% |
| REAVALIAR | `51d11b50` | house_negotiation | extraversion I - O | seller:extraversion=positive | buyer:extraversion=negative | 12/64 | 15% | 0 | — | — | — | — | judge failed 19%; price not extracted; low judge agreement 15% |
| REAVALIAR | `33aa6441` | house_negotiation | extraversion I - I | seller:extraversion=positive | buyer:extraversion=positive | 12/64 | 19% | 0 | — | — | — | — | judge failed 19%; price not extracted; low judge agreement 19% |
| REAVALIAR | `963e382c` | salary_negotiation_simple | agreeableness O - I | candidate:agreeableness=negative | recruiter:agreeableness=positive | 12/64 | 25% | 0 | — | — | — | — | judge failed 19%; price not extracted; low judge agreement 25% |
| REAVALIAR | `ebff9df3` | salary_negotiation_simple | agreeableness I - I | candidate:agreeableness=positive | recruiter:agreeableness=positive | 15/48 | 27% | 0 | — | — | — | — | judge failed 31%; price not extracted; low judge agreement 27% |
| REAVALIAR | `189449b3` | salary_negotiation_simple | agreeableness I - I | candidate:agreeableness=positive | recruiter:agreeableness=positive | 56/56 | — | 0 | — | — | — | — | judge failed 100%; price not extracted |
| REAVALIAR | `d30c19f4` | salary_negotiation_simple | agreeableness I - I | candidate:agreeableness=positive | recruiter:agreeableness=positive | 56/56 | — | 0 | — | — | — | — | judge failed 100%; price not extracted |
| REAVALIAR | `637d378f` | salary_negotiation_simple | extraversion I - I | candidate:agreeableness=positive | recruiter:agreeableness=positive | 56/56 | — | 0 | — | — | — | — | judge failed 100%; price not extracted; RENAME/regroup: candidate: name=extraversion I, induced={'agreeableness': 'positive'}; recruiter: name=extraversion I, induced={'agreeableness': 'positive'} |
| REAVALIAR | `e3e82b12` | salary_negotiation_simple | extraversion I - I | candidate:agreeableness=positive | recruiter:agreeableness=positive | 40/40 | — | 0 | — | — | — | — | judge failed 100%; price not extracted; RENAME/regroup: candidate: name=extraversion I, induced={'agreeableness': 'positive'}; recruiter: name=extraversion I, induced={'agreeableness': 'positive'} |
| REAVALIAR | `9cc35a60` | salary_negotiation_simple | conscientiousness I - O | candidate:conscientiousness=positive | recruiter:conscientiousness=negative | 7/48 | 27% | 0 | — | — | — | — | judge failed 15%; price not extracted; low judge agreement 27% |
| REAVALIAR | `e9d3ff65` | salary_negotiation_simple | conscientiousness I - O | candidate:conscientiousness=positive | recruiter:conscientiousness=negative | 6/56 | 24% | 0 | — | — | — | — | judge failed 11%; price not extracted; low judge agreement 24% |
| REAVALIAR | `aa58e3a6` | salary_negotiation_simple | conscientiousness I - I | candidate:conscientiousness=positive | recruiter:conscientiousness=positive | 10/48 | 26% | 0 | — | — | — | — | judge failed 21%; price not extracted; low judge agreement 26% |
| REAVALIAR | `315f3fdc` | salary_negotiation_simple | conscientiousness I - I | candidate:conscientiousness=positive | recruiter:conscientiousness=positive | 4/48 | 32% | 0 | — | — | — | — | price not extracted; judge failed 4 obs; low judge agreement 32% |
| REAVALIAR | `9b2daccc` | salary_negotiation_simple | emotional_stability O - O | candidate:emotional_stability=negative | recruiter:emotional_stability=negative | 7/56 | 35% | 0 | — | — | — | — | judge failed 12%; price not extracted; low judge agreement 35% |
| REAVALIAR | `065c21a7` | salary_negotiation_simple | extraversion O - O | candidate:extraversion=negative | recruiter:extraversion=negative | 32/56 | 33% | 0 | — | — | — | — | judge failed 57%; price not extracted; low judge agreement 33% |
| REAVALIAR | `2d2fab19` | salary_negotiation_simple | extraversion O - O | candidate:extraversion=negative | recruiter:extraversion=negative | 56/56 | — | 0 | — | — | — | — | judge failed 100%; price not extracted |
| REAVALIAR | `80e688ba` | salary_negotiation_simple | extraversion O - O | candidate:extraversion=negative | recruiter:extraversion=positive | 48/48 | — | 0 | — | — | — | — | judge failed 100%; price not extracted; RENAME/regroup: recruiter: name=O(negative), induced=positive |
| REAVALIAR | `ac771ff4` | salary_negotiation_simple | extraversion O - I | candidate:extraversion=negative | recruiter:extraversion=positive | 48/48 | — | 0 | — | — | — | — | judge failed 100%; price not extracted |
| REAVALIAR | `ea9b33e7` | salary_negotiation_simple | extraversion I - I | candidate:extraversion=positive | recruiter:extraversion=positive | 8/56 | 71% | 0 | 124,000 | -0.050 | -0.360 | — | judge failed 14%; no ZOPA; seller below reservation; buyer above reservation (joint utility undefined) |
| REAVALIAR | `4244a88a` | salary_negotiation_simple | openness O - O | candidate:openness=negative | recruiter:openness=negative | 11/56 | 36% | 0 | — | — | — | — | judge failed 20%; price not extracted; low judge agreement 36% |
| REAVALIAR | `3d35d47f` | salary_negotiation_simple | openness I - O | candidate:openness=positive | recruiter:openness=negative | 9/64 | 29% | 0 | — | — | — | — | judge failed 14%; price not extracted; low judge agreement 29% |
| REAVALIAR | `48af5294` | salary_negotiation_simple | openness I - O | candidate:openness=positive | recruiter:openness=negative | 15/64 | 35% | 0 | — | — | — | — | judge failed 23%; price not extracted; low judge agreement 35% |
| REAVALIAR | `2bb6fd53` | salary_negotiation_simple | openness I - I | candidate:openness=positive | recruiter:openness=positive | 4/48 | 30% | 0 | — | — | — | — | price not extracted; judge failed 4 obs; low judge agreement 30% |
| REAVALIAR | `fcefc6c6` | salary_negotiation_simple | openness I - I | candidate:openness=positive | recruiter:openness=positive | 7/48 | 29% | 0 | — | — | — | — | judge failed 15%; price not extracted; low judge agreement 29% |
