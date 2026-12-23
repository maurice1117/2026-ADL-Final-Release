# Congestion analysis (descriptive + crude model)

## 1. Purchase success rate by target type and visible stock S0

| econ | target | S0=1 | S0=2 | S0=3-4 | S0=5+ | all |
|---|---|---|---|---|---|---|
| E1 | own oracle best | 0.28 (n=188) | 0.52 (n=69) | 0.68 (n=164) | 0.95 (n=59) | 0.53 (n=480) |
| E1 | other | 0.39 (n=189) | 0.66 (n=212) | 0.78 (n=172) | 0.95 (n=60) | 0.64 (n=633) |
| E4 | own oracle best | 0.23 (n=81) | 0.38 (n=65) | 0.63 (n=98) | 0.97 (n=36) | 0.50 (n=280) |
| E4 | other | 0.42 (n=102) | 0.73 (n=83) | 0.83 (n=75) | 0.90 (n=29) | 0.66 (n=289) |

Same, L1 attempts only (E4):

| target | S0=1 | S0=2 | S0=3-4 | S0=5+ | all |
|---|---|---|---|---|---|
| own oracle best | 0.13 (n=30) | 0.44 (n=18) | 0.62 (n=37) | 1.00 (n=18) | 0.51 (n=103) |
| other | 0.48 (n=21) | 0.61 (n=23) | 0.71 (n=21) | 1.00 (n=6) | 0.63 (n=71) |

## 2. What diversifying gives up: oracle-best net minus best candidate on a different listing

| econ | group | decisions (best>0) | mean best net $ | mean 2nd (other listing) $ | mean gap $ | gap <= $1 | gap <= $3 | 2nd is same product (other seller) |
|---|---|---|---|---|---|---|---|---|
| E1 | B0 | 344 | 19.67 | 11.89 | 7.77 | 0.15 | 0.34 | 0.10 |
| E1 | TA | 812 | 16.53 | 9.41 | 7.12 | 0.27 | 0.47 | 0.22 |
| E4 | L1 | 173 | 11.65 | 5.49 | 6.16 | 0.40 | 0.54 | 0.14 |
| E4 | B0 | 168 | 14.26 | 6.76 | 7.50 | 0.24 | 0.34 | 0.12 |
| E4 | TA | 232 | 11.77 | 5.66 | 6.11 | 0.43 | 0.54 | 0.16 |

## 3. Unilateral inventory-aware re-ranking (p_hat from the other economy)

EV_c = p_hat(is own oracle best, S0 bucket) x net_c. Greedy = oracle best. Modelled per-decision EV; failure modelled as 0 (turn lost).

| applied to | group | decisions | re-rank changes choice | mean EV greedy $ | mean EV re-ranked $ | diff $/decision | x 29 purchase turns $ |
|---|---|---|---|---|---|---|---|
| E4 | L1 | 173 | 0.27 | 6.45 | 6.73 | 0.28 | 8.2 |
| E4 | TA | 232 | 0.33 | 6.45 | 6.85 | 0.41 | 11.8 |
| E4 | B0 | 168 | 0.28 | 7.50 | 7.96 | 0.46 | 13.3 |
| E1 | TA | 812 | 0.54 | 8.39 | 9.92 | 1.54 | 44.5 |
| E1 | B0 | 344 | 0.53 | 10.09 | 12.40 | 2.32 | 67.2 |

Caveats: p_hat is an observational rate (who attempts a listing is not random); the model ignores that a lost item may be re-tried later and that turns are only partly binding; others' behaviour is held fixed (valid only for a unilateral deviation by 1 of 10 buyers).
