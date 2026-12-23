# Collision / stockout analysis (descriptive, CPU)

Replay consistency: 2254/2254 purchase attempts agree with the reconstructed stock (ok <=> stock >= qty); no_stock attempts 950.

## Pairwise metrics (pooled per economy; per pair-tick rates)

| econ | pair type | pairs | pair-ticks | same action | both buy | same item / both buy | same listing / both buy | inv. collision / both buy | oracle same listing / both oracle-buy | cos(product attempts) | Jaccard(bought items) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 | B0-B0 | 12 | 360 | 0.206 | 348 | 0.353 | 0.313 | 0.239 | 0.824 | 0.617 | 0.397 |
| E1 | B0-TA | 84 | 2520 | 0.202 | 2286 | 0.269 | 0.261 | 0.138 | 0.523 | 0.534 | 0.337 |
| E1 | TA-TA | 84 | 2520 | 0.385 | 2196 | 0.441 | 0.433 | 0.169 | 0.529 | 0.823 | 0.592 |
| E1-sellerbase | TA-TA | 90 | 2700 | 0.361 | 2470 | 0.436 | 0.401 | 0.165 | 0.643 | 0.816 | 0.536 |
| E4 | B0-B0 | 6 | 180 | 0.200 | 168 | 0.244 | 0.220 | 0.119 | 0.718 | 0.683 | 0.546 |
| E4 | B0-TA | 24 | 720 | 0.233 | 662 | 0.267 | 0.264 | 0.137 | 0.503 | 0.621 | 0.344 |
| E4 | L1-B0 | 18 | 540 | 0.244 | 513 | 0.275 | 0.269 | 0.148 | 0.488 | 0.716 | 0.511 |
| E4 | L1-L1 | 6 | 180 | 0.683 | 174 | 0.684 | 0.672 | 0.195 | 0.733 | 0.872 | 0.626 |
| E4 | L1-TA | 24 | 720 | 0.499 | 672 | 0.527 | 0.512 | 0.164 | 0.634 | 0.794 | 0.495 |
| E4 | TA-TA | 12 | 360 | 0.469 | 326 | 0.518 | 0.515 | 0.166 | 0.601 | 0.787 | 0.547 |

Per run (E4 only):

| run | pair type | pairs | both buy | same listing / both buy | inv. collision / both buy | oracle same listing |
|---|---|---|---|---|---|---|
| R085a | L1-L1 | 3 | 87 | 0.609 | 0.195 | 0.632 |
| R085a | B0-B0 | 3 | 87 | 0.149 | 0.115 | 0.736 |
| R085a | TA-TA | 6 | 163 | 0.466 | 0.172 | 0.552 |
| R085a | L1-TA | 12 | 336 | 0.467 | 0.176 | 0.523 |
| R085a | L1-B0 | 9 | 261 | 0.211 | 0.165 | 0.510 |
| R085a | B0-TA | 12 | 336 | 0.185 | 0.143 | 0.560 |
| R085b | L1-L1 | 3 | 87 | 0.736 | 0.195 | 0.835 |
| R085b | B0-B0 | 3 | 81 | 0.296 | 0.123 | 0.697 |
| R085b | TA-TA | 6 | 163 | 0.564 | 0.160 | 0.649 |
| R085b | L1-TA | 12 | 336 | 0.557 | 0.152 | 0.747 |
| R085b | L1-B0 | 9 | 252 | 0.329 | 0.131 | 0.465 |
| R085b | B0-TA | 12 | 326 | 0.347 | 0.132 | 0.441 |

## Who competes with whom: same-tick same-listing co-attempts per purchase attempt, per capita

For every purchase attempt of a focal-group buyer: other buyers attempting the same listing in the same tick, by group, divided by the number of OTHER buyers of that group in the market.

| econ | focal | attempts | co-attempts by L1 /capita | by B0 /capita | by TA /capita |
|---|---|---|---|---|---|
| E1 | B0 | 352 | 0.000 | 0.310 | 0.242 |
| E1 | TA | 769 | 0.000 | 0.259 | 0.412 |
| E1-sellerbase | TA | 563 | 0.000 | 0.000 | 0.391 |
| E4 | B0 | 172 | 0.267 | 0.215 | 0.254 |
| E4 | L1 | 174 | 0.672 | 0.264 | 0.494 |
| E4 | TA | 224 | 0.512 | 0.260 | 0.500 |

## Demand vs stock per (tick, listing) with >= 1 attempt

| econ | cells | cells with demand > stock | excess units | no_stock attempts | excess by kind |
|---|---|---|---|---|---|
| E1 | 496 | 198 | 531 | 451 | {'monopoly': 50, 'competitive': 79, 'scarce': 221, 'oligopoly': 95, 'balanced': 86} |
| E1-sellerbase | 242 | 114 | 293 | 263 | {'monopoly': 22, 'scarce': 124, 'balanced': 52, 'competitive': 45, 'oligopoly': 50} |
| E4 | 235 | 90 | 255 | 236 | {'monopoly': 12, 'scarce': 110, 'balanced': 58, 'competitive': 18, 'oligopoly': 57} |

## no_stock attribution (all groups; categories from the brief)

| econ | group | no_stock | 1 own group | 2 TA | 3 B0/other | 4 several | 5 other mechanism | 6 unknown |
|---|---|---|---|---|---|---|---|---|
| E1 | B0 | 127 | 38 (30%) | 64 (50%) | 0 (0%) | 13 (10%) | 12 (9%) | 0 (0%) |
| E1 | TA | 324 | 195 (60%) | 0 (0%) | 56 (17%) | 24 (7%) | 49 (15%) | 0 (0%) |
| E1-sellerbase | TA | 263 | 211 (80%) | 0 (0%) | 0 (0%) | 0 (0%) | 52 (20%) | 0 (0%) |
| E4 | B0 | 63 | 7 (11%) | 19 (30%) | 8 (13%) | 17 (27%) | 12 (19%) | 0 (0%) |
| E4 | L1 | 76 | 12 (16%) | 33 (43%) | 5 (7%) | 25 (33%) | 1 (1%) | 0 (0%) |
| E4 | TA | 97 | 33 (34%) | 0 (0%) | 29 (30%) | 28 (29%) | 7 (7%) | 0 (0%) |

Category 5 split (sold out before the tick vs qty > stock; on_board False = target not on the board it saw):

- ('E1', 'B0', 'sold_out_before_tick', False): 12
- ('E1', 'TA', 'sold_out_before_tick', False): 49
- ('E1-sellerbase', 'TA', 'sold_out_before_tick', False): 52
- ('E4', 'B0', 'sold_out_before_tick', False): 12
- ('E4', 'L1', 'sold_out_before_tick', False): 1
- ('E4', 'TA', 'sold_out_before_tick', False): 7

Pivotal analysis for race losses (cat 1-4): would the attempt have succeeded without that group's earlier same-tick purchases?

- ('E1', 'B0'): {'B0:pivotal': 44, 'races': 115, 'B0:not': 7, 'TA:not': 7, 'TA:pivotal': 70}
- ('E1', 'TA'): {'TA:pivotal': 219, 'races': 275, 'B0:pivotal': 80}
- ('E1-sellerbase', 'TA'): {'TA:pivotal': 211, 'races': 211}
- ('E4', 'B0'): {'B0:pivotal': 13, 'races': 51, 'L1:pivotal': 17, 'TA:not': 4, 'L1:not': 4, 'TA:pivotal': 30, 'B0:not': 1}
- ('E4', 'L1'): {'L1:pivotal': 33, 'races': 75, 'TA:pivotal': 56, 'B0:pivotal': 15}
- ('E4', 'TA'): {'TA:pivotal': 61, 'races': 90, 'L1:pivotal': 41, 'B0:pivotal': 27}

## Economic view of no_stock events (E4)

| group | events | race losses (1-4) | target = oracle best | mean target net $ | mean best alt in stock $ | alt same product available | product obtained later | mean net if obtained later $ | never obtained: sum target net $ |
|---|---|---|---|---|---|---|---|---|---|
| L1 | 76 | 75 | 50 | 12.97 | 5.71 | 12 | 24 | 8.82 | 399.30 |
| B0 | 63 | 51 | 31 | 11.72 | 6.63 | 6 | 16 | 10.94 | 324.86 |
| TA | 97 | 90 | 58 | 11.09 | 5.86 | 15 | 34 | 9.63 | 431.53 |

## End of market per agent (E4)

| run | agent | group | purchase calls | ok buys | no_stock | waits | waits with positive option | oracle best at last turn $ | surplus $ | cash left $ |
|---|---|---|---|---|---|---|---|---|---|---|
| R085a | SB_r1_buyer_p1 | B0 | 29 | 14 | 15 | 1 | 0 | 5.50 | -25.4 | 123.49 |
| R085a | SB_r2_buyer_p1 | B0 | 29 | 18 | 11 | 1 | 0 | 1.30 | 98.15 | 245.04 |
| R085a | SB_r3_buyer_p1 | B0 | 29 | 22 | 7 | 1 | 0 | 4.50 | 12.85 | 278.74 |
| R085a | SA_r1_buyer_p1 | L1 | 29 | 16 | 13 | 1 | 0 | 0.36 | 110.62 | 228.31 |
| R085a | SA_r2_buyer_p1 | L1 | 29 | 15 | 14 | 1 | 0 | 2.60 | 123.78 | 217.67 |
| R085a | SA_r3_buyer_p1 | L1 | 29 | 21 | 8 | 1 | 0 | 0.36 | 136.25 | 105.14 |
| R085a | ta_buyer_p1 | TA | 26 | 14 | 12 | 3 | 2 | 2.60 | 79.76 | 218.45 |
| R085a | ta_buyer_p1_2 | TA | 29 | 16 | 13 | 1 | 0 | 2.30 | 57.94 | 60.63 |
| R085a | ta_buyer_p2 | TA | 28 | 18 | 10 | 0 | 0 | 4.50 | 135.94 | 145.63 |
| R085a | ta_buyer_p3 | TA | 29 | 17 | 12 | 1 | 0 | 2.60 | 95.83 | 155.52 |
| R085b | SA_r1_buyer_p1 | B0 | 29 | 22 | 7 | 1 | 0 | 0.36 | 58.72 | 230.61 |
| R085b | SA_r2_buyer_p1 | B0 | 29 | 14 | 15 | 1 | 0 | 0.36 | 113.45 | 242.34 |
| R085b | SA_r3_buyer_p1 | B0 | 27 | 18 | 8 | 3 | 0 | 0.00 | 149.29 | 208.98 |
| R085b | SB_r1_buyer_p1 | L1 | 29 | 14 | 15 | 1 | 0 | 2.60 | 123.4 | 214.29 |
| R085b | SB_r2_buyer_p1 | L1 | 29 | 13 | 16 | 1 | 0 | 2.60 | 104.24 | 229.13 |
| R085b | SB_r3_buyer_p1 | L1 | 29 | 19 | 10 | 1 | 0 | 0.00 | 188.57 | 146.46 |
| R085b | ta_buyer_p1 | TA | 29 | 15 | 14 | 1 | 0 | 2.20 | 157.75 | 178.44 |
| R085b | ta_buyer_p1_2 | TA | 29 | 18 | 11 | 1 | 0 | 2.20 | 149.61 | 111.5 |
| R085b | ta_buyer_p2 | TA | 26 | 15 | 11 | 2 | 2 | 2.60 | 198.72 | 163.41 |
| R085b | ta_buyer_p3 | TA | 28 | 14 | 14 | 2 | 1 | 2.60 | 148.61 | 155.3 |
