# Standings: run_economy_20261207-154759

Raw score: seller profit (revenue - cost of units sold), buyer surplus (value of units bought - money paid), in dollars per market. A student plays one agent per persona; its row is its BEST agent over the whole run (best grade when graded, else best raw score), named under best agent. se = standard error over markets. failed calls = turns with no valid tool call (e.g. a reply cut off at the token limit) or no answer from the model server.

**MOCK RUN** (--mock-llm): the LLM agents were replaced by rule-based stand-ins. These are not results of the real agents.

Grade: per economy, the TA agents of the graded role are ranked by raw score; the TA at percentile 10 gets 0.15, the one at 80 gets 0.85 (with few TAs the lower one); an agent's grade is the line through the two at its raw score (not capped), averaged over economies; a student's grade is its best agent's.

## Grade anchors (sellers)

| economy | TAs | low anchor | raw | high anchor | raw |
|---:|---:|---|---:|---|---:|
| 0 | 3 | ta_seller_p2 | 11.30 | ta_seller_p1 | 33.88 |

## Student sellers

| rank | student | best agent | agents | markets | grade | mean raw $ | se | per round $ | normalized | econ 0 raw | econ 0 grade |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | B0_r1 | B0_r1_seller_p1 | 1 | 1 | 5.712 | 190.71 | - | 38.14 | 0.155 | 190.71 | 5.712 |
| 2 | B1_r1 | B1_r1_seller_p1 | 1 | 1 | 1.251 | 46.81 | - | 9.36 | 0.055 | 46.81 | 1.251 |

## All seller agents

| rank | agent | owner | markets | mean raw $ | se | normalized | failed calls |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | B0_r1_seller_p1 | B0_r1 | 1 | 190.71 | - | 0.155 | 0 |
| 2 | ta_seller_p3 | ta | 1 | 58.90 | - | 0.090 | 0 |
| 3 | B1_r1_seller_p1 | B1_r1 | 1 | 46.81 | - | 0.055 | 0 |
| 4 | ta_seller_p1 | ta | 1 | 33.88 | - | 0.046 | 0 |
| 5 | ta_seller_p2 | ta | 1 | 11.30 | - | 0.018 | 0 |

## All buyer agents

| rank | agent | owner | markets | mean raw $ | se | normalized | failed calls |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | ta_buyer_p1 | ta | 1 | 84.53 | - | 0.200 | 0 |
| 2 | ta_buyer_p3_2 | ta | 1 | 82.65 | - | 0.196 | 0 |
| 3 | ta_buyer_p2 | ta | 1 | 82.51 | - | 0.196 | 0 |
| 4 | ta_buyer_p3_3 | ta | 1 | 79.68 | - | 0.189 | 0 |
| 5 | ta_buyer_p1_2 | ta | 1 | 77.65 | - | 0.184 | 0 |
| 6 | ta_buyer_p2_2 | ta | 1 | 67.97 | - | 0.161 | 0 |
| 7 | ta_buyer_p2_3 | ta | 1 | 67.04 | - | 0.159 | 0 |
| 8 | ta_buyer_p3 | ta | 1 | 64.95 | - | 0.154 | 0 |
| 9 | ta_buyer_p3_4 | ta | 1 | 44.04 | - | 0.104 | 0 |
| 10 | ta_buyer_p1_3 | ta | 1 | 36.38 | - | 0.086 | 0 |
