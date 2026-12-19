---
title: "Survivor mode: how it works and how score multipliers stack"
source: reddit
url: https://www.reddit.com/r/mkxmobile/comments/1s8w7f8/with_team_survivor_multipliers_coming_remember/
posted: 2026-04            # approximate: Reddit showed "8 months ago" on 2026-12-05
added: 2026-12-05
topics: [survivor, realm klash, multiplayer, multipliers, bonus characters, featured characters, score, points, drahmins mask]
---

**Community post and player notes, not official.** A post on r/mkxmobile ("With Team Survivor Multipliers
Coming Remember This") shares a table of Survivor scores for every combination of bonus characters, and
advises splitting teams up so the multipliers are not wasted.

## How Survivor mode works

**Player note (project author, from playing the game):**

- Survivor is a multiplayer mode with four difficulties: **Normal, Hard, Fatal and Elder**.
- A run is a series of fights that get harder as you go. You bring **3 characters**, and the characters and
  their equipment are **locked in** once the run starts.
- **Health carries over** between fights. If a character dies, they must be revived or stay dead for the
  rest of the run, and their score bonus is probably lost too.
- **Equipment can break** during a run.
- After the run, surviving characters and Kameos are locked, and dead characters stay dead, **until the
  weekly reset**.
- Some equipment affects Survivor specifically. For example, **Drahmin's Mask** adds a **15% battle rating
  bonus**. (According to the Fandom wiki, Drahmin's Mask is an older Epic that used to drop from Faction
  Wars. The official patch notes for update 5.4, July 2024, added it as a possible Krypt battle reward.)

According to the Fandom wiki's Realm Klash page, **featured characters** give a multiplier to the points
earned in Survivor, and **10x is the maximum** multiplier.

## Survivor scores by bonus characters (from the post)

Scores for a full run **without Drahmin's Mask**. Each entry is the bonus on each of the three team members:
5.0x, 3.0x or 1.6x, or NB for "no bonus kard."

| Bonus on the 3 characters | Elder | Fatal | Hard | Normal |
|---|---|---|---|---|
| Maximum (10x) | 5.02M | 2.55M | 1.26M | 647K |
| 3.0x, 3.0x, NB | | 2.29M | 1.13M | 582K |
| 5.0x, 1.6x, NB | 4.02M | 2.04M | 1.0M | |
| 3.0x, 1.6x, 1.6x | | 1.95M | 967K | 497K |
| 5.0x, NB, NB | 2.51M | 1.27M | 630K | |
| 3.0x, 1.6x, NB | | 1.22M | 604K | 310K |
| 1.6x, 1.6x, 1.6x | 2.05M | 1.04M | 516K | 265K |
| 3.0x, NB, NB | | 765K | 378K | 194K |
| 1.6x, 1.6x, NB | 1.28M | 652K | 322K | 165K |
| 1.6x, NB, NB | 804K | 408K | 201K | 103K |
| NB, NB, NB (no bonus) | 502K | 255K | 126K | 64K |

Blank cells were not listed in the post for that difficulty.

## How the multipliers stack

Worked out from the table (the project author agrees but has not tested it in detail):

- **Multipliers multiply together.** On Elder, no bonus gives 502K. Two 1.6x characters give about 2.56x
  (1.6 × 1.6) for 1.28M, three give about 4.1x for 2.05M, and 5.0x with 1.6x gives 8x for 4.02M. On Fatal,
  two 3.0x characters give 9x: 2.29M versus a 255K base.
- **The total is capped at 10x.** Any combination above 10x scores the same as the maximum row.

## Points per fight: Elder and Fatal (charts posted in the comments)

Charts shared in the same thread (posted about October 2026, later than the original post) break down Elder
and Fatal Survivor points fight by fight. They confirm the
multiply-and-cap rule above. The figures below were checked by recalculating every row. The charts have four
arithmetic mistakes between them (one fight value on Elder and three totals), which are corrected here.

### Elder

- Elder has **15 fights**. The base points start at **9,000 for fight 1 and go up by 3,500 per fight**, to
  58,000 for fight 15, for **502,500 in total** with no bonus characters.
- Each fight's points are multiplied by the team's combined multiplier, capped at 10x:

| Bonus on the 3 characters | Multiplier | Fight 1 | Fight 15 | Run total |
|---|---|---|---|---|
| No bonus | 1x | 9,000 | 58,000 | 502,500 |
| 1.6x | 1.6x | 14,400 | 92,800 | 804,000 |
| 1.6x, 1.6x | 2.56x | 23,040 | 148,480 | 1,286,400 |
| 1.6x, 1.6x, 1.6x | 4.096x | 36,864 | 237,568 | 2,058,240 |
| 3.0x, 1.6x, 1.6x | 7.68x | 69,120 | 445,440 | 3,859,200 |
| 3.0x, 3.0x, 1.6x | 14.4x, capped to 10x | 90,000 | 580,000 | 5,025,000 |
| 5.0x, 1.6x, 1.6x | 12.8x, capped to 10x | 90,000 | 580,000 | 5,025,000 |

### Fatal

- Fatal has **12 fights**. The base points start at **7,500 for fight 1 and go up by 2,500 per fight**, to
  35,000 for fight 12, for **255,000 in total** with no bonus characters.

| Bonus on the 3 characters | Multiplier | Fight 1 | Fight 12 | Run total |
|---|---|---|---|---|
| No bonus | 1x | 7,500 | 35,000 | 255,000 |
| 1.6x | 1.6x | 12,000 | 56,000 | 408,000 |
| 1.6x, 1.6x | 2.56x | 19,200 | 89,600 | 652,800 |
| 1.6x, 1.6x, 1.6x | 4.096x | 30,720 | 143,360 | 1,044,480 |
| 3.0x, 1.6x, 1.6x | 7.68x | 57,600 | 268,800 | 1,958,400 |
| 3.0x, 3.0x, 1.6x | 14.4x, capped to 10x | 75,000 | 350,000 | 2,550,000 |
| 5.0x, 1.6x, 1.6x | 12.8x, capped to 10x | 75,000 | 350,000 | 2,550,000 |

The multiplier math applies to every difficulty (the score table above follows the same pattern on Normal
and Hard). The fight count and per-fight base points are only known for Elder and Fatal.

**The post's advice:** break up your teams and use bonus characters separately. Because the total caps at
10x, stacking strong bonuses on one team wastes the excess. For example, 5.0x × 3.0x would be 15x, but it
only counts as 10x. Spreading bonus characters across separate teams or runs gets more total points.
