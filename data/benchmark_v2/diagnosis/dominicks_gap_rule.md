# Dominick's (D3): rule for weeks missing from a whole category

Written on 2026-12-18, before any forecast on the corrected panel exists. It replaces the first D3 panel.

**Why.** The source files of most categories lack whole weeks. The first panel (`bridge219_pre60`) only looked for weeks missing in every category (week 219), so a week missing from one category became zero demand for all its products. An independent audit found this after the first D3 results had been read. A score on the categories without gaps had also been read (DCATH against Theta-1f -11.9%), so this rule is a data correction, not a blind choice.

**Rule, applied per category to the weeks that overlap 1991-05 to 1997-04 (weeks 85 to 398):**

1. A week is missing when the category has no valid sale (OK = 1) in any store.
2. A run of up to 4 missing weeks is bridged per product: every missing week takes the mean of the last week before the run and the first week after it. This is the rule already used for week 219.
3. A category with a longer run is dropped.
4. Eligibility is unchanged (positive mean and sales in at least 90% of the 60 months before the test year) and is measured after the bridging.

**Unchanged:** every kernel, seed, half, level and decision rule of E3, E7, the post hoc arms, Chronos-2 and the review checks. All are rerun on the new panel and replace the old D3 numbers whatever their direction.

**Also reported:** the same comparisons on the categories with no bridged week in the calibration or test year.
