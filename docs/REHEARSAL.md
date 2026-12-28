# The dress rehearsal

**Question:** a launch wasn't randomized, and seven methods give seven answers. Which one do you trust?

**Answer:** the ones that were right when the answer was known. Before the launch, and in markets that
never launched, the true effect is zero. Whatever a method reports there is its error.

## How it works

1. **Rehearse.** Run every method on pretend launches: other markets on the real date, other markets on
   earlier dates, and the launch markets themselves on earlier dates.
2. **Reject.** Drop a method if its errors in the launch markets were bigger than its errors elsewhere
   (F-test at 5%).
3. **Blend.** Average the methods that are left. Accurate ones count for more: twice the error means 1/16 of the
   weight. Each is judged by the worse of its two records: other markets, or these markets.
4. **Say how sure.** Build the interval from the blend's own rehearsal error, and widen it when those methods
   disagree. Report the smallest effect this data could have found.
5. **Or refuse.** If every method was rejected, give no answer.

For features users opt in to, the same idea runs on the period before launch, when nobody could have been
affected. A method that finds an effect there hasn't removed the difference between adopters and others.

## How well it works

300 simulated launches per row and effect size. The usual method is textbook difference-in-differences for
markets, and doubly robust estimation for opt-in features. The target for false claims is 5%, and for intervals
95%. Giving no answer counts as not making a claim.

| Situation | False claims: **rehearsal** | False claims: rehearse, but pick one method | False claims: usual method | Rehearsal gave an answer | Its interval held the truth | It found a real effect of +1 |
|---|---|---|---|---|---|---|
| Nothing goes wrong | 2% | 3% | 14% | 100% | 98% | 100% |
| Only one market launches | 2% | 3% | 71% | 100% | 98% | 88% |
| Launch markets already growing | 2% | 4% | 100% | 97% | 98% | 96% |
| Launched where growth was fastest | 3% | 11% | 94% | 96% | 97% | 66% |
| A shared wave hits them harder | 13% | 17% | 81% | 76% | 82% | 65% |
| Launch markets unlike all others | 10% | 13% | 67% | 92% | 90% | 86% |
| A dip prompted the launch | 10% | 16% | 31% | 76% | 87% | 59% |
| **A random mix of these** (not fastest growth) | 7% | 13% | 56% | 95% | 93% | 88% |
| Active users opt in more (logged) | 5% | – | 8% | 100% | 95% | 100% |
| A hidden, stable trait | 1% | – | 100% | 99% | 99% | 99% |
| A curved relationship | 4% | – | 100% | 93% | 96% | 93% |
| *Blind spot:* another change, same day | 100% | 100% | 99% | 100% | 0% | 100% |
| *Blind spot:* a need that starts at launch | 98% | – | 100% | 99% | 0% | 99% |

**What to take from this**

- On a random mix of problems, false claims fall from 56% to 7%. Checking the launch markets' own past does most of
  that: picking the method that is most accurate elsewhere, without that check, still gives 41%.
- Blending helps too: betting on the single best method gives 13%.
- **It is not quite a 95% interval.** On that mix it held the truth 93% of the time, and less when a shared wave or a dip
  was the problem.
- Hidden, stable differences between users don't have to ruin a study. The rehearsal rejected every method that
  ignores them and kept the ones that compare each user with their own past.

## On real data

Simulated worlds are ours to choose, so we also ran it where the data is real and the answer is known. Reproduce these
with `sims/real_data.py`; the numbers are in `sims/real_data.json`.

### Uber pickups: nothing launched, does it say so?

Daily Uber pickups across New York City. We pretended that 4 of 24 areas launched something, 300 times for each way of
choosing them. The trends, dips and noise are real, and the true effect is zero. The last three columns add a lift of 10%
and ask how often it is found.

The first version picked one method instead of blending. On the 2015 data it made false claims for 20% of launches in
fast-growing zones. Blending was then worked out on simulated launches only, and scored once on each table below.

**April to September 2014: data first used after the fix**

| Launch areas were | False claims: **rehearsal** | False claims: pick one (old rule) | False claims: textbook DiD | False claims: synthetic DiD | Rehearsal found +10% | Old rule found +10% | Synthetic DiD found +10% |
|---|---|---|---|---|---|---|---|
| Random | 3% | 6% | 11% | 6% | 43% | 52% | 47% |
| Just had a dip | 5% | 10% | 67% | 23% | 15% | 25% | 24% |
| Biggest | 0% | 3% | 51% | 3% | 25% | 43% | 41% |
| Fastest-growing | 8% | 11% | 67% | 22% | 18% | 27% | 71% |

**January to June 2015: the data that showed the problem**

| Launch areas were | False claims: **rehearsal** | False claims: pick one (old rule) | False claims: textbook DiD | False claims: synthetic DiD | Rehearsal found +10% | Old rule found +10% | Synthetic DiD found +10% |
|---|---|---|---|---|---|---|---|
| Random | 2% | 3% | 13% | 5% | 68% | 75% | 76% |
| Just had a dip | 3% | 7% | 55% | 12% | 36% | 45% | 57% |
| Biggest | 4% | 8% | 55% | 13% | 33% | 45% | 60% |
| Fastest-growing | 14% | 20% | 54% | 24% | 22% | 29% | 82% |

- **False claims are now at or near the 5% target**, except for fast-growing areas in 2015.
- **The price is missed effects.** Blending finds a real 10% lift less often than the old rule, and under half the
  time unless areas were picked at random in 2015. "No clear effect" does not mean "no effect" here: check the smallest
  effect the data could have found, which every answer reports.
- **Growth is handled by caution, not by accuracy.** In fast-growing areas in 2014, its typical miss was 14%, against 7% for
  synthetic DiD. It knows it is unsure, but its best guess is worse.
- The runs reuse the same six months, so they are not independent, and these rates are less certain than 300 runs
  suggests.

### Job training: does it agree with a randomized trial?

In the 1970s, a randomized trial found that job training raised 1978 earnings by $1,794. Since LaLonde (1986),
researchers have swapped the trial's control group for people from national surveys, to see which methods still get
there. We rehearsed each method on 1975 earnings, before the training.

| Compared with | Simple difference | Rehearsal's answer | Clear effect? | Rejected |
|---|---|---|---|---|
| The trial itself | +$1,794 | +$1,619, from +$307 to +$2,931 | Yes | 0 of 5 |
| Trained people vs the CPS survey | −$8,498 | +$2,772, from +$742 to +$4,802 | Yes | 3 of 5 |
| Trained people vs the PSID survey | −$15,205 | +$2,294, from −$686 to +$5,273 | No | 2 of 5 |

- The simple difference has the wrong sign, and is rejected both times.
- The rehearsal gets the right sign, and its interval includes the trial's result. With the PSID survey the trusted
  methods disagree (from −$722 to +$2,828), so it no longer calls the effect clear.
- This is two tests, not a success rate.
- The trial measures the effect on people who were trained. Our methods average over a wider group, so the two are not
  strictly the same quantity.

## What it can't see

- **Anything that starts with the launch:** another change on the same day, or users who opted in because their
  need had just changed. Every method is fooled, the rehearsal passes them, and the answer is confidently wrong.
- **An effect that leaks into the other markets.** The answer is too small.
- **A temporary dip that prompted the launch** is only partly caught.

Only the design of a launch fixes these: stagger the dates, hold markets back, or randomize.

## What is new here, and what isn't

The parts are established. Testing methods on placebo launches, synthetic control and its placebo tests, and
intervals built from errors on untreated units ([Unit-level conformal inference](https://arxiv.org/abs/2611.19209))
all come from the literature. Existing work is close:

| Work | What it does | What this adds |
|---|---|---|
| [Recast's geo study](https://research.getrecast.com/geolift-sim-study) | Scores four geo tools on simulated launches with a known effect | Checks methods on your own data, not only in general |
| [OpportunityFinder](https://arxiv.org/abs/2309.13103) (Amazon) | Picks a method by rules, then by the lowest standard error among those that agree | Blends by measured error on your data, and can refuse |
| [Close Enough?](https://arxiv.org/abs/2201.07055) (Gordon et al.) | Shows double ML missing the answer of 663 randomized ad tests | A check that can catch some of those misses beforehand |
| [diff-diff](https://pypi.org/project/diff-diff/), [DoWhy](https://github.com/py-why/dowhy) | Broad estimators with diagnostics and refutation tests | One decision across method families, with the decision rule itself scored |

We did not find another tool that puts these together *and* scores its own answers and refusals against a known
truth. That is a search, not a proof. A synthetic control toolkit with a gate that refuses to conclude exists
too, so refusing on its own is not new.

## Design choices

| Choice | Why |
|---|---|
| A method is a function from data to a number | Adding one takes a function and a dictionary entry |
| One interval rule for every method | Methods can only be compared if they are judged the same way |
| Methods written in numpy and scipy | Each answer needs about 600 fits. Checked by hand against `diff-diff` (synthetic DiD), `statsmodels` (structural model) and a general solver (synthetic control) |
| EconML is optional | Only curved opt-in relationships need it |
| The structural model is CausalImpact-*style* | Same model family, fitted by maximum likelihood with one predictor. It is not the CausalImpact package |
| Rules tuned on one set of seeds, scored on another | Otherwise the scores flatter the rules |

## Not included yet

Staggered launches, uplift (who to target, which is a different question from the average effect), and regression
discontinuity. Two improvements come straight from the real data: a better guess, not only a more cautious one, when
launch markets are growing fast; and the effect on people who opted in, instead of on everyone.
