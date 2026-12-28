# The dress rehearsal

**Question:** a launch wasn't randomized, and seven methods give seven answers. Which one do you trust?

**Answer:** the ones that were right when the answer was known. Before the launch, and in markets that
never launched, the true effect is zero. Whatever a method reports there is its error.

## How it works

1. **Rehearse.** Run every method on pretend launches: other markets on the real date, other markets on
   earlier dates, and the launch markets themselves on earlier dates.
2. **Reject.** Drop a method if its errors in the launch markets were bigger than its errors elsewhere
   (F-test at 5%).
3. **Pick.** Use the most accurate method left. Judge it by the worse of its two records: other markets, or
   these markets.
4. **Say how sure.** Build the interval from the rehearsal errors, not from the method's own formula. Report
   the smallest effect this data could have found.
5. **Or refuse.** If every method was rejected, give no answer.

For features users opt in to, the same idea runs on the period before launch, when nobody could have been
affected. A method that finds an effect there hasn't removed the difference between adopters and others.

## How well it works

300 simulated launches per row and effect size. The usual method is textbook difference-in-differences for
markets, and doubly robust estimation for opt-in features. The target for false claims is 5%, and for intervals
95%. Giving no answer counts as not making a claim.

| Situation | False claims: **rehearsal** | False claims: most accurate elsewhere, reject none | False claims: usual method | Rehearsal gave an answer | Its interval held the truth | It found a real effect of +1 |
|---|---|---|---|---|---|---|
| Nothing goes wrong | 3% | 6% | 14% | 100% | 97% | 100% |
| Only one market launches | 3% | 7% | 71% | 100% | 97% | 90% |
| Launch markets already growing | 4% | 90% | 100% | 97% | 96% | 96% |
| A shared wave hits them harder | 17% | 51% | 81% | 76% | 77% | 66% |
| Launch markets unlike all others | 13% | 36% | 67% | 92% | 86% | 87% |
| A dip prompted the launch | 16% | 41% | 31% | 76% | 79% | 59% |
| **A random mix of these** | 19% | 46% | 56% | 94% | 80% | 87% |
| Active users opt in more (logged) | 9% | – | 8% | 100% | 91% | 100% |
| A hidden, stable trait | 3% | – | 100% | 99% | 97% | 99% |
| A curved relationship | 4% | – | 100% | 93% | 96% | 93% |
| *Blind spot:* another change, same day | 100% | 100% | 97% | 100% | 0% | 100% |
| *Blind spot:* a need that starts at launch | 98% | – | 100% | 99% | 0% | 99% |

**What to take from this**

- On a random mix of problems, false claims fall from 56% to 19%. Most of the gain comes from checking the launch
  markets' own past: picking the method that is most accurate elsewhere, without that check, still gives 46%.
- **It is not yet a 95% interval.** On that mix it held the truth 80% of the time. When several methods
  were rejected, treat a clear effect as something to confirm, not as proof.
- It doesn't always miss by less. On that mix its typical miss was 0.47 points, against 0.43 for DiD with its own trend and
  0.77 for plain DiD. Its advantage is knowing how wrong it may be.
- Hidden, stable differences between users don't have to ruin a study. The rehearsal rejected every method that
  ignores them and kept the ones that compare each user with their own past.

## On real data

Simulated worlds are ours to choose, so we also ran it where the data is real and the answer is known. Nothing was
tuned on these results. Reproduce them with `sims/real_data.py`; the numbers are in `sims/real_data.json`.

### Uber pickups: nothing launched, does it say so?

Daily Uber pickups in 101 New York taxi zones, January to June 2015. We pretended that 4 of 24 zones launched
something, 300 times for each way of choosing the zones. The trends, dips and noise are real, and the true effect is
zero. The last two columns add a lift of 10% and ask how often it is found.

| Launch zones were | False claims: **rehearsal** | False claims: textbook DiD | False claims: synthetic control | False claims: synthetic DiD | Rehearsal's interval held the truth | Rehearsal found +10% | Synthetic DiD found +10% |
|---|---|---|---|---|---|---|---|
| Random zones | 3% | 13% | 5% | 5% | 97% | 75% | 76% |
| Zones that just dipped | 7% | 55% | 25% | 12% | 93% | 45% | 57% |
| The biggest zones | 8% | 55% | 95% | 13% | 92% | 45% | 60% |
| The fastest-growing zones | 20% | 54% | 31% | 24% | 79% | 29% | 82% |

- With textbook DiD, more than half the pretend launches looked real unless zones were picked at random.
- **Fast-growing zones are still a problem.** False claims are 20%, and a real 10% lift is usually missed. Growth in these
  zones slowed down. DiD with its own trend passed the rehearsal while growth lasted, then assumed it would go on.
- **Synthetic DiD on its own is the closest rival.** Its false claims are higher everywhere, but it found the lift more
  often.
- The runs reuse the same 181 days, so they are not independent, and these rates are less certain than 300 runs suggests.

### Job training: does it agree with a randomized trial?

In the 1970s, a randomized trial found that job training raised 1978 earnings by $1,794. Since LaLonde (1986),
researchers have swapped the trial's control group for people from national surveys, to see which methods still get
there. We rehearsed each method on 1975 earnings, before the training.

| Compared with | Simple difference | Rehearsal's answer | Method it chose | Rejected |
|---|---|---|---|---|
| The trial itself | +$1,794 | +$1,632, from +$486 to +$2,779 | Propensity weighting | 0 of 5 |
| Trained people vs the CPS survey | −$8,498 | +$3,018, from +$1,776 to +$4,260 | Double ML | 3 of 5 |
| Trained people vs the PSID survey | −$15,205 | +$2,828, from +$1,330 to +$4,327 | Double ML | 2 of 5 |

- The simple difference has the wrong sign, and is rejected both times.
- The rehearsal gets the right sign, and its interval includes the trial's result. It is still more than $1,000 too high.
- This is two tests, not a success rate. In the PSID data, doubly robust also passed and says −$722. Double ML was
  chosen because it was more precise.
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
| [OpportunityFinder](https://arxiv.org/abs/2309.13103) (Amazon) | Picks a method by rules, then by the lowest standard error among those that agree | Picks by measured error on your data, and can refuse |
| [Close Enough?](https://arxiv.org/abs/2201.07055) (Gordon et al.) | Shows double ML missing the answer of 663 randomized ad tests | A check that can catch some of those misses beforehand |
| [diff-diff](https://pypi.org/project/diff-diff/), [DoWhy](https://github.com/py-why/dowhy) | Broad estimators with diagnostics and refutation tests | One decision across method families, with the decision rule itself scored |

We did not find another tool that puts these together *and* scores its own choices and refusals against a known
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
discontinuity. Two improvements come straight from the real data: handle growth that slows down, and estimate the
effect on people who opted in instead of on everyone.
