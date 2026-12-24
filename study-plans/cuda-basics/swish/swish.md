# Swish

Swish multiplies each score by its own sigmoid response. The score determines both the signal being transmitted and how strongly it passes through. This makes Swish a **self gated activation**. Each output depends on one input value, so the same idea fits a parallel map over a vector of scores.

The version in this exercise is also called the sigmoid linear unit, or SiLU. Its sigmoid uses the original score with a fixed scale of one. The shape resembles GELU, but the fraction retained comes from a different curve. A few carefully chosen scores reveal where that difference matters.

## Separating the signal and the gate

The sigmoid of a score $x$ is a fraction between zero and one. Multiplying the score by that fraction gives the Swish response.

$$
\operatorname{Swish}(x) = x \sigma(x) = \frac{x}{1 + e^{-x}}
$$

The numerator carries the original signed score. The denominator controls how much of it survives. At a positive score the exponential is smaller than one, so the denominator lies between one and two. More than half of a positive score passes through.

At a negative score the exponential exceeds one, making the denominator greater than two. Less than half of the negative score passes through in magnitude. The denominator is always positive in exact arithmetic, so a negative score retains its sign.

At zero the sigmoid gives one half. Multiplying that fraction by the original zero gives zero. This distinction between a gate and the value it controls is the quickest way to tell whether a result contains the entire activation.

## A fraction you can predict from the odds

The natural logarithm of three, approximately 1.098612, is the score whose exponential equals three. For this positive score the negative exponential equals one third. Adding one gives four thirds, so the reciprocal is three quarters.

The positive Swish response is therefore three quarters of 1.098612, or approximately 0.823959. For the opposite score the negative exponential becomes three, making the denominator four. The negative response is a quarter of $-1.098612$, or approximately $-0.274653$.

| Score | Sigmoid fraction | Swish response |
| --- | --- | --- |
| $-\ln 3$ | $1/4$ | $-0.274653$ |
| $-\ln 2$ | $1/3$ | $-0.231049$ |
| 0 | $1/2$ | 0 |
| $\ln 2$ | $2/3$ | 0.462098 |
| $\ln 3$ | $3/4$ | 0.823959 |

The fractions are exact for the mathematical logarithms, while the decimal responses are rounded. These scores are convenient because the fractional part of the work is simple enough to verify independently of any device calculation.

The same reasoning extends to any positive weight. A weight of four against a reference weight of one gives a sigmoid fraction of four fifths. Swish passes that fraction of the original logarithmic score, which is different from passing four fifths of the weight itself.

## How the output behaves around zero

For a small score the sigmoid stays close to one half. Swish therefore looks locally like a line whose output is half the input. The gate changes slightly as the score moves, creating a smooth bend instead of a sharp corner.

Take inputs of 0.25 and $-0.25$. Their sigmoid fractions are approximately 0.562177 and 0.437823. The responses are about 0.140544 and $-0.109456$. Both differ a little from the straight line values of 0.125 and $-0.125$.

The positive response is slightly larger than half the input. The negative response lies slightly above half the negative input on the number line because its magnitude is smaller. Both sides therefore bend upward near the origin.

This matters when comparing Swish with an activation that keeps every positive score unchanged. A small positive value such as 0.25 loses almost half its original magnitude. A rule that starts by passing every positive input through unchanged will miss the smooth transition where the two behaviors differ most visibly.

## Why the negative side has a dip

Moving a score from zero toward more negative values changes two things together. The original signal grows in magnitude while its sigmoid fraction shrinks. The product depends on which effect dominates.

| Input | Fraction retained | Output |
| --- | --- | --- |
| $-0.5$ | 0.377541 | $-0.188770$ |
| $-1.25$ | 0.222700 | $-0.278375$ |
| $-2.5$ | 0.075858 | $-0.189645$ |
| $-3.5$ | 0.029312 | $-0.102593$ |

From $-0.5$ to $-1.25$, the original magnitude grows by a factor of 2.5. The gate shrinks, but enough passes through for the output to become more negative. From $-1.25$ to $-2.5$ the magnitude doubles while the gate falls to about a third of its previous value. The output moves back toward zero.

Farther to the left the exponential in the denominator grows much faster than the magnitude of the numerator. The response approaches zero from below. This explains why very negative values can have less influence than moderately negative ones.

The dip also means that two different negative scores can produce almost the same response. In the table the first and third outputs differ by less than one thousandth even though their inputs differ by two. A test that uses only those two values can make a mistaken exchange of output positions difficult to notice.

## Where the positive side goes

For a large positive input the exponential of its negative approaches zero. The denominator approaches one, so the response approaches the original input. Unlike a sigmoid alone, the output has no upper bound of one.

At a score of 1.5 the sigmoid fraction is about 0.817574. Multiplication gives about 1.226362. At 3.5 the fraction is about 0.970688 and the response is about 3.397407. Both are greater than one while still smaller than their original inputs.

There is a useful distinction between the fraction retained and the amount lost. The fraction grows continuously on the positive side. The amount lost starts at zero, becomes substantial at moderate scores and shrinks again as the gate approaches one.

For 1.5 the shortfall is approximately 0.273638. For 3.5 it has fallen to about 0.102593. These shortfalls should look familiar from the negative responses. The connection follows directly from sigmoid symmetry.

## Matching opposite scores

The sigmoid fractions for $x$ and $-x$ add to one. For a positive score $x$, the fraction missing from the positive response is precisely the fraction that passes through for its negative partner.

$$
\operatorname{Swish}(x) - \operatorname{Swish}(-x) = x
$$

For the logarithm of three, subtracting the negative response of about $-0.274653$ from the positive response of about 0.823959 gives 1.098612. This recovers the original positive score.

A common error is to expect the two outputs to add to zero. That would require the same multiplier on both sides. The sigmoid gives different multipliers except at the center. The negative response balances only the part missing from the positive response.

The difference check has limits. ReLU also gives a difference of $x$ for a pair of opposite scores, and so does GELU. The identity helps test the relationship between the two sides, while a known individual response tests which gate the calculation actually uses.

## Comparing two smooth gates

GELU multiplies by the cumulative area under a standard normal curve. Swish multiplies by a logistic sigmoid. Both gates are halfway open at zero, but the normal area approaches its endpoints faster in the tails.

| Input | Swish | Error function GELU |
| --- | --- | --- |
| $-2.5$ | $-0.189645$ | $-0.015524$ |
| $-0.75$ | $-0.240616$ | $-0.169971$ |
| 0.75 | 0.509384 | 0.580029 |
| 2.5 | 2.310355 | 2.484476 |

At $-2.5$ the difference is substantial. Swish still retains about 7.6 percent of the score, while GELU retains only about 0.6 percent. At positive 2.5 the corresponding difference appears as a larger shortfall for Swish.

A general family of Swish functions includes a coefficient that changes the horizontal scale of the sigmoid. Increasing that coefficient makes the gate open faster for positive scores and close faster for negative scores. In this exercise the coefficient is fixed at one. There is no parameter to estimate from the vector or adjust to make the curve resemble a different activation.

## What finite precision changes

The mathematical expression contains an exponential, and the range of float32 is limited. At a score of $-90$ the denominator asks for an exponential of positive 90, which is larger than the greatest finite float32 value. A direct evaluation can produce an infinite denominator and a zero response.

The mathematical response is still negative and tiny, around $-7.37 \times 10^{-38}$. The magnitude of the original score matters here. The sigmoid fraction by itself is even smaller, around $8.19 \times 10^{-40}$. Multiplying by 90 brings the final magnitude back into the normal float32 range.

This is a useful reminder that a small intermediate value can still affect a representable final result. Equivalent expressions for sigmoid can have very different intermediate ranges. Thinking in terms of the relative weights helps identify where an unnecessarily large exponential might appear.

For a large positive score the opposite situation occurs. The tiny exponential can disappear when added to one, leaving a denominator of exactly one in float32. An output equal to the original score is plausible far into the positive tail. The same equality at 0.75 would indicate a much larger error.

## Following a vector through the launch

The supplied launch uses blocks of 256 threads. Each valid thread can read its score once and use that same value for the gate and the signed signal. No other score participates in either part.

Take a vector of 258 values. The four positions around the block boundary contain $-1.25$, 0.75, 1.25 and $-0.75$, beginning at index 254. The two blocks should produce the following continuous sequence of answers.

| Index | Owner | Approximate response |
| --- | --- | --- |
| 254 | Block zero | $-0.278375$ |
| 255 | Block zero | 0.509384 |
| 256 | Block one | 0.971625 |
| 257 | Block one | $-0.240616$ |

The opposite pairs are deliberately split between blocks. The responses at positions 256 and 254 should differ by 1.25. Those at positions 255 and 257 should differ by 0.75. These relationships let you check the placement of the results even though the threads never need to communicate.

The remaining threads in block one have no valid inputs or destinations. The length controls which positions exist. The sign controls the numerical value of the response, with valid negative scores requiring a write just as positive scores do.

## What changes when a batch grows

The sigmoid here compares one score with a fixed reference. Adding a thousand more scores to the vector leaves the existing gates untouched. In particular, adding a very large positive score to a batch should have no influence on an earlier response near the negative dip.

This gives a practical contrast with softmax. A softmax probability can shrink dramatically when a strong competitor arrives because the shared denominator changes. Swish has a denominator for each individual score. Its exponential contains only that score, so no summary of the whole batch is required. Checking the same short sequence alone and as the beginning of a longer vector can uncover an unintended dependence on the batch length.

## Why the intermediate gate can stay private

A separate array of sigmoid fractions would occupy four extra bytes per position. Writing that array and reading it back for a second operation would add two transfers of each fraction. In this map a fraction is consumed only by the score that produced it.

A thread can retain a temporary value privately while evaluating its response. The useful global data movement is then one four byte score read and one four byte response written. Neighboring threads access neighboring locations, allowing the device to combine requests within a warp.

This pattern illustrates why related elementwise operations often fit together in one kernel. The association between each score and its own gate stays local. A different operation that needed every gate to form a shared sum would change the data dependencies and require more coordination.

## Choosing a revealing check

A compact set of inputs should include the center, a positive score with a response greater than one and a moderately negative score near the dip. Each probes a different part of the activation.

- **At zero**, a result of one half suggests the sigmoid fraction reached the output without the original signal.
- **At 1.5**, a result below one may indicate a missing multiplication or an unintended upper bound.
- **At negative 1.25**, an exact zero would erase a response close to negative 0.278, which is much too large to disappear through ordinary rounding.

These observations are more informative together than a long list of very large positive scores, where several different activations resemble the identity.

## Common mistakes to avoid

- **Returning sigmoid alone.** The response loses its sign on negative scores and stays bounded by one.
- **Applying a fixed negative slope.** The fraction retained changes continuously with the score.
- **Reversing the exponent sign.** Large positive signals are suppressed while large negative signals pass through.
- **Introducing a learned scale.** Changing the sigmoid scale changes the specified curve.
- **Discarding negative outputs.** The shallow negative dip is part of Swish even when the positive side resembles ReLU.