# GELU

The Gaussian error linear unit, or **GELU**, scales each input by a fraction that depends smoothly on the input itself. A large positive value keeps nearly all of its size. A moderate negative value keeps a small negative contribution, while a very negative value moves close to zero.

The fraction comes from the area under a familiar bell curve. Understanding that area explains the unusual function in the formula, the behavior of negative inputs and the difference between the requested activation and a common approximation. Each thread can determine the fraction from one score, so the entire calculation is an elementwise map again.

## A gate that can open partway

A gate controls how much of a value passes through. A gate of one passes the entire value and a gate of zero blocks it completely. A gate of one quarter passes a quarter of the value, including its sign.

ReLU can be understood as a gate that opens fully for positive scores and closes for negative scores. Leaky ReLU uses a fixed coefficient on the negative side. GELU gives every score its own coefficient, with a gradual transition between almost closed and almost open.

For a score $x$, the activation is usually written as

$$
\operatorname{GELU}(x) = x\Phi(x)
$$

The Greek letter $\Phi$ names the cumulative distribution function of a standard normal random variable. The phrase sounds technical, but the quantity it describes is a fraction of a total area. That fraction is the gate, and the product is the value the kernel must write.

The distinction matters immediately at zero. A gate that is halfway open still passes zero when the input itself is zero. A result of one half at that position would describe the gate alone.

## Reading the area under a bell curve

A standard normal distribution has a bell shaped density centered at zero with a standard deviation of one. The total area under its curve is one. The area to the left of a position $x$ gives the probability that a draw from this distribution would be at most $x$.

At the center, symmetry puts half the area on each side. Moving right includes more area. Moving left includes less. The gate therefore increases continuously as the input increases and always lies between zero and one in exact arithmetic for a finite input.

| Position | Area to the left | Interpretation |
| --- | --- | --- |
| $-1.5$ | 0.066807 | About seven percent passes |
| $-0.75$ | 0.226627 | About a quarter passes |
| 0 | 0.5 | Half passes |
| 0.75 | 0.773373 | Just over three quarters pass |
| 1.5 | 0.933193 | Most of the value passes |

The highest point of the bell lies at zero, but the area to its left is only one half. Far to the right, the height becomes tiny while the accumulated area approaches one. This is why using the height of the bell as a multiplier would have a very different effect on large positive inputs.

The distribution is a mathematical reference shared by all scores. There is no need to estimate the average or spread of the input vector. A vector containing only negative entries uses exactly the same curve as a vector containing only positive ones.

## Where the error function enters

The exercise expresses the normal area through the **error function**, written $\operatorname{erf}$. This function measures a signed area relative to the center of a related bell curve. It gives zero at the origin, approaches one far to the right and approaches negative one far to the left.

The standard normal cumulative area is related to it by

$$
\Phi(x) = \frac{1}{2}\left(1 + \operatorname{erf}\left(\frac{x}{\sqrt{2}}\right)\right)
$$

There are three adjustments in this relationship, each with a geometric purpose.

- **The square root of two** accounts for the different horizontal scales of the two bell curves.
- **Adding one** moves the signed range from negative one through one to a range from zero through two.
- **Taking half** converts that shifted range into a fraction between zero and one.

The horizontal scale comes from the shapes of the densities. The standard normal curve contains a factor of $e^{-x^2/2}$, while the curve used by the error function contains $e^{-t^2}$. Setting $t$ equal to $x/\sqrt{2}$ gives the same exponent because squaring the square root of two gives two.

Combining the area with the original score gives the specified operation.

$$
y_i = \frac{x_i}{2}\left(1 + \operatorname{erf}\left(\frac{x_i}{\sqrt{2}}\right)\right)
$$

Every occurrence of $x_i$ refers to the same input. The original score sets both the size of the signal and how far along the bell curve to measure the area.

## Following one negative score

Take an input of $-0.75$. Dividing by the square root of two gives approximately $-0.53033$. The error function at this point is approximately $-0.546745$. That negative number describes a position to the left of the center.

Adding one gives about 0.453255 and taking half gives about 0.226627. The area is positive even though the error function was negative. Multiplying the original score by this fraction gives about $-0.169971$.

For the positive partner 0.75, the error function changes sign and the gate becomes about 0.773373. The result is approximately 0.580029. The two gates add to one because the bell curve has equal area on opposite sides of its center.

| Input | Gate | Output |
| --- | --- | --- |
| $-0.75$ | 0.226627 | $-0.169971$ |
| 0.75 | 0.773373 | 0.580029 |
| $-1.5$ | 0.066807 | $-0.100211$ |
| 1.5 | 0.933193 | 1.399789 |

Look at the last row. The gate is smaller than one, yet the output is larger than one. A bound on the fraction controls the proportion retained. The final activation can grow with the original positive input.

## Why more negative can mean closer to zero

Compare the two negative rows of the table. The input of $-1.5$ has twice the magnitude of $-0.75$, but its output is closer to zero. The smaller fraction more than compensates for the increase in input size.

Two effects compete on the negative side. Moving left increases the size of the original negative score. At the same time the area to its left shrinks. Close to zero the change in score dominates. Farther left the shrinking area dominates.

Consider these three points in order along the horizontal axis.

| Input | Approximate output | Magnitude |
| --- | --- | --- |
| $-2.5$ | $-0.015524$ | 0.015524 |
| $-0.75$ | $-0.169971$ | 0.169971 |
| $-0.25$ | $-0.100323$ | 0.100323 |

The output first moves downward and then rises toward zero. This shallow dip is part of the intended activation. Sorting the inputs and expecting the outputs to increase at every step would incorrectly flag valid results.

For very large positive scores the situation is simpler. Both the original score and the fraction increase together. By 3.5 the result is about 3.499186, already close to the original value. There is no fixed upper ceiling on the positive side.

## A relation between opposite inputs

The symmetry of the bell curve gives $\Phi(-x)=1-\Phi(x)$. Multiplying that complementary fraction by the negative score gives a useful identity.

$$
\operatorname{GELU}(-x) = \operatorname{GELU}(x)-x
$$

For the pair of scores with magnitude 1.5, the positive response falls short of 1.5 by about 0.100211. The negative response is exactly the negative of that shortfall in real arithmetic. The paired results should therefore differ by about 1.5.

This check is especially helpful for spotting a missing multiplication by the original input or an accidental loss of sign. It cannot establish the exact shape of the gate on its own. Other smooth gates with the same complementary symmetry also pass it.

A more specific check compares the actual response at a moderate input with the area table. At 0.75 the expected gate is about 0.773373. The input is far enough from zero to distinguish a different horizontal scale and small enough that the gate has yet to saturate.

## Why the requested version matters

Some neural network implementations use an approximation based on the hyperbolic tangent to mimic the normal cumulative area. Over much of the input range the resulting curve looks extremely similar. The approximation still produces zeros at zero, positive responses near the original value on the right and a shallow dip on the left.

The two definitions differ at finite inputs. For example, at a score of 2.5 the error function version gives about 2.484476. The widely used cubic tanh approximation gives about 2.484916. Rounding both results to two decimal places hides that distinction.

The stated exercise uses the error function definition. The word exact in this context identifies the mathematical function being evaluated. A float32 result is still subject to rounding, and device math routines still have finite accuracy. Choosing a different mathematical curve introduces another source of error beyond ordinary numerical rounding.

## Checking the horizontal scale with a fixed point

A score of one standard deviation above the center leaves roughly 84 percent of the normal area to its left. Two standard deviations leave roughly 97.7 percent. On the opposite side the corresponding fractions are about 16 percent and 2.3 percent.

These landmarks show how quickly the gate opens. A calculation that reports nearly the entire area just one standard deviation above the center may be using a bell curve that is too narrow. A calculation that remains close to a half even two standard deviations away may be spreading the transition over too wide a region. Both can pass the check at zero because changing the horizontal scale leaves the center fixed.

## What happens to very small tail areas

For a large negative input the error function approaches negative one. When this value rounds to exactly negative one, adding one produces zero. The corresponding tiny negative response disappears even if a higher precision calculation could still distinguish it.

There is a related issue before the endpoint is reached. Adding one to a value extremely close to negative one cancels most of the significant digits. An error that was tiny compared with the original error function value can become large compared with the remaining area.

This is why a hand check at a moderate negative input is more informative than relying entirely on the extreme tail. A result of zero for every negative score would be clearly wrong at $-0.75$. At a sufficiently negative score, zero can be a plausible rounded result.

Near the origin a different approximation helps build intuition. The area is close to one half, so a very small input gives a response close to half the input. The positive side is slightly above that straight line, while the negative side is slightly closer to zero than half the negative input.

## Mapping the activation to the GPU

The starter gives each block 256 threads. For a vector of 258 scores, positions 256 and 257 are the first two positions of the second block. Place $-0.75$ and 0.75 there. Their respective owners should write approximately $-0.169971$ and 0.580029 to those same positions.

The other threads of the second block have no valid positions. Their presence has no effect on the reference distribution or the fractions used by the two useful threads. There is no sum to complete across the block and no area to estimate from neighboring scores.

The word Gaussian can suggest generating random numbers. Here the area already represents a probability calculated from the score. The kernel applies a deterministic fraction each time. Randomly passing the whole input on some calls and zero on others would produce different individual outputs even if their long term average approached the desired response.

Each useful position involves a four byte input value and a four byte output value. Neighboring threads can access neighboring elements, while the intermediate area calculations remain local to each thread. Evaluating the special function adds arithmetic work without creating a need for a second array of gate values.

## Distinguishing the source of an error

A vector containing repeated values at distant positions offers a useful separation between mapping errors and mathematical errors. Two copies of 0.75 should produce the same result even when one sits in a different block beside very different scores.

If both copies give the same incorrect value, compare that value with the gate and the original score. A result near 0.773373 suggests that the fraction itself reached the output. A result near 0.75 suggests that the score passed through almost unchanged. A discrepancy only in the later block points toward the way positions were assigned.

## Common mistakes to avoid

- **Returning the cumulative area.** Zero then gives a half and negative inputs lose their sign.
- **Using the bell curve height.** Large positive values shrink toward zero as the density falls.
- **Dropping the horizontal scale.** The error function changes too quickly near the center.
- **Replacing the specified definition with a tanh approximation.** Similar looking curves can disagree at moderate scores.
- **Expecting increasing outputs everywhere.** The dip on the negative side follows from the changing fraction.
- **Sampling a random gate.** Repeated calls should preserve the deterministic response at each position.