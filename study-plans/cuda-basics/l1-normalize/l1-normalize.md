# L1 Normalization

A set of signed weights can describe how strongly different signals push a prediction up or down. To compare two sets of weights, it helps to give each the same total magnitude while keeping the direction of every contribution. L1 normalization gives each entry a signed share of that total.

## Measuring how much changed

A delivery route starts at a warehouse, travels six kilometers east, then four kilometers west and finally two kilometers west. The net displacement is zero. The vehicle still traveled twelve kilometers, which is the quantity that matters when estimating fuel use.

The same distinction applies to a vector of signed changes. Adding the changes directly measures their net effect. Adding the distances traveled in each direction measures the total activity. A positive change of six and a negative change of six each contribute six units of activity.

Let $x_i$ be the entry at position $i$ in the input vector of length $N$, counting from zero. Its absolute value $|x_i|$ is the distance from zero on the number line. The **L1 norm** of the vector, written $\|x\|_1$, adds these distances.

$$
\|x\|_1 = \sum_{j=0}^{N-1} |x_j|
$$

A norm measures the size of an entire vector. The subscript one refers to the first power of each magnitude. Doubling the magnitude of one entry therefore doubles that entry's contribution to the norm, regardless of its sign.

The route has an L1 norm of twelve. Looking at that total lets us describe the first leg as half the distance, the second as a third and the last as a sixth. We can preserve the direction of each leg by carrying the original sign into its share.

## One denominator for all the shares

Write $y_i$ for the output at position $i$. The input value keeps its sign in the numerator, while the denominator measures the entire vector's magnitude.

$$
y_i = \frac{x_i}{\|x\|_1}
$$

For the route, the output is $(1/2,-1/3,-1/6)$. Its signed entries still add to zero, and their absolute values add to one. Both facts are meaningful. The first describes where the vehicle ended relative to its starting point, and the second accounts for the full distance traveled.

The exercise guarantees a positive total magnitude. Individual entries can be zero, and a signed sum of zero is perfectly valid. The only vector with zero L1 norm would have every entry equal to zero, since each term in the denominator is nonnegative.

This guarantee matters for small inputs too. A vector with a single reading of negative eight has a norm of eight and a normalized value of negative one. Adding a small constant to the denominator would change that mathematical relationship, especially for readings very close to zero.

## A signed budget with an inactive entry

Consider four signal weights $x=(-5,0,3,12)$. Their signed sum is ten, but their total magnitude is twenty. A weight of negative five consumes a quarter of the available magnitude even though it pushes the prediction downward.

| Original weight | Magnitude | Signed share |
| --- | --- | --- |
| $-5$ | $5$ | $-0.25$ |
| $0$ | $0$ | $0$ |
| $3$ | $3$ | $0.15$ |
| $12$ | $12$ | $0.60$ |

The magnitudes of the shares add to $0.25+0+0.15+0.60=1$. The signed shares add to $0.50$. A positive net effect of half the budget means that three quarters point in the positive direction and one quarter points in the negative direction.

Changing just the sign of the first entry makes all the active weights positive. The norm stays twenty, and only the first output changes sign. The signed sum of the outputs is now one because every active signal points in the same direction.

Changing the magnitude of that first entry has a wider effect. Replace negative five by negative fifteen and the norm rises from twenty to thirty. The final weight is still twelve, but its share falls from sixty percent to forty percent. A shared denominator connects entries that might be far apart in memory.

## Why the output has unit L1 norm

A positive denominator can move outside an absolute value without changing its sign. All output magnitudes therefore divide their corresponding input magnitudes by the same total. Adding them gives

$$
\sum_{i=0}^{N-1}|y_i|
= \frac{\sum_{i=0}^{N-1}|x_i|}{\|x\|_1}
= 1.
$$

This is a property of the full vector. A particular group of entries can use a small fraction of the budget, and another group can use nearly all of it. Their shares together account for the unit total.

Several predictions follow from that relationship.

- An individual output has magnitude at most one because its input magnitude cannot exceed the entire sum.
- A single nonzero input receives the whole budget and therefore becomes positive or negative one.
- Equal input magnitudes produce equal output magnitudes, including when the original signs differ.
- An input zero stays zero, even when it lies between entries with large opposing signs.

Applying L1 normalization again leaves the mathematical output unchanged because its new denominator is already one. Rounded floating-point outputs may sum to a value very slightly above or below one, so a second normalization can change a few final digits.

## Which information survives a change of units

Measure every leg of the delivery route in meters instead of kilometers. The signed readings grow by a factor of one thousand and the total distance grows by exactly the same factor. The shares remain one half, negative one third and negative one sixth.

This property is called invariance to positive scaling. It lets two vectors with very different overall magnitudes be compared in terms of how their activity is distributed. A common negative multiplier reverses every sign while leaving the normalized magnitudes unchanged.

There is an information cost to that convenience. The routes $(6,-4,-2)$ and $(60,-40,-20)$ produce the same shares. Knowing the normalized vector alone cannot tell us which vehicle traveled farther. Recovering the original distances would also require the original norm.

The ratios between nonzero entries do survive. Dividing the last share by the second gives one half, exactly the ratio between their original signed readings. Multiplying the whole vector by a single positive factor moves it along the same direction in coordinate space.

## A unit of magnitude can be split

Take two nonnegative weights $(8,2)$. Their shares are $0.8$ and $0.2$. Split the first weight into two contributions of three and five. The new vector $(3,5,2)$ has the same norm, and the two new shares add back to $0.8$.

This works because both pieces have the same sign. Splitting eight into eleven and negative three keeps the signed total at eight while raising the combined magnitude to fourteen. The full vector $(11,-3,2)$ now has norm sixteen, and the last entry receives only one eighth of the budget.

The same reasoning explains a common reduction error. A group containing eleven and negative three has a signed subtotal of eight. Taking the absolute value of that subtotal loses six units of magnitude before the group meets any other contributions.

The distinction matters even when the final denominator is positive either way. A denominator of ten in place of sixteen would make all three output magnitudes too large. The problem originates inside the first group, but the error is visible throughout the output.

## How one block accounts for a long vector

The supplied CUDA launch uses a single block of 256 threads for the magnitude calculation. A later launch covers the output positions with as many blocks as needed. The two launches describe different kinds of work.

Consider a vector with 770 entries. Three complete groups of 256 account for 768 positions, leaving two more readings at the end. The initial block has to account for all four regions even though it contains only 256 threads.

| Region | Positions | Nonzero reading |
| --- | --- | --- |
| First | $0$ through $255$ | $-2$ at $0$ |
| Second | $256$ through $511$ | $3$ at $300$ |
| Third | $512$ through $767$ | None |
| Last | $768$ through $769$ | $5$ at $769$ |

The norm is ten. The first output should be negative one fifth, the reading at position 300 should become three tenths and the final reading should become one half. A partial total covering only the first 768 positions would make the first two magnitudes twice as large as expected.

For a vector of ten million entries, the average work per thread in the first block exceeds thirty-nine thousand readings. A thread can represent many input positions through a partial sum. Combining these partial sums is a reduction, and the positions represented by all the partial sums must cover the vector exactly once.

The later output launch has a different job. Once the denominator is available, every position has enough information in its own original reading and the single shared total. Different output positions can then be evaluated independently.

## Why the shared total must be complete

Consider a vector split into regions with total magnitudes of two and eight. Independently normalizing each region would give each one a full unit of magnitude, for a combined total of two. The correct shares for the regions are one fifth and four fifths.

Even a temporary denominator can cause trouble. A worker that sees the early total of two would produce shares five times too large. Completing the total later would leave those output values unchanged unless they were evaluated again.

CUDA operations submitted in order to the same stream have an execution order. In the supplied arrangement the later work can consume the completed result of the earlier calculation. This separates the time when the total is being formed from the time when many workers read it.

Within the first block, threads sharing partial sums still need to agree about when those sums are ready. A worker that has no further input readings may still be involved in a collective exchange. Finishing an individual contribution and completing the group total are distinct events.

## Precision when many small magnitudes accumulate

All contributions to the norm are nonnegative. Opposite signs cannot cancel, yet rounding can still cause small contributions to disappear in a large accumulated value.

Consider one reading of $16777216$ and 256 more readings of one. The exact total is $16777472$. At the starting magnitude, consecutive float32 values in the increasing direction are two units apart. Adding a single one can round back to the same large value under the usual tie rule.

The small readings together are worth 256 units, which is easily distinguishable at this scale. A subtotal formed from them can preserve information that separate additions to a large float32 value might lose.

The supplied intermediate storage uses double precision, which can represent the integers in this example exactly. A wider destination preserves additional precision only when that information is still present in the value being stored. Converting an already rounded subtotal to a wider format cannot restore missing contributions.

The output entries are float32 values. Fractions such as one third have no exact finite binary representation, so their displayed magnitudes can add to slightly less or more than one. Small rounding differences and a full extra unit from separately normalized regions have very different causes.

## Reading a normalized vector as evidence

For the signal weights $(-5,0,3,12)$, the first and last nonzero outputs describe the same original magnitude budget. Dividing five by the first output magnitude gives twenty. Dividing twelve by the last output magnitude also gives twenty.

Repeating this comparison across distant nonzero positions can reveal whether they shared a denominator. Agreement around an incorrect total points toward how the total was formed. Different inferred totals in separate regions suggest that the regions used different information.

A zero entry cannot reveal the denominator through this comparison, since its normalized value is zero for every positive total. Its role is to show that the output retains the same positions and that inactive signals stay inactive.

## Common mistakes to avoid

- **Taking the magnitude of a subtotal.** Opposing readings can cancel before their individual distances have been counted.
- **Removing signs from the output.** The direction of each original reading belongs in its signed share.
- **Normalizing each region independently.** All regions together share one unit of total magnitude.
- **Limiting coverage to one reading per thread.** The first block can be much smaller than the vector it represents.
- **Expecting a signed sum of one.** The unit total applies to the absolute values of the shares.