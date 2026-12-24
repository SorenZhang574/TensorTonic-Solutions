# RMS Normalization

A token representation can grow in magnitude as it passes through a model. RMS normalization measures the typical size of its features and divides the entire row by that shared scale. The features keep their signs and relative proportions through this division, after which the model can give each feature its own learned weight.

## A scale that survives opposite signs

A row containing six and negative six has an average of zero. Both features are substantial, so the average gives a poor description of their size. A measure of magnitude should give the same answer when either sign changes.

One measure with that property is the **root mean square**, usually shortened to RMS. The name describes three mathematical operations that you can read from the inside out. A square turns each magnitude into a nonnegative contribution, a mean expresses the contribution per feature, and a square root brings the result back to the original units.

For six and negative six, both squares equal thirty-six. Their average is thirty-six and its square root is six. The row therefore has the same RMS as a row containing two positive sixes, even though their averages differ.

A row with one large feature and many small features behaves differently. Squaring makes a feature of magnitude six contribute four times as much as a feature of magnitude three. This gives larger features considerable influence over the scale used by the entire row.

## The quantity shared by one row

Let $x_{ij}$ represent the entry in the input matrix at row $i$ and column $j$, with indices starting at zero. The matrix has $M$ rows and $N$ feature columns. Define $q_i$ as the mean square of row $i$.

$$
q_i = \frac{1}{N}\sum_{j=0}^{N-1} x_{ij}^2
$$

The ordinary RMS is $\sqrt{q_i}$. The exercise uses a stabilized denominator called $\mathrm{rms}_i$ that includes a supplied positive constant $\epsilon$ inside the square root.

$$
\mathrm{rms}_i = \sqrt{q_i+\epsilon}
$$

Every feature in a row shares this denominator. Two different rows may have different denominators even though they have the same width. A large feature in the final row can influence every output in that row and leaves the first row alone.

Write $u_{ij}$ for the scaled reading before any learned weight is applied. Since the denominator is strictly positive, dividing by it preserves the sign of each nonzero reading.

$$
u_{ij} = \frac{x_{ij}}{\mathrm{rms}_i}
$$

For any two nonzero features in the same row, their common denominator cancels in a ratio. If one feature started at twice the value of another, the same relationship holds between their intermediate values in exact arithmetic.

## Tracing a row with a zero feature

Take a row of four features $(2,-4,0,4)$. The positive and negative fours contribute equally to the scale, while the zero contributes nothing to the sum of squares. The zero still occupies a feature position in the average.

| Feature value | Square | Share of squared total |
| --- | --- | --- |
| $2$ | $4$ | $1/9$ |
| $-4$ | $16$ | $4/9$ |
| $0$ | $0$ | $0$ |
| $4$ | $16$ | $4/9$ |

The squares add up to thirty-six. Dividing by four gives a mean square of nine, so the ordinary RMS is three. With $\epsilon=0.0001$, the stabilized denominator is approximately $3.000017$.

The intermediate row rounded to four decimal places is

$$
u \approx (0.6667,-1.3333,0,1.3333).
$$

Two entries have magnitude greater than one. RMS normalization controls a typical size across a row, so individual readings can exceed that size. The zero remains zero because it is divided by the same positive number as its neighbors.

Removing the zero feature would leave the squared total at thirty-six but reduce the width to three. The mean square would rise to twelve, and the remaining features would all shrink after normalization. A zero reading and an absent feature have different effects on this operation.

## How the learned scale changes the pattern

The scale vector $\gamma$ contains one entry per feature column. Its length is $N$ regardless of how many rows are present. The final output $y_{ij}$ uses the same column weight for every row.

$$
y_{ij} = u_{ij}\,\gamma[j]
$$

Use the vector $\gamma=(1.5,0.5,7,-1)$ with the previous example. Multiplying the first intermediate value by one and a half takes it close to one. The second value is halved, the third stays zero, and the final value reverses sign.

| Column | Intermediate value | Weighted output |
| --- | --- | --- |
| $0$ | $0.6667$ | $1.0000$ |
| $1$ | $-1.3333$ | $-0.6667$ |
| $2$ | $0$ | $0$ |
| $3$ | $1.3333$ | $-1.3333$ |

The numbers in the table are rounded after evaluating each quantity. Multiplying already rounded values by their weights can give a slightly different last digit.

The learned scale makes it possible to suppress one feature without suppressing the whole row. Setting the last weight to zero removes the last output, while the original four in that position still contributes sixteen to the squared total. Including the weight in the original squares would change the scale seen by every other feature.

There is no additive shift in this exercise. A zero input therefore stays zero for any finite column weight, including a large one. This is a useful prediction when looking at sparse rows with only a few active features.

## Why the mean level remains visible

Layer normalization measures departures from a row's mean. RMS normalization measures distances from zero. The distinction matters whenever a row carries a strong common level across its features.

Consider the rows $(-2,2)$ and $(8,12)$. Adding ten to both features moves the first row to the second. Both rows have departures of negative two and positive two from their respective means.

Their mean squares differ substantially. The first gives four, while the second gives $(64+144)/2=104$. With a small stability constant and unit weights, the first row becomes approximately $(-1,1)$ and the second becomes approximately $(0.7845,1.1767)$. The second row keeps both signs positive.

There is a direct mathematical link between these two ways to measure size. Let $\mu_i$ be the row mean and $\sigma_i^2$ its population variance, the average squared distance from that mean. The mean square satisfies

$$
q_i = \sigma_i^2+\mu_i^2.
$$

To see why, write each feature as the mean plus its departure from the mean. Squaring gives a squared departure, a squared mean and a cross term proportional to the departure. Averaging removes the cross term because the departures sum to zero.

For $(8,12)$ the variance is four and the squared mean is one hundred. Together they account for the full mean square of 104. A constant row is the extreme case, with all of its mean square coming from the common level.

## The stability constant sets a scale near zero

An all-zero row has a mean square of zero. The denominator then equals $\sqrt{\epsilon}$, which makes every intermediate value zero. A row of identical positive readings behaves quite differently because its mean square includes the squared common reading.

For a concrete comparison, choose $\epsilon=0.0001$ and unit weights. A row filled with the same value $a$ has an intermediate value of $a/\sqrt{a^2+0.0001}$ at every position.

| Common reading | Mean square | Intermediate value |
| --- | --- | --- |
| $0$ | $0$ | $0$ |
| $0.001$ | $0.000001$ | $0.0995$ |
| $0.01$ | $0.0001$ | $0.7071$ |
| $1$ | $1$ | $0.99995$ |

The transition happens around a reading of $0.01$, the square root of our chosen constant. Well below that scale, the denominator changes little as the features grow. Far above it, the denominator grows almost proportionally with the readings.

This explains why scaling up a row by a positive factor often leaves the normalized pattern nearly unchanged. The numerator and most of the denominator grow together. For a tiny row the constant remains significant, so the same change can produce a noticeably larger output.

## Comparing RMS with vector length

The Euclidean length of a row is the square root of its sum of squares. Its ordinary RMS divides that length by $\sqrt{N}$. The distinction is easy to see in the four-feature example, where the length was six and the RMS was three.

A useful thought experiment is to repeat a complete row twice across the feature dimension. The sum of squares doubles and the number of features doubles. The mean square stays exactly the same, including the contribution per feature of any zeros.

The ordinary length grows by a factor of $\sqrt{2}$, while the stabilized RMS denominator stays unchanged for a fixed constant. Repeating the weights as well would therefore give two identical copies of the original weighted output.

Another check comes from squaring the intermediate normalized values and averaging them. Their common denominator contributes a factor of $q_i+\epsilon$ to every squared term, so their mean square equals $q_i/(q_i+\epsilon)$. It approaches one for energetic rows and falls toward zero for tiny rows.

Once different learned weights are applied, the squared values receive different multipliers. A final output with RMS greater than one can be entirely consistent with a learned scale that amplifies several columns.

## How a block sees a wide row

The supplied CUDA launch uses a block of 256 threads for each row. The features of a row occupy consecutive positions in row-major storage. Different rows have separate regions in the input and output matrices, while their scale vector is shared.

Consider a row of width 513. It contains two complete groups of 256 features and one extra feature. Give only the final feature a value of nine and leave every earlier position at zero.

The squared total is eighty-one and the mean square is $81/513$. Missing the last feature would make the row appear entirely empty. Counting a full third group in the divisor would also distort the denominator, even if the extra positions contributed zeros.

For a narrow row of width seventeen, the same block has many more threads than features. A contribution of zero is harmless to a sum of squares, but a fictitious feature would change the count used in the average. The physical block size stays fixed while the feature count follows the data.

The block's work contains two different kinds of dependence.

- Each squared contribution is independent once its original reading is known. Combining the contributions into a total is a reduction shared by the row.
- Each final output needs its own original reading, its column weight and the completed row scale. A partially combined total describes only part of the row.
- Other rows can progress independently because their squared totals involve different readings. The shared weights are read without being changed.

A block can exchange intermediate values through shared memory, storage visible to threads of that block. Communication requires agreement about when a shared value is ready. A thread that reads the scale too early might normalize its own feature against a smaller set of readings than its neighbors use.

## A distant feature changes a local output

Take a row with four ones and unit weights. Its mean square is one. Change only the final feature to five and the new squared total becomes twenty-eight, giving a mean square of seven.

The first feature still holds one, yet its normalized value drops from nearly one to about $0.378$ for a small stability constant. The final feature rises to about $1.890$. Their ratio remains five because they share the same denominator.

Changing only the final weight instead would leave the first output untouched. These two experiments distinguish an error in how the shared statistic is formed from an error in which learned weight a feature receives.

They also illustrate why a large reading near the end of a wide row is particularly informative. Its influence should be visible near the beginning, across all the positions that use the same scale, while the first feature of the next row remains independent.

## Squaring changes the numerical range

A reading can fit comfortably into a float32 value while its square exceeds the range of that format. For instance, a magnitude of $10^{20}$ is representable to float32 precision, but its square is around $10^{40}$. The largest finite float32 magnitude is only about $3.4 \times 10^{38}$.

A denominator that grows without bound during that intermediate calculation can make ordinary features appear to vanish. The final mathematical ratio could still be close to one for a constant row. This is why the range of the squared contributions deserves separate attention from the range of the inputs and outputs.

## Common mistakes to avoid

- **Subtracting the row average.** A constant positive row retains a positive intermediate value under RMS normalization.
- **Squaring the average reading.** Opposite readings cancel in an average even when both should contribute substantial squared magnitude.
- **Excluding zero features from the count.** Every real column contributes to the width used in the mean square.
- **Using the full vector length.** The ordinary RMS differs from the Euclidean length by a factor of $\sqrt{N}$.
- **Weighting the original squares.** The supplied column scales adjust the normalized values after the shared statistic is determined.