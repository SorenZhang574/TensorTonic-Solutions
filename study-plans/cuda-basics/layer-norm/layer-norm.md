# Layer Normalization

A model can represent each token with a row of feature values. Two tokens might have similar patterns of high and low features even when one row sits far above the other. Layer normalization measures each feature relative to its own row, then lets the model adjust the scale and offset of each feature individually.

## The row sets the reference

Consider two tokens whose features are $(2,5,8)$ and $(102,105,108)$. Looking only at the first feature, the second token appears much larger. Looking across each row, that first feature is three units below the middle in both cases.

A row gives us two useful pieces of context. Its **mean** tells us where the values are centered. Its **standard deviation** tells us how large a typical departure from that center is, using squared distances to measure the spread.

Moving every feature up by one hundred changes the mean by one hundred and leaves all distances from the mean intact. Stretching the distances by a factor of two doubles the standard deviation. Measuring departures in units of that spread makes patterns comparable even when their original units have different scales.

The matrix called input has $M$ rows and $N$ columns. In the token example, $M$ counts tokens and $N$ counts features per token. Only the $N$ values belonging to a particular token influence its center and spread. Adding more tokens to the matrix leaves the statistics of the existing rows alone.

## Centering makes the signs meaningful

Write $x_{ij}$ for the entry of the input matrix at row $i$ and feature column $j$. Both coordinates start at zero. The row mean $\mu_i$ gives every feature the same weight.

$$
\mu_i = \frac{1}{N}\sum_{j=0}^{N-1} x_{ij}
$$

For $(2,5,8)$, the total is fifteen and the mean is five. Subtracting five gives $(-3,0,3)$. The first feature started positive, yet its centered value is negative because it sits below the average for this token.

One way to check the centering is to add up the departures. The original total equals $N$ copies of the mean. Subtracting a copy from every entry removes the entire total, so the centered values sum to zero in exact arithmetic.

That observation also explains why the average departure would be a poor measure of spread. A row containing three identical values and a row containing widely separated values would both receive a spread of zero. Squaring each departure before averaging keeps positive and negative distances from canceling.

## The population includes every feature

The population variance $\sigma_i^2$ measures the average squared departure across all columns of row $i$.

$$
\sigma_i^2 = \frac{1}{N}\sum_{j=0}^{N-1}(x_{ij}-\mu_i)^2
$$

Here the entire feature row is the population whose spread we want. A divisor of $N-1$ appears in statistics when estimating a population variance from a sample. That correction would change the scale of every feature in this exercise and would leave a row of width one undefined.

| Reading | Departure from five | Squared departure |
| --- | --- | --- |
| $2$ | $-3$ | $9$ |
| $5$ | $0$ | $0$ |
| $8$ | $3$ | $9$ |

The squared departures total eighteen. Dividing by three gives a variance of six, and the square root of six is about $2.4495$. Taking the square root matters because variance carries squared units. A measurement expressed in volts would have variance in squared volts and standard deviation in volts.

Dividing each departure by a quantity in the same units gives a dimensionless score. In our example, the low and high features are each roughly $1.225$ standard deviations from the center. A score larger than one in magnitude is entirely reasonable.

## Why a small constant appears under the root

A row such as $(7,7,7)$ has a well-defined center and zero variance. Every departure is zero, which would leave an undefined division of zero by zero. The supplied positive constant $\varepsilon$ adds a small amount to the variance before taking its square root.

Call the resulting denominator $d_i$ and the intermediate normalized value $z_{ij}$. The denominator belongs to a row and the normalized value belongs to one position in the matrix.

$$
d_i = \sqrt{\sigma_i^2+\varepsilon}
$$

$$
z_{ij} = \frac{x_{ij}-\mu_i}{d_i}
$$

For the row with variance six and $\varepsilon=0.0001$, the denominator is about $2.44951$. The normalized row is approximately $(-1.22473,0,1.22473)$. Both nonzero values are slightly smaller in magnitude than they would be without the added constant.

The effect becomes easier to see when the variance itself is small. Take the two features $(-0.01,0.01)$. Their mean is zero and their variance is $0.0001$, equal to our chosen constant. The denominator becomes the square root of $0.0002$, giving normalized values near $-0.7071$ and $0.7071$.

Moving the constant outside the square root would give a denominator of $0.0101$ and magnitudes near $0.9901$. Both versions avoid division by zero, yet they treat a nearly constant row quite differently.

## What remains true after normalization

All centered entries in one row share the same positive denominator. Their sum therefore remains zero and their ordering stays intact. Their variance changes in a predictable way because dividing each value by $d_i$ divides every squared departure by $d_i^2$.

Let $v_i$ denote the variance of the normalized row before any learned adjustment. The previous observation gives

$$
v_i = \frac{\sigma_i^2}{\sigma_i^2+\varepsilon}.
$$

The ratio is close to one whenever the original variance is much greater than the added constant. It equals one half in the two-feature example and zero for a constant row. Expecting exactly unit variance in every case would obscure these differences.

A common positive rescaling of the original features multiplies their variance by the square of the scale factor. The supplied constant stays fixed. This is why doubling a row with very little spread can change the normalized magnitudes appreciably, while doubling a row with a broad spread may barely change them.

## Learned adjustments follow the columns

A model may benefit from a wider range in one feature and a positive baseline in another. The vectors $\gamma$ and $\beta$ each contain $N$ values. The first supplies one scale per column and the second supplies one shift per column. These parameters are given to the operation and can come from training.

For the final output entry $y_{ij}$, the affine adjustment is

$$
y_{ij} = \gamma[j] z_{ij} + \beta[j].
$$

The word **affine** means that a multiplication is followed by an addition. The distinction matters when the multiplier is zero. A zero multiplier removes the normalized value and still leaves the shift in place.

Use $\gamma=(2,0,-1)$ and $\beta=(1,4,0.5)$ with the first token above. The table keeps a few extra digits to show where the signs come from.

| Feature | After scaling | After shifting |
| --- | --- | --- |
| First | $-2.44947$ | $-1.44947$ |
| Second | $0$ | $4$ |
| Third | $-1.22473$ | $-0.72473$ |

The second token had the same centered values, so it gets the same output under these parameters. A constant third token would produce $(1,4,0.5)$ because its normalized values are all zero.

The final output can have a nonzero mean, a large variance or a different ordering from the original row. The learned parameters act differently on each column. Checks based on centering and variance apply most directly to the intermediate normalized values.

## Two directions of dependence

Pick a single output near the bottom right corner of a large matrix. Its normalized component depends on the entire bottom row. Its learned adjustment depends on the final entries of two vectors that are shared across all rows.

The distinction becomes concrete when changing one input at a time.

- Increasing the first reading in a row changes its mean and usually its variance. Even the last normalized feature can change while its own reading stays fixed.
- Increasing the first shift by two adds two to the first output of every row. The other columns keep their previous values.
- Setting the final scale to zero makes the last output of every row equal to its final shift. The last input still contributes to the statistics of its row.

That last case is easy to overlook. A feature with a zero scale still helps determine the context in which all the other features are measured. Excluding it from the mean would change their values.

## Sharing a row across CUDA threads

The supplied grid assigns one block of 256 threads to each row. In row-major storage, all the features of that row lie next to each other. Moving to the next row advances by $N$ elements, while the two parameter vectors start at the same feature zero for every row.

A single thread may see only a small part of a row. Combining contributions from several threads into one quantity is called a **reduction**. The mean and variance are shared quantities, so a thread responsible for one output needs information originating at other columns.

Consider a row of width 300. The block has fewer threads than features. If every thread accounted for just one feature, forty-four readings would be missing from the statistics. A large reading in one of those positions could shift every output in that row.

For a row of width three, most of the block has no corresponding reading. Treating the extra positions as actual zero-valued features would dilute the average. The sum of $(2,5,8)$ is fifteen regardless of how many threads help, and the divisor remains three.

Sharing intermediate results introduces a timing requirement. A thread that reads a partial sum before its contributors finish can see a different mean from another thread in the same block. A block barrier is a point where participating threads wait for one another and make their earlier writes visible to the group.

An unused feature position and an unused participant in a collective operation are different concepts. A thread with no real feature can still be part of the agreed communication pattern. Keeping that distinction in mind is especially useful for narrow rows and partially filled groups.

## Small differences on top of a large baseline

The second token illustrated how a large common offset can disappear under centering. Floating-point arithmetic introduces a complication when measuring a small spread around a much larger baseline.

Take a two-feature row $(9999,10001)$. Its mean is ten thousand and its departures are negative one and positive one. The population variance is exactly one.

An algebraic identity also expresses variance as the average of the squared readings minus the square of the mean. For these readings the two quantities are $100000001$ and $100000000$. Their difference contains all the information about the spread.

Around one hundred million, consecutive representable float32 numbers are eight units apart. Rounding the larger quantity to float32 can erase the difference of one entirely. Subtraction then gives zero even though the input features are distinct.

This loss of significant digits is called **cancellation**. Measuring the small departures directly keeps the important numbers near one in this example. The positive constant under the root protects a genuinely constant row, but it cannot recover a variance that was lost earlier.

A useful comparison is to move the same row down by ten thousand and keep the parameters fixed. Both versions should describe the same pattern. A large change in the output points toward the precision of the row statistics.

Centering also relies on the precision of the mean. The two float32 numbers 16,777,216 and 16,777,218 have an exact midpoint of 16,777,217. That midpoint lies between representable float32 values. Rounding it to the lower endpoint changes the departures from −1 and 1 to 0 and 2. A wider intermediate can preserve the center even when the final outputs use float32.

## Separating scale errors from centering errors

For a row with equally spaced features, the middle feature should land at its own shift whenever it sits exactly at the mean. Changing the denominator cannot move that centered zero. If the middle output moves while the scale and shift stay fixed, inspect the center first.

The outer features carry different information. With equal scales and zero shifts, their distances from zero should match. When those distances match each other but both are too small, a larger denominator could explain the observation. The middle and outer features together provide more information than a single output comparison.

## A row with a single feature

When $N=1$, each reading is its own mean. Its departure and variance both vanish, and the positive denominator makes its normalized value zero. Every row therefore produces the one supplied shift, even when the original readings differ dramatically.

This case brings several ideas together. The rows remain independent, the population divisor stays valid, and the adjustment still applies after normalization. It also shows why checking only ordinary rows with unit scales and zero shifts misses part of the operation.

## Common mistakes to avoid

- **Sharing a mean across tokens.** Each row supplies its own reference level.
- **Counting threads as features.** The population size follows the row width.
- **Adding the stability constant after the root.** A row with variance comparable to the constant exposes the change in scale.
- **Applying the shift before the scale.** A zero scale should leave the supplied shift visible in the final output.
- **Expecting every output row to have unit variance.** The positive constant changes the intermediate variance and the learned parameters can change it again.
- **Losing small departures during subtraction.** Nearly equal squared quantities can round to the same float.