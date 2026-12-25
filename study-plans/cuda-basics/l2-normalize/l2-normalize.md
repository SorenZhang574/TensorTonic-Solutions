# L2 Normalization

A direction in space can be represented by many arrows of different lengths. L2 normalization replaces a nonzero arrow with a unit arrow pointing in the same direction. This lets a model compare directions without giving an advantage to a feature vector simply because its coordinates are larger.

## Distance from the origin

Start with a displacement of five units to the left and twelve units upward. The two components form the perpendicular sides of a right triangle. Its diagonal has length thirteen because the squared lengths of the sides add to $25+144=169$.

The displacement is $(-5,12)$. A move to the right instead of the left would have the same length, even though the direction would change. Squaring each coordinate captures this symmetry and preserves the contribution of both axes.

The same idea extends to more dimensions. Let $x_i$ denote the coordinate at position $i$ of the input vector of length $N$, starting at zero. The Euclidean length, also called the **L2 norm**, is

$$
\|x\|_2=\sqrt{\sum_{j=0}^{N-1}x_j^2}.
$$

The subscript two refers to the power applied to each magnitude. Adding squared coordinates gives a squared length. Taking the square root returns a distance in the original units, just as the diagonal of a triangle is measured in the same units as its sides.

A vector with many coordinates can be hard to draw. Each additional coordinate acts like a new perpendicular direction, so its squared magnitude adds to the squared length accumulated from the earlier coordinates. The arithmetic works even when the drawing would require thousands of dimensions.

## Shrinking an arrow without turning it

Write $y_i$ for the output coordinate corresponding to $x_i$. Dividing every coordinate by the same positive length changes the scale of the arrow while preserving its direction.

$$
y_i=\frac{x_i}{\|x\|_2}
$$

For the displacement $(-5,12)$, the new coordinates are $(-5/13,12/13)$. The arrow still points left and upward. The upward movement per unit of leftward movement remains twelve fifths.

| Coordinate | Original value | Normalized value |
| --- | --- | --- |
| Horizontal | $-5$ | $-0.384615$ |
| Vertical | $12$ | $0.923077$ |

Using exact fractions, the squared coordinates become $25/169$ and $144/169$. They add to one, which gives the new arrow a length of one. Rounding the displayed coordinates before checking their length can introduce a small discrepancy.

This example gives two independent checks on a normalized vector. Its length must be one, and its direction must match the input. Reversing both signs would preserve the length while pointing the arrow in the opposite direction.

The input is guaranteed to have nonzero length. A vector of all zeros would have no direction and no positive denominator. A vector with some zero coordinates poses no problem because the remaining coordinates supply a positive squared total.

## Why the unit length survives in any dimension

Each output coordinate contains the same denominator. Squaring that coordinate places the squared length in the denominator, and the squared length is precisely the sum of the original squares.

$$
\sum_{i=0}^{N-1} y_i^2
= \frac{\sum_{i=0}^{N-1} x_i^2}{\|x\|_2^2}
= 1
$$

This equality gives a way to interpret the individual squares. Each normalized square measures the fraction of the original squared length associated with one coordinate. The fractions can be uneven while their total stays fixed.

Take a three-dimensional vector $(2,-6,3)$. Its squared coordinates are four, thirty-six and nine. The squared length is forty-nine, so the length is seven and the normalized coordinates are $(2/7,-6/7,3/7)$.

| Coordinate | Squared contribution | Fraction of squared length |
| --- | --- | --- |
| First | $4$ | $4/49$ |
| Second | $36$ | $36/49$ |
| Third | $9$ | $9/49$ |

The middle coordinate accounts for almost three quarters of the squared length. Its magnitude is twice that of the final coordinate, so its squared contribution is four times as large. Taking the absolute values alone would assign a different balance between these two coordinates.

A coordinate of magnitude one in the normalized vector would use up the entire squared length. Every other coordinate would then have to be zero. This explains why the output values lie between negative one and positive one even though their signed sum can exceed one in magnitude.

## Different meanings of a unit vector

Some operations describe size by summing absolute values. Others average squared values before taking a root. Comparing them on one example makes the role of the denominator clearer.

Use the vector $(2,2,2,2)$. Its absolute values sum to eight, its squares sum to sixteen, and its mean square is four. The three resulting scales describe different properties of the same data.

| Scale | Denominator | Each resulting coordinate |
| --- | --- | --- |
| L1 norm | $8$ | $0.25$ |
| L2 norm | $4$ | $0.5$ |
| Ordinary RMS | $2$ | $1$ |

For the L2 result, four coordinates of one half give four squares of one quarter. Those squares add to one. Averaging the original squares instead would give a result whose typical coordinate has magnitude one and whose full length is two.

The difference becomes larger as the vector grows. With $N$ identical positive coordinates, the L2-normalized value at each position is $1/\sqrt{N}$. Repeating the vector twice doubles its squared length and reduces each normalized magnitude by a factor of $\sqrt{2}$.

Appending zeros has a different effect. The sum of squares stays exactly the same, so all existing normalized coordinates keep their values. This is a useful way to distinguish a length calculation from one that depends on the average per coordinate.

## Comparing directions with a dot product

For two vectors, the dot product adds the products of matching coordinates. A large dot product can come from similar directions, large lengths or both. Unit vectors remove the length dependence and leave a comparison of direction called cosine similarity.

Take a query pointing along the horizontal axis, represented by $(1,0)$. One candidate is $(5,12)$ and another is $(2,0)$. Their raw dot products with the query are five and two. The first candidate scores higher even though the second points exactly along the query.

After L2 normalization the candidates become $(5/13,12/13)$ and $(1,0)$. The new dot products are five thirteenths and one. The second candidate now has the highest possible agreement with the query.

Several geometric cases become easy to recognize once the vectors have unit length.

- A vector compared with itself gives one because the dot product adds its squared coordinates.
- A vector compared with its exact opposite gives negative one because every squared contribution changes sign.
- Two perpendicular vectors give zero because their matching products balance.

The present operation produces the normalized coordinates themselves. The comparison explains why retaining the sign of each coordinate matters and why a later calculation may rely on the full output vector.

## One large coordinate affects all the others

Return to $(2,-6,3)$ and increase the first coordinate to six. The squared total grows from forty-nine to eighty-one and the length grows from seven to nine. The unchanged last coordinate now produces one third in place of three sevenths.

The middle coordinate changes from negative six sevenths to negative two thirds. Its direction along its own axis remains negative, while its share of the total squared length falls. The first and middle coordinates now have equal magnitudes, so their normalized magnitudes match.

That dependence extends to positions far apart in memory. A large coordinate near the end of a long vector can change the very first output. A worker responsible for the first coordinate needs information about the rest of the input even though its final numerator is local.

A common positive rescaling of every input coordinate has a simpler effect. The squared total scales by the square of that factor, and the length scales by the factor itself. The normalized vector stays the same. A negative rescaling also reverses the direction, which changes every nonzero output sign.

## Squared lengths combine across regions

Divide a vector into two disjoint regions. Let the first have length five and the second have length twelve. Together they have squared length $25+144=169$ and full length thirteen.

Adding the local lengths directly would give seventeen. That sum treats movement in the two regions as distances traveled along one path. The regions contain distinct coordinates of the same vector, so their squared contributions combine like perpendicular sides of a triangle.

The same reasoning applies to partial results held by different CUDA threads. A summary of a group must represent a quantity that can be combined correctly with the summaries of other groups. A sum of squares retains exactly the additive information needed here.

Taking a square root changes that property. A square root of a sum generally differs from a sum of square roots. The distinction is especially visible when each region contains a single nonzero coordinate, since separately taking roots would turn those coordinates into absolute values.

## The two launches see different amounts of work

The supplied first launch has a single block of 256 threads. Its shared result describes the whole vector. The second launch uses enough blocks to cover the individual output coordinates, which can be evaluated independently once the common squared total is ready.

Take a vector of length 1025 with a five at position zero, a negative twelve at position 1024 and zeros everywhere else. Four complete regions of 256 positions precede the final coordinate. The first block still has responsibility for all 1025 values.

Ignoring the final coordinate would leave a length of five, making the first output equal to one. The correct first output is five thirteenths because the distant negative twelve supplies most of the squared length.

The first launch involves a reduction, where contributions from many positions become one quantity. Threads exchanging partial results need to agree about when those results are ready. A worker that has completed its own squares may still depend on values produced by other workers.

The later launch reads a common quantity that the earlier launch has finished producing. CUDA work ordered in the same stream provides that separation between the two calculations. The later workers can share a read of the denominator information without modifying it.

Each output still needs the original signed coordinate. Its square alone cannot reveal whether the arrow pointed in the positive or negative direction along that axis. This explains why the input remains useful after the reduction has finished.

## The square can outgrow its input format

A float32 value can represent magnitudes near $10^{20}$, but its square would be around $10^{40}$, beyond the largest finite float32 value. A vector with two such equal positive coordinates has an ordinary normalized answer near $0.7071$ at each position.

If the squares overflow to infinity before being combined, a finite coordinate divided by that infinite length can become zero. The final answer has lost the direction even though every input and every expected output lies within the float32 range.

Very small readings present the opposite problem. A coordinate near $10^{-25}$ has a square near $10^{-50}$, below the smallest positive float32 value. Rounding every such square to zero could create a zero denominator for a genuinely nonzero vector.

The supplied temporary quantity uses double precision, which has a much wider exponent range. The precision and range used when forming a square matter independently of the destination that eventually receives the total. Widening an infinite or zero intermediate value after the loss cannot recover the original square.

Even with ordinary magnitudes, rounded output coordinates may give a length slightly different from one. The important distinction is between a small representation error and a major loss such as an entire nonzero vector collapsing to zero.

## Reading the simplest directions

A vector with a single nonzero coordinate lies along a coordinate axis. Its normalized output has just one nonzero value, positive one or negative one according to the original sign. The position of that coordinate has no effect on its final magnitude.

Moving the coordinate across a block boundary should move the unit entry with it. Adding another coordinate of equal magnitude should bring both magnitudes close to $1/\sqrt{2}$. These small changes let you check coverage, sign preservation and the shared scale without needing a long calculation.

## Common mistakes to avoid

- **Dividing by the squared length.** A vector of length seven needs a denominator of seven even though its squared total is forty-nine.
- **Adding local lengths.** Distinct coordinate groups contribute additively through their squared lengths.
- **Averaging the squares.** Appending zeros must leave the original normalized coordinates unchanged.
- **Discarding the original signs.** The output direction depends on the signed readings even after their squares have been combined.
- **Overlooking the range of a square.** A finite input can overflow or underflow during an intermediate float32 multiplication.