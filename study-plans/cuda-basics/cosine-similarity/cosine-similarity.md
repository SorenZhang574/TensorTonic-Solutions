# Cosine Similarity

Two documents might mention the same topics in nearly the same proportions even when one is much longer. A vector of word counts for the longer document could then contain much larger numbers. If we care about the balance of topics, we need a comparison that can look past that difference in scale.

**Cosine similarity** compares the directions of two nonzero vectors. It gives one when their directions agree, zero when they are perpendicular and negative one when they point in exactly opposite directions. A pair of vectors with millions of coordinates still produces a single number.

The challenge on a GPU is to combine all the coordinates without losing the relationship between direction and length. Three totals carry the necessary information, and understanding what each measures helps explain why they must cover the same full vectors.

## A comparison where length is misleading

Take a reference vector $A=(3,4)$ and two candidates $B=(6,8)$ and $C=(20,0)$. The first candidate doubles every coordinate of the reference. The second has a much larger first coordinate and no second component.

The **dot product** multiplies corresponding coordinates and adds the products. For the first candidate it gives $3\cdot6+4\cdot8=50$. For the second it gives $3\cdot20+4\cdot0=60$.

A larger dot product favors the second candidate even though the first has exactly the same proportions as the reference. The size of the second candidate has influenced the comparison. To isolate direction we need to measure the lengths of the vectors as well.

The length of a two-dimensional vector follows from the Pythagorean theorem. Square each component, add the squares and take a square root. The reference length is $\sqrt{9+16}=5$. The first candidate has length ten and the second has length twenty.

| Candidate | Dot product with reference | Product of lengths |
| --- | --- | --- |
| $(6,8)$ | 50 | 50 |
| $(20,0)$ | 60 | 100 |

Dividing each dot product by its product of lengths gives one for the first candidate and 0.6 for the second. The larger raw dot product now corresponds to the weaker directional match.

## What dividing by length does

Dividing a vector by its own length gives a **unit vector**, a vector of length one pointing in the original direction. The reference becomes $(0.6,0.8)$. The doubled candidate becomes the same pair, and the other candidate becomes $(1,0)$.

Taking the dot product of the two identical unit vectors gives $0.36+0.64=1$. Taking the dot product of the reference unit vector with $(1,0)$ gives 0.6. These are exactly the scores obtained by dividing the original dot products by the products of lengths.

The equivalence follows because each coordinate of the first vector uses the same first length, and every coordinate of the second uses the same second length. The two divisors can be factored out of the sum of products.

For vectors of length $N$, let $A_i$ and $B_i$ denote the entries at position $i$. The Euclidean length, also called the L2 norm, is

$$
\lVert A\rVert_2=\sqrt{\sum_{i=0}^{N-1}A_i^2}.
$$

The same definition applies to $B$. Their cosine similarity is

$$
s=\frac{\sum_{i=0}^{N-1}A_i B_i}
{\lVert A\rVert_2\lVert B\rVert_2}.
$$

The formula allows us to compute a directional comparison without storing two extra arrays of normalized coordinates. Only the three sums need to survive the pass over the data.

## How the angle enters the calculation

In a plane, projecting a unit vector onto another unit vector gives the signed length of its component along the second direction. This projection equals the cosine of the angle between them. For a reference direction along the horizontal axis, the projection is simply the horizontal coordinate of the other unit vector.

The same geometry extends to higher dimensions. Two vectors determine at most a plane through the origin, even when they are described by thousands of features. Their dot product after normalization measures the same directional agreement within that plane.

A unit vector can project at most one unit forward or one unit backward. This explains the range from negative one to one. A value close to zero indicates little net alignment, which can arise in several ways.

Consider $A=(3,4)$ and $B=(-4,3)$. The two products are negative twelve and positive twelve. They cancel exactly, so the vectors are perpendicular even though every coordinate is nonzero. A different pair such as $(2,0)$ and $(0,7)$ also gives zero because there is no coordinate where both are nonzero.

For vectors made of nonnegative word counts, each product is nonnegative and the score cannot be negative. Signed features such as learned embedding coordinates allow negative products and a wider range of possible relationships.

## Tracking three quantities through one example

Take two vectors with four coordinates, $A=(2,-1,2,4)$ and $B=(1,2,-2,4)$. At each position, one product measures agreement while two squares measure contributions to the vectors' lengths.

| Position | Product | Squares of first and second entries |
| --- | --- | --- |
| 0 | 2 | 4 and 1 |
| 1 | $-2$ | 1 and 4 |
| 2 | $-4$ | 4 and 4 |
| 3 | 16 | 16 and 16 |

The products sum to twelve. The squares for the first vector sum to twenty-five, and the squares for the second also sum to twenty-five. Both lengths are five, so the final similarity is $12/25=0.48$.

The first two coordinates make zero net contribution to the dot product. They still add five to each squared length. Removing them would leave the dot product unchanged while reducing the squared lengths to twenty. The similarity would increase to 0.6.

This is why a coordinate with a zero product deserves attention too. When one entry is zero and the other is large, the product vanishes, but the nonzero entry can still change the denominator substantially. A comparison must account for every position in both length calculations.

## Why local similarities cannot be averaged

A GPU distributes a long vector across many threads. It is tempting to compute a similarity for each portion and then average those similarities. The trouble is that each portion would use its own lengths, giving short and long pieces an influence unrelated to the original geometry.

Take $A=(10,1)$ and $B=(10,-1)$. If each coordinate is treated as its own one-dimensional vector, the first pair points in the same direction and scores one. The second points in opposite directions and scores negative one. Their average is zero.

The complete vectors have a dot product of $100-1=99$. Each squared length is 101, so the true similarity is $99/101$, about 0.9802. The large matching coordinate dominates the overall direction, a fact that disappears when each coordinate is normalized separately.

| Portion | Product total | Squared lengths |
| --- | --- | --- |
| First coordinate | 100 | 100 and 100 |
| Second coordinate | $-1$ | 1 and 1 |
| Combined | 99 | 101 and 101 |

The three columns of numerical information can be added across portions before any square root or division. This restores the proper influence of each coordinate. It also handles portions where a vector is entirely zero, for which a local similarity would be undefined.

## What a reduction carries

A **reduction** combines contributions from many entries into a summary. Here the summary has three parts. Call them $P$ for the product sum, $U$ for the first sum of squares and $V$ for the second sum of squares.

Two disjoint groups of coordinates might produce summaries $(P_1,U_1,V_1)$ and $(P_2,U_2,V_2)$. Their union has the summary

$$
(P_1+P_2,\ U_1+U_2,\ V_1+V_2).
$$

This rule works because every coordinate contributes exactly once to each sum. A group with no coordinates contributes three zeros. The same rule can combine work held by individual threads, groups within a block or complete blocks.

A square root behaves differently. Two partial squared lengths of nine and sixteen correspond to a combined length of five. Taking the square roots before combining and adding them would give seven. The distinction between a length and a squared length therefore matters at every stage of the reduction.

Keeping the three totals together also makes it easier to check coverage. If a final portion of the vector contributes to the dot product but disappears from one length calculation, the numerator and denominator describe different sets of coordinates. The result can even fall outside the geometric range.

## Reading the inputs on the GPU

Each pair of entries supplies all three contributions. Once a thread has read two values, it has enough information to form their product and both squares. Reusing those values avoids separate trips through the input for each quantity.

At the largest permitted length of ten million, two float32 vectors contain eighty million bytes in total. Reading both once accounts for that amount of logical input traffic. A separate pass for the dot product and another pass over each vector for its squared length would double the logical input reads.

A thread may contribute many positions to its local totals. When neighboring threads read neighboring positions together, the GPU can often combine those requests efficiently. The way those positions are divided among threads can change without changing the mathematical answer, provided all corresponding pairs remain aligned.

A block can combine local summaries using storage accessible to its threads. Different blocks can finish in any order, so a completed summary inside one block describes only that block's portion. The final scalar needs the contributions from every block, including a partially filled group at the end.

The supplied result buffer holds one number. The three intermediate totals serve different purposes and must remain distinguishable until the full comparison is available. Writing a provisional similarity from each block into the same destination would leave a result determined by whichever write happened last.

## Scale changes that preserve direction

Multiplying the first vector by a positive number $c$ multiplies the dot product by $c$. Every square from that vector grows by $c^2$, so the length grows by $c$. The factor cancels between the numerator and denominator.

A negative multiplier reverses the vector's direction. Its length still grows by the magnitude of the multiplier, while the product sum changes sign. The similarity therefore changes sign as well.

- Doubling either input leaves the directional comparison unchanged.
- Negating either input reverses the sign of the score.
- Negating both inputs leaves the score unchanged because every product keeps its original sign.
- Swapping the two inputs leaves the score unchanged because both the product and the pair of lengths are symmetric.

Adding a constant to every coordinate behaves differently. The vectors $(1,0)$ and $(0,1)$ begin perpendicular. Adding ten to every entry gives $(11,10)$ and $(10,11)$, which point in nearly the same direction. A comparison that first subtracts each vector's mean would answer a different question.

## The role of floating-point precision

In exact arithmetic the score stays within its geometric limits. Float32 rounds products and intermediate sums. A long sum may combine very large and very small contributions, and a small contribution can disappear when added to a much larger running total.

The product sum is especially sensitive when positive and negative contributions nearly cancel. Combining them in different orders can leave slightly different residuals near zero. The sums of squares have no sign cancellation, although they still accumulate rounding error.

The fact that each input fits in float32 does not guarantee that its square fits. A value near $10^{20}$ has a square near $10^{40}$, beyond the finite range of float32. Very small values can have squares that round to zero. Wider intermediate arithmetic or scaling by a positive magnitude can help preserve the intended geometry across extreme ranges.

A zero vector has no direction and makes the denominator zero. Both complete inputs are guaranteed to be nonzero here. Adding a constant to every denominator would change well-defined comparisons, especially when the vectors have very small lengths. For example, two identical nonzero vectors should have similarity one even if both are scaled down substantially.

## Checking the final few coordinates

The starter launches at most 1,024 blocks of 256 threads for the partial sums. That gives 262,144 threads. With 262,145 coordinates, assigning exactly one pair to each thread leaves a pair unprocessed. At least one thread needs to account for a second pair.

A test with 262,145 coordinates places a one at the first position of each input and zeros everywhere else except the final position. Give the last entries values of three and negative three. The product sum becomes negative eight, and both squared lengths become ten. The expected similarity is negative 0.8.

If the final position is omitted entirely, the result jumps to one. If the final second entry is changed to positive three, the two vectors become identical and the result should be one. This pair of checks makes the final contribution easy to distinguish from small rounding differences.

A second check puts all nonzero entries of the first vector near the beginning and all nonzero entries of the second near the end. Both lengths are positive, yet the product sum is zero. This case reveals why a group with a zero local length still has useful information to contribute.

## Common mistakes to avoid

- **Using squared lengths in the final divisor.** Each sum of squares needs its square root to represent a vector length.
- **Averaging local similarities.** Local normalization discards the relative magnitudes that determine the direction of the complete vectors.
- **Ignoring zero products.** One coordinate can contribute to a squared length even when the corresponding product is zero.
- **Losing the sign of the dot product.** Opposing directions should give negative similarity.
- **Treating one block's totals as global.** Every portion of both vectors contributes to the single scalar result.