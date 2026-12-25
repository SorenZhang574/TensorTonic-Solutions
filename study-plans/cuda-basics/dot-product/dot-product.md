# Dot Product

A search system can compare a query with a document by assigning each a vector of features and measuring how strongly the matching features agree. A dot product turns those agreements and disagreements into a single score. On a GPU, many threads can evaluate individual matches at once, but every contribution ultimately belongs to the same result.

## Each position has a partner

Let $A$ and $B$ be vectors of length $N$. Position $i$ has the same meaning in both vectors, with the first position numbered zero. The dot product multiplies corresponding entries and adds the resulting contributions.

$$
\mathrm{dot}(A,B)=\sum_{i=0}^{N-1} A[i]\,B[i]
$$

A feature pointing in the same direction in both vectors adds a positive amount. A feature with opposite signs subtracts from the score. A zero in either vector removes that particular contribution, regardless of the other value.

The magnitude of each entry matters too. Two modest positive features can be outweighed by one strong disagreement. Counting matching signs alone would miss that effect.

The feature pairing is part of the meaning of the operation. A query coordinate measuring one property needs its counterpart for that same property. An accidental shift in either vector changes the comparison even if every value is still read exactly once.

## A score built from five matches

Take the vectors $A=(2,-3,4,0,1)$ and $B=(5,2,-1,7,3)$. The first pair strongly agrees, the next two disagree, and the fourth pair contributes nothing. Before adding, keep a record of the individual terms.

| Position | Paired values | Contribution |
| --- | --- | --- |
| $0$ | $2$ and $5$ | $10$ |
| $1$ | $-3$ and $2$ | $-6$ |
| $2$ | $4$ and $-1$ | $-4$ |
| $3$ | $0$ and $7$ | $0$ |
| $4$ | $1$ and $3$ | $3$ |

The first three contributions cancel exactly. The fourth leaves that balance unchanged and the final pair gives the complete score of three. A small score here hides several large individual contributions.

Changing the second entry of $B$ from two to negative two changes its product from negative six to positive six. That is a rise of twelve, so the new score is fifteen. Only one pair changed, which makes it possible to predict the new result without recomputing the other four products.

The fourth entry illustrates a different effect. Replacing seven with any ordinary finite number leaves the score at three in the original example because its partner remains zero. Swapping that seven with the final three would raise the score to seven because the seven would acquire a different partner.

## Why adding each vector first loses the matches

The sum of the entries of $A$ is four and the sum of the entries of $B$ is sixteen. Multiplying those totals gives sixty-four, far from the score of three. The reason becomes clearer with just two positions.

Let the two pairs be $(a,c)$ and $(b,d)$, where $a,b$ belong to the first vector and $c,d$ to the second. The desired contributions are $ac$ and $bd$. Multiplying the separate totals expands into

$$
(a+b)(c+d)=ac+ad+bc+bd.
$$

The extra terms $ad$ and $bc$ compare different features. They appear because adding first discarded the identity of the positions. Once a matching product has been formed, its feature identity can safely disappear into a subtotal.

There is a useful distinction between moving the pairs and moving their members. Shuffling both vectors with the same permutation keeps all matching products intact. Shuffling just one vector generally changes the score. In exact arithmetic, the order of completed products matters less than the pairing that created them.

## Reading the score as alignment

For two-dimensional vectors, the dot product has a geometric interpretation. An arrow pointing right has a positive agreement with another arrow pointing right and a negative agreement with an arrow pointing left. A vertical arrow contributes nothing along the horizontal direction.

For example, the vectors $(2,1)$ and $(-1,2)$ have products of negative two and positive two. Their sum is zero. Both vectors have nonzero lengths and are perpendicular, which is why their directional contributions balance.

More generally, write $\|A\|_2$ and $\|B\|_2$ for the Euclidean lengths of two nonzero vectors, and $\theta$ for the angle between them. The geometric relationship is

$$
\mathrm{dot}(A,B)=\|A\|_2\,\|B\|_2\cos\theta.
$$

This explains a limitation of using raw dot products to measure similarity. Doubling the length of one vector doubles the score even if its direction stays fixed. When both vectors have unit length, the score equals the cosine of their angle. The inputs in this exercise can have arbitrary lengths, so scores above one or below negative one are perfectly reasonable.

Comparing a vector with itself gives a sum of squares. Every contribution is then nonnegative and the result equals the squared length. This special case helps connect a familiar geometric quantity to the same matching rule used for two unrelated vectors.

## Subtotals can cover disjoint groups

The five products above can be grouped in several ways. Place the first two together, the next two together and the last one alone. Their subtotals are four, negative four and three.

| Positions represented | Contributions | Subtotal |
| --- | --- | --- |
| $0,1$ | $10,-6$ | $4$ |
| $2,3$ | $-4,0$ | $-4$ |
| $4$ | $3$ | $3$ |

Adding the three subtotals gives the original score. Each group has already handled its own pairings, so no later calculation needs the original members of those pairs. A subtotal represents all the contributions from its group.

Combining many contributions into a smaller collection of summaries is a **reduction**. For a dot product, the summaries combine by addition. This creates a simple way to reason about a parallel calculation.

- Every original position must belong to a group that contributes to the final score.
- Groups combined by addition must account for each original product exactly once.
- A group with no valid pair contributes zero, the value that leaves a sum unchanged.

A duplicated pair can be just as damaging as a missing one. Counting the second position twice in the example lowers the result by six. Omitting it raises the result by six. Both mistakes can hide when a duplicated or missing product happens to be zero.

## Where a block stops and the grid continues

The supplied CUDA launch uses groups of 256 threads and enough blocks to cover the vector length. On a vector of 259 entries, there is room for one full group and three additional pairs. The second block still contains 256 thread positions.

A thread position beyond the end has no valid partner in either buffer. Its mathematical contribution to a sum is zero. Reading outside the vector in the hope of finding a zero would access storage that belongs to neither input.

Consider a sparse example with only three nonzero products. Position zero contributes eight, position 255 contributes negative three and position 258 contributes eleven. Every other pair has a zero member.

The first block's region contributes five. The second region contributes eleven, giving a final answer of sixteen. Looking only at the first region misses most of the score, even though it contains almost all the positions.

Both blocks can evaluate their own matches independently. A block can also coordinate its threads when sharing partial totals. A barrier within a block lets participating threads wait for one another, but it says nothing about whether the other block has finished its products.

This difference in scope matters because there is room for only one float in the result buffer. The final score must reflect the work of every block regardless of which block happens to finish first.

## How a contribution can disappear

The supplied result starts at zero. Consider two independent groups with contributions of five and eleven. A group trying to update a running total needs to observe the existing value and include its own contribution in the new value.

If both groups read zero before either has written, each computes a different proposed replacement. One proposes five and the other proposes eleven. Whichever replacement lands last becomes the visible result, losing the other contribution entirely.

| Event | First group | Second group |
| --- | --- | --- |
| Observe current total | $0$ | $0$ |
| Calculate replacement | $5$ | $11$ |
| Write in that order | $5$ | $11$ |

This is a **lost update**, a race in which separate calculations overwrite one another. Waiting for both groups to finish afterward leaves eleven in storage. Completion alone cannot repair information that has already been overwritten.

An atomic update is an operation that makes a shared change indivisible with respect to competing updates to that location. For addition, each successful change includes the preceding total. The two groups can then contribute in either order, with the second update seeing the effect of the first.

The number of competing updates influences cost. Many groups trying to change a single location must take turns at that location. A subtotal can represent many products in one change, although forming that subtotal involves coordination of its own.

## The cost of keeping intermediate products

A dot product reads two float32 values per position. Each takes four bytes, so a million positions account for eight million bytes of logical input reads. The final score occupies only four bytes.

Keeping a separate full vector of products would require a place for another million floats. Writing that vector and reading it again would introduce another eight million bytes of logical traffic. The mathematics requires each product to enter the sum, while its lifetime as an individually stored number can be very short.

Consecutive positions in each vector are adjacent in memory. When neighboring threads request neighboring positions, the GPU can combine nearby requests into memory transactions. This favors keeping the two input sequences aligned by feature index even when the later combination of subtotals follows a different grouping.

The final result presents almost the opposite access pattern. Many contributions converge on one location. Efficiently reading the inputs and correctly coordinating the final score are separate concerns, and a design that handles one well can still struggle with the other.

## Rounding and cancellation are different from lost work

The mathematical sum of the products is independent of grouping. A float32 value has limited precision, so intermediate rounding can make several correct groupings differ slightly. This is especially visible when a small contribution is combined with much larger opposing products.

Take $A=(10000,1,10000)$ and $B=(10000,1,-10000)$. The products are one hundred million, one and negative one hundred million. Their exact sum is one.

At that magnitude the spacing between adjacent float32 values is eight. Adding one to one hundred million and rounding to float32 can leave the large value unchanged. Canceling the two large terms afterward then leaves zero. Combining the large terms first allows the one to survive.

The earlier block example used small integer contributions of five and eleven. Both possible orders of those additions are exactly representable in float32. An answer of eleven there would require an explanation beyond ordinary rounding.

Choosing numbers whose products and sums are exactly representable helps isolate coverage and communication problems. More challenging magnitudes can then reveal how much precision is retained when contributors meet in a different order.

## Predicting a result from one selected feature

A vector with one entry equal to one and every other entry zero acts as a selector. Its dot product with another vector equals the other vector's reading at that position. This is a direct consequence of the matching rule and provides a useful way to inspect the boundaries of a long input.

Place the selector first at position 255 and then at position 256 of a sufficiently long vector. The two answers should be the neighboring readings, even though the positions lie in different blocks under the supplied launch. Moving the selector to the final valid position makes the last partial group responsible for the entire score.

For a vector of length one, the same reasoning leaves a single product. The result still occupies one float, just as it does for ten million pairs. What grows with the input is the number of contributions whose effects must survive.

## Common mistakes to avoid

- **Pairing different features.** A shift in one input changes the products even when both vectors are fully covered.
- **Adding before pairing.** Multiplying two independent totals introduces comparisons between unrelated positions.
- **Dropping the final partial group.** A single remaining feature can determine the entire score.
- **Overwriting another group's contribution.** Concurrent changes to one location can lose work when both groups observe the same old total.
- **Treating a negative term as an error.** Features with opposing signs deliberately reduce the score.