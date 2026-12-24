# Matrix-Vector Multiplication

**Matrix-vector multiplication** applies several sets of weights to the same input vector. Each row of the matrix holds one set of weights and produces one score. A sensor that reports three measurements can feed several detectors this way. Each detector gets its own row, while every row uses the same three measurements.

## A row describes one weighted sum

Let $x$ be a vector of $N$ measurements. A detector assigns a coefficient to each measurement, multiplies each reading by its coefficient, and adds the contributions. This weighted sum is called a **dot product**.

For example, a detector comparing two nearby temperatures might assign weights of one and negative one. Two identical temperatures then give a score of zero. A third measurement with a weight of zero has no influence on this particular score, although it may matter to another detector.

Collect $M$ sets of weights in a matrix $A$ with $M$ rows and $N$ columns. Each column has a consistent meaning across rows. If column zero describes the first temperature, all weights in that column apply to the first temperature.

The output vector $y$ has one entry for each detector. For a row numbered $i$, the column number $j$ identifies both a weight and the measurement that it multiplies. Counting from zero gives

$$
y[i] = \sum_{j=0}^{N-1} A[i,j] \, x[j].
$$

Reading the equation from the outside in helps with the two indices. The row number stays fixed while computing one answer. The column number ranges over all the contributions to that answer. Once those contributions have been added, the output has no separate column coordinate left.

## A contrast and a weighted average

Take three readings $x=(8,5,2)$. The first detector compares the first two readings. The second detector smooths the readings by putting half of its weight on the middle measurement and splitting the remaining half equally across its neighbors.

$$
A = \begin{bmatrix}
1 & -1 & 0 \\
0.25 & 0.5 & 0.25
\end{bmatrix}
$$

Each reading has two uses. Writing the contributions by column makes it easy to check which measurement each coefficient belongs to.

| Reading | First detector | Second detector |
| --- | --- | --- |
| $8$ | $1 \cdot 8 = 8$ | $0.25 \cdot 8 = 2$ |
| $5$ | $-1 \cdot 5 = -5$ | $0.5 \cdot 5 = 2.5$ |
| $2$ | $0 \cdot 2 = 0$ | $0.25 \cdot 2 = 0.5$ |

The first column of contributions totals three. The second totals five. We have turned three readings into two scores, so the output is $y=(3,5)$.

The second score happens to equal the middle reading. The two outer readings lie equally far from five in opposite directions and have equal weights, so their effects balance. Changing either outer reading would generally break that equality.

Now increase the middle reading from five to seven. The first detector subtracts that reading, so its score falls by two. The second detector gives it half weight, so its score rises by one. The new scores are $(1,6)$, and we could predict both changes using only one column of the weight matrix.

## Why the dimensions have different jobs

The matrix shape determines how many input values a detector expects and how many detectors are present. In the example, a third row would add a new detector for the same three readings. A fourth column would require a fourth measurement for every detector.

| Change to $A$ | Effect on $x$ | Effect on $y$ |
| --- | --- | --- |
| Add one row | Same length | One extra score |
| Add one column | One extra reading | Same length |
| Exchange two rows | Same readings | Exchange two scores |

The distinction is useful when examining unusual shapes. A matrix with one row and many columns gives a single dot product. A matrix with one column and many rows scales the same scalar by many different coefficients. Both are valid instances of the operation.

A square matrix can make a mistaken interpretation look plausible because the input and output lengths match even after exchanging the axes. A rectangular matrix immediately exposes which dimension survives. Three measurements paired with two detectors leave room for exactly two output entries.

Transposing the matrix would turn the detectors into columns. The original example would then have three rows of two coefficients, requiring two input values and producing three outputs. That would describe a different mapping between quantities.

## The same product viewed by columns

There is another way to understand the effect of a measurement. Read down a column of $A$ to see how one reading influences every output. Multiplying that whole column by its reading gives a vector of contributions, one for each detector.

For the original input, the first reading contributes $(8,2)$. The second contributes $(-5,2.5)$ and the third contributes $(0,0.5)$. Adding these short vectors coordinate by coordinate gives the same $(3,5)$ as the row calculation.

This view explains a useful property of matrix-vector multiplication called **linearity**. Holding the weights fixed, doubling every measurement doubles every contribution. Adding two input vectors before applying the matrix gives the same mathematical result as applying it to each vector and adding the two outputs.

A particularly simple input has one measurement equal to one and all others equal to zero. It selects one column exactly because all other contributions vanish. With $x=(0,1,0)$, the detector matrix above produces $(-1,0.5)$.

That small experiment checks the relationship between the two axes without requiring much arithmetic. Moving the one to the last position should expose the final column $(0,0.25)$. A shifted or repeated weight often becomes obvious when the expected column is easy to recognize.

## Connecting the rows to a device buffer

The matrix is stored in row-major order, so the first detector's three weights appear consecutively, followed immediately by the three weights for the second detector. The physical sequence is $1,-1,0,0.25,0.5,0.25$.

Passing a full row advances by $N$ entries. Reaching row $i$ therefore skips $iN$ entries, and column $j$ lies another $j$ entries along that row. The vector $x$ already contains exactly one copy of the readings in column order.

| Row | Weight offsets | Reading offsets |
| --- | --- | --- |
| First | $0,1,2$ | $0,1,2$ |
| Second | $3,4,5$ | $0,1,2$ |

Follow the second detector's middle contribution. Its weight is at offset four in the matrix, while its measurement is at offset one in the vector. Both refer to the same feature because the matrix offset includes the preceding row.

The output has a third layout. Its entries are consecutive scores, so the second detector's total belongs at offset one. Using a matrix row start as an output offset would jump beyond the two available positions in this example.

These three roles can be kept separate by naming the units of each distance. A row of weights spans three coefficients, a complete input spans three readings, and a completed detector occupies one score.

## The launch distributes output rows

The supplied CUDA launch has one dimension and groups threads into blocks of 256. The grid size follows $M$, the number of scores. This gives each valid thread position a complete row to account for, regardless of how many columns that row contains.

Consider $M=258$ and $N=7$. The first block covers 256 scores and the second has two further scores to cover. Each valid score depends on seven products. The extra positions in the second block correspond to no detector, even though all seven input readings are present.

Now keep the row count fixed and increase the width to 700. The launch still covers 258 scores. Each score now draws on a hundred times as many measurements, which changes the amount of work inside a row without changing the number of independent rows.

The difference between these two forms of parallelism matters. Separate rows share the input vector, but they only read it. They have separate totals and separate output positions. Finishing one score requires no contribution from another detector's score.

Within a row, adding the products is a reduction, meaning a collection of numbers becomes one total. A reduction can happen within the work of a single thread. Communication among threads becomes relevant when several threads share responsibility for the same total.

## How the row layout looks to a warp

A warp groups thirty-two threads. With consecutive thread positions associated with consecutive rows, the members of a warp examine different detectors. At a particular column, those detectors all need the same reading from $x$ and different coefficients from $A$.

Take a matrix with a width of eight. At column two, the first four rows need matrix offsets two, ten, eighteen and twenty-six. The spacing between neighboring requests is eight elements, even though one detector sees consecutive coefficients as it moves along its own row.

This gives two perspectives on locality, the tendency to use nearby addresses.

- From one detector's perspective, advancing to the next feature moves one element ahead in both the weight row and the reading vector.
- From the warp's perspective, advancing to the next detector at a fixed feature moves a full row ahead in the weight buffer.
- From the input vector's perspective, many detectors can request precisely the same address for a feature.

The GPU can combine nearby requests into memory transactions. Widely spaced requests often need more transactions than consecutive ones. Caches can also help when later requests revisit data that has already been fetched.

A contiguous row for one thread therefore tells only part of the performance story. The matrix width, the way detectors are distributed and the reuse of the input vector all influence the traffic seen by the memory system.

## More rows and longer rows stress different resources

Two matrices can contain the same number of weights while offering very different amounts of independent work. Compare a matrix with 4096 rows and four columns to another with four rows and 4096 columns. Both contain 16384 coefficients.

The first matrix offers thousands of independent short scores. The second offers four long scores under the supplied mapping. Most positions in its single block have no row to process, while the few active positions have long sequences of contributions.

There is a tradeoff in assigning several workers to a long row. The workers could examine different columns concurrently, but their partial totals would need to meet before the score was complete. Keeping a whole row together eliminates that exchange at the cost of less parallel work for a very tall input vector paired with very few rows.

This tradeoff helps explain why the shape of a matrix can matter as much as its total element count. It also distinguishes a mathematical property from a launch choice. The product always contains one sum per row, while the hardware can distribute responsibility for those sums in several ways.

## Cancellation inside a score

Positive and negative contributions can represent deliberate subtraction. The first detector compares temperatures, so it should report zero when the first two temperatures agree. A zero score can therefore be meaningful even when the products themselves are large.

Floating-point arithmetic has limited precision. Consider three contributions of $100000000$, $1$ and $-100000000$. Their exact total is one. Near one hundred million, adding one can leave a float32 value unchanged because the gap to the next representable number exceeds one.

Combining the two large opposite contributions first leaves zero and then adding one gives one. Combining the first two contributions first can lose the small term and leave a final zero. The mathematical equation permits both groupings, while their rounded intermediate values differ.

For a hand check of indexing, use small integers or simple fractions such as halves and quarters. Those choices make it easier to separate a missing coefficient from a rounding effect. Longer rows with large opposing terms then illustrate why numerical precision deserves separate attention.

## Reading an unexpected detector response

Return to the two detectors and change only the third reading from two to six. The first detector ignores that reading, so its score must stay at three. The second detector gives the change a quarter weight, so its score rises from five to six.

If both scores rise by one, the first detector appears to have inherited the second detector's final coefficient. If neither changes, the final column may have been missed. If the result contains three scores, the number of measurements has likely been used as the number of detectors.

Changing one feature at a time gives a precise prediction for every row. This approach remains useful when the full weighted sums would be tedious to recompute by hand.

## Common mistakes to avoid

- **Exchanging the dimensions.** Each row produces one score and each column contributes one weighted reading to that score.
- **Advancing the input with the row.** Every detector reads the same vector from its first feature onward.
- **Carrying a total between detectors.** A previous row's contributions have no place in the current score.
- **Treating spare thread positions as rows.** A partially occupied final block can extend well past the available weights.
- **Assuming consecutive warp requests.** Adjacent detectors at one feature access coefficients separated by a complete row width.