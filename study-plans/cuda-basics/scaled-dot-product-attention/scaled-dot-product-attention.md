# Scaled Dot-Product Attention

**Attention** lets each position in a sequence combine information from other positions. The proportions depend on the input, so a word can draw on different context each time it appears. In a sentence about a river, the word bank may benefit from information about water and nearby land. In a sentence about a loan, different words become useful.

Three vectors describe each position. A **query** represents what the position is looking for. A **key** represents what another position can match against. A **value** contains the information that position can contribute. Comparing a query with all the keys determines how much of each value to include.

This exercise begins with the three sets of vectors already available. The goal is to produce one blended value vector for each query. Following a single query through the calculation makes the roles of the matrices easier to separate.

## A query with three possible matches

Take three positions, each described by two features. Focus first on a query whose features are $(2,0)$. The three keys point in different directions, and each has its own associated value.

| Position | Key | Value |
| --- | --- | --- |
| 0 | $(1,0)$ | $(6,0)$ |
| 1 | $(0,1)$ | $(0,3)$ |
| 2 | $(-1,0)$ | $(3,9)$ |

A dot product compares the query and a key by multiplying corresponding features and adding the products. The first comparison gives $2\cdot1+0\cdot0=2$. The second gives zero, and the third gives negative two.

These numbers are raw scores. They establish an ordering among the keys, but using them directly as weights would give the last value a negative contribution and the second no contribution at all. We want a set of nonnegative proportions whose total is one.

The first key has the strongest match. Its associated value is $(6,0)$, so we can already predict that the first feature of the result will receive a substantial contribution from six. The precise amount depends on how the other scores compare with the first.

## Why the dot product gets scaled

The feature count is called $D$. Each dot product adds $D$ terms. As the feature count grows, even unrelated vectors can produce larger positive or negative scores simply because more terms contribute.

For a rough model, take independent products with mean zero and variance one. Variance measures the typical squared deviation from the mean. Adding $D$ independent terms of that kind gives variance $D$, so the typical scale measured by standard deviation grows like $\sqrt D$.

Dividing the dot product by $\sqrt D$ brings that standard deviation back to one under these assumptions. Actual learned features can have other distributions. The argument explains the choice of scale, while the required factor stays the same for every input of a given feature width.

In our example $D=2$. The three scaled scores are approximately $1.414,0,-1.414$. The best match stays the same because every score is divided by the same positive number. The distances between scores shrink, which matters when they become exponents.

For two scores separated by four, the larger exponential weight is about fifty-five times the smaller one. If the feature width is sixteen, scaling divides the gap by four. A gap of one gives a weight ratio of about 2.72. Scaling can therefore change a nearly exclusive choice into a much more balanced mixture.

## Turning one row into proportions

**Softmax** exponentiates each score and divides by the sum of the exponentials. The result is a collection of proportions for one query. A common shift of all the scores multiplies every exponential by the same factor, which cancels in the division.

Subtracting the largest scaled score makes the largest exponential equal to one and keeps every other exponential at most one. This avoids overflowing float32 when a query and key have a very large positive dot product.

For the first query, the largest scaled score is approximately 1.414. The table uses rounded values for display.

| Position | Shifted score | Exponential weight |
| --- | --- | --- |
| 0 | 0 | 1 |
| 1 | $-1.414$ | 0.2431 |
| 2 | $-2.828$ | 0.0591 |

The weights sum to approximately 1.3022. Dividing each by that sum gives proportions of about $0.768,0.187,0.045$. Their total is one up to rounding. The negative raw score still receives a small positive share.

The normalization belongs to this query alone. A different query may prefer an entirely different key or distribute its attention almost equally. Its scores need their own maximum and their own sum.

## Combining complete value vectors

Each proportion multiplies a whole value vector. The first position contributes about $0.768$ times $(6,0)$, while the second contributes about $0.187$ times $(0,3)$. The third receives only a small share but has a large second feature.

Each feature has one zero contribution. Leaving those zero terms out and using the rounded proportions, the first output feature is

$$
0.768\cdot6+0.045\cdot3=4.743.
$$

The second output feature is

$$
0.187\cdot3+0.045\cdot9=0.966.
$$

The result is near $(4.74,0.97)$ with the unrounded proportions. Its first feature lies between zero and six, and its second lies between zero and nine. Each coordinate is a weighted average of the corresponding value coordinates, so it must lie within their range apart from small rounding effects.

The third position illustrates why attention weights and contributions are different quantities. Its share is less than five percent, yet its contribution to the second feature is substantial compared with the second position's contribution. Both the proportion and the size of the value matter.

Changing the third value from $(3,9)$ to $(3,0)$ leaves the scores and proportions fixed. Only the second output feature changes for this query. Changing the third key instead could affect every proportion because the denominator depends on all of the keys.

## Extending the example to other queries

Choose a second query of $(0,2)$. Its raw scores against the same keys are $0,2,0$. The first and third keys now tie, and the second gets the largest share. After scaling and normalization, the proportions are approximately $0.164,0.673,0.164$, with rounding accounting for the slight excess over one.

A third query of $(-2,0)$ reverses the preferences of the first query. Its strongest match is the third key, whose value has a second feature of nine. The second coordinate of the resulting blend will therefore be much larger than for the first query.

| Query | Raw scores | Strongest match |
| --- | --- | --- |
| $(2,0)$ | $(2,0,-2)$ | Position 0 |
| $(0,2)$ | $(0,2,0)$ | Position 1 |
| $(-2,0)$ | $(-2,0,2)$ | Position 2 |

Every query compares with every key, including the key at its own position. There is no restriction here that an earlier query can use only earlier positions. Adding such a restriction would change which terms appear in the softmax denominator and alter the output.

## Two matrix products with different inner dimensions

Stack the query vectors into a matrix $Q$, the keys into $K$ and the values into $V$. There are $N$ positions and $D$ features, so each matrix has $N$ rows and $D$ columns.

A query row needs a dot product with each key row. Writing the key matrix transposed in the mathematical product places each original key row in the role of a column. The scaled score matrix $S$ is

$$
S=\frac{QK^\mathsf{T}}{\sqrt D}.
$$

For three positions and two features, the result has three rows and three columns. The entry in row one and column two compares query one with key two. Its two products run over the feature dimension.

Applying softmax to each row gives the attention matrix $A$ with the same square shape. The final product uses the positions as its shared dimension.

$$
Y=AV
$$

One row of $A$ has three proportions in the example. Each column of $V$ supplies three numbers for a particular feature. Their dot product produces one output coordinate, so the final shape returns to three rows and two columns.

| Quantity | Shape | Meaning of a column |
| --- | --- | --- |
| Query, key or value matrix | $N\times D$ | Feature |
| Scores or attention | $N\times N$ | Key position |
| Output | $N\times D$ | Value feature |

When $N$ and $D$ happen to match, a calculation that mixes them up can have plausible dimensions throughout. Choosing different sizes exposes which terms belong in each product and which width separates consecutive rows in memory.

## What the transpose means in storage

All supplied matrices are row-major. The two features of the first key are consecutive, followed by the two features of the next key. A transposed symbol in the score equation describes how vectors are paired. The original key buffer still contains one key per row.

In the example, key two occupies flat positions four and five. Comparing query zero with key two reads the query's first and second features against those two key features. The score belongs at flat position two in the first row of the square score matrix.

For query one the same key still occupies positions four and five, but the new score belongs at flat position five because the score row is three entries wide. The output row for query one starts at flat position two because each output has just two features.

Following these positions helps distinguish a mathematical transpose from a physical change to the input. Mixing a feature from each of two different keys would change the comparison before softmax even begins.

## Where GPU threads need to cooperate

The comparisons for distinct query and key pairs are independent. Once the shared inputs are available, a thread computing one score has no use for a neighboring pair's partial dot product. This makes the square score matrix a natural two-dimensional collection of work.

The situation changes during normalization. Each score needs information from the entire row. Threads working on different parts of a query row must agree on the maximum and on the sum of the shifted exponential weights. A **reduction** combines their partial summaries into those shared quantities.

For a row of 600 keys and a group of 256 threads, the row extends beyond two complete groups of 256 entries. The last 88 scores still matter. If the best match lies at position 599, omitting those entries can dramatically change the proportions assigned to the earlier keys.

Rows remain independent of one another throughout this stage. A very large score in one row should have no effect on the numerical scale of another. Using one global maximum can leave all the shifted exponentials in a smaller row too tiny to represent.

Once the proportions are available, different output features can again be evaluated independently. Two features in the same row share their attention weights but read different columns of the value matrix. Each completed result belongs in the supplied output buffer.

## Why the intermediate matrix can dominate memory

The number of scores grows with the square of the sequence length. Doubling the number of positions doubles the number of queries and also doubles the keys examined by each query. The feature width can stay fixed while the number of scores quadruples.

At $N=1024$, the square matrix contains 1,048,576 float32 entries. At four bytes per entry this occupies four MiB. A value matrix with the same number of positions and a feature width of sixty-four occupies just one quarter of a MiB.

The exercise permits a temporary square buffer. Scores and their normalized proportions have matching shapes, and a row's original scores become unnecessary once its normalization has finished. This relationship explains why a single temporary matrix can represent different quantities at different stages of the calculation.

The two matrix products each involve roughly $N^2D$ multiplications. Increasing feature width adds work to both products even though the temporary matrix stays the same size. Sequence length and feature width therefore affect the workload in distinct ways.

## Predictions that require little arithmetic

Several changes to the inputs have predictable effects and make useful checks of the whole calculation.

- If all keys are identical, each query gives equal scores to every position. Every output becomes the mean of the value rows.
- If every value row is the same vector, any valid collection of attention proportions reproduces that vector.
- If two queries are identical, their output rows match even when the keys at those two positions differ.
- If a key and its associated value move together to a different position in a permutation, the same weighted contributions remain available to each fixed query.

The last property depends on keeping each key paired with its value. Shuffling values alone leaves every score unchanged but changes which information receives each proportion. This is a direct check of the link between the columns of the attention matrix and the rows of the value matrix.

## Common mistakes to avoid

- **Scaling by sequence length.** The feature count determines how many products contribute to a raw score.
- **Comparing a query with a stored key column.** Each key occupies one original row, with its features in consecutive positions.
- **Normalizing across queries.** The proportions for one query must sum to one across all its keys.
- **Using keys as the information to blend.** Keys determine the matches, and the associated values supply the output features.
- **Keeping a square output.** Each query produces one vector with the same feature width as a value row.