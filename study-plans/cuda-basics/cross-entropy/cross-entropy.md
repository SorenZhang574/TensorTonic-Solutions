# Cross-Entropy Loss

A classifier can make the same prediction on two examples while showing very different levels of confidence. Giving the correct class a probability of 0.51 wins a two-class decision, and so does giving it 0.99. During training, a score that distinguishes those cases gives the model more information than a count of correct decisions.

**Cross-entropy loss** measures how much probability the model assigns to the correct class. For one example with a single correct label, the loss is the negative natural logarithm of that class's probability. For a batch, the requested answer is the average of the individual losses.

A GPU calculation has to combine values at two different scales. The class scores in one row determine the probability of its target. The losses from all rows then determine the batch mean. Keeping these two groups clear also makes it easier to understand why a numerically stable calculation works.

## What the logarithm measures

Call the probability assigned to the target $p$. A probability near one gives a loss close to zero. As the model assigns less and less probability to the target, the loss grows without a finite upper bound.

$$
\ell = -\log p
$$

| Target probability | Loss, approximately |
| --- | --- |
| 1 | 0 |
| 0.5 | 0.693 |
| 0.25 | 1.386 |
| 0.125 | 2.079 |
| 0.01 | 4.605 |

Each halving of the target probability adds the same amount, about 0.693. That follows from the logarithm turning a ratio into a difference. Reducing a probability from one half to one quarter carries the same increase in loss as reducing it from one quarter to one eighth.

This property makes a very confident mistake costly. A target probability of one hundredth contributes more loss than six examples with target probability one half combined. A batch containing a few such mistakes can have high accuracy and still have a substantial mean loss.

## From class scores to probabilities

The model supplies **logits**, real-valued scores for the candidate classes. A logit can be negative or greater than one. Only differences between scores determine the probabilities after softmax.

For one row of $C$ scores, write $z_j$ for the score of class $j$. Softmax converts each score into a positive weight by exponentiation and divides by the sum of all weights in that row.

$$
p_j=\frac{\exp(z_j)}{\sum_{k=0}^{C-1}\exp(z_k)}
$$

If two scores differ by $\log 2$, the larger score gets twice the weight of the smaller one. This relative weight stays the same regardless of how many other classes appear, although adding another class changes the sum that turns weights into probabilities.

Take three scores $0,\log 2,\log 5$. Their exponential weights are one, two and five. The total is eight, so the probabilities are one eighth, two eighths and five eighths.

| Class index | Probability | Loss if this is the target |
| --- | --- | --- |
| 0 | $1/8$ | $2.079$ |
| 1 | $2/8$ | $1.386$ |
| 2 | $5/8$ | $0.470$ |

The target is an integer selecting one column. If the supplied label is one, the correct loss is about 1.386 even though the model favors class two. Choosing the largest score as the target would measure confidence in the prediction regardless of whether the prediction was right.

## Why every class contributes

Only one probability appears in the loss for a given example. It can be tempting to read just the target score. The denominator of softmax explains why that loses information.

Keep the target at class one and raise the score of class zero from zero to $\log 9$. The target's own exponential weight is still two. The competing weights are now nine and five, so the total rises from eight to sixteen.

The target probability falls from one quarter to one eighth, and the loss grows by about 0.693. No change to the target score itself was needed. A higher score for a rival class changes how much of the total probability remains for the target.

This gives two distinct roles to the logits. Every class participates in the normalization, and the target label selects the one score that receives special treatment in the final comparison. A class that never appears as a target in a batch can still influence every row's loss.

## Shifting all scores together

Add a common amount $s$ to every score in a row. Each exponential weight picks up the same factor $\exp(s)$. That factor appears in both numerator and denominator and cancels, leaving every probability unchanged.

$$
\frac{\exp(z_j+s)}{\sum_k \exp(z_k+s)}
=
\frac{\exp(z_j)}{\sum_k \exp(z_k)}
$$

This freedom matters for float32 arithmetic. A row of scores $1000,1001,1002$ has ordinary differences between classes, yet exponentiating any of those scores directly exceeds the available range. A row of very large negative scores can instead yield weights that all round to zero.

Choose the largest score in the row and call it $m$. Subtracting $m$ from every score makes the largest shifted score zero. Its exponential is exactly one. All other shifted scores are at most zero, so their exponential weights lie between zero and one in floating-point arithmetic.

The sum of shifted weights, called $S$ here, therefore has a useful scale.

$$
S=\sum_{k=0}^{C-1}\exp(z_k-m)
$$

$$
1\le S\le C
$$

At least one class supplies a one, and no class supplies more than one. Even a row with thousands of classes has a manageable total. Each row needs its own maximum because different examples can have completely different score ranges.

## Staying in logarithms

The shifted weights address overflow, but an extremely unlikely target can still receive a weight so small that it rounds to zero. Taking a logarithm of that rounded probability would lose a finite answer.

Let $t$ denote the target index. In exact arithmetic, the logarithm of the target probability separates into two parts. The logarithm of the exponential recovers the shifted target score, and the logarithm of the denominator becomes a subtraction.

$$
\log p_t=(z_t-m)-\log S
$$

Changing the sign gives the loss.

$$
\ell=(m-z_t)+\log S
$$

The first term measures how far the target trails the highest score. The second measures how much weight the entire row carries relative to its strongest class. Both are nonnegative, which makes this expression useful for interpreting a result as well as computing it.

Take scores $0,-200$ with class one as the target. The shifted maximum is zero and the smaller exponential is too tiny to survive float32 rounding. The sum is effectively one, so its logarithm is effectively zero. The gap between the maximum and target is still two hundred, giving a loss close to two hundred.

The tiny weight matters enormously if we try to store the target probability itself. Its effect on a denominator already containing one is negligible. Keeping the target gap available in score units preserves the information that matters for the loss.

## A batch with two different score ranges

Consider two examples with three classes each. The first has logits $1000,1001,1002$ and target index zero. The second has logits $-50,-50,-50$ and target index two.

After shifting the first row, its scores are $-2,-1,0$. The weights are approximately $0.1353,0.3679,1$, giving a sum near 1.5032. The natural logarithm of that sum is about 0.4076. The target lies two below the maximum, so the first loss is about 2.4076.

All three scores in the second row become zero after shifting. The weights are all one, giving a sum of three. The target is tied for the largest score and contributes no gap. Its loss is therefore $\log 3$, approximately 1.0986.

| Example | Target gap | Row loss |
| --- | --- | --- |
| First | 2 | 2.4076 |
| Second | 0 | 1.0986 |

The mean is approximately $(2.4076+1.0986)/2=1.7531$. There are six class scores but only two examples contributing losses. Dividing by six would shrink the result by a factor of three.

A single maximum taken over the whole batch would leave the second row more than a thousand below that maximum. All of its shifted weights could vanish in float32. The equal scores should have produced equal probabilities, making this an especially clear check of the normalization axis.

## How a block combines a row

A **reduction** combines many values into a smaller summary. Computing the maximum of a row and summing its shifted weights are both reductions, but they combine different quantities and depend on each other.

A CUDA block can share a row's work among threads. Each thread may be responsible for several classes when a row is wide. The largest score from each group is enough to determine the row maximum, since the largest score anywhere must also be the largest score in its own group.

The shifted weights need a common reference. Consider two groups with scores $(4,3)$ and $(1,0)$. Shifting each group by its own maximum would give identical weights in both groups. That would erase the three-point advantage of the first group.

With the shared maximum of four, the second group instead receives shifted scores of negative three and negative four. Its weights are much smaller, as they should be. The partial weight sums now use the same scale and can be added directly.

Three questions help check the work shared by a block.

- Has every class participated in the maximum, including the final few columns of a wide row?
- Does every contribution to the sum use the same completed row maximum?
- Is the logarithm applied to the combined weight sum after all contributions are available?

The last question matters because logarithms change addition. Two partial sums of one each produce a total of two, whose logarithm is about 0.693. Adding the logarithms of the two partial sums would instead give zero.

## Short rows and wide rows

A row can have a single class or as many as 4096. With one class, the target must be zero, the single weight after shifting is one, and the loss is zero for any finite logit. This is a useful check of how unused threads affect the calculation.

If a thread has no score to contribute, it should have no effect on the combined result. Negative infinity serves that role for a maximum and zero serves it for addition. Treating an absent class as a real logit of zero could introduce extra probability mass, particularly when all actual scores are negative.

For a wide row, each group of classes can contribute several scores to the reduction. A maximum in the very last column matters just as much as a maximum in the first. Changing only that last score while keeping the target near the beginning tests whether the full row participates.

The input is row-major, so a row spans $C$ consecutive scores. The target array contains just one integer per row. Repeated target labels across examples are common, and each refers to a column within its own example.

## Combining the losses across blocks

Once a row has a loss, its class scores have served their purpose for this calculation. The remaining operation is a sum of $B$ row losses followed by division by the number of rows $B$. Each example carries equal weight.

Several blocks may finish their rows at nearly the same time. A private sum inside one block accounts only for the rows that block processed. Combining results from different blocks requires a mechanism that preserves every contribution, since ordinary simultaneous updates to one scalar can overwrite one another.

The required output is a single float32 mean in the supplied device buffer. Small rounding differences can arise when a parallel reduction combines fractional values in different orders. Larger discrepancies often become easier to locate by duplicating a row throughout a batch. Its mean should remain the same as the original single-row loss.

Another useful prediction concerns tied scores. If every row has $C$ equal scores, every target has probability $1/C$, so the mean must be $\log C$ regardless of batch size or the chosen labels. This tests normalization and averaging together without requiring a detailed reference calculation.

## Common mistakes to avoid

- **Selecting the predicted class.** The integer target identifies the class whose probability determines the loss, including when the prediction is wrong.
- **Sharing a maximum across examples.** Each row needs a reference close to its own scores to keep the shifted weight sum reliable.
- **Taking the logarithm of a rounded probability.** A very unlikely target can have a finite score gap even when its probability rounds to zero.
- **Combining logarithms of partial sums.** The denominator is the sum of all shifted class weights in one row.
- **Averaging over classes.** Each example contributes one loss, so the number of examples determines the final divisor.