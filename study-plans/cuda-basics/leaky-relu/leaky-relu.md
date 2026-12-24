# Leaky ReLU

Leaky ReLU leaves positive inputs unchanged and multiplies negative inputs by a supplied slope. An ordinary ReLU sends every negative value to zero. With a small positive slope, Leaky ReLU lets a fraction of each negative signal reach the next layer, preserving information about its sign and size.

The CUDA kernel applies the same rule independently across a vector. This time one of the inputs to the calculation is a **scalar**, a single number shared by the whole vector. Its value can change between calls. Understanding what that number controls is essential because the exercise allows a wider range of slopes than the small values often used in neural networks.

## Two straight lines meeting at zero

Call the slope $\alpha$, pronounced alpha. For a value $x_i$ at position $i$, the activation is

$$
y_i =
\begin{cases}
x_i & x_i \geq 0 \\
\alpha x_i & x_i < 0
\end{cases}
$$

Read each row as a description of one region of the graph. On the right of zero the output follows the input exactly. On the left, moving one unit along the horizontal axis changes the output by $\alpha$ units. Both lines reach zero at the origin.

Take a slope of 0.25. A score of $-8$ becomes $-2$, and a score of $-4$ becomes $-1$. The input moved four units to the right, while the output moved just one unit. This ratio of one to four is the slope of the negative side.

| Input | Region | Output at slope 0.25 |
| --- | --- | --- |
| $-8$ | Negative | $-2$ |
| 2.5 | Positive | 2.5 |
| $-4$ | Negative | $-1$ |
| 0 | Boundary | 0 |
| $-0.5$ | Negative | $-0.125$ |

The last entry is worth a closer look. Multiplying half by a quarter gives an eighth. The negative sign stays because the slope is positive. A small negative signal becomes smaller in magnitude while retaining its position on the negative side of the number line.

## Why let negative signals through

Ordinary ReLU cannot distinguish a score just below zero from a strongly negative score after activation. A later layer receiving zero in either case has no way to recover the difference from that response alone.

With slope 0.25, the scores $-0.5$ and $-8$ yield distinct responses of $-0.125$ and $-2$. A later weighted sum can respond differently to the two cases. The slope determines how strongly the negative part of the original signal influences that sum.

There is also a connection to training. A layer learns partly through information about how its output changes when its input changes. On the flat negative side of ordinary ReLU, a small change that stays below zero produces no output change. A positive slope allows a small change to pass through even in that region.

For instance, increasing a score from $-4$ to $-3.8$ changes the input by 0.2. With slope 0.25 the response moves from $-1$ to $-0.95$, a change of 0.05. That factor of one quarter is also the local derivative on the negative side. The exercise asks only for the forward values, but the derivative explains why the choice of slope can matter during learning.

## What the supplied range permits

Many examples of Leaky ReLU use a slope such as 0.01. The contract here allows any finite nonnegative float32 slope. That includes zero, one and values larger than one. The name of the activation describes a typical use while the mathematical rule covers all of these cases.

| Slope | Response to $-6$ | Response to 6 |
| --- | --- | --- |
| 0 | 0 | 6 |
| 0.125 | $-0.75$ | 6 |
| 0.5 | $-3$ | 6 |
| 1 | $-6$ | 6 |
| 1.5 | $-9$ | 6 |

With zero slope the negative side becomes flat and the map agrees with ReLU. With slope one both lines have the same slope, so the graph becomes a single straight line through the origin. The result is an exact copy of the input values in the separate output buffer.

At slope 1.5 the negative side is steeper than the positive side. A negative signal grows in magnitude while keeping its sign. The positive response remains six even though multiplying it by the slope would give nine.

These cases reveal why the region of the original input matters. The coefficient controls a particular side of the graph. Its size has no authority to move the boundary or to change which side receives the scaling.

## Why choosing the larger candidate can fail

For a small slope there is a tempting observation. Compare a number with a scaled version of itself. At slope 0.25, the larger of $-8$ and $-2$ is the desired negative response. The larger of 8 and 2 is also the desired positive response.

That observation relies on the scaled number being closer to zero than the original. Once the slope exceeds one, the ordering reverses on both sides. At slope 1.5 the candidates for a negative input of $-8$ are $-8$ and $-12$. The larger candidate is now the original value, while the required response is $-12$.

The same reversal occurs for positive eight. The larger candidate is twelve, although the positive side of the graph still passes through eight. An expression that looked convincing across many small slopes has silently changed the function on both sides of zero.

This is a useful example of the difference between a property of a restricted parameter range and a property of the activation itself. When considering a shortcut, identify the assumption that made it work and compare that assumption with the full range of the supplied parameter.

## Separating the scalar from the vector

The input vector contains one score for every position. The slope arrives as one value passed to the kernel for this launch. Every valid thread uses the same slope even though its score may differ from all the others.

Consider two calls on the same three scores, $-12$, 4 and $-2$. With a slope of 0.25 the output is $(-3,4,-0.5)$. With a slope of 0.75 it becomes $(-9,4,-1.5)$. Both negative responses triple because their common coefficient triples. The positive response stays exactly where it was.

A single change in the scalar can therefore affect many outputs without creating a dependency between threads. Each thread already has the parameter it needs. None needs to wait for another thread to compute the slope or to tell it which region of the graph applies.

This differs from a layer with a separate learned coefficient for every channel. Such a layer would need a rule connecting each position to its channel and a collection of coefficients to read. The present interface supplies a single coefficient, so changing the position changes only the score being processed.

## Three ways to change the input

The effect of an edit depends on whether it changes a score, the slope or the ordering. These differences give you several ways to reason about a vector without evaluating every entry again.

- **Changing one score** affects only its own output. Moving it through zero changes which line of the graph determines the response.
- **Changing the slope** can affect every negative score together. Positive scores and zeros should retain their original values.
- **Reordering the scores** reorders the responses in exactly the same way because the scalar belongs to the whole launch.

For a concrete boundary crossing, let a score move from $-2$ to 2 with slope 0.25. The response moves from $-0.5$ to zero during the negative part of the journey, then from zero to two during the positive part. Its total change is 2.5.

Multiplying the entire four unit input change by a quarter would give only one. The mistake is treating the slope as constant across a journey that crosses the origin. The graph makes it clear where the response changes pace.

## Following two blocks with different signs

A launch in the starter uses 256 threads per block. Take 259 scores with the last five values arranged as follows and set the slope to 0.125. That coefficient passes one eighth of a negative score.

| Position | Score | Expected response |
| --- | --- | --- |
| 254 | $-16$ | $-2$ |
| 255 | 5 | 5 |
| 256 | $-24$ | $-3$ |
| 257 | 0 | 0 |
| 258 | 0.5 | 0.5 |

The first block finishes its assigned range at position 255. Position 256 belongs to the first local seat of the next block. The input address changes with that global position while the coefficient remains one eighth.

The thread for position 257 must produce zero even if the result buffer initially contains some unrelated number there. Position 259 is a different situation altogether. It lies beyond the vector, so there is no input score to classify and no output location to update.

A repeated copy of earlier scores at positions 256 through 258 suggests that the local seat was mistaken for a global location. Correct placement with the wrong sizes only on negative entries points more directly toward handling of the slope. Looking at both signs near the boundary helps separate these causes.

## How mixed signs affect execution

A warp is a group of 32 threads that can issue an instruction together. In a vector with alternating signs, half the lanes of a full warp may require the negative response while the other half preserve their scores.

The device can handle short conditional choices through instructions that select a value separately for each lane. In other cases it may execute different paths with some lanes temporarily inactive. The distribution of signs tells you what results are required, while the compiled instructions determine how much extra work the mixture introduces.

The memory requests remain regular. Consecutive threads can read consecutive float32 scores and write consecutive results. A full warp therefore needs 128 useful bytes of scores and produces 128 useful bytes of responses. The shared scalar introduces no second vector of 32 different coefficients to fetch.

One reason to keep these concepts separate is that sorting scores by sign would destroy the original order. Restoring that order would need additional information and data movement. The simple map already permits neighboring threads to make different choices while preserving the natural layout of the vector.

## Precision of a scaled negative value

A slope such as 0.125 has an exact binary representation because it is one divided by a power of two. Scores such as $-16$ and $-24$ also have exact float32 representations. This makes the preceding example a clean check of arithmetic and position.

A decimal coefficient such as 0.2 usually reaches the GPU as a nearby binary approximation. Multiplying by it can introduce another small rounding difference. A displayed result that differs in its final digit may still be consistent with float32 arithmetic. A sign change or an unchanged large negative score at a small slope calls for a different explanation.

Very large allowed slopes also deserve care. Two finite float32 numbers can have a product outside the finite range of that type. Conversely, a very small negative value multiplied by a tiny coefficient can round to zero. Claims about perfectly preserved signs and recoverable values apply to ordinary representable products, with these limits in mind.

## Checking a candidate with a pair of calls

Use a vector containing at least one negative fraction, one large negative number, zero and a positive fraction. Compare a call at slope one with a second call at slope two. The first result should reproduce the entire input. The second should double only the negative values.

If both calls return the same negative entries, the supplied coefficient may be ignored. If the positive fraction doubles too, the multiplication has extended beyond its intended region. If the second call changes only the positive entries, the comparison between original and scaled candidates deserves attention.

A third call at slope zero checks whether the kernel can still produce the familiar ReLU response. Together the three calls distinguish a fixed slope, unconditional scaling and an assumption that every slope lies below one.

## Common mistakes to avoid

- **Fixing the slope at a familiar value.** Two calls with different coefficients produce identical negative responses.
- **Scaling both regions.** Positive entries must stay unchanged even when the slope exceeds one.
- **Always choosing the larger value.** A slope above one reverses the ordering that made this shortcut attractive.
- **Treating the scalar as a vector.** Each thread receives the same coefficient for the entire call.
- **Skipping zeros.** A valid zero score still requires a result in the preallocated output buffer.