# Fused Bias, GELU and Residual

A neural network layer can shift each feature with a bias, apply a nonlinear activation and add a signal that bypasses the activation. Each output depends on just one matrix position and its feature bias. **Kernel fusion** takes advantage of this independence to avoid moving intermediate matrices through device memory.

## Three signals meet at one position

A dense layer can produce a row of numbers for each token in a sentence. A column then describes one feature across all those tokens. A bias gives that feature a learned shift. The activation controls how much of the shifted value reaches the next layer. The residual carries information from an earlier point in the network.

These three signals have different shapes and different jobs. Consider two tokens and three features. A bias of 0.5 on the second feature applies to both tokens. The second feature of the residual can be positive for one token and negative for the other.

| Input | Shape | Shared across rows |
| --- | --- | --- |
| Layer output | $M\times N$ | No |
| Bias | $N$ | Yes |
| Residual | $M\times N$ | No |

Here $M$ counts the rows and $N$ counts the features. The output has the same shape as the layer output. Losing a row or combining several features into a total would discard information needed by the next layer.

The word **broadcasting** describes how the same short vector participates in many rows. It can look as though a separate copy of the bias has been placed beside every row. The original vector already contains all the information needed, so those copies do not have to exist in memory.

## The column selects the bias

In a row-major matrix with three columns, flat positions 1 and 4 both belong to column 1. They use the same bias even though they lie in different rows. Each position has its own residual value.

For position 4, let the input be −1.5, the bias be 0.5 and the residual be 2. The biased value is $z=-1$.

## Following the feature across a row boundary

A flat array stores all the values in one row before the next row begins. With three columns, the pattern of bias positions repeats every three entries. The positions in the two matrices keep advancing.

| Flat position | Matrix position | Bias position |
| --- | --- | --- |
| 0 | Row 0, column 0 | 0 |
| 1 | Row 0, column 1 | 1 |
| 2 | Row 0, column 2 | 2 |
| 3 | Row 1, column 0 | 0 |
| 4 | Row 1, column 1 | 1 |
| 5 | Row 1, column 2 | 2 |

Positions 2 and 3 are neighbors in memory even though they use opposite ends of the bias vector. A warp can cross this boundary in the middle of a group of reads. The width of the matrix determines when the feature numbering restarts. The width of the warp only describes how many threads execute together.

For a matrix with one column, all rows use the same bias. For a matrix with one row, the flat position and the feature position happen to agree. Both are useful limiting cases, but neither exposes every way the mapping can go wrong. A rectangular input with at least two rows and distinct biases is much more informative.

## Why the residual stays outside GELU

GELU multiplies $z$ by the fraction of a standard normal distribution lying below $z$. The error function in the formula gives that fraction after shifting and scaling. At −1 the fraction is about 0.1587, so the activation is about −0.1587. Adding 2 gives **1.8413**.

Moving the residual inside the activation changes the argument to 1. GELU then gives about 0.8413. The bypass signal was meant to reach the output unchanged, and the difference here is a full unit.

## What the activation does to small values

The name GELU stands for Gaussian Error Linear Unit. The Gaussian part comes from the familiar bell-shaped normal distribution. Its cumulative distribution function, written $\Phi(z)$, is the probability that a standard normal random variable is less than or equal to $z$. That probability lies between zero and one.

Multiplying the input by the probability gives the activation. This is a deterministic function. Evaluating it twice at the same value gives the same mathematical result. The probability describes the shape of the curve, so drawing a random number is unnecessary.

| Biased value | Fraction | GELU |
| --- | --- | --- |
| −2 | 0.0228 | −0.0455 |
| −1 | 0.1587 | −0.1587 |
| 0 | 0.5000 | 0 |
| 1 | 0.8413 | 0.8413 |
| 2 | 0.9772 | 1.9545 |

The entries are rounded independently for readability. For large positive values the fraction approaches one, so most of the value passes through. For large negative values the fraction approaches zero. The negative side bends back toward zero, which explains why the value at −2 is closer to zero than the value at −1.

This last comparison is easy to miss if the only familiar activation is ReLU. ReLU sends both negative inputs to zero. GELU preserves a small negative contribution from each, and the size of that contribution changes smoothly with the input.

The standard normal distribution is symmetric around zero. The fraction below $-z$ equals one minus the fraction below $z$. As a result, the activation at a positive value and the activation at its negative have a simple relationship.

$$
\operatorname{GELU}(z)-\operatorname{GELU}(-z)=z
$$

For the pair 1 and −1 the difference is approximately $0.8413-(-0.1587)=1$. This identity applies to the biased values before adding the residual. A difference of one alone cannot confirm the scale inside the error function.

Check the two outputs separately. Omitting the division by $\sqrt{2}$ gives approximately 0.92135 and −0.07865. Both values are too high by the same amount, so their difference still equals one. The error cancels because the error function changes sign when its input changes sign, even if both inputs have been scaled incorrectly.

## A complete row by hand

Consider an input row $[1,-1.5,2]$, a bias vector $[-1,0.5,-1]$ and a residual row $[-2,2,0.25]$. The shifted values are 0, −1 and 1. The middle feature is the position examined earlier.

| Column | Activation | Final value |
| --- | --- | --- |
| 0 | 0 | −2 |
| 1 | −0.1587 | 1.8413 |
| 2 | 0.8413 | 1.0913 |

Column 0 has an activation of zero and still produces a negative output. The residual carries that value through the layer. A second activation applied to the final result would change the bypass signal again.

The row also separates two changes that may sound similar. Increasing the residual at column 2 by 0.25 increases its final value by exactly 0.25 in real arithmetic. Increasing the bias at that column by 0.25 moves the activation to another point on its curve. The resulting change generally has a different size and appears in every row of that column.

## Why each thread can work independently

Some neural network operations depend on an entire row. A softmax needs a denominator that combines every entry. A normalization layer may need a mean or a sum of squares. Here every quantity needed for a result can be found at one matrix position and its matching bias position.

That independence permits threads to finish in different orders. Two threads can read the same bias safely because neither changes it. Their residual entries and output destinations are distinct. A block that reaches the end of a row has no information to pass to the block that handles the next row.

The starter uses a flat group of 256 threads per block. With a matrix of 17 rows and 16 columns there are 272 entries. One block covers 256 and the next has 16 useful positions. Those remaining positions form a whole row in this particular shape.

A matrix of 16 rows and 17 columns has the same number of entries and the same number of useful threads in the last block. This time position 255 is already the first entry of the final row. The remaining 16 entries belong to columns 1 through 16. Restarting the bias at the beginning of the block would shift every value in that tail.

## What fusion saves

The starter assigns consecutive positions to neighboring threads in blocks of 256. The threads can read consecutive FP32 entries from both matrices. Each can keep its biased value and activation in registers because no other thread needs them.

With three separate kernels, the biased matrix and the activated matrix each need a write and a later read. For two intermediates at four bytes per value, fusion removes 16 bytes of intermediate reads and writes per output before caching. The activation still costs arithmetic, so the actual speedup depends on how much time the separate kernels spent moving data.

## Counting reads and writes for one output

A more detailed count explains where the 16 bytes come from. Treat every FP32 read or write as four bytes and count requests before considering cache reuse. The three separate operations have the following costs.

| Operation | Reads | Writes |
| --- | --- | --- |
| Bias addition | 2 | 1 |
| Activation | 1 | 1 |
| Residual addition | 2 | 1 |

The separate version requests five reads and three writes. The fused version requests three reads, one each for the input, bias and residual, followed by one output write. The difference between eight and four requests is four FP32 values per output.

At 128 rows and 128 columns, the matrix contains 16,384 positions. Avoiding those four requests per position removes 262,144 bytes of intermediate traffic, or 256 KiB. The bias vector itself occupies only 512 bytes. Reuse of this small vector can make its actual traffic much lower than one independent device-memory read per output.

Intermediate arrays can also stay in cache between separate kernels, so a count of requested bytes does not directly predict the amount transferred to physical memory. The calculation explains what work fusion removes. Timing tells us how much that work mattered on a particular device.

## When fusion saves less time than expected

A kernel launch takes time even when the array is small. Combining three launches into one can matter on a short row where the data itself takes very little time to move. On a large array, avoiding repeated transfers can become a more important part of the gain.

The activation brings a different cost. Adding a bias and a residual uses simple arithmetic. Evaluating an error function requires more work. A GPU that can feed the arithmetic units quickly may still spend a substantial part of the kernel evaluating that function.

Fusion also changes how many temporary values a thread needs at once. The original input, intermediate activation and residual may overlap in their use of registers. If many other operations were fused into the same kernel, the number of live values could eventually reduce the number of warps available to hide latency. This small chain is useful because the intermediate values have short lifetimes.

The value of an intermediate result also depends on what comes next. If another part of a model needs the biased matrix, writing it out once might be necessary. In the present operation only the final sum leaves the kernel. Keeping earlier values local suits that contract.

## Separating numerical differences from indexing errors

Using the exact error-function definition still involves finite-precision arithmetic. A displayed value rounded to four decimal places is an illustration of the curve. Feeding that rounded number into the residual addition can change the last few digits, especially when the residual nearly cancels the activation.

Several patterns help identify the source of a larger discrepancy.

- **A repeating shift every row.** If the first feature is correct and each later row starts at a different bias, check how the flat position relates to the number of columns.
- **Errors only around negative inputs.** Comparing the activation at −1 and −2 reveals whether negative values have been clipped or their signs lost.
- **Changes in unrelated columns.** Altering one residual entry must affect only its matching output. Altering one bias entry can affect many rows but only one column.

A particularly clear case uses a bias that exactly cancels the input at one position. The activation there vanishes, leaving the residual as the entire output. This separates the bypass connection from the particular shape of the activation curve.

The reverse experiment is just as revealing. With a residual of zero, the output isolates the activation of the shifted input. Comparing these two cases makes it possible to diagnose the order of operations without having to estimate several unfamiliar function values at once.

## Common mistakes to avoid

- **Indexing bias by row.** All features within a row would receive the same shift.
- **Clipping negative inputs.** GELU can produce small negative values, as the example shows.
- **Using the tanh approximation.** Its values differ from the error function form used here.
- **Processing extra threads.** The last block can extend beyond the final matrix entry.