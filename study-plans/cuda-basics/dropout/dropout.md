# Dropout

During training, a neural network can become dependent on a particular combination of activations. **Dropout** deliberately removes some activations on each training pass. A later layer then sees different combinations of the available signals and has to work with the ones that remain.

Removing activations also changes the size of the signal reaching that layer. **Inverted dropout** compensates by increasing the magnitude of the activations that survive. The amount of compensation comes from the probability of keeping an activation.

In this exercise the decisions have already been made. An array called a **mask** records which positions survive. The GPU applies those decisions and the appropriate scaling to the input. Separating the decision from the scaling is the key to understanding what the output should contain.

## Reading a mask

Take five activations with values $6,-3,0,9,-12$. The mask is $1,0,1,1,0$. A one allows a value through and a zero removes it. Before considering the scale, the selections look like this.

| Activation | Mask | Value after selection |
| --- | --- | --- |
| 6 | 1 | 6 |
| $-3$ | 0 | 0 |
| 0 | 1 | 0 |
| 9 | 1 | 9 |
| $-12$ | 0 | 0 |

The third activation was kept even though its output is zero. Looking at an output alone cannot always tell us which positions were dropped. This distinction matters when another calculation needs to use exactly the same decisions.

The result has five positions in the original order. The nine stays in the fourth position even though an earlier value disappeared. A downstream layer still expects the fourth input to represent the same feature it represented before dropout.

Multiplication by a binary mask expresses the selection directly. Multiplying by one preserves the signed value and multiplying by zero removes its contribution. The sign of an activation has no role in determining whether it survives.

## Which probability sets the scale

Write $p$ for the probability of dropping an activation. The probability of keeping it is $q=1-p$. If the drop probability is one quarter, the keep probability is three quarters. Across many independent training passes a fixed activation would survive roughly three times out of four.

Consider an activation of six. Without compensation its contribution over three kept passes and one dropped pass would be $6+6+6+0=18$. The average would be 4.5, lower than the original six. To average six over four passes, the total should be twenty-four.

The three surviving values would each need to contribute eight. Multiplying six by four thirds achieves exactly that. Four thirds is the reciprocal of the keep probability, so the compensation factor is $1/q$.

| Drop probability | Keep probability | Scale when kept |
| --- | --- | --- |
| 0 | 1 | 1 |
| 0.2 | 0.8 | 1.25 |
| 0.5 | 0.5 | 2 |
| 0.8 | 0.2 | 5 |

The more rarely an activation survives, the larger its contribution on the occasions when it does. Using a drop probability of one half for every hand calculation can conceal confusion between the two probabilities because both happen to equal one half.

## The expected value of one position

An **expected value** is a weighted average over possible outcomes, with each outcome weighted by its probability. For a fixed input value $x$, the output $Y$ has two possible outcomes under a random mask. It is zero with probability $p$, and it is $x/q$ with probability $q$.

$$
\mathbb{E}[Y]=p\cdot0+q\cdot\frac{x}{q}=x
$$

This equality concerns repeated draws of a mask with the stated keep probability. A particular group of four training passes may keep an activation once, twice or even four times. The earlier calculation used three survivors to illustrate the proportions behind the expectation.

Negative activations follow the same argument. With a keep probability of one quarter, a value of negative three contributes negative twelve when kept. Its expected contribution is one quarter of negative twelve, which recovers negative three.

Averaging only the occasions when the value survives answers a different question. Every surviving copy of negative three in this example is negative twelve. The dropped occasions with value zero are essential to the expected value calculation.

## Applying the scale to a supplied pattern

Return to the five activations and use a drop probability of one quarter. Each surviving activation receives a factor of four thirds. The mask remains exactly as supplied.

| Position, counting from zero | Selected value | Final value |
| --- | --- | --- |
| 0 | 6 | 8 |
| 1 | 0 | 0 |
| 2 | 0 | 0 |
| 3 | 9 | 12 |
| 4 | 0 | 0 |

The output is $8,0,0,12,0$. Its sum is twenty. The original activations sum to zero, since the two negative values cancel the positive values. Dropping both negative values produces a very different total on this pass.

The mask contains three ones among five entries, giving an observed keep fraction of three fifths. The configured keep probability is three quarters. Those numbers describe different things. One describes this particular sample of decisions, and the other describes the probability used to define the training rule.

Scaling by five thirds to compensate for the observed count would change the eight to ten and the twelve to fifteen. That would make the output at the first position depend on decisions made at unrelated positions. The specified operation has no such dependency.

## What can change when a mask changes

Keep the same input and probability, then replace the last mask entry with one. The final activation of negative twelve now contributes negative sixteen. Every other output stays exactly as it was because both its own mask value and the common scale remain unchanged.

This gives a simple way to reason about three different changes.

- Changing one mask entry can affect only the output at that position.
- Changing an activation under a zero mask leaves the entire output unchanged for finite input values.
- Changing the drop probability changes the scale of every kept nonzero activation while leaving the selection fixed.

These predictions are especially useful when diagnosing a result that looks plausible in aggregate. A shifted mask might keep exactly the right number of entries while selecting entirely different features. Comparing individual positions exposes the difference.

The operation is deterministic for a fixed input, mask and probability. Running it again with the same three pieces of information should give the same selections. Drawing additional random decisions would change the meaning of the supplied mask and could drop an activation twice through two separate decisions.

## Why preserving the average still introduces noise

An activation can have the right expected value and still vary considerably from pass to pass. With a drop probability of one half, a value of four becomes either zero or eight. Each outcome is four units away from the original.

Raise the drop probability to three quarters. The same value now becomes zero three quarters of the time and sixteen one quarter of the time. Its expected value remains four, but the occasional large response has moved much farther from the original.

One way to quantify the change is **variance**, the expected squared distance from the mean. For the first case the squared distance is always sixteen. In the second case it is sixteen when dropped and 144 when kept. The weighted average becomes forty-eight.

For a general input $x$, the dropped value is a distance of magnitude $\lvert x\rvert$ from the mean. The kept value differs from the mean by $x/q-x=xp/q$. Weighting the two squared differences gives

$$
\mathrm{Var}(Y)=p x^2+q\left(\frac{xp}{q}\right)^2
=\frac{p}{q}x^2.
$$

The fraction grows as the keep probability shrinks. This explains why a very high drop probability can create large fluctuations despite preserving the average. The variance calculation describes the training behavior and requires no extra output from the GPU.

## What a later layer receives

A layer that forms a weighted sum of its inputs has a useful property. The expected sum equals the sum of the expected contributions. If dropout preserves the expected value at each position, the weighted sum has the same expectation it would have with all original activations present.

For example, take two activations of two and six with a later layer computing twice the first plus the second. The original sum is ten. Under independent masks with a drop probability of one half, the four equally likely combinations give sums of zero, eight, twelve and twenty. Their average is ten.

A nonlinear operation can behave differently. Squaring those four sums gives zero, sixty-four, 144 and 400, whose average is 152. Squaring the original ten gives one hundred. Preserving the expected activation therefore makes a precise claim about the dropout operation itself, with limits on what we can infer about later predictions.

Inverted dropout places the compensation in training. At inference, ordinary use disables dropout and passes the original activation through unchanged. Applying the same compensation again at inference would amplify a signal that already contains all of its features.

## Extreme probabilities and unusual masks

At $p=0$ the scale is one. A mask generated from that probability would keep every activation. The exercise supplies the mask independently, so the arithmetic still respects any zero entries present in the given pattern.

At the other extreme, $p=1$ would leave no chance of survival. There would be no finite multiplier capable of recovering a nonzero expected activation from an output that is always zero. This explains the strict upper bound on the drop probability.

An all-zero mask produces a zero in every output position for any permitted probability. There is no division by the number of survivors, so an empty selection has a well-defined result. An all-one mask applies the full compensation factor to every activation even if no entry happened to be removed.

A probability close to one leaves a small positive denominator. With $p=0.99$, the mathematical scale is one hundred. A kept input of fifty becomes five thousand. Float32 represents many decimal probabilities approximately, and a small difference in the denominator can become visible after division. Exact halves and quarters make particularly clear initial checks.

## Independent work across the array

The mask and input each contain $N$ entries. One thread owns one output position and reads the corresponding activation and mask value. The probability is a scalar shared by the entire operation. No thread needs to know how many other threads kept their activations.

The specified block size is 256. An array with 515 entries spans two full blocks and three positions in a third block. Those last three positions follow exactly the same rule as the first 512. The unused threads in that final block have no corresponding input or mask entry.

For consecutive positions, nearby threads read consecutive values in both arrays and write consecutive output values. The GPU can often combine neighboring memory requests efficiently. Even a mask alternating between zeros and ones leaves this address pattern unchanged because the mask never moves an output to a different position.

The supplied arrays use float32 for both activations and mask entries. For each position, the logical data movement consists of two four-byte values read and one four-byte value written. Across a million positions that amounts to twelve million bytes of array data, apart from the scalar and any effects of caching or transaction size.

There is little arithmetic relative to that data movement. Counting survivors across the GPU would add communication and extra reads without providing information needed by the calculation. The expected-value argument already supplies the common scale before any mask entries are examined.

## Distinguishing selection errors from scaling errors

A small test with distinct nonzero values makes the two stages visible. Use activations $2,-4,6,-8$ with mask $0,1,1,0$ and drop probability three quarters. Only the middle two positions survive, and the expected result is $0,-16,24,0$.

First inspect which positions contain zeros. If the outer positions contain nonzero values, the pattern was read incorrectly. Then compare each surviving result with its own input. Both ratios should be four even though the input signs differ.

Keeping the same mask and changing the probability to one half should halve both surviving outputs. Finally, changing only the first mask entry to one at that probability should add a four at the first position and leave the rest unchanged. These checks isolate the selection, common multiplier and independence of neighboring entries.

## Common mistakes to avoid

- **Confusing drop and keep probabilities.** The surviving values compensate for how often they are kept, so the denominator is the keep probability.
- **Estimating the scale from the supplied mask.** The observed number of ones may differ from its expected count on any pass.
- **Generating fresh selections.** The supplied mask already determines every decision for this calculation.
- **Removing positions from the output.** Dropped activations occupy their original locations with a value of zero.
- **Expecting an unchanged total on each pass.** The equality of averages concerns repeated random masks, and a single pattern can change the total substantially.