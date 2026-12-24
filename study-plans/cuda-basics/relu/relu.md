# ReLU

ReLU preserves positive values and replaces negative ones with zero while keeping each value in place. For example, a detector in a neural network gives a score for how strongly a patch of an image resembles a vertical edge. A strong match might score 6.5, a weak match 0.25 and a patch with the opposite pattern $-4$. The next layer should receive the strength of each positive match, with zero at places where the detector gave a negative score.

The **rectified linear unit**, usually called ReLU, performs this transformation separately at every position. On the GPU a thread can decide the fate of its own score without inspecting the rest of the image. The interesting part of this map is that neighboring threads can encounter different signs even while they perform the same operation.

## Reading the activation as a choice

An activation is a function applied to a value produced by a network layer. Here the choice is between the original value $x$ and zero. The larger of the two becomes the output $y$.

$$
y = \max(x, 0)
$$

For a positive input the original value wins. For a negative input zero wins because it lies farther right on the number line. At exactly zero the two candidates agree, so the forward result is unambiguous.

| Detector score | Larger candidate | Output |
| --- | --- | --- |
| $-4$ | Zero | 0 |
| 0.25 | Original score | 0.25 |
| 0 | Both agree | 0 |
| 6.5 | Original score | 6.5 |
| $-0.125$ | Zero | 0 |

The word maximum can also describe the largest entry of a collection. Here the candidates in each comparison come from a single row of the table. The score of 6.5 has no influence on the answer for 0.25. Every score gets its own comparison with the same fixed threshold.

The output therefore has five entries in the original order. A list containing just 0.25 and 6.5 would lose the image locations associated with the three zeros. The next layer needs those locations to know where the detector responded.

## How the shape of the function explains the name

Draw input values on a horizontal axis and output values on a vertical axis. Starting at $-4$ and moving toward zero, the output stays on the horizontal axis. The detector can go from a very negative score to a slightly negative one without changing what the next layer sees.

After the input crosses zero, each increase of one in the score raises the output by one. The graph follows a straight line through points such as $(1,1)$ and $(3,3)$. There is no upper cutoff. A score of 60 passes through just as faithfully as a score of 0.25.

The two straight pieces meet at the origin. The change of slope there gives the whole function a bend. This explains how something with linear in its name can introduce nonlinearity into a network.

One way to see the effect of that bend is to compare two scores of $-3$ and 5. Their sum is two, which remains two after ReLU. Applying ReLU to each score first gives zero and five, whose sum is five. The placement of the activation relative to a sum changes what the network can express.

## Why a neural network uses this bend

A layer might combine several features into one weighted score and add a constant bias. If another layer immediately takes weighted combinations of those scores, the two calculations can be combined into a single weighted calculation with a new bias. Repeating the process alone limits the shapes of the relationships the network can learn.

An activation allows the effect of a feature to change depending on its value. Consider a simple response that begins only once a measured brightness exceeds 30. A layer can produce a score equal to brightness minus 30. ReLU then measures the amount of brightness above that threshold.

| Brightness | Score after bias | Response |
| --- | --- | --- |
| 12 | $-18$ | 0 |
| 29.5 | $-0.5$ | 0 |
| 30 | 0 | 0 |
| 30.5 | 0.5 | 0.5 |
| 48 | 18 | 18 |

The threshold of 30 came from the previous layer. The activation itself still compares each supplied score with zero. Introducing another threshold inside the kernel would count the bias twice and change which patches respond.

This also clarifies why the task preserves positive magnitudes. A binary flag indicating that a patch passed the threshold would treat 30.5 and 48 alike. The next layer would lose the distinction between a barely visible edge and a strong one.

## Information that survives the activation

Once a score has passed through ReLU, a positive result tells you exactly what the input was. A zero tells you only that the original score was zero or negative. You cannot tell how far below zero it lay from the output alone.

That loss of information explains a useful property of repeated application. After one pass every value is already nonnegative. A second pass sees only values that stay unchanged, so for every input $x$,

$$
\operatorname{ReLU}(\operatorname{ReLU}(x)) = \operatorname{ReLU}(x)
$$

This property gives you a quick check on a proposed transformation. A function that halves positive scores would change them again on the second pass. A function that takes absolute values would survive the repeated application check, yet it would turn a strong negative score into a strong positive response. A second check with a known negative score catches that distinction.

The original input buffer remains important even when several different inputs map to the same output. Another part of a network may still need the scores before activation. The exercise provides separate space for the results and leaves the original scores unchanged.

## What a thread needs to know

The starter launches blocks containing 256 threads. Each thread has a position within a block and a block number within the grid. Those two pieces of information locate its candidate score in the full vector. The numerical value of the score plays no role in locating it.

A valid position and a positive score answer two different questions.

- **Does the position exist?** The length of the vector determines whether a thread has an input it may read and an output it may write.
- **What belongs at that position?** The score determines whether the result is the original value or zero.

Consider 258 image patches. The first block covers positions zero through 255. In the second block the first two threads own positions 256 and 257. All the other threads in that block fall beyond the image data.

Let the final two scores be $-8$ and 3.75. The first thread of the second block has a valid input and owes the next layer a zero. The second owes it 3.75. The third has no score at all. Giving all three threads a default value of zero to store would overwrite a positive response and access memory outside the result buffer.

This distinction matters even when a fresh output display happens to show zeros. The supplied storage can contain earlier data. A negative score requires a definite result regardless of what happens to be in that location beforehand.

## Different signs within a warp

CUDA organizes neighboring threads of a block into groups of 32 called warps. A warp issues an instruction for participating threads together. Each participating position in the warp is called a lane, and each lane can hold a different input value.

Consider four lanes from a larger warp holding scores of $-7$, 4, $-1$ and 0.5. A comparison against zero produces different decisions in the four lanes. Those decisions are local. The two lanes with positive scores do not have to persuade the other lanes to preserve their values.

There are several ways hardware can carry out a choice. A selection instruction can pick a different candidate for each lane. A longer conditional calculation might instead follow separate paths, temporarily disabling lanes that have no work on the current path. When a warp has to execute different paths like this, the behavior is called **branch divergence**.

A mixture of signs alone does not establish that a kernel will suffer a large performance penalty. For a small choice such as ReLU, a compiler may produce a short sequence with no separate paths. The mathematical rule tells you which value each lane needs. The compiled instructions determine how the device carries out that rule.

Even a warp with entirely positive scores can have unused lanes at the end of a short vector. That comes from the length of the input and is independent of the distribution of signs.

## What the GPU moves for each score

The input and output hold contiguous float32 values, each occupying four bytes. A valid thread needs one score and produces one result. That accounts for eight useful bytes per position, compared with twelve for a two input vector addition.

A full warp handling consecutive positions needs 128 bytes of input values and produces 128 bytes of results. When neighboring lanes access nearby locations, the device can combine their requests into a small number of memory transactions. The pattern of signs leaves these locations unchanged.

For an image with a million scores, even if nine hundred thousand are negative, the dense output still holds a million values. A high fraction of zeros can be useful to a later algorithm designed to exploit them. It does little to reduce the amount of output this particular operation has to write.

Because the arithmetic is so small relative to the amount of data moved, large ReLU operations often depend heavily on memory bandwidth. A network implementation can sometimes apply the activation while a previous calculation still holds its scores privately, saving a trip through memory. Here the scores already exist in a supplied buffer, which keeps the activation easy to study on its own.

## Testing the threshold with small numbers

Float32 can represent many values between zero and one. A small positive score still belongs on the rising part of the graph. There is no tolerance band in the definition that allows a small positive input to be replaced by zero.

Try the pair $-0.03125$ and 0.03125. Both have magnitude one thirty second, a fraction exactly representable in binary. The first should become zero and the second should remain 0.03125. Rounding scores to integers before deciding their outputs would erase both.

A second pair of 1.25 and 12.5 checks the other end of the graph. Both should pass through unchanged. A result capped at one could look reasonable if the only positive inputs you tried were fractions. Larger scores make that error visible.

Here are three observations that can help localize a failure in a longer vector.

- **Negative inputs become positive.** Check whether the operation reflects the negative part of the graph upward instead of flattening it.
- **All positive scores become one.** A comparison result may have replaced the value that the comparison was meant to select.
- **Only positions near the end look wrong.** Trace the final valid score and the first unused thread separately before questioning the activation formula.

## A check that preserves the image layout

Take a row of seven patches with one bright edge at position five. Give that patch a score of 4.25 and every other patch a score of $-2$. After the activation, the row should contain six zeros and one value of 4.25 at position five.

Move the edge to position one by exchanging the two input scores. The single positive output should follow it exactly. A procedure that gathers positive values at the front would produce the same compact sequence for both images. A procedure that replaces every score by the largest score would light up the entire row.

This small experiment checks three aspects of ReLU together. The sign determines whether a response survives, its magnitude determines the strength of the surviving response and its position determines where that response belongs. All three pieces of information matter to the next layer.

## Common mistakes to avoid

- **Keeping only positive entries.** Removing zeros changes the image layout and shortens the output.
- **Skipping a negative score.** The corresponding result can retain stale data unless its owner writes zero.
- **Returning a truth value.** A positive score of 6.5 must keep its magnitude instead of becoming one.
- **Taking a maximum across patches.** A strong response elsewhere has no effect on the current patch.
- **Treating unused lanes as negative inputs.** A thread beyond the vector has no valid destination for a zero.