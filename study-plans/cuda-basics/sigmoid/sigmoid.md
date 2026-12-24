# Sigmoid

Sigmoid converts a real score into a share between zero and one. For example, a model gives a photograph a score of 1.4 for the presence of a bicycle. Another photograph receives a score of 3.2. The second score is larger, but neither number can be used directly as a probability. A probability needs to lie between zero and one.

The **sigmoid** activation turns a real score into a value in that interval. Each photograph gets its own conversion, so the GPU can handle many photographs in parallel. The new challenge is numerical. The formula contains an exponential that can become enormous even when the final answer is a perfectly ordinary small number.

## From a score to a share

One way to build the sigmoid is to assign weights to two possibilities. Give the absence of a bicycle a reference weight of one. Give the presence of a bicycle a weight of $e^x$, where $x$ is the model score and $e$ is approximately 2.71828.

An exponential is always positive for a finite real input. At zero it equals one, so the two possibilities have equal weight. A positive score gives the bicycle a larger weight, while a negative score gives it a smaller one.

The share belonging to the bicycle is its weight divided by the total weight of the two possibilities.

$$
\sigma(x) = \frac{e^x}{1 + e^x}
$$

The Greek letter sigma names the function here. Dividing the top and bottom by the same positive quantity $e^x$ leaves the share unchanged. The numerator becomes one, and the reference weight in the denominator becomes $e^{-x}$. This gives the form used in the exercise.

$$
\sigma(x) = \frac{1}{1 + e^{-x}}
$$

A model trained to predict a binary event can use this share as a probability estimate. Whether its estimates agree with real frequencies depends on how the model was trained and evaluated. The activation alone only supplies the conversion.

## Following one photograph through the calculation

Consider a score of 1.4. Its positive weight is about 4.0552, so the total weight is about 5.0552. The bicycle receives about 4.0552 parts out of 5.0552, which works out to approximately 0.8022.

The expression in the prompt gives the same answer by a different route. The negative exponent gives $e^{-1.4}$ of about 0.2466. Adding one produces 1.2466, whose reciprocal is about 0.8022. In this view the reference weight has shrunk relative to a bicycle weight fixed at one.

| Score | Weight for presence | Share for presence |
| --- | --- | --- |
| $-1.4$ | 0.2466 | 0.1978 |
| $-0.4$ | 0.6703 | 0.4013 |
| 0 | 1 | 0.5 |
| 0.4 | 1.4918 | 0.5987 |
| 1.4 | 4.0552 | 0.8022 |

Two features stand out. Larger scores give larger shares, and opposite scores give shares that add to one. The center of the curve is a half because an input of zero gives equal weight to the two possibilities.

Changing the sign inside the exponential reverses the direction of the curve. A score of zero would still give a half and every answer would still be in range. A positive score with a known result is a much more revealing first check.

## Why equal changes in score have different effects

Going from a score of zero to one raises the output from 0.5 to around 0.7311. Going from four to five raises it from around 0.9820 to 0.9933. Both changes add one to the score, yet the second changes the output by much less.

The weights explain this difference. Adding one to a score multiplies the positive weight by the same factor $e$ wherever you start. When the two possibilities have comparable weights, that multiplication can shift a large share from one to the other. When one already has almost the whole share, there is little room left to gain.

Near either end the curve becomes nearly flat. This behavior is called **saturation**. In the mathematical function each finite increase in the input still increases the result, even when the change would be too small to see on a plot.

For a neural network this has a practical consequence. A small adjustment to a score near zero has a much more visible effect on the output than the same adjustment far into either tail. This is one reason it helps to look at where the scores lie when interpreting an activation.

## Reading the score back from the weights

A share of three quarters means the positive possibility has three parts for every one part left to the other possibility. That ratio is called the odds. The weights at the beginning of the lesson give the odds directly because the reference weight is one.

For a share of three quarters the exponential weight must therefore equal three. The score whose exponential equals three is the natural logarithm of three, about 1.0986. A score of the opposite sign gives one part for every three remaining parts, or a share of one quarter.

This gives a pair of useful landmarks between zero and the saturated tails. A score near 1.1 should produce a value near 0.75. A score near negative 1.1 should give about 0.25. The predictions follow from the ratio of the two possibilities without requiring a detailed table of exponentials.

## Which values belong together

A photograph with a bicycle can appear in the same batch as several other photographs with bicycles. Their probabilities need no competition. Each score already has a reference weight built into its own denominator.

For three photographs with scores of 1.4, zero and 1.4, the approximate outputs are 0.8022, 0.5 and 0.8022. Their total is 2.1044. This is a valid output because each number describes a separate binary event.

A different task might ask which one of three mutually exclusive labels best describes a single photograph. In that setting the labels would share a common total weight. A later operation called softmax addresses that kind of competition. The distinction determines what a thread needs to know.

- **For a single sigmoid output**, the thread needs the score at its own position and the fixed mathematical constants.
- **For the complementary event**, the remaining share belongs to the absence of a bicycle in that same photograph.
- **For another photograph**, the model supplies a new score with its own pair of possibilities.

Adding a fourth photograph should leave the original three answers unchanged. This provides a direct test for accidental dependence on the length of the vector or on the scores held by neighboring threads.

## A symmetry that checks both tails

The relationship between opposite scores follows from the two forms of the function. Write both with the same denominator and their sum becomes especially simple.

$$
\sigma(x) + \sigma(-x) =
\frac{e^x}{1 + e^x} + \frac{1}{1 + e^x} = 1
$$

For a score of 3.2 the share is about 0.9608. The opposite score should therefore give about 0.0392. A pair of identical outputs near 0.9608 would suggest that the sign disappeared somewhere in the calculation.

Symmetry is useful for checking results, but using a rounded large share to recover a tiny complementary share can lose information. A display showing 1.0000 might represent a value slightly below one, and subtracting the displayed value from one would give zero.

The same issue can happen inside a device calculation because the numbers themselves have limited precision. Understanding how that happens helps distinguish a genuine bug from the expected behavior of the output type.

## Why the device can produce exactly one

The buffers store numbers in float32. Near one, adjacent representable numbers above one are separated by roughly $1.19 \times 10^{-7}$. An addition that changes one by much less than half that gap can round straight back to one.

For a score of 20 the exponential $e^{-20}$ is about $2.06 \times 10^{-9}$. This tiny value can be represented on its own with good relative accuracy. Adding it to one is a different matter. The sum rounds to one in float32 under ordinary rounding to nearest, and its reciprocal is one as well.

The mathematical share still lies slightly below one. Even rounding that final mathematical share directly to float32 gives one in this example. A result of exactly one for a sufficiently large positive score is therefore consistent with the exercise.

For a score of $-20$, the mathematical share is about $2.06 \times 10^{-9}$. Numbers near zero have much finer absolute spacing than numbers near one, so this small positive value can still survive in float32. Computing it by subtracting the rounded result for positive 20 from one would erase it.

## When an intermediate value gets too large

The largest finite positive float32 value is around $3.4 \times 10^{38}$. An exponential grows fast enough to cross that limit at an input a little above 88. A finite score can therefore produce an infinite intermediate value. This is called **overflow**.

Consider a score of $-90$. The expression containing $e^{-x}$ asks for $e^{90}$, approximately $1.22 \times 10^{39}$. That exceeds the float32 range. Taking the reciprocal of an infinite denominator can give zero even though the mathematical answer is a tiny positive number.

Look back at the weight interpretation for the same score. Its bicycle weight $e^{-90}$ is tiny, while the absence weight remains one. There is no requirement in the underlying probability calculation to represent a huge positive weight. The choice of scale determines how large the intermediate numbers become.

For a positive score of 90 the danger moves to the form with the exponential in both numerator and denominator. Two overflowing quantities can produce an undefined quotient, displayed as NaN, meaning a value that is not a number. The true share is very close to one.

These examples illustrate a general principle. Algebraically equivalent expressions can require very different ranges from the hardware. When considering an expression, ask how large each intermediate quantity can become on both sides of zero and whether the final share still has a meaningful representation.

## A warp of independent conversions

The supplied launch uses blocks of 256 threads, with each block divided into warps of 32. A warp can encounter a mixture of tiny, negative and strongly positive scores. Every lane has its own score and its own result. There is no need to exchange weights across lanes.

Consider a vector of 257 scores with 1.4 at position 255 and $-1.4$ at position 256. The last thread of the first block should produce about 0.8022. The first thread of the second should produce about 0.1978. Their complementary relationship comes from the values chosen for this test. They could have been placed thousands of positions apart with the same outcome.

The rest of the second block has no valid scores. An unused thread has no destination in the output buffer. Giving it a made up input of zero would lead to an apparently plausible half in a location outside the allocation.

The memory pattern remains simple. Consecutive positions are stored next to one another, so the device can combine nearby reads and writes from the same warp. Each useful position requires four bytes of input and four bytes of output. Evaluating an exponential and a reciprocal costs more arithmetic than the comparison in ReLU, even though both operations move the same amount of useful data.

## Diagnosing a curve from a few observations

A useful check includes a center point, a moderate pair and a pair far from the center. Look at the ordering before worrying about the final decimal places. The following patterns isolate different features of the calculation.

| Observation | Expected behavior | Question to investigate |
| --- | --- | --- |
| Zero gives one | Zero gives a half | Did both weights reach the total? |
| Positive 1.4 gives 0.1978 | About 0.8022 | Which sign entered the exponent? |
| Both signs give a half | Moderate scores separate | Did the score reach the exponential? |
| Large scores give NaN | Results stay in range | Did both parts of a quotient overflow? |

A result near a half for every tiny score may simply reflect display rounding. A result near a half for 1.4 and 3.2 deserves investigation. The most useful test values are large enough to distinguish the possibilities you care about while remaining small enough for a hand calculation.

Finally, change one score while leaving all others fixed. The changed photograph should move along the same curve, and every untouched photograph should retain its original share. This checks the parallel assignment independently of the numerical details.

## Common mistakes to avoid

- **Reversing the exponent sign.** The curve decreases as the score increases, even though the midpoint still looks right.
- **Sharing a denominator across photographs.** Independent binary estimates start competing with each other.
- **Recovering a tiny share from a rounded one.** Subtraction can erase a small value that float32 could represent directly.
- **Assuming finite inputs prevent overflow.** The exponential of a moderate finite number can exceed the largest available float.
- **Rejecting every endpoint.** A value sufficiently close to one or zero can round to that endpoint in the output buffer.