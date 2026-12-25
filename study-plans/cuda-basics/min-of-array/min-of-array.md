# Min of Array

A **minimum reduction** finds the smallest value in an array by letting groups of threads compare different parts of it independently. For an array of travel times, the minimum tells us whether any route can meet a deadline. The identity of that route is a separate question.

## A deadline gives the minimum a practical meaning

Take four travel times of $18.5,12,16,14.5$ minutes. A deadline of fifteen minutes is achievable because at least one route takes less time. A deadline of eleven minutes is impossible because every route takes longer.

The boundary between those answers is twelve minutes. That value is the **minimum**, the smallest time that actually occurs in the array. It gives enough information to answer every question of the form “Can at least one route finish within this amount of time?”

Let $x_i$ denote the float32 reading at position $i$ of the input vector. There are $N$ positions, numbered from zero. The result $m$ is

$$
m=\min_{0\leq i<N} x_i.
$$

For any proposed deadline $t$, at least one reading is at most $t$ exactly when $m\leq t$. A proposed answer below every observed time would promise deadlines that no route can meet. A proposed answer above the true minimum would rule out deadlines that are actually possible.

This interpretation gives two ways to check a candidate. Find a reading that achieves it and look for any reading that beats it. A valid minimum has at least one match and no smaller rival.

## A small value can carry more information than an average

Consider three neighborhoods with different numbers of available routes. The routes in one neighborhood are consistently fast, while another has a single unusually quick connection among several slow choices.

| Neighborhood | Travel times | Fastest time |
| --- | --- | --- |
| Riverside | $11,12,13$ | $11$ |
| Market | $24,7,26,19$ | $7$ |
| Station | $9.5,10.5$ | $9.5$ |

Riverside has an average of twelve minutes and Market has an average of nineteen. Choosing the neighborhood with the better average would miss the fastest individual route. Station has an even lower average of ten and still cannot beat the seven-minute route.

The three local minima tell a different story. Seven is smaller than both eleven and nine and a half. Any route discarded within Market took at least seven minutes, and every route in the other neighborhoods took at least its own neighborhood's fastest time.

This gives a reason to summarize a region using one number. For a question about the best achievable time, all routes slower than a known local route can be eliminated. Their count, average and total have no further influence on the answer.

A large neighborhood receives no extra weight for offering more routes. One excellent route from a tiny neighborhood can beat thousands of slower choices. That distinction is important when the final region of a CUDA grid contains only a handful of readings.

## What happens when the input changes

The minimum responds asymmetrically to changes. Making a slow route slightly slower leaves the best time untouched. Making the fastest route slower may reveal a different winner, and the original minimum alone cannot tell us what that new winner will be.

Return to the three neighborhoods. The current winner takes seven minutes and the next fastest route takes nine and a half. Consider changing one reading at a time.

| Change | New minimum | Reason |
| --- | --- | --- |
| $26$ becomes $20$ | $7$ | A slower route remains slower |
| $13$ becomes $6$ | $6$ | A new route beats seven |
| $7$ becomes $8$ | $8$ | The same route still wins |
| $7$ becomes $15$ | $9.5$ | Station now has the best time |

Adding a new route is simpler than removing the winner. The best time after an addition is either the previous best time or the new reading. No discarded route can suddenly become better than both.

This gives a useful property of a running minimum. As more readings become available, the best known time can only decrease or stay fixed. Removing or changing an existing reading is a different operation because it can invalidate the evidence behind the current best time.

The array in this exercise is read as a fixed collection. Each additional group contributes evidence about the same population of values, so the running candidate should never increase as groups are incorporated.

## Zero can be an impossible travel time

The four original travel times were all positive. Starting a comparison with zero would declare an instantaneous journey better than every available route. Zero would survive the whole calculation even though the data contains no such choice.

An empty region needs a candidate that cannot defeat any real reading. For a minimum over finite float32 values, the largest finite float32 value has this property. Call it $H$, approximately $3.4 \times 10^{38}$. Every finite reading $a$ satisfies

$$
\min(H,a)=a.
$$

This makes $H$ an identity for the minimum over the finite range. The supplied initialization gives the result this value before the input groups begin their work. The large starting value represents the absence of any better known candidate.

Using an ordinary large number such as one million would work only while some input stayed at or below that number. An array containing two million and three million would leave the invented one million ahead of both actual values.

The finite upper endpoint itself can occur in the data. If every reading equals that endpoint, the correct numerical answer equals the initial candidate. A one-element output storing the value has no need to distinguish among multiple equal occurrences.

## Signed readings use ordinary numerical order

Travel times make the danger of zero particularly clear, but the exercise also accepts negative readings. A useful signed quantity is the time relative to a target. A route arriving four minutes early has a value of negative four, while a route arriving three minutes late has a value of positive three.

For the deviations $(3,-4,1,-0.5)$, the minimum is negative four. It represents the earliest arrival relative to the target. Negative one half is closer to the scheduled time, which would matter for a different question about the smallest absolute error.

Three different summaries can easily be confused in this example.

- The smallest signed deviation is negative four, the earliest arrival.
- The smallest magnitude is one half, the distance of the closest arrival from the target.
- The position of the earliest arrival is one, counting the first entry as position zero.

The requested output holds the first of these quantities in a float32 slot. The position is useful for identifying the route, while the value directly answers questions about how early a route can arrive.

Subtracting the same target from every travel time preserves their order. The shortest time becomes the smallest deviation. This simple transformation lets an all-positive example become a signed example without changing which underlying route wins.

## Turning many readings into a few candidates

The supplied CUDA launch groups 256 threads per block. A vector of 769 readings spans three complete regions of 256 positions and one region containing a single reading. The last valid position is 768.

Give every reading in the first three regions a value of forty except for a twelve somewhere in the second region. Let the final reading be eight. The four regional minima are forty, twelve, forty and eight.

The smallest result among the first three regions is twelve. The single reading in the fourth region improves it to eight. The 255 extra thread positions in that last block have no reading to contribute and no valid address to inspect in the input.

Moving the eight to position 767 and replacing the last reading with forty leaves the mathematical answer unchanged. It changes which block has responsibility for preserving the eight. Moving it back again isolates the transition between a full region and a partial one.

Inside a block, several workers can compare disjoint groups at the same time. The minimum of two groups is the smaller of their two local minima. This reduction rule can be applied repeatedly until one candidate represents the entire block.

The local result represents all the readings covered by the block. It should be ready before another worker treats it as a complete summary. Reading an unfinished candidate can eliminate a region before its best reading has reached the comparison.

## Comparing candidates across a grid

A block has shared storage available to its own threads. A synchronization point for that block can establish that all participating threads have reached a particular stage. Other blocks have separate shared storage and can still be working through earlier comparisons.

The output is a single location visible across the grid. Correctly incorporating a new candidate depends on the value already present at the moment the change takes effect. There is a risk when a worker bases its decision on an observation made earlier.

Consider a shared best time of thirty. One group has found eighteen and another has found nine. Both see thirty and both conclude that their own route is better. The nine arrives first, followed by the eighteen that was approved against the older observation.

The visible history is thirty, nine, eighteen. The rise from nine to eighteen violates the property of a running minimum. A valid route taking nine minutes was already known, and adding another choice cannot make that route disappear.

An atomic comparison and update is a way of making a shared decision take effect indivisibly relative to competing changes. The important guarantee is that a stale observation cannot authorize replacement of a newer, better candidate. A worker whose earlier observation is obsolete must respect the current best value.

Many groups can discover the same minimum. For the value alone, accepting either equal candidate has the same numerical effect. No information about the order of their discovery needs to survive.

## Precision affects the readings before comparison

The minimum selects a value that is already present. Combining two finite candidates requires an ordering decision and introduces no new rounded sum or product. The precision of the original readings can still influence which differences are visible.

Near $16777216$, adjacent float32 values in the increasing direction are separated by two. A measurement of $16777217$ can round to $16777216$ under the usual round-to-nearest rule. Two distinct original measurements may therefore appear equal in the input buffer.

The reduction operates on the values it receives. A distinction lost before the readings entered the buffer cannot be recovered by a more elaborate comparison. Conversely, two distinct representable values need no arbitrary tolerance to decide which is smaller.

Using the stored binary pattern as an ordinary integer introduces another hazard. For negative floats, a larger magnitude generally corresponds to a larger exponent field even though the numerical value is smaller. Negative sixteen must beat negative two in a minimum comparison.

These observations help separate the role of representation from the role of arithmetic. The operation should preserve the ordering of the supplied floating-point readings, including when the best signed value has a larger absolute magnitude than its competitors.

## Testing a minimum through a threshold

Return to the deadline interpretation with the vector $(13,8,8,21)$. A deadline of eight is achievable twice. A deadline just below eight is beyond the reach of every route. The minimum is eight regardless of which equal route was examined first.

Remove one of the eights and both deadline answers stay the same. Remove the remaining eight and the minimum rises to thirteen. This is why repeated winners can hide an omitted region, while a single unique winner makes that omission visible.

A useful larger example gives every region a time of twenty and inserts a single time of five. Moving the five between the first position, the last full region and the final real position should leave the threshold at five. Removing it should restore twenty.

A one-element array is the limiting case. That single reading sets the threshold by itself, whether it is a very large positive time, zero or a negative deviation. Every other thread position in the block represents no additional choice.

## Common mistakes to avoid

- **Giving an empty region a zero.** Positive readings would lose to a value that never occurred.
- **Choosing the closest value to zero.** The smallest signed deviation can have the largest absolute magnitude.
- **Discarding a small region.** The last real reading has the same opportunity to win as any other.
- **Letting the running minimum rise.** A delayed update can erase a better result discovered by another group.
- **Treating nearby readings as equal.** Distinct representable float32 values have a definite numerical ordering.