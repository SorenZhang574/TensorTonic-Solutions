# Argmax

A classifier assigns a score to each label, and the next step needs to know which label to display. The maximum tells us how high the winning score was. Argmax identifies the position that earned it, with the earliest position winning when several labels have exactly the same score.

## An index carries a different kind of information

Consider a model choosing among five sounds. The entries of its score vector follow a fixed label order, so each position identifies a particular sound even if the scores change for every recording.

| Position | Label | Score |
| --- | --- | --- |
| $0$ | Rain | $0.4$ |
| $1$ | Wind | $0.8$ |
| $2$ | Traffic | $0.2$ |
| $3$ | Birds | $0.8$ |
| $4$ | Speech | $0.6$ |

The highest score is $0.8$. Both wind and birds earned that score. Counting from zero, their positions are one and three. The requested answer is the integer one because it identifies the first occurrence of the maximum.

Changing the winning score to $4.7$ at both positions would leave the result unchanged. Exchanging wind and birds in the label list while keeping the scores fixed would also leave the numerical answer at one, although the application would now display a different label.

The output therefore has meaning relative to the original ordering of the input. A later consumer can use it to read the winning score, find a label or select a row in a larger table. Preserving that link to the original order is the main new responsibility of an index reduction.

## Two conditions identify the winner

Let $x_i$ be the float32 score at position $i$ in a vector of length $N$. Let $m$ be the highest score and let $k$ be the index returned by argmax. The first condition is that the score at $k$ equals the maximum.

$$
x_k=m=\max_{0\leq i<N}x_i
$$

The second condition is that every earlier position has a strictly smaller score. In mathematical terms, the required index is the smallest member of the set of positions that achieve $m$.

$$
k=\min\{i \mid x_i=m,\ 0\leq i<N\}
$$

These conditions give a useful way to evaluate a proposed answer. In the sound example, position three passes the first condition and fails the second. Position zero has no earlier rival but fails the first because a larger score exists.

The input always contains at least one reading, so there is a valid winning position. Its index lies between zero and $N-1$. The result buffer has a single 32-bit integer slot, enough for every valid index under the given size limit.

## A candidate needs a score and a position

Consider a group containing three scores $(-2,6,4)$ starting at position forty in a larger input. The group's strongest candidate has score six and original position forty-one. A second group reports score six at position twelve.

Keeping only the two scores would leave an unresolved tie. Keeping only the positions would hide whether they correspond to strong scores. The pair of a score and its original position carries both kinds of information needed to compare candidates.

| First candidate | Second candidate | Preferred candidate |
| --- | --- | --- |
| $(6,41)$ | $(7,90)$ | $(7,90)$ |
| $(6,41)$ | $(6,12)$ | $(6,12)$ |
| $(-3,5)$ | $(-8,1)$ | $(-3,5)$ |

Each pair in the table lists the score first and the original index second. A larger score has priority, even when it occurs much later. The index settles the choice only among equal scores.

The final row shows why starting from a preference for smaller indices would fail. Position one is earlier, but negative eight is a weaker score than negative three. A valid tie rule never turns a lower score into a winner.

## The first position and the first arrival

On a sequential reading from left to right, the first maximum encountered also has the smallest index among maxima. It is easy to carry that intuition into a parallel setting and overlook that several groups may inspect different parts of the array at the same time.

Consider equal top scores at positions twelve, 270 and 900. The group covering position 900 might finish first. Its candidate is a valid local winner, yet it has no claim to the earliest position in the whole input.

A later comparison with position 270 should prefer 270, and a comparison with twelve should prefer twelve. Reversing the order of these comparisons must produce the same answer. The fixed ordering of the input supplies a tie rule that remains meaningful under any completion order.

There is a similar issue inside one group. A comparison tree can bring a later position into its left branch and an earlier position into its right branch. Always accepting the candidate presented first on equal scores would silently attach the answer to the arrangement of the tree.

A useful question at every comparison is whether exchanging the two candidates would change the chosen original position. With distinct scores, the stronger score wins either way. With equal scores, the earlier original position wins either way.

## Why local winners can stand for whole groups

Split the sound scores into two groups, the first containing positions zero through two and the second containing positions three and four. The first group reports $(0.8,1)$ and the second reports $(0.8,3)$. Their comparison gives the original answer of one.

Now place positions zero through three together. The first group contains both tied scores. If it keeps only the later occurrence, the remaining group contains just speech and has no way to restore the lost position one.

The local rule therefore matters even when the final comparison handles ties correctly. Every group summary must stand for the best candidate in that group under the full ordering. A discarded earlier winner cannot be reconstructed from an equally high score at another position.

The reason one representative is enough follows from the two ways a candidate can lose.

- A candidate beaten by a higher score cannot be the global winner because a stronger real score already exists.
- A candidate beaten by an equal score at an earlier position cannot be the required winner because that earlier position remains a valid rival.

If a surviving candidate later loses, the new winner is preferred to every candidate already eliminated by that survivor. This property is called transitivity. It lets the comparison be grouped into a reduction without changing the final choice.

## Keeping the original coordinate through two stages

The supplied CUDA arrangement uses blocks of 256 threads to examine the original vector. Each block has a place to record a winning score and a corresponding index. A second launch examines these summaries and produces the final integer.

Take a vector with 600 entries. Most scores are negative ten, with a few higher readings placed in separate regions. The first region's best score is four at position 240. The next two regions each have a score of nine.

| Summary position | Original region | Winning pair |
| --- | --- | --- |
| $0$ | $0$ through $255$ | $(4,240)$ |
| $1$ | $256$ through $511$ | $(9,450)$ |
| $2$ | $512$ through $599$ | $(9,514)$ |

The final answer is 450. Several other numbers describe the winning candidate correctly in their own coordinate systems. Its score is nine, its summary sits at position one, and its distance from the start of its block is 194.

Only 450 identifies the correct entry in the original vector. The rival at position 514 lies just two places from the beginning of its own block. Comparing the local distances of 194 and two would incorrectly favor the later occurrence.

The temporary arrays keep scores and indices in corresponding positions. A score at summary position one must describe the same original reading as the index at summary position one. Combining the winning score of nine with the earlier block's index of 240 would create a candidate that never existed.

## The second stage can have more summaries than threads

The second launch has one block of 256 threads. For a short input that may appear generous. For a long input, the number of first-stage blocks can itself exceed 256.

At a length of 65536, exactly 256 full groups of 256 readings cover the array. Adding one more reading creates a new group and a 257th summary. That extra summary can carry the strongest score in the entire vector.

Consider an input of length 65537 with every score equal to three except the final score of eight. The correct answer is 65536. The last first-stage block has just one real reading, and the final stage has more summaries than thread positions.

A final stage that represented only the first 256 summaries would see a uniform set of threes and could return zero. The output would be a valid index pointing to a real reading, yet a higher score would exist beyond its coverage.

At the maximum input length of ten million, there are 39063 first-stage summaries. A single final block must account for that full collection. A thread can represent several summaries, just as a group can represent many original readings. The count of available threads places no bound on the number of candidates the mathematical result must cover.

## Empty positions have no original index

A partly occupied block contains thread positions beyond the input length. These positions have neither a score to read nor an original label to select. A candidate representing an empty position must lose to every real candidate.

For ordinary finite scores, a very low score can stand in for the absence of a competitive value. With argmax, equality at the lower endpoint introduces a subtlety. A real input can have exactly the same score as a finite placeholder.

Consider a final block containing one real score at position 512, equal to the lowest finite float32 value. An empty candidate assigned the same score and position zero would appear preferable under the tie rule. Its original position would be fictitious for that group.

This illustrates why a value that is harmless for a maximum reduction can still be ambiguous for argmax. The candidate's eligibility depends on the origin of its position as well as the score. Every genuine group winner should be traceable to an actual entry in that group's region.

## Equal scores and nearby scores

The first-position rule applies to equal input scores. Two displayed scores may look identical after rounding while their stored float32 values remain distinct. A higher stored score wins even when the difference is small.

Take scores of $1$ and $1+2^{-20}$. Both are representable in float32. A display limited to four decimal places would show both as $1.0000$, yet the second score is larger and position one wins.

Treating values within an arbitrary tolerance as ties can also make comparisons inconsistent. One score might be close to a second and the second close to a third while the first and third differ by more than the chosen tolerance. Different groupings could then disagree about which positions are eligible for a tie.

An actual equality of stored values is simpler. Two identical scores at different positions have a definite order by original index. This preserves a consistent comparison even when the tree combines groups in an unfamiliar order.

## Following the winner through a change

Start with all scores equal. Every position achieves the maximum and the result is zero. Raise just the final score by one representable amount and the winner moves to the last position, regardless of the number of blocks.

Raise a middle score to the same new level. The winner moves to the middle position because the final score now has an earlier equal rival. Raising an even earlier score to a slightly lower level leaves the middle winner unchanged.

These changes separate three questions about a result. Did the strongest score survive, did its original position survive with it, and did an earlier equal occurrence take priority? A correct integer answer depends on all three.

## Common mistakes to avoid

- **Returning the score itself.** The output identifies a position in the original vector.
- **Confusing arrival with position.** The earliest completed block may contain the latest occurrence of the maximum.
- **Settling ties only at the end.** A local comparison can permanently discard the earliest winning occurrence.
- **Reporting a summary position.** The winning record carries an original index distinct from its temporary location.
- **Limiting the final comparison to 256 summaries.** A longer vector can place the only highest score in a later group.