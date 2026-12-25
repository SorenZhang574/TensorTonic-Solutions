# Argmin

A clustering model assigns each observation to the nearest center. Once the distances are available, the model needs the identity of the chosen center so it can update the correct cluster. Argmin supplies that identity by locating the first position where the smallest value occurs.

## A distance table gives two answers

Consider a point on a line at coordinate seven. Five candidate centers lie at coordinates ten, four, eight, fifteen and six, in that order. The distance to each center is the absolute difference between its coordinate and seven.

| Center index | Coordinate | Distance |
| --- | --- | --- |
| $0$ | $10$ | $3$ |
| $1$ | $4$ | $3$ |
| $2$ | $8$ | $1$ |
| $3$ | $15$ | $8$ |
| $4$ | $6$ | $1$ |

The smallest distance is one. Two centers achieve it, one to the right of the point and one to the left. Their coordinates are eight and six, but their positions in the supplied list are two and four.

The exercise gives priority to the lower original index, so the output is two. This choice identifies the center at coordinate eight. Choosing the smaller geometric coordinate would favor six and lead to a different cluster assignment.

The distance calculation explains how a vector might arise in an application. The input to argmin already contains the values to compare. Its entries can represent distances, costs, errors or any other ordered scores, and the output refers to their original positions.

## What the index promises

Let $x_i$ denote the float32 input at zero-based position $i$, with $N$ entries in total. The index $k$ selected by argmin satisfies a stronger condition on its left than on its right.

Every position before $k$ must have a strictly larger value. An earlier equal value would deserve priority. Every position after $k$ may have an equal or larger value, since later ties cannot displace the first occurrence.

$$
x_i > x_k \quad \text{for } 0\leq i<k
$$

$$
x_i \geq x_k \quad \text{for } k<i<N
$$

These two statements give a direct way to check an answer. In the distance table, position two has two earlier distances of three, both strictly above one. The later distances of eight and one are both at least one.

Position four also has the smallest value, but an earlier distance of one violates the first condition. The two positions can be distinguished even though looking up their distances alone gives exactly the same number.

The result is one 32-bit integer in the range from zero through $N-1$. A one-entry vector always gives index zero, regardless of the value stored there. With every value equal, the earliest occurrence is also zero.

## Costs can cross zero

Distances are nonnegative, while a cost can be negative when an option includes a credit. Consider the cost vector $(2,-0.25,-5,0,-3)$. Choosing the smallest cost means selecting position two, where the credit is greatest.

The cost closest to zero occurs at position three. A rule based on absolute magnitude would choose that position and overlook a better financial outcome. A rule choosing the first negative value would stop at position one and miss two lower costs.

A few changes show how the ordering works.

- Reducing the cost at position four to negative five creates a later tie, leaving the answer at two.
- Reducing the cost at position one to negative five creates an earlier tie, moving the answer to one.
- Reducing the cost at position four to negative six makes it strictly better than every earlier option, moving the answer to four.

The last change shows why an earlier position has priority only when values are equal. A better cost always takes precedence, even when it appears at the very end of the vector.

## Transformations that preserve the chosen position

Adding the same fee to every option preserves the ordering of exact costs. Multiplying every cost by a positive exchange rate does the same. Equal costs stay equal and lower costs stay lower, so the chosen position remains fixed.

A related property explains why clustering systems can compare squared distances. For nonnegative distances, squaring preserves the order and preserves ties. The original distance vector $(3,3,1,8,1)$ becomes $(9,9,1,64,1)$, with the same first minimum at position two.

This argument relies on the nonnegative domain. Squaring the signed costs of negative five and negative three gives twenty-five and nine. Their order reverses, so applying the same reasoning to arbitrary signed inputs would change the selected option.

Rounding can also collapse two distinct values into one. A transformation that preserves the mathematical order may produce a tie after the transformed numbers are stored at limited precision. The argmin of the supplied array follows the stored readings as they are.

The general lesson is that the answer depends on the order of values and the order of their occurrences. A transformation that keeps both intact leaves the winning index unchanged. Rearranging the input can change the index even when it preserves every numerical value.

## A tie hidden inside one region

Consider six candidate costs $(9,4,4,7,6,8)$ split into two consecutive regions of three. The first region contains the entire tie for the smallest value. The second region's best value is six.

| Region | Lowest cost | Earliest original index |
| --- | --- | --- |
| Positions $0$ through $2$ | $4$ | $1$ |
| Positions $3$ through $5$ | $6$ | $4$ |

The first region must retain position one to give the right answer. A summary containing cost four and position two still describes a real occurrence of the local minimum, but the earliest occurrence has vanished from the information passed onward.

The second region cannot repair this mistake. Its best cost is higher, so any later comparison between the two summaries will choose the first region. The final answer inherits whichever tied occurrence that region preserved.

This is why the tie rule belongs to every level of a reduction. The useful summary of a region consists of its lowest value and the earliest original position achieving that value. Either part alone leaves a later comparison with incomplete information.

The same reasoning applies to groups formed from nonconsecutive positions. A worker might inspect several separated readings. The first value it encounters in its own inspection order could have a larger original index than another equal reading examined later.

## When separate regions tie

Move the second four to the last position, giving $(9,4,8,7,6,4)$. Each region now has a unique lowest cost of four. Their local choices are unambiguous, and the tie remains to be settled when their summaries meet.

The candidate from position one beats the candidate from position five. It does so regardless of which worker finishes first or which candidate appears on the left of a comparison. The original positions supply the ordering.

A useful way to describe the reduction is to order candidates by two keys. The first key is the cost, with smaller costs preferred. The second is the original index, with smaller indices preferred among equal costs. This is called lexicographic ordering, similar to sorting people by surname and then by given name.

There is one preferred candidate for any nonempty group of distinct original positions with ordinary finite costs. Choosing the best candidate from each smaller group and comparing the winners gives the same choice as considering the entire group at once.

To see why, take any discarded candidate. It lost either to a lower cost or to the same cost at an earlier position. That rival remains better even after more candidates enter the comparison. A later winner that beats the rival also beats the discarded candidate.

## The two arrays describe one collection of records

The supplied CUDA arrangement creates one temporary float value and one temporary integer index for each first-stage block. These separate arrays describe corresponding parts of a single candidate record.

Take an input with 780 positions. Each region of 256 positions supplies one candidate, including the shorter final region. Give the regions the following local winners.

| Summary slot | Cost | Original position |
| --- | --- | --- |
| $0$ | $2.5$ | $81$ |
| $1$ | $0.4$ | $507$ |
| $2$ | $0.4$ | $513$ |
| $3$ | $1.2$ | $774$ |

The winning record lives in summary slot one and points to original position 507. The other equal cost occurs at position 513. Both positions lie close to the boundary between two regions.

Within their own regions, the two winners have offsets 251 and one. Ranking those offsets would favor the second region's later occurrence at 513. The original position carries information that a local offset cannot preserve across regions.

There is another way for the record to lose its meaning. Pairing the lowest cost of $0.4$ with the smallest listed position of 81 would create a record that claims the wrong cost for position 81. The two fields must always describe the same original observation.

A later consumer should be able to read the input at the reported index and recover the value that won the comparison. This simple check exposes mismatched fields even when the final index lies within the valid range.

## A short final block and a long final reduction

In the 780-position example, the last block covers only twelve real entries. Its unused thread positions have no input value and no eligible index. An empty position that appears to offer a low cost could incorrectly defeat every genuine option.

A very high finite cost may seem enough to exclude an empty position. There is still a tie to consider when an actual reading equals that upper endpoint. An invented earlier index could then displace the real one. Empty candidates must remain ineligible even at the limits of the value range.

The second launch has a single block of 256 threads. Its input consists of the regional summaries, which can number far more than 256. For a vector with 131073 entries, there are 512 full first-stage regions and one additional region containing a single entry.

That gives 513 summaries to consider. Place the only cost of negative one at the final position and set every earlier cost to zero. The expected result is 131072. The final summary has to participate even though its slot lies beyond the number of threads in the final block.

Now place another negative one at position 100000. The correct answer moves to 100000. Both winning occurrences are beyond the first 256 regions, so seeing only the beginning of the summary arrays would miss the correct cost as well as the correct index.

## Communication can separate a cost from its owner

Inside a block, workers can use shared storage to exchange candidate records. A worker reading a replacement cost before its matching index has become available could observe a combination of old and new fields. Both fields may look individually reasonable while describing different entries.

A collective synchronization point can establish when participating threads have finished a stage of their exchange. The relevant dependency concerns the entire record. A comparison needs the two costs and, if they tie, the corresponding original indices from the same stage.

Between the two supplied launches, the later calculation consumes the summaries produced by the earlier calculation. Their order in the same CUDA stream allows the second stage to see completed first-stage work. The final stage then has its own responsibility for coordinating the records it combines.

This separation helps explain why the original index is carried through temporary storage. The final calculation sees a smaller collection ordered by summary slot. Its purpose is to recover the original choice even after the other readings have been discarded.

## A small difference can settle the choice

For costs of $1$ and $1-2^{-20}$, both numbers can be represented in float32. Displayed to four decimal places, both may look like one. The second value is strictly smaller, so its later position wins.

An approximate tie rule would risk choosing the first cost and would alter the meaning of the operation. Exact repeated readings are different. They make the original index decisive even if the matching occurrences are separated by thousands of positions.

Returning to the nearest centers, equal distances can arise naturally from symmetry. A fixed first-occurrence rule gives the same assignment whenever the ordered list of distances is unchanged. Reordering equally distant centers can then change which physical center receives the observation, exactly as the index-based rule predicts.

## Common mistakes to avoid

- **Choosing the smallest magnitude.** A negative cost can beat a value much closer to zero.
- **Choosing the smallest local offset.** Positions in different regions must be compared in the original coordinate system.
- **Losing a tie inside a region.** Later summaries cannot restore an earlier occurrence discarded locally.
- **Separating a cost from its index.** The winning pair must describe one real input entry.
- **Ignoring late summaries.** A single final block can have many more regional records than participating threads.