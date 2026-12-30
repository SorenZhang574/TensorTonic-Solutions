# Stable Stream Compaction

A GPU may process thousands of candidates and discover that only a few need more work. Leaving each surviving candidate at its original position creates gaps. A later calculation would have to inspect those gaps just to find the useful entries.

**Stream compaction** gathers the survivors into consecutive positions. The word **stable** means that two surviving items keep their original order, even if the thread handling the later item finishes first. In this exercise a value survives exactly when it is strictly positive.

Deciding which values qualify is a local question. Finding where a qualifying value belongs takes information from earlier positions. A count of earlier survivors provides that information without requiring the threads to write in sequence.

## What the output contains

Take the input $[8,-1,5,0,8]$. The positive values are eight, five and eight, in that order. Both copies of eight survive because each occurrence is a separate item.

The output reserves its first slot for the number of survivors. The qualifying values follow immediately, and every unused position contains zero. Five input entries therefore require six output slots, even though this example keeps just three values.

| Output slot | Contents | Meaning |
| --- | --- | --- |
| 0 | 3 | Number kept |
| 1 | 8 | First survivor |
| 2 | 5 | Second survivor |
| 3 | 8 | Third survivor |
| 4 and 5 | 0 | Unused space |

The complete buffer is $[3,8,5,8,0,0]$. The initial three describes the sequence that follows. It remains separate from the data even when three itself is also a surviving value.

Stability rules out sorting the survivors or gathering equal values together. The five must stay between the two eights. A reader of this result can rely on the candidates appearing in the same relative order as they did before filtering.

## A position is a count of earlier survivors

Give every input a **keep flag** equal to one for a positive entry and zero otherwise. These flags record how much output space each item needs. A survivor takes one position, and a rejected item takes none.

An exclusive prefix sum of the flags counts the ones strictly before each input. Call this count the **rank** of an item among the survivors when it qualifies. Ranks begin at zero.

| Input | Keep flag | Earlier survivors |
| --- | --- | --- |
| 8 | 1 | 0 |
| $-1$ | 0 | 1 |
| 5 | 1 | 1 |
| 0 | 0 | 2 |
| 8 | 1 | 2 |

The first eight has no earlier survivors, so its rank is zero. The five has one earlier survivor and rank one. The final eight has two earlier survivors and rank two. The common value of the two eights has no effect on their ranks.

The negative one and the five both have one earlier survivor. This shared count is harmless because the rejected item has no destination. The five alone owns the next available place in the compacted sequence.

Notice how the count changes. It advances by exactly one after a survivor and stays fixed after every rejection. Even a long stretch of rejected entries cannot create a gap between two survivors.

## From rank to an output slot

For an input at position $i$, let $f_i$ denote its keep flag. Its count of earlier survivors is

$$
r_i=\sum_{j=0}^{i-1} f_j.
$$

At position zero the sum is empty and equals zero. For a qualifying entry, its place in the output buffer is one past its rank because slot zero holds the final count. The five with rank one therefore occupies output slot two.

An inclusive sum of flags counts the current flag as well. At a surviving position that flag is one, so the inclusive sum already equals the output slot. These two interpretations describe the same placement from different starting conventions.

| Survivor | Exclusive rank | Inclusive count and output slot |
| --- | --- | --- |
| First eight | 0 | 1 |
| Five | 1 | 2 |
| Final eight | 2 | 3 |

At a rejected position, the inclusive count refers to how many survivors have appeared so far. A rejected item has no right to write there. For example, the zero after the five has an inclusive count of two. Writing that zero to slot two would erase the five.

The inclusive count at the very end gives the total number of survivors even if the final input is rejected. With $K$ survivors, the occupied data slots are one through $K$, leaving exactly $N-K$ unused slots for an input of length $N$.

## Why the placement is stable

Take any two surviving positions $i$ and $j$ with $i$ earlier than $j$. The count before $j$ includes every survivor before $i$ and also includes $i$ itself. It may include additional survivors between the two.

The rank of $j$ is therefore at least one larger than the rank of $i$. Their output positions are distinct and appear in the correct order. When no other survivor lies between them, the ranks differ by exactly one. This proves both the ordering and the absence of gaps.

The proof relies only on the input flags. The thread handling the last eight can finish before the thread handling the first eight. Once their ranks are known, each writes a separate location and neither needs to move later.

This distinction between determining order and performing writes is useful throughout parallel programming. A dependency in how positions are calculated need not impose a sequence on the physical stores.

## Why a shared counter can scramble the result

An atomic counter can reserve a unique position for each arriving thread. In a histogram, the final count of arrivals is enough to describe a category. In stable compaction, the order in which the reservations happen would also become visible in the output.

Return to the three survivors. The thread holding five might reach the counter first, followed by the thread holding the last eight and then the first eight. The resulting data would be $[5,8,8]$. There are three entries, each value has the correct frequency, and all occupied slots are consecutive.

The answer still violates stability because the five has moved ahead of the first eight. Atomicity can protect a count from lost updates while leaving the order of those updates dependent on scheduling.

A test with all equal positive values could hide this error. Interleaving distinct values and repeated values exposes the ordering requirement. For example, $[7,-2,3,7,0,1]$ must preserve the sequence $[7,3,7,1]$. A count of four alone says little about whether the sequence is right.

## Counting inside a warp

A CUDA warp has 32 threads called lanes. When consecutive lanes represent consecutive input positions, the earlier positions in the warp correspond to lower-numbered lanes. A **warp vote** can represent the decisions of the lanes as a single set of bits, with one bit marking each qualifying lane.

Use the first eight lanes for a small illustration. Their flags in increasing lane order are $[0,1,1,0,0,1,0,1]$. The set bits belong to lanes one, two, five and seven.

| Surviving lane | Earlier set bits | Local rank |
| --- | --- | --- |
| 1 | None | 0 |
| 2 | Lane 1 | 1 |
| 5 | Lanes 1 and 2 | 2 |
| 7 | Lanes 1, 2 and 5 | 3 |

Counting the set bits belonging to earlier lanes gives the same information as an exclusive scan of the flags within that warp. The number of set bits in the entire vote gives the warp's survivor count.

A lane beyond the end of the input has no real value to select. Its contribution to the vote must be zero. An extra set bit could increase the reported count even if no invalid value ever appears among the stored outputs.

The local rank answers only the question of how many qualifying entries came earlier in this warp. Lane one of a later warp might have no earlier survivor nearby and still belong well into the compacted sequence.

## Carrying the count across warps

The supplied block has 256 threads, or eight warps. Give the first four warps survivor counts of three, zero, four and two. The first survivor in each nonempty warp must follow all the survivors from earlier warps.

| Warp | Survivor count | Survivors before this warp |
| --- | --- | --- |
| 0 | 3 | 0 |
| 1 | 0 | 3 |
| 2 | 4 | 3 |
| 3 | 2 | 7 |

The empty second warp contributes no space. The first survivor of warp two has rank three within the block, and the last of its four survivors has rank six. Warp three begins at rank seven.

A thread with local rank one in warp three has eight earlier survivors in the block. Seven came from earlier warps and one came from its own warp. These groups are disjoint, so adding their counts includes every earlier qualifying item exactly once.

The warp totals form another short sequence of counts. Their exclusive prefixes tell each warp where its contribution begins. A warp must be able to rely on the completed counts from earlier warps before treating its local positions as positions within the block.

## One block handling several chunks

The supplied launcher starts a single block even when the input contains thousands of entries. With 256 positions considered together, the same block can work through successive chunks. Each chunk has its own pattern of flags and its own number of survivors.

Say nineteen items survived the first chunk and the first two entries of the next chunk are rejected. The next qualifying item has no earlier survivor within its chunk, yet its overall rank is nineteen. It belongs in output slot twenty, immediately after the earlier nineteen values.

The count of nineteen describes the history before the current chunk. Every warp in that chunk needs the same history. If the chunk contributes seven new survivors, the history for the following chunk becomes twenty-six.

A warp that mistakenly sees twenty-six while still placing the current seven entries would begin too far along the output and leave a gap. A warp that continues to use nineteen in the following chunk could overwrite prior survivors. The transition matters even though only one block is active.

A completely rejected chunk contributes zero and leaves the history unchanged. With 65,536 inputs there can be 256 chunks of 256 positions each. A long sequence of empty chunks must preserve the survivor count from all the earlier work.

## The final part of the buffer

The launcher clears the output before processing. Once the survivors occupy slots one through $K$, every later slot remains zero as long as no extra writes reach it. In the all-rejected case, the count and all $N$ data slots are zero.

At the other extreme, if every value survives, the final value occupies slot $N$. This position exists because the supplied buffer has $N+1$ slots. An array of length one makes both outcomes easy to see. An input of negative four produces $[0,0]$, while an input of six produces $[1,6]$.

The final input in a longer array deserves a similar check. With 257 entries, only the first position of the second chunk contains a real value. If that entry is the only positive value and equals nine, the result begins $[1,9]$ and all remaining slots are zero.

## What the GPU work costs

Each signed 32-bit input needs a read to determine whether it survives. Only the selected values require data writes after the initial clearing, along with the final count. When few entries survive, the compacted sequence can make later processing much smaller even though the filter itself must examine the entire input.

Keeping flags and intermediate counts in registers or shared memory can avoid writing a full temporary array of ranks to global memory. The cost is coordination among the threads sharing those counts. A single block also limits how much of a large GPU can participate at once.

The benefit of compaction depends on the work that follows. If nearly every entry survives, little later work disappears. If a costly calculation needs only a small fraction of the candidates, placing those candidates together can save repeated checks of rejected entries.

## Common mistakes to avoid

- **Treating zero as positive.** A zero occupies no data slot and adds nothing to later ranks.
- **Reserving space by arrival time.** Unique reservations can still put a later survivor ahead of an earlier one.
- **Adding the count slot twice.** A surviving entry's inclusive flag total already gives its physical output slot.
- **Restarting ranks at a boundary.** Earlier warps and earlier chunks both contribute to a survivor's overall position.
- **Including lanes beyond the input.** Only real positive entries can contribute to the count or occupy a data slot.