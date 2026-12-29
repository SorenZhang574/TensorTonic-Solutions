# Parallel Prefix Sum

A **prefix** is the part of an array from its first element through a chosen position. If the entries record changes in a balance, the sum of a prefix tells us the balance after one particular change, starting from zero. A list of these sums shows the entire history, including moments when the balance fell.

A reduction gives one total for the whole array. A **scan** keeps the total at each position. The final entry agrees with a reduction, but the earlier entries can answer questions that the final total alone cannot. One useful example is assigning space to several items whose sizes differ.

On a GPU the interesting question is how a thread near the end can learn about all the earlier values without waiting for every earlier thread to finish in sequence.

## Inclusive and exclusive sums

An **inclusive** scan counts the current element. An **exclusive** scan stops just before it, so its first sum is zero. The difference is easiest to see by following both conventions over the same changes.

| Input | Inclusive sum | Exclusive sum |
| --- | --- | --- |
| 2 | 2 | 0 |
| 5 | 7 | 2 |
| $-3$ | 4 | 7 |

The final inclusive sum drops from seven to four because the current change is negative. The exclusive sum at that position still records seven, the balance just before the change. Each row's inclusive sum equals its exclusive sum plus the current input.

This exercise asks for inclusive totals. With entries $x_0$ through $x_{N-1}$, the result $y_i$ at position $i$ is

$$
y_i=\sum_{j=0}^{i}x_j.
$$

The first answer equals the first input even when that input is negative. The last answer includes all $N$ entries. A zero in the input repeats the preceding total, so two equal neighboring outputs can be entirely correct.

There is also a useful way to read the result backwards. For every position after the first, the difference between consecutive inclusive totals recovers the current input. In the table, $7-2=5$ and $4-7=-3$. This checks every transition in a scan, including transitions across boundaries in the GPU work.

## Using a scan to assign space

Three threads need to write two, five and three values into a common array. Their lengths are known, but the second thread needs to know where the first thread's range ends. The third thread needs the combined length of both earlier ranges.

The exclusive sums $[0,2,7]$ give the starting positions. The inclusive sums $[2,7,10]$ give the first position after each range. Their difference recovers each length.

| Thread | Slots owned | First slot after the range |
| --- | --- | --- |
| First | 0 through 1 | 2 |
| Second | 2 through 6 | 7 |
| Third | 7 through 9 | 10 |

Once the threads know their ranges, the third can write first without taking space from either earlier thread. The scan has converted a dependency about placement into separate ranges that can be filled independently.

A length of zero would give equal starting and ending positions, naturally describing an empty range. Negative values would have no meaning as lengths, but they remain valid inputs to the running-total problem. The interpretation of a prefix depends on what the numbers represent.

## The dependency in a running total

A familiar way to maintain a balance is to add each new change to the previous balance. For four inputs $[4,2,3,1]$, this produces four, then six, then nine, then ten. The fourth calculation needs the third answer, which needs the second, which needs the first.

Giving those four positions to four threads does little by itself. If every thread waits for the previous answer, there is still a chain of four dependent calculations. At the other extreme, each thread could add its entire prefix independently. That gives the last thread four inputs to sum and repeats much of the work already done for earlier positions.

For a thousand entries, independently reading every prefix would involve $1+2+\cdots+1000=500{,}500$ input visits. Many of those visits describe the same short groups of values. The opportunity for parallel work lies in building those short sums together and using them to form longer ones.

Integer addition here is **associative**, meaning we can change the grouping without changing the result. The final total of the four inputs can be written as $(4+2)+(3+1)$. The two parenthesized sums are independent and can be ready at the same time.

## How far a partial sum reaches

For a scan, we need a useful group ending at every position. Think of each partial sum as carrying a description of the consecutive input positions it covers. Initially every position knows just its own value.

In one round, each position combines its value with its immediate predecessor when one exists. The first position has no predecessor and keeps four. The next three calculations give $2+4=6$, $3+2=5$ and $1+3=4$.

| Position | Original value | After one round |
| --- | --- | --- |
| 0 | 4 | 4 |
| 1 | 2 | 6 |
| 2 | 3 | 5 |
| 3 | 1 | 4 |

The two fours in the last column have different histories. The first covers only position zero. The last covers positions two and three. Equal numbers can represent different ranges, which is why tracking coverage is more informative than looking at the totals alone.

The last position now needs the first two inputs. Their sum of six is available two places earlier. Combining that six with the last four gives ten. The third position holds five for positions one and two, so it needs only the four at position zero to reach nine.

The first two positions already cover everything through their own endpoints. They keep their totals. The whole progression is

| Stage | Totals |
| --- | --- |
| Original entries | $[4,2,3,1]$ |
| Groups reaching back one place | $[4,6,5,4]$ |
| Groups reaching back two more places | $[4,6,9,10]$ |

Every combination joined neighboring ranges without a gap or overlap. Combining the last four with the five immediately before it would have counted position two twice and missed the beginning. The distance between partners grows because the ranges represented by the numbers grow.

## Why a round needs a consistent starting point

The first round relies on the original entries being available to every reader. Consider what happens if the thread at position one replaces its two with six before the thread at position two reads it. The latter now combines three with six and gets nine instead of five.

Nine looks convincing because it happens to be the correct final answer at that position. Yet the next round expects a sum covering only positions one and two. Adding the four at position zero again would produce thirteen. The error appears later than the read that caused it.

Shared memory lets threads in a CUDA block exchange these partial sums. The important condition is that every reader for a round sees values representing the same stage. Threads need a clear separation between using the previous stage and making replacements visible to other readers.

This is a timing issue as well as an arithmetic issue. Running the same calculation repeatedly might expose different results if some readers sometimes arrive before a replacement and sometimes after it. A reliable scan gives the same integer totals regardless of how the threads are scheduled.

## Growing beyond four positions

After the first round a partial sum covers up to two consecutive inputs. After the next it covers up to four. Another round extends the reach to eight. Near the beginning the range stops at position zero because there is nothing earlier to include.

For six inputs, the last position can hold a group covering positions two through five after two rounds. The earlier group ending at position one covers only zero and one. Joining those groups gives all six inputs even though the longer reach could accommodate eight.

This explains why a power of two is convenient for describing the rounds but unnecessary for the input length. The current group may end before the full reach of a round, and missing entries contribute nothing.

Eight doublings take a reach of one to 256. In a group of 256 positions this reduces the number of dependent stages substantially compared with passing a running total from neighbor to neighbor. The tradeoff is that many positions perform additions during each stage.

A tree of disjoint groups offers another way to share sums. Its early stages build totals for pairs, then larger groups. To recover all prefixes, information about preceding groups must also travel back toward the individual positions. Such a design can reduce repeated arithmetic while introducing a different pattern of coordination.

## A local prefix and its missing history

The supplied launch groups consecutive entries into blocks of up to 256. A block can compute prefixes for its own entries, but the first entry of a later block has a history extending beyond that block.

Use smaller groups for a hand calculation. The first group contains $[5,4,3]$, the second contains $[-2,1,-4]$, and the third contains $[6,0,-3]$. Their totals are twelve, negative five and three.

| Group | Prefixes within the group | Prefixes in the full array |
| --- | --- | --- |
| First | $[5,9,12]$ | $[5,9,12]$ |
| Second | $[-2,-1,-5]$ | $[10,11,7]$ |
| Third | $[6,6,3]$ | $[13,13,10]$ |

Every answer in the second group is missing the same twelve. Every answer in the third is missing seven, the sum of twelve and negative five. The first local six in that group becomes thirteen, and the zero that follows keeps the total at thirteen.

The missing amount is the sum of **all earlier groups**. Looking only at the immediately preceding group would give negative five for the third group's adjustment, turning its first six into one. Including the current group's total would also be wrong because its local prefixes already account for the relevant current entries.

There is a familiar structure in those missing amounts. For group totals $[12,-5,3]$, the adjustments are $[0,12,7]$. They form an exclusive scan of the group totals, even though the requested answer for the original entries is inclusive.

## Coordination across blocks

CUDA may run blocks in any order. A block with a larger position in the array can start before one responsible for earlier entries. A barrier inside the later block only coordinates the threads belonging to that block.

This matters whenever a calculation depends on summaries produced elsewhere. A group total has to be complete before another group can rely on it. A later kernel in the same CUDA stream can consume results from a completed earlier kernel, providing a boundary between stages of work across the grid.

The maximum input length here is 65,536. At 256 entries per group there are at most 256 group totals. This smaller collection represents all the information about preceding groups needed to correct local prefixes. Individual values inside earlier groups no longer need to be inspected once their totals are known.

A partially filled final block still contributes a total for its valid entries. Positions beyond the end have no output destination. A thread without an input may still be involved in collective work, and zero is the neutral contribution for a missing integer.

## Checking both work and correctness

Reading one signed 32-bit integer and writing one signed 32-bit total accounts for eight bytes per position before intermediate traffic. Keeping a group's changing partial sums in on-chip storage can avoid repeated trips to global memory. Exchanging summaries across groups adds traffic, so the number of stages alone cannot predict running time.

The input bounds also make exact reasoning possible. Even if all 65,536 inputs have magnitude one thousand and the same sign, the largest possible prefix magnitude is 65,536,000. That fits comfortably in a signed 32-bit integer.

A few input patterns isolate different parts of the calculation.

- An array of ones should produce consecutive integers starting at one, including 257 at the first position of the second full group.
- A single negative entry followed by zeros should remain visible in every later prefix, including those several groups away.
- Alternating positive and negative copies of the same magnitude should repeatedly return the balance to zero.

For a long irregular input, checking the first total and the differences between adjacent totals verifies the whole sequence. Checking only the final sum can miss misplaced or repeated intermediate results.

## Common mistakes to avoid

- **Starting the inclusive output at zero.** The first position already includes the first input.
- **Combining overlapping ranges.** Each earlier entry belongs exactly once in the prefix ending at a given position.
- **Mixing stages of a round.** A value replaced too early can cause another thread to count part of the input twice.
- **Using only the previous block total.** Later groups need the combined contribution of every group before them.
- **Assuming block order implies completion.** A block's position in the array gives no guarantee about when its totals become available.