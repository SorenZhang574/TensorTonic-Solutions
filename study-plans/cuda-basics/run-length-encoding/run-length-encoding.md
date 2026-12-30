# Run-Length Encoding

A row of pixels may contain a long stretch of one color, a short stretch of another and then a return to the first color. Writing down the color of every pixel repeats information. We could describe each stretch by recording its color once and the number of pixels it covers.

**Run-length encoding** stores one value and a repetition count for each uninterrupted stretch of equal values. Such a stretch is called a **run**. The order of the runs matters because expanding the pairs in sequence should recover the original input exactly.

A GPU can discover many changes in value at the same time. The challenge is to turn those changes into ordered pairs and measure the length of each run, including a run that continues beyond the group of entries currently being examined.

## What makes two entries part of the same run

Consider the seven entries $[6,6,6,-2,-2,6,6]$. The first three sixes form one run. The two negative twos form a second run, and the final two sixes form a third.

| Run in order | Value | Length |
| --- | --- | --- |
| First | 6 | 3 |
| Second | $-2$ | 2 |
| Third | 6 | 2 |

The value six occurs five times overall. A histogram could tell us that total, but it would lose the information that the negative twos came between two different stretches of sixes. Keeping those stretches separate lets us recover the original arrangement.

Each run extends as far as it can while the values stay equal. Splitting the first three sixes into a pair of sixes and a single six would still allow reconstruction, but it would add an unnecessary pair and violate the requirement to encode the entire uninterrupted stretch together.

A value appearing just once also forms a run. For $[6,-2,6]$, each of the three runs has length one. The two sixes remain separate even though there is only one other value between them.

## Reading the output buffer

The exercise reserves the first output slot for the number of runs. Each run then occupies two consecutive slots, with its value first and its length second. For the seven entries above, the meaningful part of the output is

$$
[3,6,3,-2,2,6,2].
$$

The leading three tells us to read three pairs. The next three is the length of the first run. These identical numbers play different roles because of where they appear.

| Slots | Contents | Interpretation |
| --- | --- | --- |
| 0 | 3 | Three runs follow |
| 1 and 2 | $6,3$ | Three copies of six |
| 3 and 4 | $-2,2$ | Two copies of negative two |
| 5 and 6 | $6,2$ | Two copies of six |

The full buffer contains $2N+1$ integers for an input of length $N$. With seven inputs that means fifteen slots. The seven meaningful integers leave eight unused slots, which must remain zero.

Zero can also be a real run value. For $[0,0,-1]$, the meaningful output is $[2,0,2,-1,1]$. Stopping at the first zero would discard the very first pair. The leading run count determines how many pairs belong to the encoding.

## A boundary belongs to two neighboring runs

A new run begins at the first entry and wherever an entry differs from its immediate predecessor. In the seven-entry example, the first negative two appears at position three and the return to six occurs at position five. The starts are therefore zero, three and five.

A start also marks the first position after the preceding run. The negative two at position three tells us that the sixes occupy positions zero through two. There are three of them, given by the difference between the two starts.

| Start | Next boundary | Length |
| --- | --- | --- |
| 0 | 3 | 3 |
| 3 | 5 | 2 |
| 5 | 7 | 2 |

The final boundary is position seven, just beyond the end of the array. It marks where the final run stops without requiring an eighth input value. Subtracting the final start of five gives the last length of two.

A boundary of this kind is called an **exclusive end** because the entry at the end position lies outside the run. Counting from a start $s$ up to but excluding an end $e$ gives exactly $e-s$ entries. This convention handles a single-entry run naturally because its next boundary is one place away.

## Finding changes independently

To decide whether position five starts a run, we need only compare the six there with the negative two at position four. We can make that decision before knowing where the negative twos began or how many runs came before them.

This observation makes parallel boundary detection possible. Mark a run start with one and every continuation with zero. For our example the entries and marks are

| Position | Input value | Start mark |
| --- | --- | --- |
| 0 | 6 | 1 |
| 1 | 6 | 0 |
| 2 | 6 | 0 |
| 3 | $-2$ | 1 |
| 4 | $-2$ | 0 |
| 5 | 6 | 1 |
| 6 | 6 | 0 |

The first position is special because there is no earlier value to compare. Every permitted input contains at least one entry, so position zero always starts a run. Treating an absent predecessor as zero would incorrectly suppress a first run whose value happened to be zero.

All later decisions use actual neighboring entries. The pattern $[1,0,0,1,0,1,0]$ contains three ones, exactly the number of runs. The final boundary at seven helps measure the last length and contributes no extra mark, since there is no additional run there.

## How a start gets its pair number

The start marks are similar to the keep flags in stable stream compaction. We want to retain the marked positions in their original order. For any marked position, the number of earlier marks gives its rank among the starts.

Position zero has no earlier marks and receives rank zero. Position three has one earlier mark and receives rank one. Position five has two earlier marks and receives rank two. A scan of the marks supplies this ordering independently of which thread happens to finish first.

Each rank identifies a pair occupying two slots. Rank zero owns slots one and two, rank one owns slots three and four, and rank two owns slots five and six. The spacing is two because both the value and its count travel together.

An unmarked position can have the same number of earlier marks as a later start. It is part of an existing run and has no pair of its own. Counting every position with that rank as a new pair would generate extra copies and shorten the surrounding stretches.

The rank determines where a pair belongs, while the distance to the next boundary determines its length. These are separate pieces of information. Knowing that a run is third tells us nothing about whether it contains one entry or ten thousand.

## What a thread knows at a change

At a newly discovered start, the value of the new run is immediately available. The same boundary also determines the length of the preceding run if its starting position is known. The length of the new run remains open until another change or the end of the input.

Take the shorter sequence $[9,9,4,4,4,7]$. At position two, the first four establishes that the run of nines had length two. It also identifies four as the next value, but there is still no evidence about how long the fours will last.

Position five supplies the missing boundary. The fours lasted for $5-2=3$ entries. The seven starts a final run there, and the end position six gives that run length one.

This distinction helps explain why determining the correct set of pairs can require more coordination than finding the marks. A thread can recognize a start from two neighboring inputs. Measuring a long run may require information from a distant part of the array.

## When a run crosses a chunk boundary

The supplied launcher starts one block of 256 threads. For a longer input, the block handles successive chunks. The first chunk covers positions zero through 255, and the next begins at 256.

A run of sixes might start at position 254 and continue through position 259. The first different value then occurs at position 260. The complete run has six entries.

| Chunk | Positions containing this run | Entries in this chunk |
| --- | --- | --- |
| First | 254 and 255 | 2 |
| Second | 256 through 259 | 4 |

Position 256 is the first position of a new chunk, but its value matches position 255. It continues the same run. The boundary at 260 gives the correct length of $260-254=6$ only if the original start remains available.

Changing just the value at position 256 can produce a very different result. If it becomes eight and positions 257 through 259 remain six, the original stretch splits into a run of two sixes, a single eight and a run of three sixes. The change creates starts at both 256 and 257.

The first position of each chunk therefore has the same comparison rule as every other position after zero. Its predecessor may belong to a previous chunk, but the two entries are still adjacent in the original input.

## A chunk without any new starts

Consider a longer run beginning at position 250 and ending just before position 530. The first chunk contains six entries of the run. The next chunk, positions 256 through 511, contains 256 more. The third chunk contributes another eighteen before the value changes.

There are no new starts in the entire middle chunk. Its start count is zero, yet all 256 entries contribute to the open run. The complete length is $6+256+18=280$, also equal to $530-250$.

Two kinds of history matter here. The number of earlier starts tells us how many pairs already have a place in the output. The location of the most recent start tells us how far the open run extends. An empty set of new marks leaves the earlier run alive.

A uniform array of 65,536 entries stretches this idea to the full input limit. The first entry supplies the only start. Every later chunk continues that run, and the final boundary supplies a length of 65,536. There is still exactly one pair to report.

## When encoding saves space

For $R$ runs, the meaningful output contains $1+2R$ integers. The leading one accounts for the count, and the remaining terms describe the pairs. The encoded sequence is shorter than the original whenever $1+2R$ is less than $N$.

For the first example, seven inputs produce three runs and seven meaningful output integers. The representation preserves the data but saves no space at that length. A uniform sequence of a hundred values needs only three meaningful integers, while a hundred alternating values require 201.

This explains the buffer capacity of $2N+1$. In the worst case every adjacent pair differs, so every entry begins a run. The allocated storage must accommodate that case even when a typical input uses far fewer meaningful slots.

The launcher clears the supplied output in advance. Leaving unused positions untouched preserves the required zero padding. A compact meaningful prefix can reduce the data a later consumer needs to inspect, although the reserved buffer itself stays the same size.

## Reading and checking the encoded result

Neighboring threads compare overlapping pairs of signed 32-bit inputs. The requests are close together in memory, and the number of comparisons stays much the same whether values are uniform or alternating. The number of pairs to write changes dramatically with the frequency of transitions.

Several checks can distinguish a valid encoding from one that merely has plausible lengths.

- Every reported length must be positive, and all the lengths together must sum to the input size.
- Consecutive reported values must differ because adjacent equal runs would belong to one longer stretch.
- Expanding the pairs in order must reproduce the original values at every position.
- All slots beyond the reported pairs must remain zero, including when the final real value is itself zero.

The first check catches a missing final stretch. The second catches a run split at a chunk boundary. Reconstruction catches a different class of mistakes, such as exchanging the lengths of two runs while preserving their total.

For a final small test, use one entry whose value is zero. The result is $[1,0,1]$. That single case checks the unconditional first start, the end boundary, the order of the pair and the distinction between a real zero and unused space.

## Common mistakes to avoid

- **Combining separated copies.** A return to an earlier value after an interruption begins a new run.
- **Reading before the first entry.** Position zero starts a run without any predecessor comparison.
- **Closing a run at every chunk.** A change of work group has no bearing on whether neighboring values are equal.
- **Adding one to a boundary difference.** The next start is already the first position outside the current run.
- **Using zero as an end marker.** The count identifies the meaningful pairs, and zero is a valid value inside one.