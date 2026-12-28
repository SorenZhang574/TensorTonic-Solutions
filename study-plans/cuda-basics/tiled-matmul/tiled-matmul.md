# Tiled Matrix Multiplication

A row of the left matrix participates in every answer along an output row. A column of the right matrix participates in every answer down an output column. When neighboring GPU threads compute these answers separately, they often request the same input numbers over and over.

**Tiling** organizes the calculation so a group of threads can reuse those numbers. A block works on a small rectangle of the output, called a tile. The threads bring pieces of both inputs into shared memory, where the whole block can read them while forming its dot products.

The mathematical product stays the same. The new challenge is deciding when a piece of input is ready to use and when the block can safely replace it with another piece. A small multiplication shows why those two moments are different.

## Where the reuse comes from

Take a matrix $A$ with two rows and three columns and a matrix $B$ with three rows and two columns.

$$
A=\begin{bmatrix}
2 & 1 & 3\\
4 & 0 & 5
\end{bmatrix}
$$

$$
B=\begin{bmatrix}
1 & 6\\
2 & 7\\
3 & 8
\end{bmatrix}
$$

The upper left answer is the dot product of the first row of $A$ with the first column of $B$. It equals $2\cdot1+1\cdot2+3\cdot3=13$. The upper right answer uses the same row with the second column, giving $2\cdot6+1\cdot7+3\cdot8=43$.

The lower answers use a different row of $A$ but the same two columns of $B$. They are nineteen and sixty-four. The complete result is

$$
C=\begin{bmatrix}
13 & 43\\
19 & 64
\end{bmatrix}.
$$

Follow the three in the first row of $A$. It contributes nine to the upper left and twenty-four to the upper right. Follow the eight in the second column of $B$. It contributes twenty-four to the upper right and forty to the lower right. Each number serves two answers, and its partner depends on which answer is being computed.

## Splitting a dot product into pieces

A dot product adds products over a shared dimension. If $A$ has shape $(M,K)$ and $B$ has shape $(K,N)$, then $K$ is the number of terms in each answer. The output has $M$ rows and $N$ columns.

$$
C_{i,j}=\sum_{k=0}^{K-1} A_{i,k}B_{k,j}
$$

The output coordinates $i$ and $j$ stay fixed while the shared coordinate $k$ moves through the corresponding row and column. We can divide that sum into consecutive pieces and add the partial totals.

Use a tile width of two just for the small example. The first piece covers shared positions zero and one. The second covers position two. The partial results for all four answers are

| Answer | First two products combined | Last product |
| --- | --- | --- |
| Upper left | 4 | 9 |
| Upper right | 19 | 24 |
| Lower left | 4 | 15 |
| Lower right | 24 | 40 |

The upper right answer, for example, has a running total of nineteen after the first piece. It must keep that nineteen while the inputs for the final product arrive. The answer belongs to the same thread throughout, even though the numbers that thread reads change from one piece to the next.

## Which input rectangles belong together

For the first piece of the example, the block needs the first two columns of $A$ and the first two rows of $B$. These contain all the partners for shared positions zero and one.

$$
A_{\text{first}}=\begin{bmatrix}
2 & 1\\
4 & 0
\end{bmatrix}
\qquad
B_{\text{first}}=\begin{bmatrix}
1 & 6\\
2 & 7
\end{bmatrix}
$$

Moving to the next piece advances horizontally through $A$ and vertically through $B$. The output tile stays in place. Moving horizontally through both inputs would change which output columns were being computed and pair entries belonging to different shared positions.

For a larger example, focus on the output tile covering rows sixteen through thirty-one and columns thirty-two through forty-seven. During the piece for shared positions sixteen through thirty-one, the required rectangles have the following coordinates.

| Matrix | Rows | Columns |
| --- | --- | --- |
| $A$ | 16 through 31 | 16 through 31 |
| $B$ | 16 through 31 | 32 through 47 |
| $C$ | 16 through 31 | 32 through 47 |

During the next piece, the columns of $A$ and the rows of $B$ both advance to thirty-two through forty-seven. The rows of $A$ and columns of $B$ remain attached to the chosen output tile. This distinction keeps the block working on the same collection of answers.

## What shared memory provides

Shared memory is a small storage area on the GPU accessible to the threads of a block. A value placed there by one thread can become an input to several other threads in the same block. A register, by contrast, holds a thread's own working value, such as a running dot product.

The exercise uses sixteen by sixteen threads per block. A full output tile therefore contains 256 answers. For one complete piece along $K$, the block needs a sixteen by sixteen rectangle from each input. Together the two rectangles contain 512 float32 values, occupying 2048 bytes of shared storage.

Each element of the left rectangle belongs to one row and one shared position. Sixteen output columns in that row can use it. Each element of the right rectangle belongs to one column and one shared position. Sixteen output rows in that column can use it.

The arithmetic for this piece includes $256\cdot16=4096$ products. Reading two operands separately from the original arrays for every product would amount to 8192 logical operand reads. The two shared rectangles can supply those operands after 512 input values have been brought into the block.

This factor of sixteen describes reuse inside a full tile. It does not predict an exact speedup. Caches may already serve repeated accesses, and cooperative loading, synchronization and shared-memory reads have their own costs.

## Why the block waits twice

During a cooperative load, different threads are responsible for different parts of a rectangle. A thread can finish placing its own values into shared memory before a neighboring thread has placed the value it needs. Reading immediately could give it an old or undefined number.

A **block barrier** is a point where participating threads wait for the block to reach the same stage. The first required barrier separates filling the two rectangles from reading them for the dot products. Once the block has completed that handoff, the contributions in shared memory are ready for their consumers.

A different risk appears near the end of the piece. One group of threads might finish its products quickly and begin filling the same storage with the next rectangles. Another group could still need the old values for its final products.

| Moment | Risk without coordination |
| --- | --- |
| After loading | A reader can arrive before a needed value is available |
| After accumulation | A writer can replace a value while another thread still needs it |

The second required barrier separates the last reads of the current piece from any reuse of its storage. Waiting only after loading solves the first timing problem and leaves the second one open.

A small input with a single piece may never expose an early replacement because there is no next piece. Testing with a shared dimension larger than sixteen makes the transition between pieces part of the computation.

## A final piece shorter than sixteen

Take $K=19$. The first piece covers positions zero through fifteen, leaving positions sixteen, seventeen and eighteen. The shared rectangles have space for sixteen positions even in the last piece. Only three of those positions correspond to real products.

The mathematical sum can be extended with zero products without changing its value. The required convention fills out-of-range input locations in shared memory with zero. Every row and column can then participate in the same fixed-size calculation.

Return to the teaching example with a piece width of two. Its final piece has one real shared position and one absent position. The padded rectangles are

$$
A_{\text{last}}=\begin{bmatrix}
3 & 0\\
5 & 0
\end{bmatrix}
\qquad
B_{\text{last}}=\begin{bmatrix}
3 & 8\\
0 & 0
\end{bmatrix}.
$$

The upper right contribution is $3\cdot8+0\cdot0=24$. If the unused positions retained the previous piece's one and seven, that same calculation would add an unwanted seven. Leaving a location untouched can therefore produce a plausible number inherited from earlier work.

Padding belongs to the temporary rectangles. The original input buffers contain only their actual matrix elements, so an absent element has no valid global address to read.

## Threads at the edge of the output

Partial output tiles raise a separate question. Take $M=18$, $N=17$ and $K=32$. The bottom right block covers two valid rows and one valid column. Only two threads have final answers to write, but the input rectangles for those answers still span sixteen shared positions per piece.

The two rows of $A$ need thirty-two real values per piece. The single column of $B$ needs sixteen. A thread outside the valid output columns can still help supply an entry of a valid left row. A thread outside the valid output rows can still help supply an entry of the valid right column.

For example, consider the local position at row zero and column five of this block. Its proposed output column is twenty-one, outside the seventeen-column result. Yet the sixth shared position in the first valid row of $A$ is needed for the answer at output row sixteen and column sixteen.

The block's responsibilities therefore separate into three questions.

- Does the proposed left input belong to a real row of $A$ and a real shared position?
- Does the proposed right input belong to a real shared position and a real column of $B$?
- Does the final answer belong to a real row and column of $C$?

The answers can differ for the same thread. Keeping the block together through its cooperative work and both barriers preserves the contributions needed by the surviving outputs. Only valid output positions have a destination in the supplied result buffer.

## Global row lengths and local row lengths

All three original matrices use row-major storage. A row of $A$ contains $K$ elements, while a row of $B$ and a row of $C$ each contain $N$. The temporary rectangles have sixteen columns regardless of the widths of the original matrices.

For $K=35$ and $N=21$, moving down one row in $A$ crosses thirty-five elements. The same movement in $B$ crosses twenty-one. Once those values are placed in a sixteen-wide rectangle, the distance down one local row becomes sixteen.

This distinction also explains a useful memory access pattern. Neighboring threads can bring in consecutive entries along rows of both original matrices. Later, a thread needs a column of the right rectangle for its dot product. Shared memory makes the cooperatively collected values available in that different order without fetching each column separately from the original buffer.

A block's shared storage belongs only to that block. Adjacent output tiles may need the same original input rectangle, but one block cannot rely on another block having filled its own shared memory. The blocks remain independent because their final output rectangles are disjoint.

## Tests that isolate tile boundaries

A pair of matrices filled with ones has a simple expected result. Every valid output equals $K$. For $K=19$, a result of sixteen suggests the last three products were lost. A result of three suggests the earlier running total disappeared when the final piece arrived.

A more selective test gives only shared position sixteen nonzero entries. Let the corresponding column of $A$ contain row-dependent values and the corresponding row of $B$ contain column-dependent values. Every answer then consists of one meaningful product in the second piece.

For an output with eighteen rows and seventeen columns, choose the last entry of that column of $A$ to be three and the last entry of that row of $B$ to be five. The bottom right output must be fifteen. This single position exercises the second piece along $K$ and the partial tiles along both output axes.

Finally, changing the values at shared position zero should add their contribution to the existing answers. A correct result retains both pieces even though their temporary inputs occupy the same storage at different times.

## Common mistakes to avoid

- **Advancing both input tiles along columns.** A new shared position moves across the left matrix and down the right matrix.
- **Discarding the running total between pieces.** Each piece contributes to the same dot product owned by the thread.
- **Skipping a load outside the matrix without supplying zero.** An unused location can retain an earlier value in shared memory.
- **Removing edge threads from cooperative work.** A thread without a valid output may still supply an input needed by another thread.
- **Waiting only for the load.** The block must also finish reading the current rectangles before their storage is reused.