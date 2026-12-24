# Hadamard Product

A confidence map can tell you how much of each pixel in an image to keep. A bright pixel may have low confidence while its neighbor has high confidence, so a single multiplier for the whole image would throw away useful information. The Hadamard product gives each position its own multiplier and keeps the result at that same position.

## One coordinate identifies three numbers

Think of a small image with $M$ rows and $N$ columns. The matrix $A$ holds the measured intensities and the matrix $B$ holds the confidence at each location. The result $C$ is another image with exactly the same dimensions.

Choose a row $i$ and a column $j$, counting both from zero. Once you have picked that location, you know precisely which two numbers influence the output there.

$$
C[i,j] = A[i,j] \cdot B[i,j]
$$

You can cover the rest of both images with a sheet of paper and still compute that one answer. This is what **elementwise** means in this exercise. The operation treats each matching pair independently, even when the surrounding values look closely related.

A confidence map usually has values between zero and one. The mathematical operation works with a wider range of weights, which lets us use the same reasoning for other kinds of data.

- A weight of one passes the original measurement through unchanged.
- A weight of zero removes that measurement from the output.
- A weight between zero and one reduces its magnitude.
- A negative weight reverses the sign of a nonzero measurement.
- A weight greater than one amplifies its magnitude.

These cases also make a useful way to read a matrix of multipliers before doing any arithmetic. You can predict where you expect changes of sign, where you expect zeros, and which measurements should be easy to recognize in the result.

## A small map with different weights

Take a pair of rows from a sensor that reports deviations above and below a reference level. We will use three columns so that the two dimensions are easy to tell apart. The readings are

$$
A = \begin{bmatrix} 8 & -6 & 3 \\ 4 & 10 & -2 \end{bmatrix}.
$$

The calibration factors vary by location. One sensor has been turned off, another has reversed polarity, and two require a change of scale.

$$
B = \begin{bmatrix} 0.5 & 1 & 0 \\ -1 & 0.2 & 1 \end{bmatrix}.
$$

Read across the first row. The first measurement is halved, the second keeps its original negative sign, and the third disappears because its weight is zero. In the second row the first reading reverses sign, the next falls to a fifth of its original size, and the final reading passes through.

| Location | Matching pair | Product |
| --- | --- | --- |
| $(0,0)$ | $8 \cdot 0.5$ | $4$ |
| $(0,1)$ | $-6 \cdot 1$ | $-6$ |
| $(0,2)$ | $3 \cdot 0$ | $0$ |
| $(1,0)$ | $4 \cdot (-1)$ | $-4$ |
| $(1,1)$ | $10 \cdot 0.2$ | $2$ |
| $(1,2)$ | $-2 \cdot 1$ | $-2$ |

Putting the products back at their original coordinates gives

$$
C = \begin{bmatrix} 4 & -6 & 0 \\ -4 & 2 & -2 \end{bmatrix}.
$$

Now change the calibration at $(0,2)$ from zero to three. The reading there is still three, so its output becomes nine. All five remaining answers stay exactly as they were. This small change tells us something important about the work we can do in parallel.

## Multiplication can preserve or combine positions

The word product also appears in ordinary matrix multiplication. It helps to look at what information survives each operation, especially when both inputs happen to be square and their shapes give you few clues.

Take a row with readings $2$ and $5$, and a matching pair of weights $3$ and $4$. The two weighted readings are $6$ and $20$. Keeping both numbers tells you how much each sensor contributed. Adding them gives $26$, which tells you the total and loses the breakdown.

A dot product performs that addition. Ordinary matrix multiplication makes a collection of dot products by pairing rows of one matrix with columns of the other. That introduces a third coordinate which ranges over the contributions to a single answer.

| Operation | Inputs for one answer | Information retained |
| --- | --- | --- |
| Hadamard product | One matching pair | Each individual product |
| Dot product | Two full vectors | One weighted total |
| Matrix product | A row and a column | One total per row and column pair |

For the two rectangular sensor matrices above, the matching positions make sense immediately. Conventional matrix multiplication in the given order would require the three columns of the first matrix to match the number of rows of the second, which is only two.

There is also a subtler distinction from scaling each column by a single vector. In the sensor example, the first column uses a factor of one half in the top row and negative one in the bottom row. Reusing the first row of weights throughout would lose that difference.

## Rows in a flat buffer

A diagram draws a line break between rows, while a device buffer stores the entries consecutively. The convention here is **row-major order**, which keeps the columns of each row next to each other. The next row starts immediately after the previous one ends.

The first buffer in our example reads $8,-6,3,4,10,-2$ in order. The transition from three to four crosses a row boundary. Both numbers have neighbors in memory, but their column coordinates are two and zero respectively.

| Row | Offsets in each buffer | Values in $A$ |
| --- | --- | --- |
| $0$ | $0,1,2$ | $8,-6,3$ |
| $1$ | $3,4,5$ | $4,10,-2$ |

Each complete row takes up $N$ positions. Reaching row $i$ means passing $i$ such rows. The column then gives the distance from the beginning of that row, so the offset in elements is $iN+j$.

Follow the middle entry of the second row. One complete row occupies three elements and the middle entry is one place farther along. Offset four therefore holds ten in the first buffer, one fifth in the second buffer and two in the output.

The offset is shared because all three matrices use the same layout and dimensions. Each buffer still has its own starting address. The fourth offset in one buffer holds a different quantity from the fourth offset in another.

This distinction also explains why a square example can hide a layout error. With three rows and three columns, skipping the number of rows happens to advance by the correct width. With two rows and three columns, the same reasoning lands on the previous row's final entry.

## A tile covers part of the image

The supplied launch arranges threads in square blocks with sixteen positions across and sixteen down. A **tile** is the corresponding rectangular patch of the matrix. The horizontal direction follows columns and the vertical direction follows rows.

Consider an image with eighteen rows and twenty columns. One block can cover the top left square, leaving a narrow strip on the right and two more rows below. The launch covers the entire rectangle with four blocks of the same size.

| Patch | Valid rows and columns | Valid products |
| --- | --- | --- |
| Upper left | $16$ by $16$ | $256$ |
| Upper right | $16$ by $4$ | $64$ |
| Lower left | $2$ by $16$ | $32$ |
| Lower right | $2$ by $4$ | $8$ |

The counts add to $360$, exactly the number of entries in the image. The launch has room for $1024$ threads, which makes the difference between the launch geometry and the data geometry especially visible on this small example.

A coordinate inside a block is only a position within its patch. For instance, the upper left corner of the lower right patch corresponds to row sixteen and column sixteen of the image. Its first weight comes from that part of the map even though its local coordinates are both zero.

The width of the block describes the spacing between neighboring patches. The width of the image describes the spacing between consecutive rows in storage. In this example those distances are sixteen and twenty, and confusing them shifts every row after the first.

## An invalid column can point at a real value

Consider the candidate coordinate $(0,20)$ in the same image. The first row ends at column nineteen. Extending the offset calculation one position beyond that boundary gives twenty, a perfectly real location in the buffer.

That location belongs to $(1,0)$. A check that only asks whether twenty is below $360$ would accept both coordinates. Two threads could then claim the first entry of the second row. Even when they happen to calculate identical products, concurrent writes introduce a race.

A coordinate past the final row has a different consequence. At $(18,0)$ the offset is $360$, exactly one past the end of storage. Reading either input there already exceeds its allocation, even before considering the output.

There are two separate questions behind these examples.

- Does the proposed row belong to the matrix, including when the final patch has very few rows?
- Does the proposed column belong to that row, including when the next row happens to be present in memory?

Answering both questions preserves the one-to-one correspondence between valid coordinates and output locations. A one-column matrix is a particularly clear case because every horizontal position beyond the first lies outside its row.

## Neighboring threads and neighboring addresses

A warp is a group of thirty-two CUDA threads. Within these two-dimensional blocks, the horizontal coordinate advances fastest when threads are grouped into warps. Sixteen positions fit across a block, so a full warp covers two groups of sixteen in adjacent rows.

For a patch beginning at the upper left of our twenty-column image, the first group requests offsets zero through fifteen from $A$. The second group requests twenty through thirty-five. Four positions in between belong to the patch on the right.

The same pattern appears in the second input and the destination. Within each group, consecutive requests address consecutive elements. The GPU can combine nearby requests into memory transactions, a behavior called **coalescing**. The exact transaction count depends on alignment and which positions are active.

Changing the width to sixteen makes the two groups touch in memory. Changing it to a much larger number moves them farther apart. The block still has exactly the same shape in both cases. Looking at the actual row width helps explain why a fixed launch can produce different memory access patterns.

## The cost of keeping every product

Each valid position needs two input numbers and produces one output number. With four bytes per float, that amounts to twelve bytes of logical data movement for a single multiplication. Our six-entry example accounts for forty-eight input bytes and twenty-four output bytes.

For a large matrix this balance often makes memory bandwidth important. The byte count describes the values requested by the operation. Caches, partially used memory transactions and alignment can change how much traffic reaches physical memory.

Ordinary matrix multiplication gives neighboring answers reasons to reuse input entries. Here the weight and reading at a location serve exactly one output. Copying them into a common workspace would add work without creating additional consumers of those values.

The same independence explains why the order in which patches finish has no effect on the mathematics. A thread computing the final corner can finish before the first corner. Each has all the information it needs in its own pair, provided that the original inputs remain available and each output has a unique owner.

## Reading a result by its pattern

A useful way to reason about a larger calibration map is to leave almost every weight equal to one. Put a zero at the last column of one row and a negative weight at the first column of the next. Use distinct positive readings so that the two changes are easy to locate.

The output should preserve most of the image. A zero followed by a sign change marks the exact transition between those two rows. Repeating either change in every row suggests that a weight has been reused along the vertical direction.

Moving the two marked positions to opposite sides of a tile boundary tests a different idea. The arithmetic stays the same, but the neighboring measurements now belong to different blocks. The boundary should leave no visible trace in the calibrated image beyond the two deliberate changes.

## Common mistakes to avoid

- **Combining the products across a row.** Each calibrated reading has its own destination, so a row of twenty readings must retain all twenty individual products.
- **Using the height as the row width.** Count the entries traversed while passing one complete row of a rectangular matrix.
- **Reusing local coordinates across patches.** The first position in each patch represents a different location in the full image.
- **Accepting every offset inside the buffer.** A column beyond the right edge can land on a valid element of the next row.
- **Skipping zero products.** A zero calibration factor still determines a real output value that must appear in the supplied destination.