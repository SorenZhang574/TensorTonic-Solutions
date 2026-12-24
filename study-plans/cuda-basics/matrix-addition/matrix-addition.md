# Matrix Addition

Matrix addition combines entries that occupy the same row and column in two equally shaped arrays. The arithmetic is the same as vector addition. The new skill is connecting three views of a position, its coordinates in a matrix, its location in a continuous stretch of memory and the thread responsible for it in a two dimensional launch.

A useful example is adding a correction to each pixel of an image. Two pixels can have exactly the same brightness while requiring different corrections. The row and column identify the pixel, and that identity needs to survive the trip from a rectangular image into a flat device buffer and back.

## What the two dimensions mean

A matrix of shape $(M,N)$ has $M$ rows and $N$ columns. The first coordinate counts rows from the top, beginning at zero. The second counts columns from the left, also beginning at zero. A matrix with three rows and four columns therefore has a bottom right entry at $(2,3)$.

The inputs $A$ and $B$ and the result $C$ all have the same shape. At any valid row $i$ and column $j$ the operation is

$$
C_{ij} = A_{ij} + B_{ij}
$$

Both subscripts remain fixed throughout a single addition. There is no movement to a neighboring column and no total across a row. Every entry of the first matrix has exactly one matching entry of the second.

Consider a small image with the following pixel values and corrections. Each sequence in the table runs from the leftmost column to the rightmost.

| Row | Original values | Corrections |
| --- | --- | --- |
| 0 | 8, 4, 9, 3 | 1, 0, $-2$, 4 |
| 1 | 6, 6, 2, 7 | $-3$, 2, 0, 1 |
| 2 | 5, 1, 8, 4 | 0, 5, 1, $-1$ |

The two sixes in row one illustrate why both coordinates matter. The first receives a correction of negative three and becomes three. The second receives positive two and becomes eight. An operation that used the first correction across the whole row would lose this distinction.

## Reading the result by rows

The resulting image contains the following values. The final column in the table records one calculation from each row so you can check how the correspondence works.

| Row | Corrected values | Example position |
| --- | --- | --- |
| 0 | 9, 4, 7, 7 | $(0,2)$ gives $9-2=7$ |
| 1 | 3, 8, 2, 8 | $(1,1)$ gives $6+2=8$ |
| 2 | 5, 6, 9, 3 | $(2,3)$ gives $4-1=3$ |

The three rows of four values give twelve independent outputs. Changing the correction at $(1,1)$ would affect just one of those twelve. The two eights in the second output row came from different input pairs and have no connection after the addition.

The exercise works with general float32 values. The image interpretation helps explain position, but there is no pixel range restriction in the arithmetic. A correction can produce a negative number or a fraction, and the result buffer needs to preserve that value.

## How a rectangle fits in one buffer

Device memory stores a sequence of values. The convention called **row major order** lays down the entire first row from left to right, followed immediately by the second row and then the third. No extra space separates the rows in these buffers.

The original image therefore occupies twelve consecutive positions. The first row uses positions zero through three. The next row begins at four and the last at eight. Each row advances the starting position by four because four is the number of columns.

| Matrix position | Earlier full rows | Offset in elements |
| --- | --- | --- |
| $(0,3)$ | 0 | 3 |
| $(1,0)$ | 1 | 4 |
| $(1,2)$ | 1 | 6 |
| $(2,3)$ | 2 | 11 |

An **offset** counts how far a value lies from the start of its buffer. To reach $(1,2)$, there are four values in the preceding row and two earlier values in the current row. Six elements precede the target. This reasoning generalizes to any row and column.

$$
\text{offset} = iN + j
$$

The number of elements between the starts of consecutive rows is called the row stride. Here the stride is $N$. The number of rows tells you how often that stride can be taken before reaching the bottom of the image.

## Element positions and byte distances

Each float32 value occupies four bytes. The element at offset six starts 24 bytes from the beginning of the buffer. Moving one column to the right advances by a single element, while moving one row down at the same column advances by four elements in this example.

It helps to keep the units explicit when drawing a layout. A table of element positions uses consecutive integers. A table of byte distances for the same data advances by four. Mixing the two can make an intended move of one column skip several pixels.

The three buffers can begin at unrelated addresses. Because they have identical shapes and storage conventions, the same element offset selects corresponding values in each. At offset six the original value is two, the correction is zero and the result is two.

This equality of offsets is specific to matching layouts. A later operation such as transpose can preserve the value while changing the shape and the destination offset. For addition all three rectangles follow exactly the same arrangement.

## How the launch covers a rectangle

The starter launches a two dimensional grid of blocks. Each block contains 16 positions across and 16 positions down, for a total of 256 threads. A block corresponds to a rectangular patch of candidate entries in the output.

The horizontal direction of the grid covers columns. The vertical direction covers rows. This can feel backwards when reading a matrix coordinate because the matrix lists the row first while a horizontal and vertical coordinate pair usually lists the horizontal position first.

A block has its own location in the grid, and each thread has a local location inside its block. Consider the block one patch to the right of the origin and two patches down. Its first column is 16 because one complete patch lies to its left. Its first row is 32 because two complete patches lie above it.

A thread three positions right and five positions down inside that block belongs to column 19 and row 37. Written as a matrix coordinate the entry is $(37,19)$. For a matrix with 25 columns, 37 complete rows contain 925 values. The column contributes another 19, giving element offset 944.

The patch width of 16 helped locate the thread in the matrix. The row width of 25 helped locate the matrix entry in memory. These widths answer different questions even when a particular input happens to make them equal.

## Four kinds of block at the edges

A matrix with 18 rows and 19 columns needs two patches across and two down. Only the upper left patch fits completely. On the right edge there are three columns beyond the first sixteen. On the bottom edge there are two rows beyond the first sixteen.

| Patch | Valid shape | Useful threads |
| --- | --- | --- |
| Upper left | 16 by 16 | 256 |
| Upper right | 16 by 3 | 48 |
| Lower left | 2 by 16 | 32 |
| Lower right | 2 by 3 | 6 |

The useful counts add to 342, exactly the number of entries in an 18 by 19 matrix. The launch has room for 1024 threads because all four blocks have the same dimensions. The difference is unused execution capacity around the two edges.

The six owners in the lower right patch cover rows 16 and 17 and columns 16 through 18. A thread one position farther right has a valid row but an invalid column. A thread one position farther down has an invalid row even if its column is valid.

The small image from the opening example fits entirely within one patch. Only twelve of its 256 threads have work. This is useful for checking the arithmetic, while the larger example checks how the same map crosses block boundaries.

## Why a flat offset can look valid for an invalid column

Consider row zero and column 19 in the matrix with 19 columns. The valid columns end at 18. Extending the offset calculation one step beyond the row gives offset 19, which lies well inside a buffer containing 342 elements.

Offset 19 already belongs to row one and column zero. Accepting the extra column gives two threads a claim on the same location. A comparison with the total number of elements alone would miss this collision.

For addition, both threads might read the same pair of values and attempt to store the same sum. The numerical result could appear correct even though the assignment has overlapping writes. Another operation that treats rows and columns differently could make the collision immediately visible.

The problem arises because the launch covers a padded rectangle of candidate coordinates. A useful position must belong to both the allowed row range and the allowed column range before it can be interpreted as a unique matrix entry.

## What neighboring threads request

CUDA groups threads within a block into warps of 32. With the supplied block shape the horizontal coordinate advances fastest. The first sixteen lanes of a warp cover one local row and the next sixteen cover the following local row.

For a matrix with 19 columns, the first full patch has a warp reading offsets zero through 15 and then 19 through 34. Three elements lie between the two runs. Those elements belong to the patch on the right, which covers the remaining columns.

This is different from a single uninterrupted run of 32 values. Each group of sixteen still asks for nearby data, so the memory system can combine many requests. The exact number of transactions depends on alignment, row width and which lanes have valid work.

A matrix with exactly sixteen columns gives a different picture. The second row starts immediately after the first sixteen values, so that same warp now covers a continuous stretch of 32 elements. The shape of the matrix matters alongside the shape of the block.

## How much work belongs to one cell

Each output requires two float32 reads and one float32 write, for twelve useful bytes and one addition. A matrix with a million entries requests twelve million useful bytes across its three buffers. For large matrices the rate at which memory can supply and accept data often matters more than the speed of the adder.

No neighboring output needs the same input entry. Once the correction and original value at a coordinate have been combined, that pair has served its entire purpose. Staging a patch in shared memory would introduce extra movement without providing reuse for another addition.

There is also no reason for one patch to wait for a neighboring patch. The last row can finish before the first row, and each result still lands at its original coordinate. The supplied host wrapper waits for the device work to complete before the finished buffer is used.

## Diagnosing errors with patterns

A useful diagnostic matrix separates the visible effects of row and column. Give the first input a constant value within each row, such as zero in the first row, one hundred in the second and two hundred in the third. Give the second input the column number at every position.

The result at row two and column seven should be 207. The hundreds identify the row while the remaining digits identify the column for a narrow diagnostic matrix. An unexpected jump by one hundred suggests a row change, while a smaller shift may indicate a column displacement.

Try the same pattern on an 18 by 19 matrix. The final cell should contain 1718. If the upper left patch looks correct but the right edge repeats the first columns, inspect how the horizontal block location contributes to the global column. If the bottom repeats earlier rows, examine the vertical location.

A square matrix cannot distinguish using the row count as the stride from using the column count because those numbers coincide. A rectangle with unequal dimensions and a partial patch on each edge exposes both the storage convention and the coverage decisions in one test.

## Common mistakes to avoid

- **Using the height as the row stride.** The next row begins after all columns of the current row.
- **Confusing patch width with image width.** A block covers sixteen columns even when a full row contains many more.
- **Checking only the flat offset.** A column beyond the right edge can collide with a valid position in the next row.
- **Exchanging horizontal and vertical coordinates.** Rectangular inputs can lose coverage along the longer dimension.
- **Assuming a warp always covers one row.** The supplied block shape places each warp across two local rows.