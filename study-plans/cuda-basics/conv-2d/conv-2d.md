# 2D Convolution

An image can contain a sharp boundary even when neither side is especially bright. A small filter can detect that boundary by comparing pixels on either side. Apply the same comparison across the image and the result is a new grid showing where the change is strong and which way it goes.

In **2D convolution**, each output describes a rectangular patch of the input. A matching rectangle of weights tells us how much each pixel contributes. The calculation is still a dot product, but now a window can move down as well as across. Keeping those two movements separate is the main challenge when the image lives in a flat buffer.

## A comparison across two rows

Consider a small grayscale image. Each number is the intensity of one pixel, and the three rows appear in order from top to bottom.

$$
I =
\begin{bmatrix}
2 & 3 & 8 & 9 & 6 \\
1 & 4 & 7 & 5 & 2 \\
6 & 6 & 3 & 1 & 4
\end{bmatrix}
$$

We want to compare the right and left sides of a patch that covers two rows and three columns. Using two rows lets the response combine evidence from neighboring horizontal lines. The following filter gives each right edge pixel a positive weight and each left edge pixel a negative weight.

$$
K =
\begin{bmatrix}
-1 & 0 & 1 \\
-1 & 0 & 1
\end{bmatrix}
$$

Place the upper left corner of the filter over the upper left pixel. The top row of the patch contains $2, 3, 8$, giving $-2+0+8=6$. The next row contains $1, 4, 7$, giving another six. Together they produce a response of twelve.

The middle column is still part of the patch. Its zero weights mean that changes there have no effect on this particular response. They also keep the two sides of the comparison two columns apart. Removing that column would change both the comparison distance and how many times the filter fits across the image.

## Moving the patch across the image

A window is identified by the row and column of its upper left corner. Starting from row zero and column zero, a move to column one brings the next pair of three-pixel strips under the filter. The left edge now contains three and four. The right edge contains nine and five.

| Starting column | Top row difference | Bottom row difference |
| --- | --- | --- |
| 0 | $8-2=6$ | $7-1=6$ |
| 1 | $9-3=6$ | $5-4=1$ |
| 2 | $6-8=-2$ | $2-7=-5$ |

Adding the differences down each patch gives the first output row, $12, 7, -7$. A negative response is useful information here. It tells us that the left side is brighter in total than the right.

For the next output row the patch begins at input row one. At column zero, the old bottom row difference of six becomes the new top row difference. The row below it contributes $3-6=-3$, leaving three. Continuing across gives the full response map

$$
\begin{bmatrix}
12 & 7 & -7 \\
3 & -4 & -4
\end{bmatrix}.
$$

The repeated row difference occurs because both filter rows happen to be identical. A general filter can place very different weights on the same pixels after a vertical move. The reliable rule is to pair each pixel with the weight at its current position in the patch.

## The geometry of valid positions

The input has height $H$ and width $W$. Write $kH$ and $kW$ for the height and width of the filter. With stride one, a new window starts at every row and column where the entire rectangle fits.

A filter two rows tall can begin at rows zero and one in a three-row image. A filter three columns wide can begin at columns zero, one and two in a five-column image. Every legal row start can pair with every legal column start, which gives six positions in our example.

In general the count along each axis follows the same reasoning as a one-dimensional window. The final legal start leaves precisely enough space for the filter, and the count includes the start at zero.

$$
H_{\text{out}} = H-kH+1
$$

$$
W_{\text{out}} = W-kW+1
$$

The number of answers is the product of these two counts. Multiplying the input dimensions first and subtracting the filter area would treat the picture as a single long strip. That would allow patches to cross the right edge of one row and continue at the left edge of the next.

A filter as wide as the whole image has just one horizontal placement. It can still move vertically if its height permits. This is why a single output column can contain many valid responses.

## Reading the two sums

Let $i$ and $j$ be the starting row and column of a window. Inside that window, $a$ measures the distance down from its top edge and $b$ measures the distance across from its left edge. Both distances begin at zero.

The pixel under weight $K_{a,b}$ is at row $i+a$ and column $j+b$. Summing all the weighted pixels yields one entry of the response map $Y$.

$$
Y_{i,j} =
\sum_{a=0}^{kH-1}
\sum_{b=0}^{kW-1}
I_{i+a,j+b} K_{a,b}
$$

The inner sum combines one row of the patch with the corresponding row of the filter. The outer sum gathers the row contributions. Together they include every cell in the rectangle exactly once. Neither sum moves the starting corner to the next output.

This pairing keeps the filter in its written orientation, the operation called **cross-correlation** in signal processing. A mathematical convolution would reverse both filter axes. For our example that would exchange the positive and negative sides, turning the response of twelve into negative twelve. A symmetric blur could hide the distinction because rotating its weights by half a turn leaves them unchanged.

## Finding a rectangle in flat memory

In row-major storage, the entire first row comes before the second row. For a matrix with $C$ columns, reaching row $r$ means crossing $r$ complete rows of $C$ elements each. Moving another $c$ places reaches column $c$. The flat position is therefore $rC+c$.

For the image above, consider the patch beginning at row one and column two. It is the final patch in both directions. The following table shows the positions in the original buffer and the values stored there.

| Image row | Flat positions | Pixel values |
| --- | --- | --- |
| 1 | $7,8,9$ | $7,5,2$ |
| 2 | $12,13,14$ | $3,1,4$ |

The six pixels occupy two separate stretches of memory. Positions ten and eleven hold the first two pixels of row two, which lie to the left of our patch. Taking six consecutive numbers beginning at seven would include both unwanted pixels and omit two required ones.

To move from a pixel to the one directly below it, the distance is always five elements in this image. That distance depends on the width of the full input, even when the visible patch is narrower.

## Three buffers with different row lengths

The image, filter and output all use row-major storage. This shared convention can hide a subtle difference. The number of elements crossed by moving down one row belongs to the particular rectangle being read or written.

Take an input with six rows and eight columns and a filter with three rows and two columns. There are four valid row starts and seven valid column starts.

| Rectangle | Shape | Distance down one row |
| --- | --- | --- |
| Image | $6\times8$ | 8 |
| Filter | $3\times2$ | 2 |
| Output | $4\times7$ | 7 |

At output row two and column four, the top left input pixel occupies flat position twenty. The completed response occupies flat position eighteen in the output. The first weight still occupies position zero in the filter, because the weights begin at the same place for every patch.

The last weight lies at filter row two and column one, or flat position five. It meets input row four and column five, or flat position thirty-seven. Following one corner through all three rectangles is a compact way to check your understanding of their different widths.

Errors in row length often leave the first row looking convincing. At row zero the number of complete rows crossed is zero regardless of which width you used. Looking at the first response on the second row can reveal a problem that several correct first-row values concealed.

## Assigning patches to threads

A two-dimensional CUDA block with sixteen threads along each axis covers a rectangle of up to 256 output positions. Thinking of the horizontal direction as columns and the vertical direction as rows makes the block resemble a small piece of the response map.

Each active thread owns the dot product for one patch. The thread can accumulate the products privately because no other response needs its partial sum. Neighboring threads may read many of the same pixels, but the inputs remain unchanged and each completed response has a separate destination.

For an output with seventeen rows and thirty columns, two blocks are needed along each axis. The four blocks have very different amounts of useful work.

- The upper left block covers sixteen complete rows of sixteen responses.
- The upper right block covers the remaining fourteen columns of those rows.
- The lower left block covers sixteen responses on the last row.
- The lower right block covers just fourteen responses on that last row.

These counts add to 510, exactly seventeen times thirty. A thread can be inside the valid row range and outside the valid column range or the reverse. The rectangular boundary is what decides whether it owns a patch.

A flat position alone can be misleading at the right edge. In a thirty-column output, row zero and column thirty would flatten to the same position as row one and column zero. Only the latter is a valid coordinate. Treating both as valid could assign two different patches to one destination.

## How much neighboring patches share

Two horizontally adjacent patches of height two and width three share four pixels. Moving down by one instead shares three pixels. These counts follow directly from the overlap of the rectangles and can differ substantially for a long narrow filter.

A group of four consecutive horizontal starts with that same filter spans two rows and six columns in total. The four dot products use twenty-four pixel contributions drawn from just twelve distinct pixels. Each individual thread still needs all six products, because a shared pixel can appear under different weights.

At a fixed weight, threads in neighboring columns read neighboring input addresses. This gives the memory hardware an opportunity to combine nearby requests. A warp spanning two rows of a sixteen-wide block encounters two horizontal stretches, and the distance between them depends on the image width.

A cache can help when later requests revisit the same pixels. The amount of overlap describes how much reuse might be available. It does not guarantee a particular speedup, since the order of requests and the way memory is organized also matter.

## A test that separates vertical and horizontal movement

Choose a three-row, two-column filter with a single one in its bottom left corner and zeros elsewhere. Each answer now equals the pixel two rows below the patch start in the same column. The zero weights still determine which starts fit.

On a four-row, five-column input the output has two rows and four columns. The first output row copies the first four pixels of input row two. The second copies the first four pixels of input row three. The fifth column is absent because a second filter column must fit to the right of every start.

Move the one to the upper right corner instead. The shape remains unchanged, but the first response now comes from input row zero and column one. Labeling each input pixel with ten times its row plus its column makes these two responses twenty and one, respectively. A swapped axis, a reversed filter or an incorrect row length becomes visible without needing to check a long sum.

For a final arithmetic check, replace both corner weights with ones and keep the others zero. Each output should equal the sum of the two earlier maps at that location. This follows from distributing the multiplication over the added weights and tests whether the calculation gathers multiple rows into one answer.

## Common mistakes to avoid

- **Treating a patch as consecutive memory.** Each new patch row begins one full image width below the previous row's start.
- **Sharing a row length across buffers.** The image, filter and response map each have their own number of columns.
- **Turning the filter around.** The upper left weight meets the upper left pixel of every patch in this exercise.
- **Checking only a flat destination.** A column outside the rectangle can land on a legal address in another row.
- **Forgetting a valid edge placement.** A patch touching the bottom or right edge still contributes when every pixel fits.