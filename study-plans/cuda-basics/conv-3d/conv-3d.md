# 3D Convolution

A **3D convolution** combines information across three axes. In a video, two axes describe where a patch lies in a frame and the third tracks changes over time. A bright patch in a single frame tells us where something is visible. Comparing that region across frames can reveal whether it is getting brighter.

The input is a volume made of rectangular slices. In a video, depth can represent time. In a medical scan, depth can represent distance through the body. Either way, a small box of weights moves through the volume, and each place the box fits produces one number. The arrangement of these numbers is itself a volume.

## Building a filter out of slices

Begin with two consecutive frames. In each frame we want to measure the total brightness in a square covering two rows and two columns. Subtract the earlier total from the later total to find how much that region changed.

A filter with two depth slices can express this comparison. Its first slice gives every pixel a weight of negative one. Its second slice gives every pixel a weight of positive one.

$$
K_0 =
\begin{bmatrix}
-1 & -1 \\
-1 & -1
\end{bmatrix}
$$

$$
K_1 =
\begin{bmatrix}
1 & 1 \\
1 & 1
\end{bmatrix}
$$

This filter has depth two, height two and width two, so there are eight weights altogether. Each slice of the filter meets a matching square of the input. The eight products contribute to the same answer, even though four come from one frame and four from another.

A positive response indicates that total brightness increased in the region. Some individual pixels might still have become darker. A zero response can mean that nothing changed or that increases and decreases canceled. A single number summarizes the particular comparison expressed by the weights.

## Following one location through time

Consider three successive frames, each with two rows and three columns. The first frame is

$$
I_0 =
\begin{bmatrix}
2 & 4 & 1 \\
3 & 1 & 5
\end{bmatrix}.
$$

The next two frames are

$$
I_1 =
\begin{bmatrix}
3 & 6 & 2 \\
4 & 2 & 4
\end{bmatrix}
$$

$$
I_2 =
\begin{bmatrix}
1 & 5 & 6 \\
2 & 3 & 7
\end{bmatrix}.
$$

Focus on the leftmost square. The total in the first frame is $2+4+3+1=10$. In the next frame the same region totals fifteen. The first slice of the filter contributes negative ten and the second contributes fifteen, giving a response of five.

Move the box forward by one frame while keeping its row and column fixed. The square that just contributed positive fifteen now meets the negative weights. The last frame contributes eleven. The new response is $-15+11=-4$.

The middle frame appears in both calculations. Its role depends on where the box begins in depth. This is the same change of relative position that occurs when a two-dimensional window slides across an image.

## Following the box across a row

The frames are three pixels wide, so the two-column square also fits one place farther right. In the first frame this square contains $4,1,1,5$, whose sum is eleven. The corresponding totals for the other frames are fourteen and twenty-one.

| Frame | Left square total | Right square total |
| --- | --- | --- |
| 0 | 10 | 11 |
| 1 | 15 | 14 |
| 2 | 11 | 21 |

The right square gains three between the first two frames and seven between the next two. Putting each difference at its own depth and column gives two output slices, each containing one row.

| Starting depth | Left response | Right response |
| --- | --- | --- |
| 0 | $5$ | $3$ |
| 1 | $-4$ | $7$ |

The second pair of frames shows why keeping spatial positions matters. The left region became darker in total while the right became brighter. A single difference between whole-frame totals would lose that distinction.

Computing square totals first works neatly because all four weights in each slice are equal. In a general filter each of the eight pixels can carry its own weight. The more general interpretation is a sum of weighted patch responses across depth.

## Which axes remain in the output

Let $D$, $H$ and $W$ count the slices, rows per slice and columns per row of the input. The corresponding filter dimensions are $kD$, $kH$ and $kW$. Each dimension limits the starting positions along its own axis.

With stride one and no padding, a box can begin wherever its far corner remains inside the volume. The number of positions along each direction includes the start at zero.

| Axis | Last start | Number of positions |
| --- | --- | --- |
| Depth | $D-kD$ | $D-kD+1$ |
| Height | $H-kH$ | $H-kH+1$ |
| Width | $W-kW$ | $W-kW+1$ |

Our input shape was $(3,2,3)$ and the filter shape was $(2,2,2)$. The output shape is therefore $(2,1,2)$. A height of one means the full filter height fits in exactly one place. It still leaves the other two directions available for movement.

Depth here is a direction along which a window slides. The exercise uses a single channel, so there is no separate collection of color channels to combine. Confusing depth with channels could lead you to consume all the frames in a single response even when a shorter filter has several valid starting depths.

## Pairing coordinates inside the box

A point in the output has coordinates $(d,i,j)$ giving the starting slice, row and column of its box. A weight has coordinates $(a,b,c)$ measured from the front, top and left of the filter. The input point underneath that weight has coordinates $(d+a,i+b,j+c)$.

Let $Y$ denote the output. The contribution for one weight is the product of its value and the input at that point. The three sums gather these contributions along the three directions.

$$
Y_{d,i,j} =
\sum_{a=0}^{kD-1}
\sum_{b=0}^{kH-1}
\sum_{c=0}^{kW-1}
I_{d+a,i+b,j+c}K_{a,b,c}
$$

Read the expression from the inside out. Combining columns gives a weighted row contribution. Combining rows gives a weighted slice contribution. Combining slices completes the box. The starting coordinates remain fixed throughout the calculation for one answer.

The weights keep their original orientation along every axis. This convention is called **cross-correlation**. Reversing depth alone in the brightness example would measure earlier brightness minus later brightness. Reversing a row or column would happen to leave that particular filter unchanged, so an asymmetric spatial test is useful too.

## Measuring distances in a flat volume

A flat array has only one direction of travel. To locate a point in a volume, count how many whole slices come before it, how many complete rows precede it within its slice, and how many entries precede it within its row.

An input slice contains $H$ rows with $W$ values each. Its size in elements is $HW$. The flat position of input coordinate $(d,i,j)$ follows directly.

$$
dHW+iW+j
$$

Take a volume with four slices, three rows per slice and five values per row. The point at $(1,1,2)$ has fifteen elements in the preceding slice, five in the preceding row and two to its left. Its flat position is twenty-two.

- Moving right by one reaches position twenty-three, a distance of one element.
- Moving down by one from the original point reaches position twenty-seven, a distance of five elements.
- Moving deeper by one from the original point reaches position thirty-seven, a distance of fifteen elements.

These distances describe movements that stay inside the corresponding axis. Adding one to the final column's address may reach another valid memory location, but that location belongs to a different row. A physical neighbor in memory can be a distant neighbor in the volume.

## Three different slice sizes

Place a filter of shape $(2,2,3)$ over that volume of shape $(4,3,5)$. The output shape is $(3,2,3)$. The rectangles making up input, filter and output slices have different meanings even when their areas happen to coincide.

| Buffer | Row length | Slice size |
| --- | --- | --- |
| Input | 5 | 15 |
| Filter | 3 | 6 |
| Output | 3 | 6 |

At output coordinate $(1,1,2)$ the response belongs at flat position eleven. The box itself starts at input position twenty-two. Its far corner lies at $(2,2,4)$, which is input position forty-four. That corner meets the final filter weight at position eleven.

The coincidence between the weight and output positions comes from the chosen dimensions and coordinates. Increase the input height from three to four while keeping the filter unchanged. The input slice grows to twenty elements and the output slice grows to nine, while the filter slice stays at six.

This change makes a useful diagnostic. A computation that accidentally uses the filter's slice size when writing the output might look correct on the first volume and fail on the taller one. At depth zero the wrong slice distance contributes nothing, so always inspect a later slice when checking flat memory calculations.

## How a block covers the response volume

The specified CUDA block has eight threads along each of three directions, giving 512 threads. Each active thread owns one response and gathers its own weighted box. A block can therefore cover a small cube of output coordinates even when the filter itself has a completely different shape.

For an output with nine slices, ten rows and seventeen columns, the first eight slices fit within one group along depth and the ninth needs another. Ten rows need two groups along height. Seventeen columns need three groups across width. Together these form twelve blocks.

The block at the far corner covers only one valid depth, two valid rows and one valid column. Just two of its threads own responses. The remaining coordinates lie outside at least one output dimension. A legal depth and row alone cannot establish that a full box fits across the width.

Two blocks on opposite sides of a depth boundary may need some of the same input frames. Each reads the original frames and writes separate answers, so the order in which those blocks run has no mathematical effect. A box can safely extend beyond the range of starts assigned to its block.

## What the third dimension costs

Each output uses $kD$ weighted patches, each containing $kH$ times $kW$ products. A three by three spatial filter uses nine products at one depth. Giving it depth three raises that to twenty-seven products per response and allows it to detect changes across slices.

Neighboring boxes can share a large fraction of their input. Two cubes of side three separated by one step in depth have two complete slices in common, or eighteen shared points. A move of one column instead leaves two common columns in every row of all three slices.

For a group of eight consecutive horizontal starts and a filter three columns wide, the group spans ten input columns. At any fixed filter coordinate those eight threads request consecutive elements. Moving to another filter slice shifts the entire group by a full input slice while preserving that horizontal arrangement.

The opportunity for reuse grows with overlap, but each thread still evaluates its own products in this direct calculation. A larger filter also reduces the number of valid starts. When the filter fills the entire volume, one thread has a large dot product and there are no neighboring outputs to distribute across the GPU.

## When the box becomes a line

A filter with height and width one can still have several depth slices. With weights $(-1,1)$ along depth, every output measures the brightness change at one fixed pixel between consecutive frames. There is no mixing between neighboring pixels. The output loses one frame but retains the original height and width.

Conversely, a filter of depth one performs a spatial comparison independently on each frame. The result contains as many slices as the input. These cases connect the volume calculation to familiar operations along a line or across a single plane and clarify which dimensions a filter can shrink.

## Separating the three directions in a test

A volume whose entries encode their coordinates makes an orientation error easy to see. For small dimensions, give each point the value $100d+10i+j$. Moving down changes the value by ten, moving right changes it by one, and moving deeper changes it by a hundred.

Use a filter with shape $(2,2,3)$ and only one nonzero weight, a one at $(1,0,2)$. The first response is 102. The next response across is 103, the next one down from the first is 112, and the next one deeper is 202, provided the volume has room for those starts.

Moving the one to $(0,1,0)$ changes the first response to ten. Adding both weights together in one filter should make the first response 112. This last check catches a calculation that computes each slice correctly but discards the contribution of the earlier slice when moving to the next.

## Common mistakes to avoid

- **Collapsing depth into one answer.** A filter shorter than the input depth has several starting slices, each with its own output plane.
- **Moving by a row between slices.** Reaching the corresponding pixel in the next slice requires crossing a whole rectangle of elements.
- **Borrowing another buffer's dimensions.** The row and slice distances depend on the shape of the volume being accessed.
- **Losing earlier slice contributions.** The weighted responses from every slice of a box belong to the same total.
- **Reversing time.** The first filter slice meets the earliest frame in each window under the specified orientation.