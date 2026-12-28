# Max Pool 2D

A feature map might record how strongly a detector responded at each location in an image. If a small region contains one strong response, a later layer may only need to know how strong it was. **Max pooling** replaces a rectangular region with its largest value. Repeating that comparison across the map can reduce the amount of data passed to the next layer.

The size of each region and the distance between regions are separate choices. A wide region can move one column at a time, and a narrow region can skip columns altogether. Understanding that distinction lets you predict both the shape of the output and which input values have a chance to influence it.

## What survives a maximum

Consider a region containing two rows and three columns of detector scores.

$$
\begin{bmatrix}
-7 & -2 & -8 \\
-3 & -5 & -4
\end{bmatrix}
$$

The largest value is $-2$. The strongest response in the second row is $-3$, which still falls below the strongest response in the first row. Comparing just those two row winners gives the same answer as comparing all six numbers together.

A maximum selects a value already present in the region. The sign matters, so the score with the largest magnitude can be a poor choice. Here $-8$ has the greatest magnitude and is actually the smallest score.

The operation also discards location. Exchanging the positions of $-2$ and $-8$ within this region leaves its maximum unchanged. That makes the summary less sensitive to small changes in position, although a move into a different region can still change several answers.

## Moving across one row of starts

Take an input with four rows and eight columns. We will use a window two rows tall and three columns wide. The horizontal stride is two, meaning that consecutive starting columns differ by two.

$$
\begin{bmatrix}
-7 & -2 & -8 & 1 & 6 & 4 & 3 & 20 \\
-3 & -5 & -4 & 7 & 2 & 8 & 0 & 21 \\
4 & 9 & 3 & 2 & 5 & 1 & 6 & 22 \\
8 & 2 & 7 & 6 & 0 & 3 & 4 & 23
\end{bmatrix}
$$

The first window is the negative region we just examined. The next begins at column two, so it includes columns two, three and four. Its top row contains $-8,1,6$ and its bottom row contains $-4,7,2$. The maximum is seven.

| Starting column | Columns covered | Maximum in first two rows |
| --- | --- | --- |
| 0 | 0 through 2 | $-2$ |
| 2 | 2 through 4 | $7$ |
| 4 | 4 through 6 | $8$ |

The next possible start in the stride pattern would be six. A window starting there would need columns six, seven and eight, but the last available column is seven. The entire window is excluded.

The large values in column seven are deliberate. None of them appear in a complete window at the chosen horizontal stride. A pooling result can therefore omit even the largest number in the entire image. This is a consequence of where the windows land.

## Moving down at a different rate

Let the vertical stride be one. The second row of outputs then comes from input rows one and two. The same three horizontal placements apply, and the first of those regions now contains nine in its lower row.

The third row of outputs comes from input rows two and three. Combining all the placements gives

$$
\begin{bmatrix}
-2 & 7 & 8 \\
9 & 7 & 8 \\
9 & 7 & 6
\end{bmatrix}.
$$

Follow the two sevens in the middle column of the first two output rows. Both come from the same input score at row one and column three. The seven in the final output row comes from a different point, at row three and column two. Equal output values can have different origins.

The two nines also share a source, at row two and column one. If that nine decreased to five, the first window of the second output row would yield five. The first window of the third output row would yield eight because it also contains the eight in the bottom left corner. Overlapping windows need their own comparisons even when they currently agree.

## Why the shape involves rounding down

There are two questions to answer along each axis. How far can the window move and still fit completely? How many whole strides fit within that distance?

Let $W$ be the input width and $kW$ the window width. The last geometrically possible start is $W-kW$. Starting at zero and moving by the horizontal stride $sW$, the number of complete moves is the integer part of $(W-kW)/sW$. The original placement contributes one more answer.

$$
W_{\text{out}} =
\left\lfloor \frac{W-kW}{sW} \right\rfloor +1
$$

The floor symbols mean round down. In the example, the available movement is five columns. Two complete moves of size two fit into five, leaving one column of movement unused. Counting the initial placement gives three outputs across.

For input height $H$, window height $kH$ and vertical stride $sH$, the corresponding count is

$$
H_{\text{out}} =
\left\lfloor \frac{H-kH}{sH} \right\rfloor +1.
$$

A window that fills an entire axis has no room to move along it. There is still one valid placement because the starting position at zero fits exactly. Even a stride larger than the input dimension leaves that initial placement intact.

The unused distance also explains why shifting the final window to touch the edge would give a different operation. A start at column five fits geometrically in our example, but it falls outside the regular sequence of starts at zero, two and four.

## Overlap, contact and gaps

A window of width three behaves quite differently under different horizontal strides. Keep the window fixed and compare its first two placements on a sufficiently wide input.

| Stride | First two column ranges | Relationship |
| --- | --- | --- |
| 1 | 0 through 2, 1 through 3 | Two shared columns |
| 3 | 0 through 2, 3 through 5 | Touching regions |
| 4 | 0 through 2, 4 through 6 | One skipped column |

With overlap, a strong score can become the maximum for several neighboring outputs. When the regions touch without overlapping, each covered score belongs to just one horizontal window. With gaps, a score can lie between two complete windows and have no influence on either.

The vertical direction follows its own rule. Regions can overlap in height and leave gaps in width. A picture of disjoint squares, common in introductions to pooling, captures only one combination of window and stride choices.

For a width of one and horizontal stride three, every third column is selected. If the height is also one, the operation simply samples points on a regular grid. This limiting case separates the effect of changing resolution from the effect of comparing several scores.

## Keeping output and input positions separate

The output coordinates count placements. A column number of two in the output means the third horizontal placement. With a stride of two its input window begins at column four. The three columns inside that window are consecutive because the stride describes the distance between starts.

For output row $i$ and column $j$, the upper left corner of the corresponding region is at input row $i\,sH$ and column $j\,sW$. Distances $a$ and $b$ measured within the window then locate individual scores.

$$
I_{i\,sH+a,\ j\,sW+b}
$$

Here $I$ denotes the input map. The distance down ranges from zero through $kH-1$, and the distance across ranges from zero through $kW-1$. Taking the maximum over these distances produces one pooled value.

In the example, output row one and column two correspond to input row one and column four. The six scores are $2,8,0$ on the first row and $5,1,6$ on the second. Their maximum is eight.

Both maps use row-major storage. The top left score of that window lies at flat input position twelve because one complete row of eight comes before column four. Its pooled value belongs at flat output position five because the output has only three columns. The horizontal stride changes which input scores participate, while the output remains densely packed.

## Comparing values without introducing a candidate

A thread responsible for a region needs to retain only the strongest score seen so far. After any number of comparisons, that running maximum should equal the largest of the actual scores examined. This gives a simple way to check a partial calculation.

For the first region, read across the top row and then across the bottom row. The successive best values are $-7,-2,-2,-2,-2,-2$. Once negative two has appeared, every later score is lower. A trace beginning at zero would instead remain at zero through all six comparisons.

Zero is an extra candidate whenever all scores are negative. A genuine score from the region provides a meaningful initial candidate. The mathematical identity for a maximum is negative infinity, because comparing it with any finite value leaves that value unchanged.

Ties pose a different question. Two equal best scores have the same numerical value, so either occurrence leads to the correct pooled result. Some applications record the winning location for a later backward pass. Here the supplied output contains values alone, and no choice between tied positions is visible.

## Mapping pooling to GPU work

A block of sixteen by sixteen threads covers up to 256 pooled values. Each active thread carries out its own region's comparisons in a register and writes the final maximum once. The number of comparisons depends on the window area, while the number of useful threads depends on the output area.

For an input of height thirty-five and width thirty-five, a three by three window with stride two in both directions gives seventeen rows and seventeen columns of results. One block covers the first sixteen rows and columns. Three additional blocks cover the remaining column, remaining row and single corner location.

A boundary thread can have an input coordinate inside the original map even if its proposed window is incomplete. The complete-window counts already capture that restriction. Thinking in terms of valid output positions keeps the comparison region well defined for every active thread.

Overlapping regions require no agreement between their owners. The same input score can be read by several threads, and each compares it against a different collection of neighbors. Since those threads write separate maxima, a shared score never creates competing writes.

## Stride and the cost of reading scores

Look at adjacent output columns while holding the position inside each window fixed. With horizontal stride one, the corresponding input scores are adjacent in memory. With stride two they are separated by two elements. With a larger stride the same group of threads reaches across a wider stretch of memory.

This matters because the GPU can combine nearby requests into memory transactions. More widely spaced reads can require more transactions for the same number of active threads. At the same time, increasing stride usually reduces the number of outputs, so total work may still fall.

For a single row of eight starts and a window three columns wide, stride one covers ten distinct columns. Stride two covers seventeen. Both cases involve twenty-four column visits per window row, but the first offers more reuse. The actual amount served from cache depends on the hardware and the timing of the requests.

## Predicting how one changed score propagates

A useful way to check a pooling calculation is to place one unusually high score into a map of equal low scores. Every window containing the high score must report it. All other windows must keep the low value.

In the earlier four by eight geometry, put the high score at row one and column two. Row one belongs to starts zero and one. Column two belongs to starts zero and two, which correspond to output columns zero and one. The high score therefore appears in a two by two group in the upper left of the output.

Move it to column seven in the same row and it disappears entirely. These two placements check overlap and the unused border with no arithmetic beyond counting. Repeating the test using negative low scores also reveals whether an artificial zero has entered the comparisons.

## Common mistakes to avoid

- **Using zero as a universal starting maximum.** A region containing only negative scores must produce a negative answer.
- **Spacing scores within a window by the stride.** Neighboring scores inside one region are consecutive along each axis.
- **Including a partial border region.** Only complete windows at regular stride positions contribute to the result.
- **Writing a sparse output.** Stride determines where a window begins in the input, while neighboring pooled values occupy consecutive output columns.
- **Assuming every pixel participates.** Gaps between windows and an unused border can both exclude high scores.