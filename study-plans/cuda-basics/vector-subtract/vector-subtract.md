# Vector Subtraction

Vector subtraction measures the signed difference between matching entries in two sequences. For example, a delivery service predicts the time each parcel will take to arrive. The predictions for two parcels are both off by five minutes. One parcel arrives early and the other arrives late. A single number for the size of the error would hide a distinction that matters to anyone trying to improve the predictions.

A **signed difference** preserves that distinction. In this exercise the GPU computes a difference for each pair of values in two vectors. The same parallel arrangement used for addition still works, but now the two input buffers have different roles. You can select the right pair at every position and still get almost every answer wrong by exchanging those roles.

## Choosing the reference

Let $A$ hold the actual travel times and $B$ hold the predictions, both in minutes. An actual time of 23 against a prediction of 18 means the parcel took five minutes longer than expected. An actual time of 13 against the same prediction means it arrived five minutes early.

We are measuring how far the actual value sits above or below the reference value. The exercise fixes the first input as the quantity being measured and the second input as the quantity taken away. For a position $i$ the result is

$$
C_i = A_i - B_i
$$

You can read this from right to left on a number line. Start at the reference $B_i$ and ask what signed movement would land you at $A_i$. Positive movement goes to the right and negative movement goes to the left. That movement is the value stored in $C_i$.

| Parcel index | Actual and predicted minutes | Difference in minutes |
| --- | --- | --- |
| 0 | 23 and 18 | 5 |
| 1 | 13 and 18 | $-5$ |
| 2 | 16 and 16 | 0 |
| 3 | 11.5 and 12 | $-0.5$ |
| 4 | 12 and 11.5 | 0.5 |

The final two rows exchange the same two values. Their answers have equal sizes and opposite signs. This is a useful pair to keep in mind when a calculation seems plausible because its magnitudes look right.

## When the reference is negative

Travel times give us positive inputs, but the buffers can hold negative values too. Consider comparing temperatures with a forecast of $-6$ degrees. A reading of $-2$ is warmer than the forecast by four degrees. Both numbers sit to the left of zero, and moving from $-6$ to $-2$ takes four steps to the right.

The calculation agrees with that picture.

$$
-2 - (-6) = -2 + 6 = 4
$$

A reading of $-9$ against the same forecast gives $-3$. Here the actual value is smaller than the reference. The sign of an input on its own tells you very little about the sign of the result. Their position relative to each other determines the direction.

The same reasoning handles a pair that crosses zero. Going from a forecast of $-2.5$ to a reading of $1$ takes 2.5 degrees to reach zero and another degree to reach one. The resulting difference is 3.5 degrees. Subtracting the sizes of the two temperatures would lose the part of the journey across zero.

## What changes when the inputs move

There are several ways to check the direction of subtraction without recalculating a whole vector. Think about a single parcel with an actual duration of 23 minutes and a prediction of 18 minutes. Its original difference is five minutes.

- **Increase the actual time by two minutes.** The arrival is now seven minutes late because the destination on the number line moved two steps farther right.
- **Increase only the prediction by two minutes.** The arrival is now three minutes late because the starting point moved closer to the actual time.
- **Increase both times by two minutes.** The difference stays at five because the whole journey moved without changing its length or direction.

That last property is often useful when comparing measurements taken relative to different starting points. Two timestamps recorded as minutes after noon have the same separation as the corresponding timestamps measured from midnight, provided both use the same reference and enough precision.

For small whole numbers you can also verify a result by adding it back to the reference. For parcel one, adding $-5$ to 18 returns 13. Adding a positive five instead would give 23 and reveal that the sign was lost.

## Matching records before doing arithmetic

The two vectors arrive in a shared order. Position three in each refers to the same parcel, even if two parcels took the same amount of time. CUDA receives arrays of numbers without parcel identifiers, and the position is the only link between matching records.

A neighboring difference answers a different question. Subtracting consecutive actual times would compare two deliveries with each other. It would also raise a question about which previous parcel to use at position zero. The requested operation already has a partner for the first value in the first position of the other buffer.

This gives a useful check on the shape of the answer. With $N$ records in each input there are $N$ pairs, including the first and the last. For a single parcel there is still one complete pair and one result. No endpoint needs a special arithmetic convention.

The same applies to equal pairs. When a prediction happens to be exact, the corresponding output is a real measurement of zero error. Omitting that write would leave an unknown value in the supplied result buffer. Removing the record would shift the interpretation of every subsequent result.

## Following a pair across a block boundary

The supplied host launch divides the work into blocks of 256 threads. A thread can identify its own block and its position inside that block. To interpret those coordinates, picture a stack of pages with room for 256 parcel records on every page.

The first page contains records zero through 255. The second begins at 256, and its local numbering starts again at zero. Page two in zero based numbering begins at 512. The local number alone cannot identify which parcel a thread should compare.

Consider a report with 514 records. Most of the report is unremarkable, but four records near the end have the following times.

| Global position | Actual and predicted | Expected difference |
| --- | --- | --- |
| 510 | 37 and 35 | 2 |
| 511 | 24 and 31 | $-7$ |
| 512 | 42 and 33 | 9 |
| 513 | 19 and 19.5 | $-0.5$ |

The last two threads of block one own positions 510 and 511. The first two threads of block two own positions 512 and 513. Those four positions are consecutive in all three buffers even though their owners belong to two blocks.

Follow the owner of position 512. Its local position is zero. If it reads the prediction at local position zero while using the correct global position for the actual time, it compares parcel 512 with parcel zero. Given a prediction of 18 for parcel zero, the output would be 24 instead of nine.

This failure can survive a test where every predicted time is the same. Replacing one reference with an identical reference produces no visible change. Varying both inputs across the boundary makes a mistaken pairing much easier to identify.

## Which threads have no records

The third block in that report still contains 256 threads. Only the first two have complete pairs. The remaining 254 have no assigned records in either input and no corresponding space in the output.

Reading a spare position and assuming it contains zero would be unsafe. The buffers have room for exactly 514 elements each. The unused capacity belongs to the arrangement of threads, and the memory allocation does not grow to match it.

There is a subtle difference between an unused thread and a valid thread comparing equal values. An unused thread has no data to inspect. A valid thread comparing two equal travel times has a responsibility to store zero. A check based on the numerical result cannot distinguish these situations safely because obtaining that result already requires reading the inputs.

At a length of exactly 512 every thread in the two launched blocks has work. Testing only that length makes the boundary issue invisible. A length of 513 creates an especially revealing case because the entire final block contains just one valid record.

## Following the memory requests

The input and output buffers hold contiguous float32 values. Each value takes four bytes. Within one buffer the locations of positions 510 and 511 are four bytes apart, as are the locations of positions 511 and 512. Crossing a block boundary leaves the layout unchanged.

For a group of 32 neighboring threads, called a warp, the actual times occupy a consecutive stretch of 128 bytes when every thread has work. The predictions occupy a separate stretch of the same size. The device can combine nearby requests from a warp, a behavior called coalescing.

Subtraction has a mathematical direction, yet there is no requirement for a thread measuring parcel 511 to finish before one measuring parcel 512. Even inside one thread the two input values can be fetched independently. What matters is which role each value takes when both have arrived.

There is also no need to pass data between the two blocks. The owner of parcel 512 never needs a result from parcel 511. Copying the preceding page into a shared workspace would move extra data without supplying any missing information.

## Why a tiny difference can disappear

Float32 represents a finite set of numbers. Around small whole numbers there is plenty of room for fractions such as one half and one quarter. Farther from zero the gap between nearby representable values grows. This matters when you subtract two measurements with a large common starting value.

Consider a clock that reports elapsed seconds near 100 million. Around that size consecutive float32 values are eight seconds apart. The exact readings 100000000 and 100000001 therefore round to the same float32 value when converted to the inputs under ordinary rounding to nearest.

Their stored difference is zero, even though the original readings were a second apart. The information disappeared before the subtraction. Using more precision for the calculation after the two inputs have become identical cannot recover which reading was later.

A smaller example shows why this distinction matters. The numbers 18.25 and 18 are both exactly representable in float32. Their difference of 0.25 is exact as well. Close inputs can yield an accurate small difference when the original measurements survive conversion.

When diagnosing a suspicious answer, distinguish the numbers you intended to supply from the values that actually reached the device. Whole numbers of modest size and fractions in halves or quarters make convenient first checks because they avoid this source of ambiguity.

## Reading a pattern of errors

Return to the delivery report. A summary that counts only the average error could miss two serious problems. The first two parcels have differences of five and negative five, so their average is zero. Reversing both signs leaves that average unchanged. Exchanging the two results does too.

Inspecting individual positions gives stronger evidence. A result of positive five for both parcels suggests that only the size of the error survived. A negative five followed by a positive five could come from reversed arguments or swapped destinations. A third pair with a different magnitude helps separate those explanations.

One especially useful experiment is to change only the prediction for parcel one from 18 to 21. Its result should move from $-5$ to $-8$. Every other answer should stay fixed. An increase of three at that position points toward reversed subtraction. A change at another position suggests a broken link between records.

You can extend this idea to long inputs by placing a distinctive prediction just after a block boundary. Look for the position where its effect appears, the sign of the change and the number of affected outputs. These three observations examine placement, direction and independence separately.

## Common mistakes to avoid

- **Exchanging the measured value and reference.** Every nonzero difference changes sign.
- **Taking the absolute difference.** Early and late deliveries become indistinguishable when their errors have the same size.
- **Comparing adjacent records.** A difference between neighboring parcels ignores the prediction supplied for the current parcel.
- **Reusing a local position for one input.** Later blocks can pair new measurements with predictions from the beginning of the report.
- **Skipping exact matches.** A valid pair of equal values needs an explicit zero in its own output position.
- **Blaming subtraction for lost input precision.** Two timestamps that already rounded to the same float32 value carry no recoverable separation.