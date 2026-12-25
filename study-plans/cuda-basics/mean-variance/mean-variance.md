# Mean and Variance

The **mean** describes where a set of readings is centered. The **variance** measures the average squared distance of the readings from that center. Two machines can fill containers to the same average weight while differing widely in consistency. On a GPU, a group of threads may see only a few readings, so the distinction between a local average and the overall average matters for both quantities.

## One average can describe very different batches

Consider two batches of four containers. The first weighs $9,10,10,11$ grams and the second weighs $4,8,12,16$ grams. Both batches contain forty grams in total, and both would give ten grams per container if the contents were redistributed equally.

That equal share is the arithmetic mean. Let $x_i$ be the reading at position $i$ in the input vector, with positions starting at zero. There are $N$ readings in all, so the population mean $\mu$ is

$$
\mu=\frac{1}{N}\sum_{i=0}^{N-1}x_i.
$$

The mean can also be viewed as a balance point. For the second batch, the readings below ten have shortfalls of six and two grams. The readings above ten have surpluses of two and six grams. The shortfalls and surpluses balance exactly.

The first batch balances too, but moving just one gram from the heaviest container to the lightest would make all four weights equal. The second batch would require a much larger redistribution. A second statistic can describe this difference without listing every reading.

## Why the distances are squared

The signed departure of a reading is $x_i-\mu$. Adding these departures always gives zero in exact arithmetic because the original total equals $N\mu$. An average of signed departures would therefore assign the same spread to every batch.

Squaring each departure gives a positive contribution for any reading away from the mean. It also gives more influence to larger departures. A container six grams from the mean contributes thirty-six squared grams, nine times as much as one two grams away.

| Second batch weight | Departure | Squared departure |
| --- | --- | --- |
| $4$ | $-6$ | $36$ |
| $8$ | $-2$ | $4$ |
| $12$ | $2$ | $4$ |
| $16$ | $6$ | $36$ |

The squared departures total eighty. The **population variance**, written $\sigma^2$, is the average of those squared departures over the complete set of readings.

$$
\sigma^2=\frac{1}{N}\sum_{i=0}^{N-1}(x_i-\mu)^2
$$

The second batch has variance twenty. The first batch has departures of negative one, zero, zero and one, giving a squared total of two and a variance of one half. The means match even though the second variance is forty times the first.

Variance has squared units. Taking its square root would give the standard deviation, a quantity measured in grams for these containers. The requested second output retains the squared units, so the second batch contributes twenty to that output.

## The population determines the divisor

The input vector is the complete population being described. Every reading has weight $1/N$ in the mean and contributes the same fraction of its squared departure to the variance.

A different situation arises when a statistician has a sample and wants to estimate the variance of a larger population. Using a mean estimated from that same sample tends to reduce the observed squared departures. The familiar divisor $N-1$ corrects for that effect under standard sampling assumptions.

Here the goal is to describe exactly the supplied readings. Dividing the second batch's squared total of eighty by three would yield about $26.67$, which answers a different statistical question. Dividing by four gives the average squared departure of these four actual containers.

The distinction becomes decisive at length one. A single reading of negative seven has mean negative seven. Its departure from itself is zero, so the population variance is zero. The population definition remains meaningful even for this smallest valid vector.

A constant vector behaves similarly at any length. Every reading equals the common mean and every squared departure vanishes. A large constant level contributes to the mean without creating any spread.

## A shift moves the center and leaves the spread

Add one hundred grams of packaging to every container in the second batch. The readings become $104,108,112,116$ and the mean becomes 110. The departures remain negative six, negative two, two and six. The variance stays twenty.

Now change the measurement unit from grams to milligrams. Every reading and its mean grow by a factor of one thousand. Each departure grows by that same factor and its square grows by a factor of one million.

These transformations give predictions that work for any input vector.

| Change to readings | Change to mean | Change to variance |
| --- | --- | --- |
| Add a constant | Add that constant | Unchanged |
| Multiply by two | Double | Multiply by four |
| Reverse all signs | Reverse sign | Unchanged |
| Repeat the entire vector | Unchanged | Unchanged |

Repeating the vector doubles both the total and the number of readings. The mean therefore stays fixed. The squared departures repeat as well, so their total and divisor double together.

Changing only one reading has a more subtle effect. The mean shifts for the entire population, which changes the departures of readings whose own values stayed fixed. This dependence matters when separate groups of threads see different portions of the vector.

## Local means need their group sizes

Split the second batch into the first three readings $(4,8,12)$ and the final reading $(16)$. The first group has mean eight and the second has mean sixteen. Averaging those two means equally gives twelve, even though the full mean is ten.

The first mean stands for three containers and the second stands for one. Three copies of eight plus one copy of sixteen give forty, which recovers the total represented by the two groups. Dividing by the full count of four restores the correct mean.

Unequal groups occur naturally on the GPU. The supplied launch groups threads into blocks of 256 and a final group may cover only a few real readings. A group of one actual reading deserves the influence of one reading, regardless of how many thread positions are available in its block.

Consider 257 readings with the first 256 equal to zero and the last equal to 257. The population mean is one. Giving equal influence to the two block means would yield $128.5$, dramatically overstating the influence of a single reading.

Knowing the size of each group resolves the mean calculation. Variance raises a further issue because groups can have different centers even when they have equal sizes.

## A group can be perfectly consistent in a variable population

Take two containers weighing six grams each and two weighing fourteen grams each. Group the sixes together and the fourteens together. Each group has variance zero around its own mean.

The full mean is ten. Every container is four grams away from it, so the full variance is sixteen. Averaging the two zero variances would erase the entire spread.

| Group | Distance of group mean from ten | Variance within group |
| --- | --- | --- |
| $6,6$ | $4$ | $0$ |
| $14,14$ | $4$ | $0$ |

There are two sources of variation in a grouped population.

- Readings can differ from their own group's mean. This is the variation within groups.
- Group means can differ from the overall mean. This is the variation between groups.

The second source explains all the spread in this example. For groups with both kinds of variation, each original departure from the global mean contains a local departure and a shift of the group center.

Squaring that sum creates a cross term involving the local departure. Across a complete group, the local departures sum to zero, so the cross terms cancel. The squared local departures and the squared shift of the group center both remain.

This reasoning explains what information a summary of a group must retain. A count and a local variance alone cannot tell us whether the group was centered at six, fourteen or somewhere else. The missing center can matter more than the entire local spread.

## Dependencies across CUDA blocks

The mean depends on the whole input. A squared departure measured relative to that mean also depends on the whole input, even though its own reading comes from a single position. This creates a timing issue whenever workers use a shared center.

For the two groups of sixes and fourteens, an early center of six would make the first group report zero squared departure. The final center of ten requires that group to account for two squared departures of sixteen. Updating the center later cannot by itself change a subtotal already formed around six.

A block barrier coordinates threads within one block. It establishes no general completion order for the other blocks in a grid. An early block can finish its own readings while another block has yet to begin.

There are several ways to represent partial statistics, and their dependencies differ. A calculation using departures from the final mean needs a completed global center before those departures are meaningful. A calculation using local centers needs enough information to account for how those centers differ when groups meet.

The exercise allows changes to the launch structure while keeping both statistical calculations on the GPU. The relevant question for any arrangement is what each intermediate value represents at the moment another worker reads it. A partial sum, a local mean and a global mean can all occupy one number while carrying different meanings.

## When equivalent equations behave differently

Expanding the squared departures gives a familiar identity. Write $q$ for the average of the squared original readings. In exact arithmetic the population variance also satisfies

$$
\sigma^2=q-\mu^2.
$$

For the batch $4,8,12,16$, the squares total 480 and their average is 120. Subtracting the squared mean of 100 gives twenty, just as the centered calculation did.

Now consider two readings of $19998$ and $20002$. Their mean is twenty thousand, their departures are negative two and positive two, and their population variance is four.

The average square is $400000004$ and the squared mean is $400000000$. The entire variance is contained in the final four units of the larger number. Around four hundred million, adjacent float32 values are spaced thirty-two units apart.

Rounding the average square to float32 can therefore make it identical to the squared mean. The subtraction then produces zero. This is a form of numerical cancellation, where rounding errors in two large quantities dominate their small difference.

A negative computed variance can also appear when the rounded squared mean exceeds the rounded average square. A mathematical average of squared departures is always nonnegative. Replacing a negative result with zero could hide the symptom while still losing a genuine small spread.

Measuring departures near their actual scale helps explain the value of a well-chosen center. The small numbers negative two and positive two can be represented precisely here. The calculation has no need to resolve a difference of four between two rounded quantities near four hundred million when the departures themselves are available.

## Two outputs give two kinds of evidence

The result consists of a mean and a variance in separate one-element float32 buffers. Reading the two together can help isolate a discrepancy. A mean that changes when the input order is permuted by a large amount suggests a coverage or precision issue before considering the spread.

A correct mean paired with an unexpectedly small variance has different possible explanations. Groups may have used their own means and lost the variation between them. Large nearly equal quantities may also have rounded to the same value.

A useful comparison is to shift all readings down by a large common offset. The true variance stays fixed, while the size of the quantities involved in a raw square calculation falls considerably. Another comparison is to rearrange the same readings so that each group contains a mixture of high and low values.

The first comparison probes sensitivity to the baseline. The second probes sensitivity to grouping. In exact arithmetic neither should alter the population variance, so the pattern of any change tells you more than a single incorrect result.

## Common mistakes to avoid

- **Using the sample correction.** The complete population includes every supplied reading, even when there is only one.
- **Giving groups equal influence.** A final group of one reading contributes less weight than a full group of 256.
- **Averaging local variances alone.** Differences between group centers can account for the entire population spread.
- **Reading a partial center too early.** A group can finish its own work before the global mean is available.
- **Reporting standard deviation.** The variance output retains squared units.
- **Subtracting nearly equal rounded squares.** A small genuine variance can disappear against a large common baseline.