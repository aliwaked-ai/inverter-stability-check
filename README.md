# Can you still trust a learned stability check for an inverter when the grid gets weaker?

After a fault, an inverter that follows the grid either locks back onto it or slips. A small neural network can say in advance which it will be, and it can come with a guarantee. This test compares two kinds of guarantee and asks what is left of them when the grid is weaker than the one they were made for. The write-up is in [note.pdf](note.pdf).

- **Statistics:** the limit of the network is set so that at most 1% of the unsafe states pass (split conformal calibration).
- **Proof:** the output of the network falls along every path of a mathematical model until the inverter is at rest, and the computer proves it box by box (a learned Lyapunov function).

**Short answer:** on the grid they were made for, both kept their promise. In a weaker grid that is also 10% weaker than believed, with control 20% slower, 15.6% and 12.0% of the unsafe states passed. Setting the statistical limit on that case brought it back to 1.0%. A proof that holds for every control delay up to a bound let 0.2% pass, but it refuses 23% of the safe states in the weaker grid.

![States that each check approves](approved_states.png)

*Grid strength is the short-circuit ratio. The grey area is really safe, according to a detailed model of the inverter.*

## Results

Unsafe states that pass, in per cent. Mean of three repeats, except for the last row, which uses all three proofs at once:

| Check | Strength 3 to 6 | Strength 1.5 to 3 | The mix | Hardest corner | Control 40% slower |
|---|---|---|---|---|---|
| Equal area, no learning | 9.1 | 3.9 | 5.9 | 6.6 | 4.9 |
| Statistics, as usual | 0.8 | 3.0 | 3.7 | 15.6 | 12.2 |
| Statistics, prepared, limit from the mix | 0.0 | 0.0 | 1.2 | 11.3 | 7.6 |
| Statistics, prepared, limit from the corner | 0.0 | 0.0 | 0.0 | 1.0 | 3.5 |
| Proof, as usual | 0.0 | 2.2 | 2.0 | 12.0 | 11.1 |
| Proof, prepared | 0.0 | 0.0 | 0.0 | 0.1 | 2.3 |
| Proof, prepared, any of the three | 0.0 | 0.0 | 0.0 | 0.2 | 2.6 |

Safe states that are accepted, in per cent:

| Check | Strength 3 to 6 | Strength 1.5 to 3 | The mix | Hardest corner | Control 40% slower |
|---|---|---|---|---|---|
| Equal area, no learning | 39.4 | 33.1 | 37.4 | 36.2 | 34.6 |
| Statistics, as usual | 99.6 | 96.5 | 98.2 | 99.4 | 98.3 |
| Statistics, prepared, limit from the mix | 98.4 | 96.0 | 97.5 | 99.5 | 99.3 |
| Statistics, prepared, limit from the corner | 95.1 | 88.1 | 93.2 | 97.7 | 93.5 |
| Proof, as usual | 89.8 | 93.3 | 90.5 | 96.1 | 95.4 |
| Proof, prepared | 85.3 | 64.5 | 79.7 | 75.3 | 68.6 |
| Proof, prepared, any of the three | 87.3 | 76.7 | 84.4 | 87.0 | 81.9 |

*The mix* has grid strengths from 1.5 to 6, a believed strength up to 10% off and control up to 20% faster or slower. *The hardest corner* is a grid of strength 1.5 to 3 that is 10% weaker than believed, with control 20% slower. The last column lies outside of what the checks were prepared for.

- On the stronger grids nothing shows that anything is wrong. The proof as usual passes only 4 of 14,975 unsafe states there, although its equations leave out the delays of the control.
- An average can hide its worst part. With the limit from the mix, 1.2% pass on the mix and 11.3% in its hardest corner.
- One prepared proof accepts between 48% and 74% of the safe states in the weaker grid, depending on how well its network was trained. Every proof holds on its own, so a state is safe if any of the three approves it. Together they accept 77%.
- Both guarantees end where their assumption ends. With control 40% slower, 3.5% and 2.3% of the unsafe states pass the prepared checks.

![Unsafe states that pass when the grid or the control is not as believed](how_far_it_holds.png)

Every repeat is in `results.csv`.

## Method

- **Inverter:** grid-following, rated current, behind a line to a stiff grid. The phase-locked loop is tuned for a settling time of 100 ms, the current control has a time constant of 2 ms, and the measured voltage passes a 1 ms filter.
- **Detailed model:** eight states. It decides which states are really safe.
- **Simple model:** two states, the angle and the integrator of the phase-locked loop. The textbook version lets the current follow its set value at once. One extra term, `q = w0^2 * tc * tf / xf`, describes the delays of the control. It is 1.3 for this inverter.
- **Statistics:** a network with two layers of 64 units learns safe from unsafe on 40,000 random states. Another 40,000 set the limit.
- **Proof:** a second network of the same size learns the distance from rest, added up over the whole way back. The computer cuts the range of angle, loop speed and grid strength into boxes and shows for each box that the output falls along the equations. States below the proven level are approved.
- **As usual:** grid strengths from 3 to 6 for the statistics, textbook model for the proof.
- **Prepared:** grid strengths from 1.5 to 6, a believed strength up to 10% off and control up to 20% faster or slower for the statistics. The proof holds for every `q` from 0 to 2, also when it keeps changing.
- **Test:** 40,000 random states for each condition. Learning, proof and test are repeated three times.

## Run it

```
pip install -r requirements.txt
python weaker_grid.py
python figures.py
```

The second line takes about half an hour on two processor cores. It writes `results.csv` and `plane.npz`, and the third line draws the figures from them. Version 1 was repeated on a second computer (Windows instead of Linux) and gave identical numbers in all 266 rows of `results.csv`. Version 2 changes 69 of these rows, all of them for control that is at least 30% slower.

`check_models.py` checks the models: an independent solver gives the same verdict as the detailed model in 400 of 400 runs, and with control ten times faster the detailed model agrees with the textbook model in 400 of 400. Simulated exactly, the textbook model calls 14.3% of the unsafe states on grids of strength 1.5 to 3 safe. With the delay term it is 0.8%. On the simple model, with a delay term that jumps at random between 0 and 2, none of 47,717 approved states slips.

## What did not work at first

- The first proof covered the textbook model only. It did well on the stronger grids, and only the weaker grid showed that the equations were not good enough.
- The first prepared statistics had their limit from the mix only. The tests of single conditions showed the gap.
- Learning the remaining distance itself gave almost no proven region. Learning its logarithm did.
- These choices were made with other random numbers than the ones reported.
- Version 1 followed each state for 0.8 s only and counted states that swing for longer as unsafe. Version 2 follows them for 4 s. This changes only the tests with control at least 30% slower: at 40%, 3.5% and 2.3% pass the prepared checks and not 6.0% and 4.2%.

## Limits

- One inverter with a fixed set value for its current, behind a stiff grid. The DC side is left out.
- The proof holds for the simple model with any delay term from 0 to 2. For the detailed model it is only tested. There the term leaves this range at times: 80% of the values lie between 0.5 and 2.1.
- Rounding errors are ignored in the proof.
- The states are random and not recorded faults. An operator would also have to estimate the angle and the grid strength.
- Cutting boxes works for three dimensions and not for a grid with many inverters.
- None of the methods is new. The contribution is the comparison.

## Related work

- Liu, Meng, Fitzsimmons and Zhou (2025) learn Lyapunov functions with neural networks and verify them. [doi:10.1016/j.automatica.2025.112193](https://doi.org/10.1016/j.automatica.2025.112193)
- Angelopoulos and Bates (2023) explain conformal prediction. [doi:10.1561/2200000101](https://doi.org/10.1561/2200000101)
- Wu, Lyu, Wang and Blaabjerg (2024) show when the current control can be left out of the model of an inverter. [doi:10.1109/TEC.2023.3314095](https://doi.org/10.1109/TEC.2023.3314095)
- Yuankang Li's [tsa-conformal](https://github.com/Echo09z/tsa-conformal) (2026) tests the statistical guarantee on the IEEE 39-bus system when lines are out, and finds the same weakness.

The full list is in the note.

The code and the text were written with AI assistance (Claude).
