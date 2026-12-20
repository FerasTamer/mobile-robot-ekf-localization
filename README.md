# Mobile Robot EKF Localization in 3D (PyBullet)

A differential-drive robot in a 3D physics simulation localises itself with a 360° LiDAR and wheel
encoders, then drives a two-lap square loop on its **own** pose estimate with a Lyapunov-based
(Kanayama) tracking controller. The project compares dead reckoning, a classic 3-state EKF and a
**self-calibrating 5-state EKF** that learns the encoder scale errors online. Each one is checked
against ground truth and against its own claimed uncertainty (NEES).

![The simulated arena](docs/scene.png)

*A 3 m × 3 m room with 8 cylindrical landmarks placed asymmetrically. The robot has 5 cm wheels,
a 30 cm wheelbase, a caster and a LiDAR on top. Physics, wheel contact and the LiDAR rays come
from PyBullet.*

## Research question and contributions

**Question.** When wheel odometry has *systematic* errors (miscalibrated wheel radii), does a filter
that estimates them online stay accurate **and honest about its uncertainty** when the external
sensor drops out, and over what range of errors does a classic EKF stop being safe to drive on?

What this project contributes (a simulation study of known methods, not a new algorithm):

1. **A closed-loop test bed.** The robot is steered by its own estimate in a physics simulation, so
   localisation errors become driving errors (arrival error, cross-track error), not just plots.
2. **Consistency as a pass/fail criterion.** Every filter is judged by NEES against χ² bounds as
   well as by its error, which exposes a filter that is wrong *and* confident.
3. **Evidence over a range, not one point.** A sweep of the encoder mismatch (0–6 %) shows where
   the classic EKF breaks down and that the self-calibrating filter does not (see
   [the sweep](#does-it-hold-over-a-range-of-errors-scale-error-sweep)).
4. **Separating the filter from the plant.** The learned scale factors are explained down to a
   simulator effect (Bullet's rolling factor), measured independently.

**Scope.** Known landmark positions, known data association and a flat floor: this is
localisation, not SLAM. See the caveats below.

## Headline results

Mean ± std over 5 seeds. Errors are in millimetres. The full table is in
[docs/results.md](docs/results.md).

| Scenario | Pose source that steers the robot | Localisation RMS | Arrival error | ANEES (ideal ≈ 3) |
|---|---|---|---|---|
| Nominal | Odometry only (dead reckoning) | 4,145 ± 262 | 5,002 ± 1,145 | — |
| Nominal | EKF, 3-state | 2.24 ± 0.08 | 1.36 ± 0.37 | 2.50 |
| Nominal | EKF, self-calibrating | 2.28 ± 0.02 | 1.44 ± 0.32 | 1.53 |
| 10 s LiDAR outage | EKF, 3-state | 2,983 ± 359 | 2,884 ± 664 | 4,224 |
| 10 s LiDAR outage | EKF, self-calibrating | **17.6 ± 8.6** | **1.81 ± 0.90** | 1.38 |

- **Dead reckoning fails.** The encoders have a 1 % and a 2 % scale error. With them alone the
  robot is off by more than 4 m, drives into the wall and "arrives" about 5 m from the real goal.
- **With the LiDAR, both filters localise to about 2 mm.** In the nominal case the extra states buy
  no accuracy, because the landmarks correct the pose 10 times a second.
- **The difference appears when the LiDAR goes away.** During a 10 s outage (t = 20–30 s) the
  3-state filter dead-reckons with uncorrected scale errors. It ends up about 1 m off while
  claiming roughly 0.2 m of uncertainty. When the LiDAR comes back, the Mahalanobis gate treats
  the correct measurements as outliers (about 2,700 rejections per run), and the filter never
  recovers. The
  self-calibrating filter had already learned the scale errors, so it drifts only centimetres and
  then snaps back to millimetre accuracy.

![Outage experiment](docs/outage.png)

## How it works

```
 PyBullet world ──► wheel encoders (scale error + noise) ──► EKF predict (50 ms)
       │                                                         │
       └──────► LiDAR 360 beams ──► landmark extraction ──► EKF update (100 ms, gated)
                                                                 │
              wheels ◄── saturate ◄── Kanayama controller ◄── estimated pose
```

The loop runs **sense → log → act** each control step, so the logged truth and the logged
estimate always refer to the same instant (see *Lessons* below).

### Motion model (mid-point unicycle)

With wheel rim speeds $u_l, u_r$ from the encoders, $v = (u_l+u_r)/2$ and $\omega = (u_r-u_l)/L$:

$$
\begin{aligned}
x_{k+1} &= x_k + v\,\Delta t \cos(\theta_k + \omega\Delta t/2) \\
y_{k+1} &= y_k + v\,\Delta t \sin(\theta_k + \omega\Delta t/2) \\
\theta_{k+1} &= \theta_k + \omega\,\Delta t
\end{aligned}
$$

The covariance is propagated as $P \leftarrow G P G^\top + V M V^\top$. $G$ and $V$ are the
Jacobians with respect to the state and to $(v, \omega)$. $M$ is the velocity noise from the
classic $\alpha_{1..4}$ model, with small floors so the robot is never treated as noise-free when
it stands still.

### Self-calibrating filter (5 states)

The state is augmented with the encoder scale factors, $\mathbf{x} = [x, y, \theta, c_l, c_r]$.
The true rim speeds are $c_l u_l$ and $c_r u_r$. The scale factors follow a slow random walk, and
the coupling block of the Jacobian is

$$
G_{[0:3,\,3:5]} = V \begin{bmatrix} u_l/2 & u_r/2 \\ -u_l/L & u_r/L \end{bmatrix}
$$

so every landmark update also corrects the wheel calibration through the cross-covariances.

### Measurement model and update

Each landmark observation is range-bearing, $z = [r, \phi]$:

$$
r = \sqrt{\Delta x^2 + \Delta y^2}, \qquad \phi = \operatorname{atan2}(\Delta y, \Delta x) - \theta
$$

Here $\Delta$ is measured from the LiDAR mount, 8 cm ahead of the wheel axle, to the landmark
centre. The update uses:

- **Known correspondences.** Each beam reports which body it hit, so data association is not part
  of this project.
- **A Mahalanobis gate.** A measurement is used only if $\nu^\top S^{-1} \nu \le 9.21$ (χ², 2 DOF,
  99 %).
- **The Joseph-form covariance update**, $P = (I-KH)P(I-KH)^\top + KRK^\top$, which keeps $P$
  symmetric and positive definite.

The landmark centres are estimated from the raw beams, not given. The bearing is the circular mean
of the beam angles. The distance comes from each beam's hit point on the circle,
$D = \rho\cos\delta + \sqrt{R^2 - (\rho\sin\delta)^2}$, averaged over the beams.
$R$ (the measurement noise) is set to twice the residual noise measured from this extractor:
4.9 mm in range and 0.51° in bearing.

### Controller

The robot follows the path with the Kanayama (1990) tracking law. Its Lyapunov function is
$V = \tfrac12(e_x^2+e_y^2) + (1-\cos e_\theta)/k_y$. The controller is reused from my
[path-tracking project](https://github.com/FerasTamer/mobile-robot-pathfinding-simulator). Here it
is fed the **estimated** pose, so localisation error turns directly into driving error. The robot
stops when its own estimate says it has reached the goal. The **arrival error** is the true
distance to the goal at that moment.

## Is the filter honest? (consistency)

Low error alone is not enough. The filter must also *know* how uncertain it is. The normalised
estimation error squared, $\text{NEES} = e^\top P^{-1} e$, should average to 3 (the number of pose
states). For one run, 95 % of samples should fall between 0.216 and 9.348.

![NEES over time](docs/consistency.png)

- **3-state EKF:** ANEES 2.5, with 95 % of samples inside the bounds. This is well calibrated.
- **5-state EKF:** ANEES 1.5, with 91.5 % inside the bounds. It is slightly **under-confident**:
  the extra process noise on the scale factors makes it claim more uncertainty than it has. That is
  the safe direction, and it is why it survives the outage while the over-confident 3-state filter
  does not.

## Online calibration

![Learned encoder scales](docs/calibration.png)

The odometry is given a −1 % (left) and +2 % (right) scale error. If those were the only errors,
the filter should learn $c_l = 1/0.99 = 1.0101$ and $c_r = 1/1.02 = 0.9804$. It learns 1.0266 and
0.9957 instead.

The gap is not a filter error. In Bullet, a wheel covers about **1.7 % more ground** than
$\omega R$ because of its contact model. I measured this independently on a straight run with
perfect encoders: ground speed / rim speed = 1.0174. The filter has no way to tell this effect
from an encoder error, so it absorbs both. The expected values, 1.0174/0.99 = 1.0277 and
1.0174/1.02 = 0.9975, match the learned values to within 0.2 %. The test suite checks the ratio
$c_l/c_r$ (which the rolling factor cancels out of) and the common factor separately.

## Does it hold over a range of errors? (scale-error sweep)

The results above use one calibration error (−1 % left, +2 % right). To test the hypothesis over a
range, the left/right encoder mismatch is swept from 0 to 6 % (split as −e/2 and +e/2), each run
with the same 10 s LiDAR outage, 5 seeds per point (60 missions).

![Scale-error sweep](docs/scale_sweep.png)

| Mismatch | Peak outage error, 3-state | Peak outage error, self-calibrating | ANEES, 3-state | ANEES, self-calibrating |
|---:|---:|---:|---:|---:|
| 0 % | 97 mm | 115 mm | 1.6 | 1.5 |
| 1 % | 296 mm | 136 mm | 2.0 | 1.4 |
| 2 % | 520 mm | 89 mm | 3.2 | 1.5 |
| 3 % | 1,680 mm | 108 mm | 7,487 | 1.5 |
| 4 % | 2,895 mm | 150 mm | 16,108 | 1.4 |
| 6 % | 3,539 mm | 91 mm | 36,280 | 1.5 |

- **The classic EKF has a cliff, not a slope.** Up to 2 % it degrades gracefully and stays
  consistent (ANEES ≈ 3). Between 2 and 3 % the drift during the outage exceeds what its covariance
  allows, the Mahalanobis gate rejects the returning landmarks, and the filter is lost for the rest
  of the mission while claiming high confidence (ANEES in the thousands).
- **The self-calibrating EKF is flat** over the whole range: peak error about 0.1 m and ANEES
  about 1.5 at every mismatch, because the scale factors are learned before the outage starts.
- **There is a small price at 0 %.** With perfect encoders the extra states only add uncertainty,
  and the 5-state filter drifts slightly more during the outage (115 vs 97 mm, within the seed
  spread).

Full numbers: [docs/results.md](docs/results.md#scale-error-sweep-10-s-lidar-outage).

## Lessons and honest caveats

- **A logging bug looked like an inconsistent filter.** At first ANEES was about 11, which
  suggested the filter was badly over-confident. The cause was the order of the loop: the truth
  was logged *after* the physics step and the estimate *before* it, so they were 50 ms apart. With
  sense → log → act, ANEES fell to about 2.2. A regression test now checks that both are logged at
  the same instant.
- **The heading bias comes from systematic encoder error, not noise.** The 3-state filter shows a
  steady −0.5° heading bias. With the calibration error turned off it falls to +0.03°, which
  confirms the cause. This bias is what led to the 5-state filter.
- **The world is idealised.** Landmark positions are known, data association is perfect, and the
  floor is flat. The point of the project is estimation and consistency, not SLAM.
- **The results come from one simulator.** Bullet's contact model (the rolling factor above) is
  part of the "plant". A real robot would have different systematic errors, but the same method
  would estimate them.

## Run it

Python 3.10+. Tested with Python 3.11 and PyBullet 3.2.5.

```bash
pip install -r requirements.txt          # numpy, pybullet, matplotlib
pip install -r requirements-dev.txt      # pytest, ruff (for development)

python demo.py                           # 3D window: watch the EKF drive the robot
python demo.py --mode odometry           # dead reckoning only: watch it drift into the wall
python demo.py --outage 20 30 --no-calibration   # classic EKF loses itself after the outage
python demo.py --outage 20 30            # self-calibrating EKF recovers

python -m pytest                         # 41 tests, about 15 s
python experiments/localization_benchmark.py     # regenerates docs/*.png and docs/results.*
```

In the demo the black trail is the true path and the blue trail is what the robot believes.
Orange rays are the LiDAR beams that hit landmarks. The text shows the live true error and the
filter's claimed σ. `--speed` sets the playback rate (default 2× real time).

## Project layout

| Path | Contents |
|---|---|
| [amr/ekf.py](amr/ekf.py) | Motion and measurement models with Jacobians; `EKFLocalizer` (3- or 5-state, gated, Joseph form) |
| [amr/world.py](amr/world.py) | PyBullet arena, the robot (URDF), wheel drive, ground truth |
| [amr/lidar.py](amr/lidar.py) | Batched ray casting; landmark extraction from raw beams |
| [amr/odometry.py](amr/odometry.py) | Encoders with scale error and noise; dead reckoning |
| [amr/control.py](amr/control.py) | Kanayama Lyapunov tracking controller |
| [amr/mission.py](amr/mission.py) | The closed loop: sense → log → act; metrics (RMS, arrival error, NEES) |
| [demo.py](demo.py) | Interactive 3D visualisation |
| [experiments/](experiments/) | Benchmark that produces every figure and table in this README |
| [tests/](tests/) | Jacobians checked numerically, filter convergence, outage divergence, calibration, physics |

## References

- S. Thrun, W. Burgard, D. Fox, *Probabilistic Robotics*, MIT Press, 2005. Ch. 5 (velocity motion
  model), Ch. 7 (EKF localisation with known correspondences).
- Y. Bar-Shalom, X. R. Li, T. Kirubarajan, *Estimation with Applications to Tracking and
  Navigation*, Wiley, 2001. NEES and consistency testing.
- Y. Kanayama, Y. Kimura, F. Miyazaki, T. Noguchi, "A stable tracking control method for an
  autonomous mobile robot," *Proc. IEEE ICRA*, 1990.
- A. Martinelli, N. Tomatis, R. Siegwart, "Simultaneous localization and odometry self
  calibration for mobile robot," *Autonomous Robots*, 22(1), 2007. Augmented-state estimation of
  odometry parameters.

## License

MIT
