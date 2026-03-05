# 2D Barnes-Hut N-Body Simulation

An optimized gravitational N-body simulation in C using the **Barnes-Hut algorithm** with **OpenMP** parallelization. The Barnes-Hut algorithm reduces the computational complexity from O(N²) to O(N log N) by hierarchically grouping distant particles via a quadtree and approximating their gravitational influence as a single body.

<p align="center">
  <img src="performance/animations/nBodies_2000_theta_1.0_comparison.gif" width="700" alt="Barnes-Hut vs Brute Force comparison">
</p>
<p align="center"><em>Barnes-Hut (blue) vs Brute Force (red) — 2000 particles, θ = 1.0, 200 iterations</em></p>

---

## Algorithm

### Quadtree Construction

At each timestep, all particles are inserted into a **quadtree** that recursively subdivides 2D space into four quadrants until each leaf contains at most one body.

```
┌───────────────────────────┐
│               │           │
│       ●       │           │
│               │           │
│───────────────│           │
│       │       │           │
│   ●   │       │     ●     │
│       │       │           │
│───────┼───────┼───────────│
│       │       │           │
│       │   ●   │           │
│       │       │           │
│       │       │     ●     │
│       │       │           │
└───────────────────────────┘
```

After building the tree, a bottom-up traversal computes the **total mass** and **center of mass** for every internal node.

### Barnes-Hut Approximation Criterion

For each particle, forces are computed by traversing the tree. A distant cluster of particles can be treated as a single body when:

$$\frac{s}{d} < \theta$$

where:
- **s** = width of the quadtree cell
- **d** = distance from the particle to the cell's center of mass
- **θ** = accuracy parameter (typically 0.5 ≤ θ ≤ 1.0)

When this criterion is satisfied, all bodies in the cell are approximated as a single body located at their center of mass. Otherwise, the algorithm recurses into the cell's children. Lower θ means higher accuracy but more computation; higher θ means faster runtime but less precision.

### Force Computation

Gravitational forces use a **softening parameter** ε = 10⁻⁴ to prevent singularities at short distances:

$$F_n = \sum_k \frac{G \cdot m_n \cdot m_k \cdot r_{n,k}}{\sqrt{(r^2 + \epsilon^2)^3}}$$

### Time Integration

Particles advance using a simple **Euler integration** with a fixed timestep dt = 0.0001:

```
v += F * dt
x += v * dt
```

### Parallelization

The force computation step is parallelized using **OpenMP**. Since each particle's force accumulation is independent once the quadtree is built, the outer loop over particles is distributed across threads with `#pragma omp parallel for schedule(dynamic)`. The tree traversal itself is read-only, so no synchronization is needed.

---

## Project Structure

```
├── src/
│   ├── barnes_hut.c     # Main simulation loop, force computation, I/O
│   ├── quadtree.c        # Quadtree construction, insertion, mass summary, force traversal
│   ├── quadtree.h        # Particle and QuadTree data structures, constants
│   ├── timer.c           # Wall-clock timer using gettimeofday
│   └── timer.h
├── performance/
│   ├── run_time_performance_graph.png
│   ├── accuracy/         # Accuracy comparison plots (RMS, max errors)
│   └── animations/       # Simulation GIFs
├── analyze_simulation.py # Python script for accuracy analysis & animation generation
├── Makefile
└── README.md
```

---

## Building & Running

### Prerequisites
- **GCC** with OpenMP support (e.g., `gcc-15` via Homebrew on macOS)
- `make`

### Build

```bash
make
```

> **macOS Note:** The Makefile uses `gcc-15` for OpenMP support. Apple's default `clang` does not ship with OpenMP. Install via: `brew install gcc`

### Run

```bash
# usage: ./barnes_hut <nBodies> <nIters> <theta> <useBruteforce>
./barnes_hut 5000 200 0.5 0    # Barnes-Hut only
./barnes_hut 2000 200 1.0 1    # Both methods (for comparison)
```

| Parameter | Description |
|-----------|-------------|
| `nBodies` | Number of particles |
| `nIters` | Number of simulation timesteps |
| `theta` | Barnes-Hut accuracy parameter (0.5–1.0) |
| `useBruteforce` | 0 = Barnes-Hut only, 1 = run both methods for comparison |

### Thread Control

```bash
OMP_NUM_THREADS=8 ./barnes_hut 10000 200 0.5 0
```

---

## Performance

### Barnes-Hut vs Brute Force

Benchmarked over 200 iterations with varying particle counts and θ values:

| N | θ | Barnes-Hut (s) | Brute Force (s) | Speedup |
|---|---|---|---|---|
| 500 | 0.5 | 0.082 | 0.067 | 0.82 |
| 500 | 0.7 | 0.061 | 0.063 | 1.03 |
| 500 | 1.0 | 0.049 | 0.064 | 1.31 |
| 1,000 | 0.5 | 0.201 | 0.238 | 1.18 |
| 1,000 | 0.7 | 0.150 | 0.243 | 1.62 |
| 1,000 | 1.0 | 0.119 | 0.246 | 2.07 |
| 2,000 | 0.5 | 0.517 | 0.939 | 1.82 |
| 2,000 | 0.7 | 0.351 | 0.969 | 2.76 |
| 2,000 | 1.0 | 0.271 | 0.990 | 3.65 |
| 5,000 | 0.5 | 1.727 | 6.068 | 3.51 |
| 5,000 | 0.7 | 1.036 | 6.230 | 6.01 |
| 5,000 | 1.0 | 0.783 | 6.307 | 8.05 |
| 10,000 | 0.5 | 3.843 | 24.461 | 6.37 |
| 10,000 | 0.7 | 2.228 | 25.136 | 11.28 |
| 10,000 | 1.0 | 1.694 | 25.407 | **15.00** |

<p align="center">
  <img src="performance/run_time_performance_graph.png" width="600" alt="Runtime performance comparison">
</p>

**Key observations:**
- For small N (≤500), brute force can be competitive due to the overhead of quadtree construction and mass summarization
- As N increases, the O(N log N) complexity dominates — achieving up to **15x speedup** at N=10,000 with θ=1.0
- Higher θ reduces tree traversal depth, trading accuracy for speed

---

## Accuracy Assessment

Accuracy is measured by comparing Barnes-Hut output against the brute-force reference across all particles after 200 iterations.

### RMS Position Error

<p align="center">
  <img src="performance/accuracy/accuracy_vs_theta_rms_position.png" width="500" alt="RMS position error vs theta">
</p>

RMS position error increases with θ across all particle counts. To maintain accuracy, θ should be kept between 0.5 and 0.75.

### RMS Velocity Error

<p align="center">
  <img src="performance/accuracy/accuracy_vs_theta_rms_velocity.png" width="500" alt="RMS velocity error vs theta">
</p>

Velocity errors are less sensitive to θ than position errors. For N=5,000 and N=10,000, there's a slight dip at θ=0.75, suggesting possible stabilization effects.

### RMS Force Error

<p align="center">
  <img src="performance/accuracy/accuracy_vs_theta_rms_force.png" width="500" alt="RMS force error vs theta">
</p>

Force errors do not increase monotonically with θ — different particle counts show different behavior, suggesting a stabilization point that varies with N.

### Max Position Error

<p align="center">
  <img src="performance/accuracy/accuracy_vs_theta_max_position.png" width="500" alt="Max position error vs theta">
</p>

Larger particle counts (N ≥ 5,000) show significantly higher max errors at high θ, suggesting position divergence accumulates more severely in dense systems.

### Max Force Error

<p align="center">
  <img src="performance/accuracy/accuracy_vs_theta_max_force.png" width="500" alt="Max force error vs theta">
</p>

Max force error plateaus for N ≥ 2,000, while smaller systems (N < 2,000) behave erratically at higher θ.

---

## Initial Conditions

All particles are uniformly randomly initialized:
- Positions: x, y ∈ [-1, 1]
- Velocities: vx = vy = 0
- Forces: Fx = Fy = 0
- Mass: 1.0
- Random seed: 42 (deterministic)