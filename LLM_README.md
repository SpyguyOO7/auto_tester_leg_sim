# 2-Link Robotic Leg Simulator & Dynamic System Identification Auto-Tester

## 1. Project Goal

Build a Python-based **simulation and automatic parameter-identification ("auto-tester") pipeline** for a planar 2-link robotic leg (hip + knee, torque input on each joint):

1. **Simulate** the nonlinear 2-link leg accurately using Euler-Lagrange dynamics and RK4 integration.
2. **Excite** the leg with a rich trajectory (e.g., multi-sine / Fourier series tracked by a PD controller, or torque excitation) while hiding the true physical parameters ("hidden system inputs").
3. **Recover** the physical/base inertial and friction parameters automatically from recorded joint states and torques using **linear least squares** on the dynamic regressor.
4. **Visualize** everything with Matplotlib animations (2D leg motion) and diagnostic plots (trajectories, torques, ground-truth vs. recovered parameters, residual errors).
5. **Validate under realistic hardware conditions** (encoder noise, quantization, Coulomb friction, torque noise, filtering) so the exact same identification code can later be run on an IRL robotic leg to measure its real parameters.

---

## 2. Physical Model & Coordinate Convention

We model a planar 2-link leg swinging in the vertical $(x, y)$ plane with gravity $g = 9.81\ \text{m/s}^2$ pointing in the $-y$ direction.

### Generalized Coordinates
- $\theta_1$: Hip angle measured counter-clockwise from **straight down** ($\theta_1 = 0$ is hanging straight down).
- $\theta_2$: **Relative** knee angle measured counter-clockwise from link 1 ($\theta_2 = 0$ means the leg is completely straight).
- State vector: $x = [\theta_1, \theta_2, \dot{\theta}_1, \dot{\theta}_2]^T$
- Torque input vector: $\tau = [\tau_1, \tau_2]^T$

### Forward Kinematics
- Knee joint position:
  $$x_{\text{knee}} = l_1 \sin\theta_1, \qquad y_{\text{knee}} = -l_1 \cos\theta_1$$
- Foot position (for animation; $l_2$ does not affect free-swinging dynamics):
  $$x_{\text{foot}} = l_1 \sin\theta_1 + l_2 \sin(\theta_1 + \theta_2), \qquad y_{\text{foot}} = -l_1 \cos\theta_1 - l_2 \cos(\theta_1 + \theta_2)$$
- Link 1 COM:
  $$x_{c1} = l_{c1} \sin\theta_1, \qquad y_{c1} = -l_{c1} \cos\theta_1$$
- Link 2 COM:
  $$x_{c2} = l_1 \sin\theta_1 + l_{c2} \sin(\theta_1 + \theta_2), \qquad y_{c2} = -l_1 \cos\theta_1 - l_{c2} \cos(\theta_1 + \theta_2)$$

### Physical Link & Joint Parameters
Because the leg moves in a 2D plane, each link only rotates around one axis and has a **scalar** moment of inertia $I_i$ about its center of mass:
- Link 1 (thigh): mass $m_1$, length $l_1$, COM distance from hip $l_{c1}$, inertia about COM $I_1$.
- Link 2 (shin): mass $m_2$, total length $l_2$ (visual/contact only), COM distance from knee $l_{c2}$, inertia about COM $I_2$.
- Joint damping (viscous): $b_1, b_2$.
- Optional IRL extensions: Coulomb (dry) friction $f_{c1}, f_{c2}$, and reflected motor rotor inertia $N_i^2 I_{\text{motor}, i}$ added to the diagonals of $M(q)$.

---

## 3. Equations of Motion (Euler-Lagrange)

The standard manipulator equation is:

$$M(q)\ddot{q} + c(q, \dot{q}) + g_{\text{vec}}(q) + b \odot \dot{q} = \tau$$

### What the $2 \times 2$ Mass/Inertia Matrix $M(q)$ Means
For a single pendulum, rotational inertia is a scalar ($I\ddot{\theta} = \tau$). For a 2-link leg:
1. **Effective inertia depends on pose $q$** (specifically knee angle $\theta_2$: a straight leg has higher inertia about the hip than a tucked leg).
2. **Joints are dynamically coupled** (accelerating the knee creates a reaction torque at the hip, and vice versa).

Kinetic energy $T = \frac{1}{2}\dot{q}^T M(q)\dot{q}$ yields a symmetric, positive-definite $2 \times 2$ matrix:
- **$M_{11}$:** Hip inertia when accelerating the hip with a locked knee ($\ddot{\theta}_2 = 0$).
- **$M_{22}$:** Knee inertia when accelerating the knee with a fixed hip ($\ddot{\theta}_1 = 0$) — constant!
- **$M_{12} = M_{21}$:** Coupling inertia between hip and knee.

Explicitly:

$$M_{11} = I_1 + m_1 l_{c1}^2 + I_2 + m_2\left(l_1^2 + l_{c2}^2 + 2 l_1 l_{c2}\cos\theta_2\right)$$

$$M_{22} = I_2 + m_2 l_{c2}^2$$

$$M_{12} = M_{21} = I_2 + m_2 l_{c2}^2 + m_2 l_1 l_{c2}\cos\theta_2$$

### Lumped (Base) Inertial Parameters
All physical link parameters enter the dynamics only through 5 constant combinations:

$$p_1 = I_1 + m_1 l_{c1}^2 + m_2 l_1^2$$
$$p_2 = I_2 + m_2 l_{c2}^2$$
$$p_3 = m_2 l_1 l_{c2}$$
$$p_4 = m_1 l_{c1} + m_2 l_1$$
$$p_5 = m_2 l_{c2}$$

Written with these base parameters:

- **Mass matrix:**
  $$M(q) = \begin{bmatrix} p_1 + p_2 + 2p_3\cos\theta_2 & p_2 + p_3\cos\theta_2 \\ p_2 + p_3\cos\theta_2 & p_2 \end{bmatrix}$$

- **Coriolis & centrifugal vector:**
  $$c(q, \dot{q}) = \begin{bmatrix} -p_3 \sin\theta_2 \left(2\dot{\theta}_1\dot{\theta}_2 + \dot{\theta}_2^2\right) \\ p_3 \sin\theta_2\,\dot{\theta}_1^2 \end{bmatrix}$$

- **Gravity torque vector:**
  $$g_{\text{vec}}(q) = \begin{bmatrix} p_4 g \sin\theta_1 + p_5 g \sin(\theta_1 + \theta_2) \\ p_5 g \sin(\theta_1 + \theta_2) \end{bmatrix}$$

- **Viscous damping vector:**
  $$d(\dot{q}) = \begin{bmatrix} b_1 \dot{\theta}_1 \\ b_2 \dot{\theta}_2 \end{bmatrix}$$

*(Optional IRL Coulomb friction adds $[f_{c1}\operatorname{sign}(\dot{\theta}_1),\, f_{c2}\operatorname{sign}(\dot{\theta}_2)]^T$.)*

---

## 4. Forward Simulation Strategy (RK4 vs. Linearization)

- **For simulating the leg:** Do **not** linearize the ODEs into state-space matrices $(A, B)$ at every timestep. Because $M(q)$ is only $2 \times 2$, solving for the exact nonlinear acceleration is trivial and fast:
  $$\ddot{q} = M(q)^{-1}\big(\tau - c(q, \dot{q}) - g_{\text{vec}}(q) - d(\dot{q})\big)$$
  Step the state $x = [\theta_1, \theta_2, \dot{\theta}_1, \dot{\theta}_2]^T$ forward with **4th-order Runge-Kutta (RK4)** using a fixed timestep (e.g., $\Delta t = 0.001\ \text{s}$ or $0.002\ \text{s}$).
- **When linearization is useful:** Local linearization $(A(x), B(x))$ can be added later if needed for linear control design (LQR/MPC), not for the forward physics simulation.

---

## 5. System Identification via the Linear Regressor

Even though the dynamics are nonlinear in $(q, \dot{q})$, they are **linear in the base parameter vector**:

$$\pi = \begin{bmatrix} p_1 & p_2 & p_3 & p_4 & p_5 & b_1 & b_2 \end{bmatrix}^T$$

At any sample time $k$, the manipulator equation can be written as:

$$Y(q_k, \dot{q}_k, \ddot{q}_k)\,\pi = \tau_k$$

where $Y_k$ is a $2 \times 7$ matrix:

- **Row 1 (hip torque $\tau_1$):**
  $$\begin{bmatrix} \ddot{\theta}_1 & \ddot{\theta}_1 + \ddot{\theta}_2 & (2\ddot{\theta}_1 + \ddot{\theta}_2)\cos\theta_2 - (2\dot{\theta}_1\dot{\theta}_2 + \dot{\theta}_2^2)\sin\theta_2 & g\sin\theta_1 & g\sin(\theta_1+\theta_2) & \dot{\theta}_1 & 0 \end{bmatrix}$$

- **Row 2 (knee torque $\tau_2$):**
  $$\begin{bmatrix} 0 & \ddot{\theta}_1 + \ddot{\theta}_2 & \ddot{\theta}_1\cos\theta_2 + \dot{\theta}_1^2\sin\theta_2 & 0 & g\sin(\theta_1+\theta_2) & 0 & \dot{\theta}_2 \end{bmatrix}$$

### Solving for Hidden Parameters
Stack $Y_k$ and $\tau_k$ across $N$ timesteps into a tall matrix $W \in \mathbb{R}^{2N \times 7}$ and vector $T \in \mathbb{R}^{2N}$:

$$W\pi = T \implies \hat{\pi} = \arg\min_\pi \|W\pi - T\|_2^2$$

Solve in one shot using `numpy.linalg.lstsq`.

### Identifiability Notes
- From motion and torque data alone, only the **base parameters** $\pi$ are uniquely identifiable (for instance, $I_1$, $m_1 l_{c1}^2$, and $m_2 l_1^2$ always appear summed in $p_1$).
- For simulation and model-based control, $\hat{\pi}$ is already complete—you don't need the separated individual values.
- If you *do* want individual physical parameters, measuring easy quantities directly (e.g., $l_1$ with a ruler, $m_1$ and $m_2$ on a scale) lets you algebraically back out $l_{c1}, l_{c2}, I_1, I_2$ from $\hat{\pi}$:
  - $l_1 = p_3 / p_5$ (this one is even recoverable purely from motion without a ruler!)
  - Given $m_2$: $l_{c2} = p_5 / m_2$, and $I_2 = p_2 - m_2 l_{c2}^2$.
  - Given $m_1, m_2, l_1$: $l_{c1} = (p_4 - m_2 l_1) / m_1$, and $I_1 = p_1 - m_1 l_{c1}^2 - m_2 l_1^2$.

---

## 6. Practical Considerations for Transitioning to an IRL Leg

To make sure the auto-tester works on real hardware and not just ideal simulation:

1. **Persistent Excitation Trajectory:**
   - Use a **Fourier series** (sum of 3–5 sine/cosine waves at different frequencies) as a reference trajectory for each joint, tracked by a simple PD controller so the leg stays safely within joint limits.
   - Check the **condition number** of the stacked regressor matrix $W$ (`np.linalg.cond(W)`)—lower condition number means better parameter separation and less sensitivity to noise.
2. **Handling Noisy Acceleration ($\ddot{q}$):**
   - Real hardware only measures joint angles $q$ (encoders) and motor currents (torques). Double-differentiating noisy $q$ to get $\ddot{q}$ amplifies noise.
   - Use zero-phase low-pass filtering (e.g., `scipy.signal.filtfilt` with a Butterworth filter) applied identically to both the regressor columns $W$ and the torque vector $T$ (or smooth $q$ with Savitzky-Golay / Butterworth before central differencing, then filter both sides).
3. **Additional IRL Effects (Phase 3+):**
   - Encoder quantization + Gaussian noise.
   - Torque/current measurement noise and torque saturation limits.
   - Coulomb (dry) friction $f_{c1}, f_{c2}$.
   - Reflected motor rotor inertia $N^2 I_{\text{motor}}$ (adds directly to $p_1$ and $p_2$, so the regressor structure stays identical).

---

## 7. Python Tech Stack & Code Organization

### Dependencies
- `numpy` — vector/matrix math, RK4 integration, linear least squares
- `matplotlib` — static diagnostic plots and 2D leg animations (`matplotlib.animation.FuncAnimation`)
- `scipy` — zero-phase Butterworth filtering (`scipy.signal`) for noisy/IRL data (added in Phase 3)

### Proposed Flat File Structure
Keep all scripts visible, flat, small, and easy to read (one clear job per function, descriptive names, plain loops where clearest):

```text
leg_auto_test/
├── README.md
├── LLM_README.md
├── leg_dynamics.py            # Base parameter conversion, M(q), C(q, dq), g(q), RK4 step
├── excitation_controller.py   # Multi-sine Fourier reference trajectory + PD torque controller
├── system_identification.py   # Regressor builder Y(q, dq, ddq), least squares solver, filtering
├── visualize_leg.py           # Matplotlib 2D leg animation and diagnostic plots
└── run_auto_test.py           # Main entry point: runs hidden-param sim -> SysID -> plots/animation
```

---

## 8. Matplotlib Plots & Animations Plan

1. **2D Leg Animation (`FuncAnimation`):**
   - Draws the hip pivot, upper link (thigh), knee joint, lower link (shin), foot, and link COM markers moving in real time.
   - Optional ghost overlay comparing the **true leg** vs. a **re-simulated leg using the identified parameters** (they should overlap almost identically!).
   - Live timestamp and joint torque indicators; option to display interactively or save as `.gif` / `.mp4`.

2. **Diagnostic Plots (multi-panel figure):**
   - **Joint Trajectories:** $\theta_1(t), \theta_2(t)$ actual vs. reference excitation trajectory (and velocities $\dot{\theta}_1, \dot{\theta}_2$).
   - **Joint Torques & Fit Validation:** Measured/simulated torque $\tau(t)$ vs. predicted torque $Y(q, \dot{q}, \ddot{q})\hat{\pi}$ and torque residuals $\tau - \hat{\tau}$.
   - **Parameter Recovery Bar Chart:** Ground-truth base parameters $\pi_{\text{true}}$ vs. estimated $\hat{\pi}$, plus percent error annotations (and regressor condition number).

---

## 9. Detailed Implementation Plan

### Phase 1 — Nonlinear 2-Link Simulator & Animation
- [ ] Implement `leg_dynamics.py`:
  - Function to compute base parameters $\pi$ from physical parameters $(m_1, m_2, l_1, l_{c1}, l_{c2}, I_1, I_2, b_1, b_2)$.
  - Functions for mass matrix, Coriolis/centrifugal vector, gravity vector, damping, and forward acceleration $\ddot{q}$.
  - RK4 integrator step function.
- [ ] Sanity-check physics:
  - With zero torque and zero damping ($\tau = 0, b = 0$), verify total mechanical energy $E = T + V$ stays constant over time.
  - With nonzero damping, verify the leg settles smoothly to straight down ($\theta_1 = 0, \theta_2 = 0$).
- [ ] Implement basic 2D leg animation in `visualize_leg.py` and confirm motion looks physically right.

### Phase 2 — Clean System Identification Auto-Tester (Zero Noise)
- [ ] Implement `excitation_controller.py`:
  - Multi-sine Fourier reference generator for $(\theta_{1,\text{ref}}, \theta_{2,\text{ref}}, \dot{\theta}_{1,\text{ref}}, \dot{\theta}_{2,\text{ref}})$.
  - PD controller generating joint torques $\tau$ (with optional torque clipping).
- [ ] Implement `system_identification.py`:
  - Single-sample regressor $Y(q, \dot{q}, \ddot{q})$ and stacked regressor $W$.
  - Least squares solver (`np.linalg.lstsq`) returning $\hat{\pi}$, condition number of $W$, and torque residuals.
  - Helper to back out individual physical parameters when $(m_1, m_2)$ are known.
- [ ] Build `run_auto_test.py` and verify **near-machine-precision recovery** (< 0.01% error) when using exact states and accelerations.
- [ ] Add all diagnostic plots + true-vs-identified ghost overlay animation in `visualize_leg.py`.

### Phase 3 — Realistic Sensor & Hardware Simulation
- [ ] Add a simulated sensor/hardware layer (toggleable in `run_auto_test.py`):
  - Only measure $q$ (with encoder quantization + Gaussian noise) and $\tau$ (with current/torque noise).
  - Estimate $\dot{q}$ and $\ddot{q}$ numerically from noisy $q$.
  - Add zero-phase Butterworth filtering (`scipy.signal.filtfilt`) to smooth derivatives and filter both $W$ and $T$.
- [ ] Add optional Coulomb friction $f_{c1}, f_{c2}$ to both simulator and regressor (expanding $\pi$ from 7 to 9 parameters).
- [ ] Benchmark parameter recovery accuracy across noise levels and excitation trajectories (comparing condition numbers).

### Phase 4 — IRL Hardware Readiness
- [ ] Define a clean CSV/NumPy log format (`time, theta1, theta2, tau1, tau2`) so `system_identification.py` can ingest real hardware logs directly without touching the simulator.
- [ ] Add a cross-validation check: fit $\hat{\pi}$ on trajectory A, then validate torque prediction and forward-sim rollout on an unseen trajectory B.
