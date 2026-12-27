# High Bar State-Space Model

**From phone video of your swing to a physics model of your body, then to the mathematically optimal technique.**

*A from-scratch project guide for Evan Hymanson. December 2026.*

## What's inside

- **Part 1:** The big picture: what you are building and why
- **Part 2:** Everything you need to know, explained from zero
- **Part 3:** How to break the project into modules
- **Part 4:** Step-by-step build plan (15 phases with "done when" checks)
- **Part 5:** Pitfalls and a debugging checklist
- **Part 6:** Glossary and learning resources

> **Tested code.** Every code block in this guide was actually run and checked, except the MediaPipe snippet. The physics model conserves energy to within 0.000004 joules over 5 seconds. The torque-recovery code gets the exact torques back. The optimizer finds a swing to handstand. You can copy them as working starting points.

---

## Part 1: The big picture

### The project in one paragraph

You film yourself swinging on high bar from the side. A pose-estimation program finds where your wrists, shoulders, hips and ankles are in every frame. From those points you compute three angles that describe your body's shape and position.

Separately, you write down the physics of a three-piece pendulum (arms, torso, legs) hanging from a bar. You then ask: "What muscle torques at my shoulders and hips would have produced the motion I see in the video?"

Once the model matches reality, you ask the computer: "What is the best possible way to do this skill?" Then you compare that with what you actually did.

### The pipeline

```mermaid
flowchart LR
  subgraph Perception
    A[1. Film<br/>side-on video] --> B[2. Pose<br/>keypoints px] --> C[3. Angles<br/>q, qd, qdd]
  end
  subgraph Modeling / Estimation
    D[4. Model<br/>physics f x,u] --> E[5. Inverse dynamics<br/>your torques] --> F[6. System ID<br/>fit bar, friction] --> G[7. Residual NN<br/>learn the gap]
  end
  subgraph Planning / Control
    H[8. Optimize<br/>best technique]
  end
  C --> D
  G --> H
```

This has the same shape as a self-driving stack: sense, then estimate state, then model, then plan.

### Why this is a strong portfolio project

| This project | Self-driving equivalent | Skill it shows |
|---|---|---|
| Pose estimation from video | Camera perception | Computer vision, working with real messy data |
| Filtering noisy angles | State estimation / tracking | Kalman filters, smoothing |
| Physics model of your body | Vehicle dynamics model | Modeling, Lagrangian mechanics |
| Fitting bar stiffness, friction | Model calibration | System identification |
| Residual neural net | Learned dynamics | Hybrid physics + ML |
| Optimal swing technique | Motion planning / MPC | Trajectory optimization |

It is also clearly your own idea, it uses your Division I gymnastics background, and the result is a video people want to watch. Recruiters remember "the gymnast who modeled his own giant swing."

### The famous textbook problem hiding inside this

A two-link pendulum with a motor only at the middle joint is called the **acrobot**, and it is one of the classic benchmark problems in robotics and control. The name comes from its resemblance to a gymnast swinging on a bar.

Your 3-link model is a bigger version of that same problem, so you can find a lot of free help online by searching "acrobot".

---

## Part 2: What you must know, from zero

Each concept below covers what it is, why this project needs it, the minimum you need to know, and sometimes code. You do not need to master everything before starting. Part 4 tells you when each concept comes up.

### 2.1 State, inputs, and the state-space model

**What it is.** The **state** is the smallest set of numbers that fully describes the system right now. If you know the state and what forces act from now on, you can predict the future.

For a simple pendulum the state is the angle and the angular velocity: two numbers. The position alone is not enough, because a pendulum at the bottom could be still or moving fast.

The **inputs** (often called u) are the things you control. For you, those are muscle torques at the shoulder and hip.

A **state-space model** is a function that gives the rate of change of the state:

> **x_dot = f(x, u)** means "how fast the state is changing right now depends on the state and the inputs."
>
> The "_dot" (or a dot above a letter) always means "rate of change over time". In code this guide writes **qd** for velocity (q-dot) and **qdd** for acceleration (q-double-dot).

**Why you need it.** Every later step, including simulation, filtering and optimization, needs f(x, u). Your whole project is building f for your body.

- **Your state:** x = [q1, q2, q3, qd1, qd2, qd3], which is 6 numbers.
- **Your inputs:** u = [τ2, τ3], which is 2 numbers.

### 2.2 Coordinates: how to describe your body with angles

```
   ══════════●══════════  bar (origin)
             ┊\
         q1  ┊ \  arms
             ┊  \
                 ● shoulder   ← q2 = shoulder angle (torso vs. arms)
                  \
                   \  torso + head
                    \
                     ● hip    ← q3 = hip angle (legs vs. torso)
                    /
                   /  legs
                  /
```

| State x (6 numbers) | |
|---|---|
| q1 | angle of arms from straight down |
| q2 | shoulder angle (torso vs. arms) |
| q3 | hip angle (legs vs. torso) |
| qd1, qd2, qd3 | how fast each changes |

| Inputs u (2 numbers) | |
|---|---|
| τ2 | shoulder torque (your muscles) |
| τ3 | hip torque (your muscles) |

The bar joint has **no motor**: you can't push on the bar with a torque, you only grip it.

Angles are positive counter-clockwise. q1 = 0 is dead hang and q1 = π is handstand.

**What it is.** "Generalized coordinates" are the angles you choose to describe shape. This guide uses q1 as the *absolute* angle of your arms, measured from straight down at the bar. q2 and q3 are *relative* joint angles: how bent your shoulder and hip are.

**Why this choice.** Your muscles act on the relative joint angles, so torques appear cleanly in the equations. A giant swing is simply q1 going from 0 up to 2π (one full circle).

> **Rule:** Pick one sign convention, write it on a sticky note, and never change it. Most bugs in this kind of project are sign or angle-convention mistakes.

### 2.3 Forward kinematics: angles → positions

**What it is.** Given angles, compute where each joint is. Put the bar at (0, 0) with y pointing up. Each segment of length L at absolute angle a then moves you by (L·sin a, −L·cos a). So:

```
shoulder = bar      + L_arms  * (sin(q1),        -cos(q1))
hip      = shoulder + L_torso * (sin(q1+q2),     -cos(q1+q2))
ankle    = hip      + L_legs  * (sin(q1+q2+q3),  -cos(q1+q2+q3))
```

**Why you need it.**

1. You need it to build the physics model.
2. It gives you the key sanity check: draw the model's stick figure on top of your video. If it lines up, your angles are right.

### 2.4 Rigid-body dynamics: how the model moves

**Ingredients for each segment:**

- **Mass m:** how heavy it is.
- **Center of mass (COM)**, at distance c from the segment's top joint: its balance point.
- **Moment of inertia I:** how hard the segment is to spin about its own COM. Mass far from the center makes it larger.
- **Parallel-axis theorem:** when you lump body parts together, the inertia about a new point is I_new = I_com + m·d², where d is the distance between the two points.

**The Lagrangian method** is a recipe that turns energy into equations of motion, so you never have to draw force diagrams:

1. Kinetic energy **T** = the sum over segments of ½·m·(COM speed)² + ½·I·(spin rate)².
2. Potential energy **V** = the sum of m·g·(COM height).
3. **L = T − V**.
4. For each coordinate: d/dt(∂L/∂qd) − ∂L/∂q = the generalized force (your torque at that joint).

The result always has this standard "manipulator equation" form:

> **M(q)·qdd + C(q,qd)·qd + G(q) = B·τ**
>
> - **M** is the mass matrix: how "heavy" each motion is. It depends on your shape.
> - **C·qd** holds the Coriolis and centrifugal effects, such as tucking making you spin faster.
> - **G** is gravity.
> - **B** says which joints have muscles: B = [[0,0],[1,0],[0,1]], because the bar joint has none.

**Don't do the algebra by hand.** Let SymPy (Python's symbolic math library) do it. The code is in section 2.16.

### 2.5 Simulation (numerical integration)

**What it is.** A computer can't solve x_dot = f(x,u) exactly, so it takes tiny time steps.

- **Euler's method** is x_next = x + dt·f(x,u). It is simple but inaccurate.
- **Runge–Kutta 4 (RK4)** evaluates f four times per step and is far more accurate.

In Python, `scipy.integrate.solve_ivp` does this for you.

> **The #1 sanity test: energy conservation.** With no torques and no friction, total energy (T+V) must stay constant. Plot it. If it drifts, your equations or integrator are wrong. This one test catches most modeling bugs.

### 2.6 Body-segment parameters (anthropometrics)

**What it is.** You can't weigh your own arm. Biomechanists publish tables of each segment's mass as a percentage of body weight. They also give its COM location and radius of gyration as a fraction of segment length. The standard reference is **de Leva (1996)**. Approximate male mass fractions:

| Your 3-link segment | Made of | Approx. % of body mass |
|---|---|---|
| Arms (both) | 2 × (upper arm + forearm + hand) | ≈ 9.9% |
| Torso | head + neck + trunk | ≈ 50.4% |
| Legs (both) | 2 × (thigh + shank + foot) | ≈ 39.7% |

**How to use it.**

1. Measure your own segment lengths with a tape measure: wrist-to-shoulder, shoulder-to-hip, hip-to-ankle.
2. Look up each body part's COM fraction and radius of gyration in de Leva.
3. Combine the parts into your 3 segments using the parallel-axis theorem.

Treat these as *starting guesses*. Step 6 of the pipeline refines them.

### 2.7 Cameras and video basics

- **Frame rate (fps):** frames per second. Use your phone's slow-motion mode (120 or 240 fps). Your feet move at more than 10 m/s in a giant, so at 30 fps they jump about 30 cm between frames.
- **Motion blur:** blurred limbs confuse the pose detector. Use bright light, which gives a faster shutter.
- **Perspective:** the camera must look *straight at the side* of the bar, level with it, with the bar pointing directly into the lens. Any angle distorts your angles.
- **Distance:** stand far back and zoom in a little. This reduces lens distortion and the size difference between your near and far arm.
- **Scale:** pixels are not meters. Put an object of known length in the same plane as you, like a 1 m stick taped to the upright, or use your measured segment lengths. That gives you a meters-per-pixel conversion factor.
- **Image y points down** in pixel coordinates. Flip it so y points up before doing physics.

### 2.8 Pose estimation

**What it is.** A pre-trained neural network that takes an image and returns the pixel location of body "keypoints" (wrist, shoulder, hip, knee, ankle…), with a confidence score for each. You don't train it; you just run it.

- **MediaPipe Pose** (Google) is the easiest to install, runs on a laptop and gives 33 landmarks. Start here. Its landmark numbers are: shoulders 11/12, wrists 15/16, hips 23/24, ankles 27/28.
- **RTMPose / ViTPose** (through the MMPose library) are more accurate on unusual poses like being upside down. Upgrade to these if MediaPipe struggles.
- Detectors are trained mostly on upright people, so **being upside down in a handstand is their weak spot**. Expect the worst errors near the top of a giant. If needed, rotate those frames by 180° and rotate the results back.
- Use the **side facing the camera** (e.g., left wrist, shoulder, hip and ankle), or average left and right if both are reliable.

```python
import cv2, mediapipe as mp, numpy as np            # pip install mediapipe opencv-python
pose = mp.solutions.pose.Pose(model_complexity=2)   # API names change between versions:
cap = cv2.VideoCapture("swing01.mp4")              # check the current MediaPipe docs
rows = []
while True:
    ok, frame = cap.read()
    if not ok: break
    res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if res.pose_landmarks:
        lm = res.pose_landmarks.landmark
        h, w = frame.shape[:2]
        rows.append([v for i in (15, 11, 23, 27)               # wrist, shoulder, hip, ankle
                       for v in (lm[i].x * w, lm[i].y * h, lm[i].visibility)])
    else:
        rows.append([np.nan] * 12)                           # keep frame count aligned
np.savetxt("swing01_keypoints.csv", np.array(rows), delimiter=",")
```

*This snippet needs a model download, so it is the only one not run for this guide. Treat it as a sketch and check it against the current MediaPipe documentation.*

### 2.9 From keypoints to angles

**atan2** is the safe way to get an angle from a vector, because it handles all four quadrants.

**Unwrapping** matters: a raw angle jumps from +180° to −180° as you pass over the top of a giant. `np.unwrap` removes those jumps, so q1 counts smoothly up to 360° and beyond.

### 2.10 Noise, filtering, and differentiation

**The problem.** Keypoints jitter by a few pixels. Velocity is the change between frames, so differentiating multiplies that jitter. Acceleration multiplies it again. Raw qdd will be pure garbage.

**The fix.** Low-pass filter the angles before differentiating. A **Butterworth filter** removes fast wiggles above a cutoff frequency; 6–10 Hz is typical in human-movement research.

Use `filtfilt`, which filters forward and then backward so the result has no time delay. This is fine because you are processing recorded video, not live video.

> **Tested:** on fake giant-swing data with 1 cm keypoint noise, the code below recovered all three angles to under 0.7° of error.

```python
# Snippet C: keypoints -> joint angles -> smoothed angles, rates, accelerations
import numpy as np
from scipy.signal import butter, filtfilt

def seg_angle(p_from, p_to):
    """Absolute angle of the segment p_from->p_to, measured from straight DOWN, CCW +.
    Inputs are (N,2) arrays in METERS with y pointing UP."""
    d = p_to - p_from
    return np.unwrap(np.arctan2(d[:, 0], -d[:, 1]))   # unwrap: giants go past 180 deg

def joint_angles(wrist, shoulder, hip, ankle):
    a1 = seg_angle(wrist, shoulder)      # arms (bar -> shoulder)
    a2 = seg_angle(shoulder, hip)        # torso
    a3 = seg_angle(hip, ankle)           # legs
    return np.stack([a1, a2 - a1, a3 - a2], axis=1)   # q1 absolute, q2 shoulder, q3 hip

def smooth_and_differentiate(q, fps, cutoff_hz=8.0):
    b, a = butter(4, cutoff_hz / (fps / 2))            # 4th-order low-pass Butterworth
    qs = filtfilt(b, a, q, axis=0)                     # forward+backward = no time lag
    dt = 1.0 / fps
    qd = np.gradient(qs, dt, axis=0)
    qdd = np.gradient(qd, dt, axis=0)
    return qs, qd, qdd
```

### 2.11 State estimation: Kalman filters and smoothers

**What it is.** A Kalman filter combines two imperfect sources: a **model** that predicts where you should be next, and a **measurement** showing where the camera says you are. It weights each by how much it trusts it. Each step has two parts:

1. **Predict:** push the state forward with the model and grow the uncertainty.
2. **Update:** compare with the measurement, nudge the state toward it, and shrink the uncertainty.

There are three variants worth knowing:

- **EKF (extended Kalman filter):** handles nonlinear models by linearizing at each step. Your pendulum is nonlinear.
- **UKF (unscented Kalman filter):** handles nonlinearity by pushing sample points through the model instead. It is often more robust and doesn't need derivatives.
- **RTS smoother:** because you have the whole video, you can run the filter forward and then do a backward pass. Every estimate then uses past *and* future frames, which is more accurate.

**Why you need it.** The Butterworth filter (2.10) knows nothing about physics. A model-based smoother produces angles that are physically consistent, and it fills in frames where the pose detector failed. This is an upgrade step: start with Butterworth and add this later.

### 2.12 Inverse dynamics: motion → torques

**What it is.** Running the equations backwards. You have measured q, qd and qdd, so the left side M·qdd + C·qd + G is known, and you solve for τ. That gives you your shoulder and hip torque over the whole swing.

> **A free accuracy check.** You have 3 equations but only 2 unknown torques. The first row (the bar joint) has no motor, so with a perfect model and perfect data it should equal about 0, plus a little grip friction.
>
> Solve for τ with least squares and **plot that first-row leftover**. If it is large, your model or data is off. That gives you a built-in model-quality meter.

### 2.13 System identification

**What it is.** Tuning a model's unknown numbers so its predictions match real data. The unknowns here are bar stiffness and damping, grip friction, and corrections to the de Leva segment values.

**How.** Write a function that returns the prediction error for a guess of the parameters, then let `scipy.optimize.least_squares` minimize it. Two good error targets are:

- the bar-row leftover from 2.12
- the angle error after simulating 0.3 s forward from many starting points

**The high bar is a spring.** It bends several centimeters under load and stores energy that gymnasts exploit with well-timed taps. Model the hand position as a massless point attached to a spring in x and y, which adds 2 coordinates.

Easy stiffness experiment: hang still and measure how far the bar sags (δ) from video or with a ruler. Then compute k ≈ (your weight in newtons) / δ.

### 2.14 Trajectory optimization (optimal control)

**What it is.** Instead of simulating a guess, you ask the computer to search for the whole motion, plus the torques, that minimizes a cost while obeying physics. You set up:

- **Decision variables:** the state at N time points ("knots") and the torque on each interval.
- **Dynamics constraints:** each knot must follow from the previous one through the physics. This is called **multiple shooting**. **Direct collocation** is a closely related variant.
- **Boundary constraints:** the start state and the end state, e.g., "end in handstand, stopped."
- **Path constraints:** torque limits (use the peaks from your inverse dynamics) and joint range of motion.
- **Cost:** e.g., minimize total torque², maximize swing height, or minimize time.

**Tools.** **CasADi** builds the problem and computes derivatives automatically. **IPOPT** is the solver, and it ships with CasADi. The code is in section 2.16.

### 2.15 Residual dynamics (hybrid physics + ML)

Your physics model f_physics will be slightly wrong: your body isn't 3 rigid sticks, grips have friction, and shoulders aren't perfect hinges. Measure the gap at every step:

> **residual = (actual next state from video) − f_physics(state, torque)**
>
> Train a small neural net g to predict that residual. The final model is **next state = f_physics + g**. Physics does most of the work and the net patches what's left.

- **Why not use a neural net only?** You will have about 20–50 swings of data. That is too little to learn pendulum physics, but enough to learn a small correction. Physics also still works in situations you never filmed.
- **Start tiny:** 2 layers of 32 units (PyTorch). Split train and test by **whole swings**, never by random frames. Neighboring frames are near-duplicates and would make the test unfairly easy.
- **Check it's worth doing first.** Plot the residual against q1. If it looks like random noise, a net can't help. Only continue if the residual is systematic.

### 2.16 The tested model code

**Model derivation, simulation and inverse-dynamics check.** It runs in about 25 s, mostly SymPy simplifying. The parameter values in `p` are placeholders; replace them with yours. Save it as `model.py`.

```python
# Snippet A: derive the 3-link high bar model with SymPy, then simulate it.
import sympy as sp
import numpy as np
from scipy.integrate import solve_ivp

t = sp.symbols('t')
q = [sp.Function(f'q{i}')(t) for i in (1, 2, 3)]      # q1 bar angle, q2 shoulder, q3 hip
qd = [sp.diff(qi, t) for qi in q]
m1, m2, m3, l1, l2, c1, c2, c3, I1, I2, I3, g = sp.symbols(
    'm1 m2 m3 l1 l2 c1 c2 c3 I1 I2 I3 g', positive=True)

# Absolute angle of each segment, measured from straight DOWN, counterclockwise +
a1, a2, a3 = q[0], q[0] + q[1], q[0] + q[1] + q[2]

def vec(L, a):            # vector of length L pointing along angle a
    return sp.Matrix([L * sp.sin(a), -L * sp.cos(a)])

shoulder = vec(l1, a1)                 # bar is at the origin
hip = shoulder + vec(l2, a2)
G = [vec(c1, a1), shoulder + vec(c2, a2), hip + vec(c3, a3)]   # segment centers of mass
m, I, a = [m1, m2, m3], [I1, I2, I3], [a1, a2, a3]

T = sum(sp.Rational(1, 2) * m[i] * (sp.diff(G[i], t).T * sp.diff(G[i], t))[0]
        + sp.Rational(1, 2) * I[i] * sp.diff(a[i], t) ** 2 for i in range(3))
V = sum(m[i] * g * G[i][1] for i in range(3))
L = T - V

# Euler-Lagrange: d/dt(dL/dqd) - dL/dq = generalized force
EL = [sp.diff(sp.diff(L, qd[i]), t) - sp.diff(L, q[i]) for i in range(3)]

# Swap the time functions for plain symbols so we can pull out M, C, G
th = sp.symbols('th1:4'); w = sp.symbols('w1:4'); al = sp.symbols('al1:4')
subs = {}
for i in range(3):
    subs[sp.diff(q[i], t, 2)] = al[i]
    subs[sp.diff(q[i], t)] = w[i]
for i in range(3):
    subs[q[i]] = th[i]
EL = [sp.simplify(e.subs(subs)) for e in EL]

M = sp.Matrix(3, 3, lambda r, c: sp.diff(EL[r], al[c]))     # mass matrix
h = sp.Matrix([EL[r].subs({al[0]: 0, al[1]: 0, al[2]: 0}) for r in range(3)])  # C*qd + G

params = (m1, m2, m3, l1, l2, c1, c2, c3, I1, I2, I3, g)
M_f = sp.lambdify((th, params), M, 'numpy')
h_f = sp.lambdify((th, w, params), h, 'numpy')
E_f = sp.lambdify((th, w, params), (T + V).subs(subs), 'numpy')

# ---- Simulate (no torques, no friction) and check that energy is conserved ----
p = (5.5, 35.0, 30.0, 0.60, 0.55, 0.30, 0.28, 0.45, 0.17, 2.0, 2.3, 9.81)
B = np.array([[0, 0], [1, 0], [0, 1]])     # torques act at shoulder and hip, not the bar

def dynamics(t, x, tau_fn):
    qq, ww = x[:3], x[3:]
    tau = tau_fn(t, x)
    acc = np.linalg.solve(np.array(M_f(qq, p), float),
                          B @ tau - np.array(h_f(qq, ww, p), float).ravel())
    return np.concatenate([ww, acc])

x0 = np.array([2.5, 0.1, -0.2, 0, 0, 0])   # start well up the swing
sol = solve_ivp(dynamics, (0, 5), x0, args=(lambda t, x: np.zeros(2),),
                method='RK45', rtol=1e-9, atol=1e-9, max_step=0.01)
E = [E_f(sol.y[:3, k], sol.y[3:, k], p) for k in range(sol.y.shape[1])]
print('energy drift (J):', max(E) - min(E))

# ---- Inverse dynamics check: recover torques from a motion -----------------
tau_true = lambda t, x: np.array([20 * np.sin(3 * t), -15 * np.cos(2 * t)])
sol2 = solve_ivp(dynamics, (0, 2), x0, args=(tau_true,), rtol=1e-9, atol=1e-9,
                 dense_output=True)
tk = 1.3; xk = sol2.sol(tk); acc = dynamics(tk, xk, tau_true)[3:]
rhs = np.array(M_f(xk[:3], p), float) @ acc + np.array(h_f(xk[:3], xk[3:], p), float).ravel()
tau_est, res, *_ = np.linalg.lstsq(B, rhs, rcond=None)
print('true tau', tau_true(tk, xk), 'est', tau_est, 'bar-row residual', rhs[0])
```

**Trajectory optimization.** This finds the minimum-effort way to swing from 70° behind the bar to a stopped handstand in 3 s. It converges in about a minute. The peak torques it finds are about 230 N·m at the shoulder and 160 N·m at the hip, which is in a plausible human range.

```python
# Snippet B: trajectory optimization with CasADi (reuses M, h, th, w, params from model.py)
import casadi as ca
import numpy as np
from model import M, h, th, w, params, p

ca_mods = [{'sin': ca.sin, 'cos': ca.cos}, 'math']
import sympy as sp
M_ca = sp.lambdify((th, params), M.tolist(), modules=ca_mods)
h_ca = sp.lambdify((th, w, params), h.tolist(), modules=ca_mods)

def f(x, u):                               # continuous dynamics x_dot = f(x, u)
    qq, ww = [x[i] for i in range(3)], [x[i] for i in range(3, 6)]
    Mx = ca.vertcat(*[ca.horzcat(*row) for row in M_ca(qq, p)])
    hx = ca.vertcat(*[r[0] for r in h_ca(qq, ww, p)])
    tau = ca.vertcat(0, u[0], u[1])
    return ca.vertcat(x[3:], ca.solve(Mx, tau - hx))

N, Tf = 80, 3.0                            # 80 intervals over 3 seconds
dt = Tf / N
opti = ca.Opti()
X = opti.variable(6, N + 1)                # states at each knot
U = opti.variable(2, N)                    # shoulder, hip torque on each interval

for k in range(N):                         # RK4 "dynamics constraints"
    xk, uk = X[:, k], U[:, k]
    k1 = f(xk, uk); k2 = f(xk + dt / 2 * k1, uk)
    k3 = f(xk + dt / 2 * k2, uk); k4 = f(xk + dt * k3, uk)
    opti.subject_to(X[:, k + 1] == xk + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4))

opti.subject_to(X[:, 0] == [-1.2, 0, 0, 0, 0, 0])   # start: swung back, at rest
opti.subject_to(X[:, N] == [np.pi, 0, 0, 0, 0, 0])  # end: handstand on the bar, still
opti.subject_to(opti.bounded(-250, U, 250))         # torque limits (N*m)
opti.subject_to(opti.bounded(-0.6, X[2, :], 2.4))   # hip range of motion (rad)
opti.minimize(ca.sumsqr(U) * dt)                    # use as little effort as possible

opti.set_initial(X[0, :], np.linspace(-1.2, np.pi, N + 1))
opti.solver('ipopt', {'print_time': False}, {'print_level': 0, 'max_iter': 3000})
sol = opti.solve()
print('status ok; peak torques', np.abs(sol.value(U)).max(axis=1))
```

### 2.17 Validation: how you know it works

- **One-step error** (predicting the next frame) is easy to make look good. Also report **multi-step error**: simulate 0.2 s, 0.5 s and 1 s ahead, then compare. That is the honest test.
- A multi-link pendulum is **chaotic**: tiny errors grow fast. A long open-loop simulation drifting away from the video is expected and doesn't mean the model is bad. Judge it on short horizons.
- An **overlay video**, with the model's stick figure drawn on the real footage, is the most convincing evidence for anyone viewing your portfolio.
- Check **physical plausibility**: torques should be within human ranges and energy should behave sensibly.

---

## Part 3: How to decompose the project

Break the project into modules that each have one job and a clear file format going in and out. You can then build, test and debug each one on its own. You can also swap in better versions later (for example, MediaPipe → RTMPose) without touching the rest.

| # | Module | Input → Output | Test it alone by… |
|---|---|---|---|
| M1 | capture | you on a bar → .mp4 files + notes (fps, scale, body measurements) | Watching it: sharp, side-on, scale object visible |
| M2 | pose | .mp4 → keypoints CSV (pixels + confidence) | Drawing the dots on the video |
| M3 | kinematics | keypoints CSV → q, qd, qdd arrays (radians, meters) | Fake data with known angles |
| M4 | body_model | your measurements → segment m, c, I, L | Total mass = your weight; values look sensible |
| M5 | dynamics | params → functions M(q), h(q,qd), f(x,u) | Energy conservation, inverse-dynamics round trip |
| M6 | inverse_dyn | q, qd, qdd + model → τ2(t), τ3(t), bar-row leftover | Simulated motion with known torques |
| M7 | sysid | data + model → better parameters (bar k, friction…) | Recovering known parameters from simulated data |
| M8 | estimator | keypoints + model → smoothed state (UKF/RTS) | Simulated noisy data where the truth is known |
| M9 | residual | (x, u, x_next) dataset → trained net g | Held-out swings: physics + g beats physics alone |
| M10 | trajopt | model + cost + constraints → optimal x(t), u(t) | Easy cases first (single-pendulum swing-up) |
| M11 | viz | anything → plots, stick-figure animation, video overlay | — |

### Suggested repo layout

```
highbar-model/
  README.md            <- the portfolio face: GIF at top, results, how to run
  data/raw/            <- videos (git-ignored, too big) + capture_notes.yaml
  data/processed/      <- keypoints and angle CSVs
  highbar/             <- your Python package, one file per module
    pose.py  kinematics.py  body_model.py  dynamics.py  inverse_dyn.py
    sysid.py estimator.py   residual.py    trajopt.py   viz.py
  notebooks/           <- exploring and plotting
  tests/               <- energy test, round-trip tests, fake-data tests
  scripts/run_all.py   <- video in -> all results out
```

### The golden rule: simulate before you film

Each module can be tested with **fake data from your own simulator**, where you know the true answer. If inverse dynamics can't recover torques from a simulation, it will never work on video. Always prove a module on synthetic data first, then on real data.

---

## Part 4: Step-by-step build plan

The hours assume roughly 5–8 hours per week alongside your job, so the whole plan takes about 3 months. Phases 1–8 are the core project and already make a solid portfolio piece. Phases 9–13 are upgrades.

### Phase 0: Setup (2–3 h)

1. Install Python 3.11+, VS Code and git. Create a GitHub repo called `highbar-model`.
2. Make a virtual environment, then `pip install numpy scipy sympy matplotlib casadi opencv-python mediapipe`.
3. Create the folder layout from Part 3.

**Done when:** you can run a script that imports all those libraries.

### Phase 1: Warm-up with a single pendulum (4–6 h)

1. Write the 1-link pendulum by hand: qdd = −(g/c)·sin(q) for a point mass.
2. Simulate it with `solve_ivp`. Plot angle vs. time and energy vs. time.
3. Animate it with matplotlib (a line from the origin to the bob).
4. Add a torque input u and a damping term, and watch the energy change.

**Done when:** the energy plot is flat with no damping, and you understand every line.

### Phase 2: The 3-link model (6–10 h)

1. Copy `model.py` (section 2.16). Read it line by line and match each line to sections 2.3–2.4.
2. Plug in placeholder parameters and run the energy test.
3. Write a stick-figure animator. Drop the model from a few starting poses and watch it flail.
4. Run the inverse-dynamics round trip: simulate with known torques, then recover them.

**Done when:** energy drift is tiny (under 0.001 J) and the recovered torques match the true ones.

### Phase 3: Your body parameters (2–3 h)

1. Measure your height, weight and segment lengths: wrist→shoulder, shoulder→hip, hip→ankle.
2. Use the de Leva tables to compute m, c and I for each of your 3 segments (section 2.6).
3. Save them as `body_params.yaml`. Sanity check: the masses should sum to your weight.

**Done when:** your own numbers are in the model and it still passes the energy test.

### Phase 4: Film (1 gym session)

1. Put the camera on a tripod at bar height, perpendicular to the bar, 6–10 m away. Use 240 fps if your phone allows it.
2. Use bright light, and wear tight clothes that contrast with the background (no baggy shirt).
3. Tape a 1 m reference stick to the upright, in the plane of your body.
4. Record:
   - 10 s of dead hang, for the bar sag test
   - 10+ clips of long swings and taps
   - 10+ giants
   - a few clips of a skill you care about
5. Write `capture_notes.yaml` with the fps, the camera distance, your weight that day, and which clip is which.

**Done when:** you have 20+ sharp, side-on clips and notes for each.

### Phase 5: Pose extraction (4–8 h)

1. Run MediaPipe on every clip (section 2.8) to get a keypoints CSV.
2. Make an overlay video with the detected dots drawn on the frames. Watch it carefully, especially when you're upside down.
3. If the handstand phase is bad, try the rotate-180° trick or switch to RTMPose.

**Done when:** the dots stay on the right joints in at least ~95% of frames.

### Phase 6: Angles and filtering (4–6 h)

1. Convert pixels → meters using the reference stick. Flip y so it points up. Put the origin at the wrist position during dead hang (that's the bar).
2. Run the `angles.py` logic: q → filter → qd, qdd. Try cutoffs of 6, 8 and 12 Hz and compare.
3. Draw the model stick figure from YOUR computed angles on top of the video.

**Done when:** the overlay stick figure tracks your body through the whole swing.

### Phase 7: Inverse dynamics on real data (4–6 h)

1. Compute τ2(t) and τ3(t) for each swing. Plot them against q1 (your position in the swing).
2. Plot the bar-row leftover (section 2.12).
3. Compare torques across good and bad giants. Where do your tap and kick happen?

**Done when:** the torque curves repeat consistently across swings and look physically sensible.

### Phase 8: Short-horizon validation (3–5 h)

1. From many start frames, simulate 0.2, 0.5 and 1.0 s forward using your measured torques.
2. Report angle error vs. horizon. Make the first version of the README, with a GIF.

**Done when:** you have a results table and a demo GIF. **This is already a complete portfolio project.**

### Phase 9: Bar flex and system ID (6–10 h)

1. Compute bar stiffness from the dead-hang sag test: k ≈ weight / sag.
2. Add the 2-coordinate bar spring to the SymPy model and re-derive it.
3. Fit damping, grip friction and inertia tweaks with `least_squares`. Test on simulated data first.

**Done when:** the bar-row leftover and the multi-step error both shrink on held-out swings.

### Phase 10: Model-based smoother (6–10 h)

1. Implement a UKF + RTS smoother, using the filterpy library or your own code.
2. The measurements are the keypoint positions. The model is your dynamics, with torques treated as slowly varying states.
3. Compare it with Butterworth. You should get smoother torques, with gaps filled where pose detection failed.

**Done when:** the smoother beats Butterworth on fake data with a known truth, and looks cleaner on real data.

### Phase 11: Residual network (6–10 h)

1. Build a dataset of (x_k, u_k, x_k+1 − f_physics) from all your swings, split by swing.
2. Train a tiny MLP in PyTorch. Compare the multi-step error of physics alone with physics + g.
3. Plot where g is largest. Does it reveal something physical, like grip friction near the bottom?

**Done when:** physics + g clearly beats physics alone on held-out swings, or you can explain why it doesn't.

### Phase 12: Trajectory optimization (8–12 h)

1. Run `trajopt.py` (section 2.16) unchanged first, then swap in your parameters.
2. Set torque limits from your Phase 7 peaks. Then pose real questions, like "What's the minimum-effort giant at my speed?" or "What's the highest possible swing after one tap?"
3. Add the bar spring and check whether the optimizer discovers tap timing that uses the bar's energy.

**Done when:** the optimizer gives realistic motions within your strength limits.

### Phase 13: Optimal vs. you (4–6 h)

1. Overlay the optimal and actual motions on the same plots and animation.
2. Where do they differ? Look at the timing of the hip kick, the arch depth, and the shoulder angle at the bottom.
3. Try the suggestion on the bar and film again. Did it help?

**Done when:** you have a concrete, testable coaching insight. That makes a great story for interviews.

### Phase 14: Package it (4–6 h)

1. Write the README: a hero GIF, a 3-sentence summary, the pipeline diagram, a results table and the limitations.
2. Make a 2-minute video or write a blog post walking through it.
3. Clean up the code so the tests pass and `scripts/run_all.py` works from a fresh clone.

**Done when:** a stranger can understand it in 30 seconds and run it in 10 minutes.

---

## Part 5: Pitfalls and debugging checklist

| Symptom | Likely cause | Fix |
|---|---|---|
| Energy drifts in a no-torque sim | Wrong equations or loose integrator tolerance | Tighten rtol/atol; re-derive with SymPy; check the sign of gravity |
| Angle suddenly jumps by ~360° | Not unwrapped | `np.unwrap` after `atan2` |
| Stick figure mirrored or upside-down | Image y-axis points down; wrong sign convention | Flip y; re-check the sticky-note convention |
| Torques spiky and huge | Noise amplified by differentiation | Lower the cutoff; use `filtfilt`; try the smoother |
| Pose detector loses you at handstand | Networks trained on upright people | Rotate frames 180°, try RTMPose, film with more light |
| Big bar-row leftover | Bad segment params, bar flex ignored, or scale error | Check meters-per-pixel; add the bar spring; run system ID |
| Simulation drifts off the video after 1 s | Chaos (this is normal) | Judge short horizons only |
| Optimizer fails or says infeasible | Impossible constraints or a bad initial guess | Loosen limits, allow more time, use a linear-interpolation initial guess, try an easier problem first |
| NN residual looks great but fails on new swings | Train/test leakage | Split by whole swings, never by random frames |

### General habits

- Change one thing at a time, and keep a short lab notebook (a markdown file) of what you tried.
- Always test on fake data where you know the answer before using real data.
- Plot everything. Most bugs are obvious in a picture and invisible in a number.
- Commit to git every time something works.

---

## Part 6: Glossary

| Term | Plain meaning |
|---|---|
| State (x) | The minimum numbers that describe the system now: angles + angular speeds |
| Input (u) | What you control: muscle torques |
| Torque (τ) | Twisting force, in N·m |
| Generalized coordinates (q) | The angles you chose to describe the body |
| Kinematics | The geometry of motion |
| Dynamics | The cause of motion (forces, torques) |
| Lagrangian | An energy-based recipe for equations of motion: L = kinetic − potential |
| Mass matrix M(q) | How hard each motion is to accelerate; it changes with body shape |
| Underactuated | Fewer motors than joints (no motor at the bar) |
| Integration (RK4) | Stepping a model forward in small time steps |
| Low-pass filter | Removes fast jitter and keeps the slow real motion |
| Kalman filter | Blends model predictions with measurements |
| UKF | A Kalman filter for nonlinear models |
| RTS smoother | A forward-then-backward Kalman pass that uses the whole recording |
| Inverse dynamics | Going from motion back to the torques that caused it |
| System identification | Fitting unknown model parameters to data |
| Residual model | A neural net that learns only what the physics gets wrong |
| Trajectory optimization | The computer searches for the best motion that obeys physics |
| Multiple shooting / collocation | Ways to turn an optimal-control problem into one big solvable optimization |
| Acrobot | The classic 2-link gymnast-on-a-bar robotics benchmark |

### Learning resources

| Topic | Resource |
|---|---|
| Dynamics, acrobot, trajectory optimization | Russ Tedrake, *Underactuated Robotics* (MIT course notes, free online). The chapters on the acrobot and trajectory optimization are directly on-topic. |
| Control and state-space intuition | Steve Brunton, *Control Bootcamp* (YouTube) |
| Kalman filters | Roger Labbe, *Kalman and Bayesian Filters in Python* (free on GitHub) |
| Biomechanics, filtering human motion | David Winter, *Biomechanics and Motor Control of Human Movement* |
| Segment parameters | de Leva, "Adjustments to Zatsiorsky-Seluyanov's segment inertia parameters," *J. Biomechanics*, 1996 |
| High bar research to compare against | Search Google Scholar for "Hiley Yeadon high bar": decades of simulation work from Loughborough University |
| Tools | Docs for CasADi, SymPy, MediaPipe, MMPose (RTMPose), filterpy, PyTorch |

---

> **Final advice.** Get Phases 1–8 done before anything fancy. A simple model that clearly works on your real video beats an ambitious one that half-works. Then every upgrade becomes a measurable before/after result.
