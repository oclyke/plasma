# FRC Pulsed-Power Simulation Roadmap

A self-study path from "first plasma code" to "2D kinetic simulations of a field-reversed
configuration (FRC)", sized for one person and a home machine
(RTX 2060 6 GB, 60 GB RAM, 32 threads).

Work through the modules in order. Each one has the same parts:

- **Goal**: what you'll understand when you're done
- **Background**: what to read first
- **Physics**: the equations you'll implement
- **Build**: step-by-step tasks
- **Validate**: checks against known answers. *Do not skip these.* An unvalidated
  simulation just makes pretty pictures.
- **Explore**: experiments to run once it works
- **Pitfalls**: where people usually get stuck

Rough time estimates assume evenings and weekends.

| # | Module | Main idea | Est. time |
|---|--------|-----------|-----------|
| 0 | Setup | Tools, project layout, habits | an evening |
| 1 | Plasma parameter calculator | Getting a feel for FRC scales | a weekend |
| 2 | 0D reactor power balance | Does the concept make net energy? | 1–2 weeks |
| 3 | Pulsed-power circuit + compression | Capacitor bank → coil → plasma → recovered energy | 2–3 weeks |
| 4 | FRC equilibrium (Grad–Shafranov) | The shape of the magnetic field | 2–3 weeks |
| 5 | Ion orbits in FRC fields | Why FRCs need kinetic models | 1–2 weeks |
| 6 | 1D electrostatic PIC (+ GPU) | How particle-in-cell codes work | 2–4 weeks |
| 7 | WarpX hybrid-PIC FRC | Research-grade FRC simulation | 1–3 months |
| 8 | Capstone: formation, merging, compression | Bringing it all together | open-ended |
| 9 | (Optional) Resistive MHD formation | Fluid model of theta-pinch formation | open-ended |

Modules 1–3 build on each other (they form the "reactor systems" track). Modules 4–5 form
the "field structure" track. Module 6 is the "numerical methods" track. Module 7 needs all
three.

---

## Core references (get these first)

- **NRL Plasma Formulary** (free PDF from the Naval Research Laboratory). Every formula
  you'll need, with units. Keep it open the whole time.
- **J. P. Freidberg, *Plasma Physics and Fusion Energy*.** Physics plus reactor
  engineering logic. Your main textbook.
- **F. F. Chen, *Introduction to Plasma Physics and Controlled Fusion*.** The gentlest
  introduction. Use it when Freidberg is too dense.
- **M. Tuszewski, "Field reversed configurations," *Nuclear Fusion* 28, 2033 (1988).**
  The classic FRC review.
- **L. C. Steinhauer, "Review of field-reversed configurations," *Physics of Plasmas* 18,
  070501 (2011).** A more modern review.
- **C. K. Birdsall & A. B. Langdon, *Plasma Physics via Computer Simulation*.** The PIC
  bible, needed for Module 6.
- **J. Lehr & P. Ron, *Foundations of Pulsed Power Technology*.** Covers capacitor banks,
  switches and transmission lines, for Module 3.

---

## Module 0: Setup

**Goal:** a reproducible environment and habits that keep later modules from turning into
chaos.

### Build

1. **Python environment.** Your system Python is 3.14, which is very new, and some
   scientific and GPU packages may not have wheels for it yet. Make a project environment
   with Python 3.12 or 3.13:
   ```bash
   # with uv (recommended)
   uv venv --python 3.12 .venv && source .venv/bin/activate
   uv pip install numpy scipy matplotlib jupyterlab h5py tqdm
   ```
2. **GPU (only needed from Module 6 on).** Your driver supports CUDA 13.2. Install the CuPy
   wheel that matches your CUDA major version (`cupy-cuda12x` or `cupy-cuda13x`; check the
   CuPy install docs). Test it:
   ```python
   import cupy as cp; print(cp.cuda.runtime.getDeviceProperties(0)["name"])
   ```
   You only need the full CUDA toolkit (`nvcc`) when you build WarpX for GPU in Module 7.
3. **Project layout:**
   ```
   plasma/
     FRC_ROADMAP.md
     common/            # shared code: constants, unit helpers, plotting style
     m01_parameters/
     m02_power_balance/
     m03_circuit/
     ...
   ```
4. **Version control:** run `git init` now and commit after every working milestone.
   You will break things that used to work.

### Habits

- **Use SI units internally** and convert to eV, keV or cm⁻³ only for input and output.
  Put the constants in one file (`common/constants.py`), or use `scipy.constants`.
- **Write a test for each validation check** (`pytest`) so you can rerun all of them after
  every change.
- **Keep models in scripts and modules.** Use notebooks for exploring and plotting only.

---

## Module 1: Plasma parameter calculator

**Goal:** build intuition for the length, time and pressure scales in an FRC, and why
each one matters for simulation. You'll reuse this code in every later module.

### Background
Chen ch. 1–2; the NRL Formulary "Fundamental Plasma Parameters" section; Tuszewski §1–2.

### Physics

Implement functions (SI units) for:

| Quantity | Formula | Why it matters |
|---|---|---|
| Electron plasma frequency | ω_pe = √(n e² / ε₀ mₑ) | Fastest timescale in a kinetic simulation |
| Debye length | λ_D = √(ε₀ k Tₑ / n e²) | Smallest length a fully kinetic code must resolve |
| Cyclotron frequency | ω_c = qB/m (each species) | Gyration timescale |
| Gyroradius | ρ = m v_⊥ / (qB), with v_th = √(kT/m) | Orbit size; compare with plasma size |
| Ion inertial length | dᵢ = c / ω_pi | Scale where ions decouple from field lines (Hall physics) |
| Alfvén speed | v_A = B / √(μ₀ ρ_mass) | Speed of magnetic signals; sets MHD timescales |
| Beta | β = Σ n k T / (B²/2μ₀) | Plasma pressure vs. magnetic pressure |
| Spitzer resistivity | η ≈ 5.2×10⁻⁵ Z lnΛ / Tₑ[eV]^{3/2} Ω·m | Sets resistive diffusion and reconnection |
| Lundquist number | S = μ₀ L v_A / η | Ideal (S huge) vs. resistive behavior |
| Collision times | τ_e, τ_i (NRL Formulary) | Is the plasma collisional or kinetic? |

FRC-specific quantities:

- **Radial pressure balance:** at the field null, all the pressure is plasma pressure, so
  p_max = B_e² / 2μ₀, where B_e is the external field.
- **Average beta:** ⟨β⟩ ≈ 1 − x_s²/2, where x_s = r_s / r_c is the separatrix radius
  divided by the coil (or wall) radius.
- **The s parameter:** roughly how many ion gyroradii fit between the field null and the
  separatrix. A crude proxy is s ~ r_s / ρᵢ (with ρᵢ evaluated in the external field).
  Steinhauer's review gives the precise integral definition, and conventions differ by
  order-one factors, so always state which one you use.

### Build
1. `common/params.py` with the functions above. Include docstrings with units.
2. A small CLI or notebook: input n, Tₑ, Tᵢ, B, species, and size → print a table.
3. Reference FRC: B_e = 1 T, peak n = 10²¹ m⁻³, deuterium, separatrix radius 5 cm.
   Use pressure balance to work out the temperature yourself.

### Validate
- Pressure balance at B_e = 1 T: B²/2μ₀ ≈ 3.98×10⁵ Pa, so with n = 10²¹ m⁻³,
  Tₑ + Tᵢ ≈ 2.5 keV.
- A deuteron at Tᵢ = 1 keV in B = 1 T: v_th ≈ 2.2×10⁵ m/s, ρᵢ ≈ 4.6 mm.
- Alfvén speed in deuterium at n = 10²¹ m⁻³, B = 1 T: ≈ 4.9×10⁵ m/s.
- Spot-check other values against the worked examples in the NRL Formulary.

### Explore
- Make a table of **simulation cost drivers** for the reference FRC: the ratio of device
  size to λ_D, and of device lifetime (say 1 ms) to 1/ω_pe. This shows directly why fully
  kinetic simulation of a whole device is impossible.
- Compute s for your reference FRC. Then double the temperature, halve B, and double the
  radius, and watch how s changes. Large-s FRCs behave like MHD fluids. Small-s FRCs are
  kinetic.
- Repeat at reactor-ish conditions (B_e ~ 10 T, n ~ 10²² m⁻³) and compare.

### Pitfalls
- Gyroradius conventions differ (√(kT/m) vs. √(2kT/m)). Pick one and note it.
- Make sure eV vs. J and cm⁻³ vs. m⁻³ conversions are right; this causes most early bugs.

---

## Module 2: 0D reactor power balance

**Goal:** figure out what temperature, density, confinement time and energy-recovery
efficiency a pulsed FRC reactor needs for net electricity, for D-T vs. D-He³ fuel.

### Background
Freidberg ch. 4–5 (power balance, Lawson criterion). Bosch & Hale, "Improved formulas for
fusion cross-sections and thermal reactivities," *Nuclear Fusion* 32, 611 (1992).

### Physics

**Reactions:**
- D + T → ⁴He (3.5 MeV) + n (14.1 MeV), total 17.6 MeV
- D + ³He → ⁴He (3.6 MeV) + p (14.7 MeV), total 18.3 MeV, all charged
- D + D → T (1.01) + p (3.02 MeV), or ³He (0.82) + n (2.45 MeV), about 50/50.
  This side reaction is unavoidable in D-He³ fuel and produces neutrons.

**Fusion power density:** P_fus = n₁ n₂ ⟨σv⟩ E_fus. For identical particles (D-D), divide
by 2.

**Reactivity ⟨σv⟩(T):** implement the Bosch–Hale parameterization (copy the coefficients
from the paper) for D-T, D-D (both branches) and D-He³.

**Bremsstrahlung:** P_br ≈ 5.35×10⁻³⁷ Z_eff nₑ² Tₑ[keV]^{1/2} W/m³.
Above ~50 keV, relativistic corrections and electron-electron bremsstrahlung add
significantly. This matters for D-He³; find a corrected formula and compare.

**Synchrotron radiation:** small for FRCs because of their low field at high β. This is one
reason FRCs are attractive for advanced fuels. Estimate it as a sanity check.

**Pulsed energy accounting (per pulse):**
- E_c = energy drawn from the capacitors
- η_r = fraction of E_c recovered back into the capacitors (from Module 3)
- E_f = fusion energy released; f_ch = charged-particle fraction (0.2 for D-T, ~1 for
  D-He³ before side reactions)
- η_d = direct-conversion efficiency for charged-particle energy (recovered as the plasma
  expands against the field)
- η_th = thermal conversion efficiency for neutron energy (~0.4)

Net electrical energy = η_r E_c + η_d f_ch E_f + η_th (1 − f_ch) E_f − E_c.

Setting this to zero gives the required ratio
**E_f / E_c = (1 − η_r) / (η_d f_ch + η_th (1 − f_ch))**.

### Build
1. `reactivity.py`: Bosch–Hale for each reaction.
2. `radiation.py`: bremsstrahlung (classical and with relativistic corrections).
3. `power_balance.py`: P_fus, P_br and P_charged vs. T for each fuel at fixed pressure
   (pressure is what the magnet confines, so fixed pressure is the fair comparison).
4. `pulse_economics.py`: the per-pulse energy accounting above.

### Validate
- D-T ⟨σv⟩ at 10 keV ≈ 1.1×10⁻²² m³/s, with a peak near 8.5×10⁻²² m³/s at ~65 keV.
- D-T ideal ignition temperature (where alpha heating equals bremsstrahlung) ≈ 4–5 keV.
- D-T Lawson triple product for ignition: n T τ_E ≳ 3×10²¹ keV·s/m³ near 10–20 keV.
  Derive this and see whether you get it.
- Reproduce one ⟨σv⟩ figure from Freidberg or Bosch–Hale by overlaying your curves.

### Explore
- Plot ⟨σv⟩ vs. T for all fuels on log-log axes. Where does D-He³ beat D-D? How far is it
  from D-T?
- Plot P_fus / P_br vs. T for D-He³. Is there any temperature where fusion beats
  bremsstrahlung? How much do relativistic corrections change the answer?
- Heatmap: required E_f/E_c as a function of η_r (0.5–0.99) and fuel. This is the key
  plot for pulsed FRC concepts: high recovery efficiency lowers the fusion gain you need
  dramatically. Then ask which η_r is realistic (Module 3 answers that).
- Model the D-D side reactions in D-He³ fuel: what fraction of energy comes out as neutrons
  vs. the He³/D mix ratio?

### Pitfalls
- Bosch–Hale's formulas expect T in keV and give ⟨σv⟩ in cm³/s. Convert to m³/s.
- Quasi-neutrality: in D-He³, the electron density is n_D + 2 n_He3. This affects
  bremsstrahlung and pressure.
- A 0D model assumes uniform profiles. Real profiles peak in the center, and because
  fusion goes as n², peaking matters. You can add a profile factor later.

---

## Module 3: Pulsed-power circuit + FRC compression

**Goal:** simulate a capacitor bank driving a compression coil around an FRC. Watch the
field squeeze the plasma, heat it, let it bounce, and push energy back into the circuit.
The output is a computed recovery efficiency η_r to feed back into Module 2.

### Background
Lehr & Ron ch. on capacitor banks and switching; Tuszewski's section on adiabatic
compression; Freidberg on adiabatic invariants.

### Physics

**Circuit** (single loop: capacitor C, switch, resistance R, stray inductance L₀, coil
inductance L_coil(t)):

```
dQ/dt = −I            (V = Q/C)
d(L I)/dt = V − R I   where L = L₀ + L_coil(t)
```

Because L changes in time, write it as d(LI)/dt, not L dI/dt. This term is how the
plasma does work on the circuit and gets energy back from it.

**Coil with plasma inside** (long single-turn coil of radius r_c and length ℓ). Treat the
FRC as a perfect conductor that keeps the flux out of radius r_s:

```
L_coil ≈ μ₀ π (r_c² − r_s²) / ℓ
B_e ≈ μ₀ I / ℓ
```

**Plasma model, stage A (quasi-static adiabatic):** fixed FRC length, fixed particle
count, γ = 5/3:
```
p V^γ = const,  V = π r_s² ℓ_s,  p ≈ B_e² / 2μ₀  (pressure balance)
```
Solve for r_s(B_e) and T(B_e). Derive the scaling exponents yourself, then compare them
with the adiabatic-compression scaling laws in Tuszewski's review. Those let the length
change too; work out why the exponents differ.

**Plasma model, stage B (dynamic "slug"):** give the plasma boundary inertia:
```
M d²r_s/dt² = 2π r_s ℓ_s (p − B_e²/2μ₀)
```
Here M is the plasma mass (crude: in reality mass is spread out, not all on the
boundary). This model lets the plasma overshoot, bounce, and expand back against the field.
That expansion is what puts energy back into the circuit.

**Energy bookkeeping** (your most important check):
```
E_cap + E_magnetic + E_plasma_thermal + E_plasma_kinetic + ∫ R I² dt = constant
```
The power transferred to the plasma is ½ I² dL/dt (watch the sign).

**Starting numbers** (realistic tabletop scale):
- C = 100 µF charged to 20 kV → 20 kJ stored
- Coil: r_c = 10 cm, ℓ = 50 cm → L_coil (empty) ≈ 79 nH
- Stray inductance L₀ = 30 nH. Real banks are dominated by stray inductance; vary it.
- R = 1–5 mΩ
- Empty-coil check: period ≈ 2π√(LC), peak current ≈ V√(C/L), and B_e = μ₀I/ℓ ≈ 1–2 T

### Build
1. `circuit.py`: vacuum RLC first (no plasma). Use `scipy.integrate.solve_ivp` with tight
   tolerances, or write your own RK4.
2. Add the plasma as a flux excluder with fixed r_s. Check that the inductance and current
   change as expected.
3. Add stage A, the quasi-static adiabatic plasma.
4. Add stage B, the dynamic slug.
5. **Switch logic:** open the switch when the current crosses zero, which traps whatever
   energy is back in the capacitor. Report η_r = E_cap(end) / E_cap(start).
6. Plots: I(t), V(t), B_e(t), r_s(t), T(t), and a stacked energy-partition plot over time.

### Validate
- Vacuum RLC matches the analytic damped-oscillator solution.
- With R = 0, total energy is conserved to solver tolerance. Plot the relative error.
- In stage A, the adiabatic invariant p V^γ stays constant to solver tolerance.
- When the compression is slow compared with the slug's natural bounce period, stage B
  should reduce to stage A.

### Explore
- **Stray inductance:** how does η_r depend on L₀ / L_coil? Why do real machines fight so
  hard to minimize stray inductance?
- **Timing:** compare the compression rise time with the radial Alfvén transit time
  r_s / v_A (from Module 1). When is "quasi-static" valid?
- **Resistance:** with nonzero R, how much do you lose per pulse? Add temperature-dependent
  coil resistance or switch losses.
- **Recovery:** sweep the parameters and find the best η_r. Feed it into Module 2. Does the
  required fusion gain look achievable?
- **Add radiation:** connect Module 2's bremsstrahlung (and fusion power, for fun) to the
  plasma energy equation. The plasma now loses energy during compression, so less comes
  back. This is the first point where your models talk to each other.
- **Multiple stages:** real systems use several coils fired in sequence. Add a second bank
  and coil.

### Pitfalls
- Forgetting the I dL/dt term is the classic mistake; energy conservation will catch it.
- Stiffness: if the slug bounce is much faster than the circuit, use an implicit solver
  (`solve_ivp(method="Radau")`).
- Energy recovery needs a switch that can reverse or open at zero current. Note which
  switch behavior you assume; real switches (thyristors, ignitrons, spark gaps) each behave
  differently.

---

## Module 4: FRC equilibrium (Grad–Shafranov)

**Goal:** compute the 2D (r, z) magnetic structure of an FRC inside a flux conserver:
separatrix, field null, closed vs. open field lines. These fields drive Modules 5 and 7.

### Background
Freidberg's ideal MHD chapters (axisymmetric equilibrium); Steinhauer's review, equilibrium
section.

### Physics

Axisymmetric field with poloidal flux function ψ(r, z):
```
B_r = −(1/r) ∂ψ/∂z,    B_z = (1/r) ∂ψ/∂r
```
Grad–Shafranov equation with no toroidal field (true for an ideal FRC):
```
Δ*ψ ≡ r ∂/∂r( (1/r) ∂ψ/∂r ) + ∂²ψ/∂z² = −μ₀ r² dp/dψ
```
(Sign conventions vary between references; pick one and stick to it.)

**Analytic test case: Hill's vortex.** Inside the separatrix,
```
ψ = C r² (1 − r²/a² − z²/b²)
```
gives Δ*ψ = −C r² (8/a² + 2/b²), i.e. constant dp/dψ. The separatrix is the ellipsoid
r²/a² + z²/b² = 1, and the field null at the midplane sits at R = a/√2. The relation
**R = r_s/√2** is a famous FRC result; check it.

**Numerical problem:**
- Domain 0 ≤ r ≤ r_c, −Z ≤ z ≤ Z (a rectangular flux conserver).
- Boundary conditions: ψ = 0 on the axis; ψ = B_e r_c²/2 on the wall (uniform external
  field); match at the ends or use the external-field value there.
- Pressure profile, e.g. p(ψ) = p₀ (ψ/ψ_min) inside the separatrix (where ψ < 0 with this
  convention) and p = 0 (or a small edge value) outside.
- Nonlinear: the right-hand side depends on ψ. Use Picard iteration:
  guess ψ → compute RHS → solve the linear problem → under-relax → repeat.

**Discretization.** Write the r-derivative in conservative form so the 1/r factor is handled
cleanly:
```
r ∂/∂r( (1/r) ∂ψ/∂r ) ≈ (r_i / Δr²) [ (ψ_{i+1} − ψ_i)/r_{i+½} − (ψ_i − ψ_{i−1})/r_{i−½} ]
```
Assemble a sparse matrix (`scipy.sparse`) and solve with `spsolve`. For a 200×400 grid a
direct solve takes well under a second.

### Build
1. Linear solver for Δ*ψ = f(r, z) with a known f. Verify it with the Hill's vortex
   solution as a manufactured test.
2. Picard iteration for the nonlinear problem. Normalize each iteration to keep the
   separatrix length or ψ at the O-point fixed. Without normalization the iteration
   usually drifts to zero or blows up.
3. Find the separatrix (the ψ = 0 contour), the O-point (the minimum of ψ), and the X-points
   if any.
4. Plots: contours of ψ (field lines), |B|, p, and the current density J_φ.
5. Save ψ, B_r and B_z to an `.h5` file for Module 5.

### Validate
- The numerical solution matches Hill's vortex to second-order accuracy: halve the grid
  spacing and the error should drop about 4×.
- For elongated equilibria: R ≈ r_s/√2 at the midplane.
- Radial pressure balance at the midplane: p(null) ≈ B_e²/2μ₀ (with B_e just outside the
  separatrix, at the midplane).
- ⟨β⟩ ≈ 1 − x_s²/2 for long FRCs.

### Explore
- Vary the elongation (separatrix length / diameter). Compare racetrack and elliptical
  shapes.
- Try different p(ψ) profiles (linear, quadratic, hollow) and see how the current profile
  changes.
- Add a pressure "edge layer" outside the separatrix (real FRCs have plasma on the open
  field lines).
- Compute the s parameter properly from the equilibrium (Steinhauer's definition) using
  your Module 1 functions.
- **Compression with ideal flux conservation:** increase the wall field B_e, recompute the
  equilibrium with the same trapped flux and particle count, and compare with Module 3's
  0D scalings.

### Pitfalls
- Without normalization, the nonlinear iteration diverges. Under-relax (ψ_new = 0.3 ψ_solve
  + 0.7 ψ_old) and normalize.
- Handle the axis (r = 0) carefully: start the grid at r = Δr, or use ψ = 0 directly.
- The equilibrium may not exist for every combination of parameters. When it won't
  converge, that's sometimes the physics talking.

---

## Module 5: Ion orbits in FRC fields

**Goal:** see with your own eyes why FRCs defy ideal MHD. Ions near the field null don't
gyrate neatly around field lines; they meander through the null on large orbits. This is
the physics behind the s parameter and kinetic stabilization.

### Background
Steinhauer's review, discussion of particle orbits and the s parameter; Birdsall & Langdon
on the Boris pusher.

### Physics

**Boris pusher** (the standard particle mover; it conserves energy exactly in a pure B
field):
```
v⁻ = vⁿ + (qΔt/2m) E
t  = (qΔt/2m) B,    s = 2t / (1 + |t|²)
v′ = v⁻ + v⁻ × t
v⁺ = v⁻ + v′ × s
vⁿ⁺¹ = v⁺ + (qΔt/2m) E
xⁿ⁺¹ = xⁿ + Δt vⁿ⁺¹
```
Work in Cartesian (x, y, z) and convert to (r, z) only to look up the field:
B_x = B_r x/r, B_y = B_r y/r.

**Conserved quantity for validation:** with axisymmetry and ψ = r A_φ, the canonical
angular momentum
```
p_φ = m r v_φ + q ψ(r, z)
```
is exactly conserved. Track it.

**Orbit types** in an FRC:
- **Drift orbits** far from the null: small gyration, drifting along field lines.
- **Betatron orbits** that cross the null: big figure-8 or meandering paths, with no
  well-defined gyroradius.
- **Cyclotron-like orbits** in the strong field near the edge.

### Build
1. Boris pusher in a uniform B field; check the gyroradius and frequency against Module 1.
2. Load the Module 4 equilibrium; interpolate B with
   `scipy.interpolate.RegularGridInterpolator` (or bilinear interpolation by hand for
   speed).
3. Launch single deuterons at different radii, energies and pitch angles. Plot orbits in
   the (r, z) plane and in 3D.
4. Vectorize: push 10⁵ particles at once with NumPy, launching a Maxwellian distribution at
   temperature Tᵢ.
5. Classify orbits (did the particle cross the null?) and compute the betatron fraction.

### Validate
- Uniform B: the gyroradius and period match the analytic values; energy is constant to
  machine precision over 10⁶ steps.
- p_φ is conserved in the FRC field to within interpolation error (smooth interpolation
  conserves it better).
- Δt convergence: halve Δt and the orbits shouldn't change visibly. Rule of thumb:
  ω_c Δt ≲ 0.1 using the maximum B.

### Explore
- Plot the **betatron orbit fraction vs. Tᵢ** for a fixed equilibrium. Translate it into
  s. Where does the plasma go from "mostly drift orbits" (MHD-like) to "mostly betatron"
  (kinetic)?
- Particle confinement: do ions on open field lines escape out the ends? How fast?
- Port the vectorized pusher to CuPy and time it vs. NumPy for 10⁶–10⁷ particles. This is
  your first GPU speedup, and practice for Module 6.

### Pitfalls
- Near r = 0, B_x = B_r x/r is fine numerically if B_r → 0 on the axis, but guard against
  division by zero.
- Particles leaving the grid need to be removed or reflected, not interpolated into garbage.

---

## Module 6: 1D electrostatic PIC (+ GPU port)

**Goal:** understand the particle-in-cell method from the inside: weighting, field solve,
push, noise and numerical heating. Every PIC code (including WarpX) does these same steps
with more machinery.

### Background
Birdsall & Langdon ch. 2–4; Philip Mocz, "Create Your Own Plasma PIC Simulation (With
Python)" (blog post plus code) as a worked example.

### Physics (normalized units: ω_pe = 1, λ_D = 1 or v_th = 1, periodic box)

The PIC cycle each step:
1. **Deposit:** spread particle charges onto the grid with cloud-in-cell (linear) weighting.
2. **Solve:** ∂²φ/∂x² = −ρ/ε₀ via FFT (periodic), then E = −∂φ/∂x.
3. **Gather:** interpolate E back to particle positions using the *same* weighting
   (otherwise particles push on themselves).
4. **Push:** leapfrog (velocities at half steps).

**Test problems:**
- **Langmuir oscillations:** a cold plasma with a small sinusoidal displacement oscillates
  at ω_pe.
- **Bohm–Gross dispersion** (warm plasma): ω² = ω_pe² + 3 k² v_th².
- **Two-stream instability:** two cold beams at ±v₀, each with half the density. Linear
  theory gives a maximum growth rate **γ_max = ω_pe/(2√2) ≈ 0.354 ω_pe** at
  **k v₀ ≈ 0.612 ω_pe**. Derive this from the dispersion relation
  1 = ω_b²/(ω − kv₀)² + ω_b²/(ω + kv₀)², with ω_b² = ω_pe²/2.
- **Landau damping:** a Maxwellian plasma with a small density perturbation at kλ_D = 0.5.
  Linear theory gives ω ≈ 1.4156 ω_pe and γ ≈ −0.1533 ω_pe.

### Build
1. NumPy implementation: around 150 lines. Start with cold Langmuir oscillations.
2. Diagnostics: field energy vs. time on a log scale (growth/damping rates are slopes),
   phase space (x, v) scatter plots or histograms, and total energy.
3. Two-stream, then Landau damping.
4. **GPU port with CuPy:** mostly swap `np` for `cp`. The deposit step needs a
   scatter-add (`cupyx.scatter_add`) because many particles write to the same cell.
5. Benchmark CPU vs. GPU for 10⁵–10⁸ particles. Find where the 6 GB of memory runs out.
   Compare float32 and float64 (consumer GPUs are much slower at float64).

### Validate
- Langmuir oscillation frequency = ω_pe.
- Measured two-stream growth rate within a few percent of 0.354 ω_pe (fit the slope of
  ln(field energy) / 2 during linear growth).
- Landau damping rate within ~10% of 0.1533. This needs a lot of particles, or a "quiet
  start" with evenly spaced velocities, because noise swamps the signal.
- Total energy conserved to within a few percent over the run.

### Explore
- **Finite-grid instability:** make the cell size ≫ λ_D and watch the plasma heat up for
  no physical reason. This is why Module 1's λ_D matters.
- **Noise:** how does the noise level scale with particles per cell? (Expect ~1/√N.)
- **Nonlinear two-stream:** after saturation, the phase-space vortices merge. Watch it.
- **Extension:** add a uniform magnetic field and a second velocity dimension (1D2V) to
  see magnetized behavior, a step toward the electromagnetic codes in Module 7.

### Pitfalls
- Leapfrog start: velocities must be pushed back half a step at t = 0.
- Mismatched deposit/gather weighting causes self-forces and energy drift.
- A Landau damping signal buried in noise isn't a failure; it's a lesson in PIC statistics.

---

## Module 7: WarpX hybrid-PIC FRC

**Goal:** run research-grade kinetic simulations of an FRC on your own GPU: test whether
your equilibrium holds together, and explore stability vs. the s parameter.

### Background
- WarpX documentation, especially the sections on the **kinetic-fluid hybrid model**
  (particle ions, massless fluid electrons, fields from a generalized Ohm's law) and the
  Python (PICMI) interface.
- Steinhauer's review on FRC stability: the tilt mode, the n = 2 rotational mode, and the
  role of s and elongation.

### Why hybrid-PIC
A fully kinetic PIC code must resolve λ_D and 1/ω_pe; Module 1 showed that's hopeless for a
whole FRC. Hybrid-PIC treats electrons as a fluid, so the smallest scales become the ion
inertial length and ion cyclotron period, which is affordable. Ions stay kinetic, which
captures the large-orbit effects from Module 5 that MHD misses.

### Build
1. **Install.** Start with the CPU build (WarpX is packaged on conda-forge) to learn the
   interface. Then install the CUDA toolkit and build with GPU support (`WarpX_COMPUTE=CUDA`
   in CMake), following the WarpX docs. Turing (compute capability 7.5) should be
   supported, but check the docs for the version you install.
2. **Reproduce the official hybrid-PIC examples** first (WarpX ships several, e.g. waves
   and instabilities). Match their reference plots before writing anything of your own.
3. **1D radial FRC slice:** initialize a rigid-rotor profile (an analytic 1D FRC
   equilibrium):
   ```
   B_z(r) = B_e tanh( K (r²/R² − 1) ),    n(r) = n_m sech²( K (r²/R² − 1) )
   ```
   with field null at R and separatrix at r_s = √2 R. Pick K and the temperature to
   satisfy pressure balance. Does it stay in equilibrium? How long?
4. **2D:** load the elongated equilibrium from Module 4 (fields, plus a density and
   temperature consistent with p(ψ)). Check whether the current build supports the hybrid
   solver in RZ geometry. If not, use 2D Cartesian (a slab "FRC") or a small 3D box.
5. **3D (small):** a coarse 3D run is needed to see the tilt mode, which is
   non-axisymmetric. Expect the 6 GB of memory to limit resolution; this is where renting a
   cloud GPU for a few hours makes sense.

### Validate
- The official examples match their published results.
- The 1D rigid rotor holds its profile for many ion cyclotron periods when properly
  initialized.
- Particle count, total energy and (in RZ) angular momentum behave sensibly.
- Results converge with resolution and particles per cell (run at least two resolutions).

### Explore
- **Tilt stability vs. s:** run the same elongated FRC at several ion temperatures
  (changing s). Ideal MHD says they all tilt. Do your low-s cases survive? This reproduces a
  central result of FRC physics.
- **Rotation:** do ions spin up? Is there a sign of the n = 2 rotational instability?
- **Compare with Module 5:** do the orbit types in the self-consistent simulation match
  what you saw in fixed fields?

### Pitfalls
- Initializing a kinetic equilibrium from an MHD equilibrium isn't exact; expect initial
  sloshing. Let it settle and measure after.
- Hybrid codes need a small resistivity and/or hyper-resistivity for numerical stability,
  and those choices affect reconnection. Document and vary them.
- Vacuum regions (density → 0) make the Ohm's law fields blow up; hybrid codes use a
  density floor. Check how sensitive your results are to it.

---

## Module 8: Capstone: formation, merging, compression

**Goal:** model a pulsed FRC cycle end-to-end at reduced fidelity, connecting the circuit
(Module 3), the equilibrium (Module 4) and the kinetic simulation (Module 7). This is
open-ended; treat it as a research project.

### Possible projects (pick one)
1. **Translation:** accelerate an FRC along a chamber with a sequence of coils (timed
   magnetic "pushes"). Start with a 0D/1D model: an FRC as a magnetic piston in a moving
   field gradient. Then move to 2D.
2. **Merging:** collide two FRCs head-on in WarpX 2D. Measure how much kinetic energy turns
   into thermal energy and how the merged FRC's flux and s compare with the originals.
3. **Compression with a driven boundary:** drive the external field in WarpX with B_e(t)
   from your Module 3 circuit. Compare the plasma's response with your 0D model. Where do
   they agree? Where does the 0D model fail?
4. **Two-way coupling:** feed the plasma's flux exclusion from the simulation back into the
   circuit's inductance each step. This gives a self-consistent circuit–plasma model, the
   kind of tool real pulsed-power fusion groups use.

### Validate
- Compare with published experimental results on FRC translation, merging and compression
  (Tuszewski and Steinhauer cite the original experiments). Match trends, not exact
  numbers.
- Energy accounting across the whole cycle, just as in Module 3.

---

## Module 9 (optional): Resistive MHD formation

**Goal:** simulate FRC *formation* by field-reversed theta pinch: pre-ionized plasma in a
bias field, rapid coil reversal, reconnection at the ends, and the FRC pulling into shape.

### Options
- **Write a 2D (r, z) resistive MHD code.** A finite-volume scheme (HLL fluxes, constrained
  transport or a flux-function formulation) is a serious but very educational project.
  Start with 1D shock-tube tests (Brio–Wu) before going to 2D.
- **Use an existing MHD code** that supports cylindrical coordinates (e.g. Athena++ or
  AthenaK) and set up the formation problem.

### Why it's optional
MHD gets the formation dynamics qualitatively right but misses the kinetic stability
physics. It's a good complement to Module 7 but not required for it.

---

## Where this leaves you

After Module 7 you'll be running the same class of simulation that FRC researchers use, at
a smaller scale. The remaining gaps between you and a professional group are mostly
compute (bigger 3D runs), additional physics (edge, neutrals, radiation, wall
interaction), and, above all, **experimental data to validate against**. Look for
published FRC experimental datasets and papers to compare with. That comparison is where
you actually learn whether your simulations mean anything.
