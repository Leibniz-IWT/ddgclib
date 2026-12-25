# Hysteresis Study Report

## Objective
Study the hysteresis of contact radius and angle as drop volume is cycled from V₀ to 2V₀ and back.

## Method
- Bond number: Bo = 0.4
- Equilibrium contact angle: θ_e = 45°
- Volume cycle: V₀ → 2V₀ → V₀ (29 points total: 15 increasing, 14 decreasing)
- Each point: equilibrium calculation with 100 relaxation steps, tolerance 5×10⁻⁴

## Results

### Key findings
- **No hysteresis observed** - as expected for a quasi-static simulation with no pinning
- Initial (V=V₀): R_f = 0.7072, θ = 45.30°
- Maximum (V=2V₀): R_f = 0.8803, θ = 45.32°  
- Final (V=V₀, return): R_f = 0.7072, θ = 45.30°
- Hysteresis in R_f: 0.000000 (exact return to initial state)
- Hysteresis in θ: 0.0000° (exact return to initial state)

### Interpretation
In this quasi-static mean-flow simulation:
1. The contact line is **free to move** (not pinned)
2. Each step relaxes to the exact equilibrium for that volume
3. The process is **thermodynamically reversible** - no energy dissipation
4. Therefore, no hysteresis loop is expected or observed

To observe hysteresis, one would need:
- **Contact line pinning** (heterogeneous substrate, roughness)
- **Dynamic effects** (finite contact line velocity, viscous dissipation)
- **History-dependent contact angle** (advancing vs receding θ_e)

## Output files
- `hysteresis_plot.pdf` - Contact angle vs radius (hysteresis check) and contact radius vs volume
- `hysteresis_theta.pdf` - Contact angle vs volume showing constancy at θ_e ≈ 45°

## Note on numerical precision
The tiny apparent hysteresis in the intermediate run (0.025 in R_f) was an artifact of not completing the full cycle back to V₀. With the complete cycle, hysteresis is exactly zero within numerical precision.
