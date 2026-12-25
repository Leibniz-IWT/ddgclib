#!/usr/bin/env python3
"""Surface energy impurities for contact angle hysteresis.

Impurities modify the liquid-solid bonding energy (not liquid-gas),
creating local variations in the Young force and equilibrium contact angle.
Each impurity is a 2D Gaussian with sigma ~ R_drop/100 and peak height
corresponding to 40° or 50° (baseline 45°).
"""
from __future__ import annotations
import numpy as np
from typing import Dict, Tuple, Optional

__all__ = ['ImpurityField', 'create_random_impurities', 'impurity_force']


class ImpurityField:
    """Spatially-varying contact angle modifier from Gaussian impurities.
    
    The local equilibrium contact angle is:
        theta_local(x,y) = theta_e + sum_i A_i * exp(-r_i²/(2*sigma²))
    
    where A_i is the amplitude (+ or -) and r_i is distance from impurity center.
    
    For Young's equation gamma_SV - gamma_SL = gamma * cos(theta), modifying
    gamma_SL by delta_gamma creates a local cos(theta) shift:
        cos(theta_local) = cos(theta_e) + delta_gamma/gamma
    
    For small perturbations around theta_e:
        theta_local ≈ theta_e - delta_gamma/(gamma*sin(theta_e))
    """
    
    def __init__(self, impurities: np.ndarray, baseline_theta: float,
                 gamma: float = 1.0):
        """
        Parameters
        ----------
        impurities : (N, 3) array
            Each row: (x_i, y_i, A_i) where A_i is the cos(theta) amplitude
        baseline_theta : float
            Far-field equilibrium contact angle [rad]
        gamma : float
            Liquid-gas surface tension (default 1.0)
        """
        self.impurities = np.asarray(impurities, dtype=float)
        self.baseline_theta = float(baseline_theta)
        self.gamma = float(gamma)
        self.baseline_cos = np.cos(baseline_theta)
    
    def cos_theta_at(self, x: float, y: float) -> float:
        """Local cos(theta) at position (x, y)."""
        cos_theta = self.baseline_cos
        for imp in self.impurities:
            xi, yi, Ai = imp
            r2 = (x - xi)**2 + (y - yi)**2
            cos_theta += Ai * np.exp(-r2 / (2 * self.sigma**2))
        return cos_theta
    
    def theta_at(self, x: float, y: float) -> float:
        """Local equilibrium contact angle at position (x, y) [rad]."""
        cos_t = np.clip(self.cos_theta_at(x, y), -1.0, 1.0)
        return np.arccos(cos_t)
    
    @property
    def sigma(self) -> float:
        """Gaussian width (set based on drop size at creation)."""
        return self._sigma
    
    @sigma.setter
    def sigma(self, value: float):
        self._sigma = float(value)


def create_random_impurities(baseline_theta: float, R_drop: float,
                             density: float = 100.0,
                             sigma: Optional[float] = None,
                             theta_low: float = 40.0,
                             theta_high: float = 50.0,
                             gamma: float = 1.0,
                             seed: Optional[int] = None) -> ImpurityField:
    """Create a random field of Gaussian impurities.
    
    Parameters
    ----------
    baseline_theta : float
        Far-field contact angle [deg] (e.g., 45°)
    R_drop : float
        Characteristic drop radius [m] (e.g., contact radius)
    density : float
        Impurities per R_drop² (default 100)
    sigma : float, optional
        Gaussian width [m]. Default: R_drop / 100
    theta_low : float
        Contact angle in low-energy spots [deg] (e.g., 40°)
    theta_high : float
        Contact angle in high-energy spots [deg] (e.g., 50°)
    gamma : float
        Liquid-gas surface tension
    seed : int, optional
        Random seed for reproducibility
    
    Returns
    -------
    ImpurityField
        The impurity field ready for use in force calculations
    """
    if seed is not None:
        np.random.seed(seed)
    
    if sigma is None:
        sigma = R_drop / 100.0
    
    # Number of impurities in area ~ pi * R_drop²
    area = np.pi * R_drop**2
    n_imp = int(density * area / R_drop**2)  # simplifies to density * pi
    
    # Random positions within a disk of radius ~1.5 * R_drop
    r_imp = np.sqrt(np.random.uniform(0, 1.5**2, n_imp)) * R_drop
    phi_imp = np.random.uniform(0, 2*np.pi, n_imp)
    x_imp = r_imp * np.cos(phi_imp)
    y_imp = r_imp * np.sin(phi_imp)
    
    # Amplitudes: alternating low/high contact angle spots
    # cos(theta_low) > cos(theta_high) for theta_low < theta_high
    cos_low = np.cos(np.radians(theta_low))
    cos_high = np.cos(np.radians(theta_high))
    cos_base = np.cos(np.radians(baseline_theta))
    
    # Amplitude is the deviation from baseline
    # 50% low spots, 50% high spots
    amp_low = cos_low - cos_base   # positive (lower theta -> higher cos)
    amp_high = cos_high - cos_base  # negative (higher theta -> lower cos)
    
    amps = np.where(np.random.random(n_imp) < 0.5, amp_low, amp_high)
    
    impurities = np.stack([x_imp, y_imp, amps], axis=1)
    
    field = ImpurityField(impurities, np.radians(baseline_theta), gamma)
    field.sigma = sigma
    
    print(f'Created {n_imp} impurities in area {area:.3f}')
    print(f'  sigma = {sigma:.6f} (R_drop/{R_drop/sigma:.0f})')
    print(f'  cos(theta) amplitude: low={amp_low:.4f}, high={amp_high:.4f}')
    print(f'  theta range: {theta_low}° to {theta_high}° (baseline {baseline_theta}°)')
    
    return field


def impurity_force(v_pos: np.ndarray, field: ImpurityField,
                   gamma: float, vertex_area: float) -> np.ndarray:
    """Young force modification due to impurities at a contact-line vertex.
    
    The Young force is F_Y = gamma * cos(theta_local) * dA_wet/dx_v.
    With impurities: cos(theta_local) = cos(theta_e) + delta_cos(x,y).
    
    The modification is:
        delta_F = gamma * delta_cos(x,y) * dA_wet/dx_v
    
    For a vertex on the contact line with associated wetted area ~vertex_area,
    dA_wet/dx_v points radially outward with magnitude ~ perimeter_length.
    
    We approximate dA_wet/dx_v as the gradient of the wetted disk area
    with respect to vertex position, which for a circular contact line
    is approximately (arc_length / 2) in the radial direction.
    
    Parameters
    ----------
    v_pos : (3,) array
        Vertex position (x, y, z)
    field : ImpurityField
        The impurity field
    gamma : float
        Liquid-gas surface tension
    vertex_area : float
        Estimated wetted area associated with this vertex (~pi*R²/N)
    
    Returns
    -------
    (3,) array
        Force modification (only x,y components; z=0 for sliding contact)
    """
    x, y = v_pos[0], v_pos[1]
    cos_delta = field.cos_theta_at(x, y) - field.baseline_cos
    
    # Radial direction (outward from origin)
    r = np.hypot(x, y)
    if r < 1e-10:
        return np.zeros(3)
    
    rh = np.array([x/r, y/r, 0.0])
    
    # The wetted area gradient magnitude for a vertex on a circular contact line
    # is approximately the arc length associated with that vertex: 2*pi*R / N
    # For N vertices on radius R, arc_length = 2*pi*R/N
    # We estimate this from vertex_area: for a circular disk, vertex_area ~ pi*R²/N
    # so arc_length ~ 2*sqrt(pi*vertex_area)
    arc_length = 2.0 * np.sqrt(np.pi * vertex_area)
    
    # Force magnitude: gamma * delta_cos * arc_length
    # (the gradient of wetted area for one vertex moving radially)
    F_mag = gamma * cos_delta * arc_length
    
    return F_mag * rh  # radial direction

