import diffrax as dfx     # https://github.com/patrick-kidger/diffrax
import equinox as eqx     # https://github.com/patrick-kidger/equinox
import optimistix as optx # https://docs.kidger.site/optimistix/
import jax                # https://github.com/jax-ml/jax
import jax.numpy as jnp

@jax.jit
def rotationMatrix(orientationArray):
    roll, pitch, yaw = orientationArray
    
    cr, sr = jnp.cos(roll),  jnp.sin(roll)
    cp, sp = jnp.cos(pitch), jnp.sin(pitch)
    cy, sy = jnp.cos(yaw),   jnp.sin(yaw)
    
    return jnp.array([
        [cy*cp,  cy*sp*sr - sy*cr,  cy*sp*cr + sy*sr],
        [sy*cp,  sy*sp*sr + cy*cr,  sy*sp*cr - cy*sr],
        [  -sp,             cp*sr,             cp*cr ]
    ])

@jax.jit
def bodyRate2EulerRate(orientationArray):
    phi, theta, _ = orientationArray
    
    cp, sp = jnp.cos(phi), jnp.sin(phi)
    tt, ct = jnp.tan(theta), jnp.cos(theta)
    
    return jnp.array([
        [1, sp*tt,      cp*tt     ],
        [0,   cp,         -sp     ],
        [0, sp/ct,      cp/ct     ]
    ])

# Trim calculation
def computeTrim(sys, t, state, args):
    '''
    Compute the trim command or an aproximation for it
    '''

    (initialControlInput) = args

    # Returns the acceleration components
    def residual_fn(u, args):
        t_, x_ = args
        return sys(t_, x_, u)[6:]
        
    # Root find f(u) = 0 for u
    sol = optx.root_find(
        residual_fn,
        optx.Newton(rtol=1e-6, atol=1e-6),
        initialControlInput,
        args=(t, state),
    )

    # Return trim solution
    return sol.value

# Function to calculate AoA from components
alphaFunc = jax.jit(lambda u,v,w: jnp.arctan2(w, u))

# Function to calculate AoS from components
betaFunc  = jax.jit(lambda u,v,w: jnp.arctan2(v,jnp.sqrt(u**2 + w**2)))

# Function to calculate magnitude from components
magFunc  = jax.jit(lambda u,v,w: jnp.sqrt(u**2 + v**2 + + w**2))

# Transform velocity from cartesian coordinates to aerodynamic coordinates
@jax.jit
def vectorToAero(velocityArray:jnp.ndarray) -> jnp.ndarray:
    """
    Takes a velocity array and compute aerodynamic orientation.
    """
    u,v,w = velocityArray
    alpha = jnp.arctan2(w, u)
    beta  = jnp.arctan2(v,jnp.sqrt(u**2 + w**2))
    magnitude = jnp.sqrt(u**2 + v**2 + + w**2)
    return jnp.array([alpha, beta, magnitude])


class ISA:
    """
    International Standard Atmosphere (ISA) model.

    Covers 0 - 32,000 m across three atmospheric layers:
      - Troposphere        (0 - 11,000 m): temperature decreases at 6.5 K/km
      - Lower Stratosphere (11,000 - 20,000 m): isothermal at 216.65 K
      - Middle Stratosphere(20,000 - 32,000 m): temperature increases at 1.0 K/km

    All inputs/outputs are compatible with both Python floats and JAX arrays.

    By: Claude Sonet 4.6
    """

    # --- Fundamental constants ---
    R :float = 287.058   # Specific gas constant for dry air, J/(kg·K)
    g0:float = 9.80665   # Standard gravity, m/s²

    # --- Sea-level reference ---
    P0:float = 101325.0  # Pressure, Pa
    T0:float = 288.15    # Temperature, K

    # --- Layer 1: Troposphere (0 - 11,000 m) ---
    L1:float = 0.0065    # Lapse rate, K/m (positive = cooling with altitude)
    H1:float = 11000.0   # Top of layer, m

    # --- Layer 2: Lower Stratosphere / Tropopause (11,000 - 20,000 m) ---
    # Isothermal: T = T1 = const, no lapse rate
    H2:float = 20000.0   # Top of layer, m

    # --- Layer 3: Middle Stratosphere (20,000 - 32,000 m) ---
    L3:float = -0.001    # Lapse rate, K/m (negative = warming with altitude)
    H3:float = 32000.0   # Top of layer, m

    def __init__(self):
        # Pre-compute boundary conditions at layer interfaces for efficiency
        self.T1 = self.T0 - self.L1 * self.H1
        self.P1 = self.P0 * (self.T1 / self.T0) ** (self.g0 / (self.R * self.L1))

        self.T2 = self.T1   # Isothermal layer: temperature unchanged
        self.P2 = self.P1 * jnp.exp(-self.g0 * (self.H2 - self.H1) / (self.R * self.T2))

        self.T3 = self.T2 + abs(self.L3) * (self.H3 - self.H2)
        self.P3 = self.P2 * (self.T3 / self.T2) ** (self.g0 / (self.R * self.L3))

    def altitude_to_pressure(self, h: float | jnp.ndarray) -> float | jnp.ndarray:
        """
        Calculate atmospheric pressure from altitude using the ISA model.

        Parameters:
            h: Altitude in meters. Valid range: 0 - 32,000 m.
        Returns:
            Atmospheric pressure in Pascals.
        """
        # Layer 1 — Troposphere: power law, positive lapse rate
        P_l1 = self.P0 * (1 - (self.L1 * h) / self.T0) ** (self.g0 / (self.R * self.L1))

        # Layer 2 — Isothermal: exponential decay
        P_l2 = self.P1 * jnp.exp(-self.g0 * (h - self.H1) / (self.R * self.T2))

        # Layer 3 — Middle Stratosphere: power law, negative lapse rate (warming)
        P_l3 = self.P2 * (1 + (abs(self.L3) * (h - self.H2)) / self.T2) ** (self.g0 / (self.R * self.L3))

        return jnp.where(h <= self.H1, P_l1,
               jnp.where(h <= self.H2, P_l2,
                                       P_l3))

    def pressure_to_altitude(self, P: float | jnp.ndarray) -> float | jnp.ndarray:
        """
        Calculate altitude from pressure using the ISA model.

        Parameters:
            P: Atmospheric pressure in Pascals. Valid range: ~868 Pa - 101,325 Pa.
        Returns:
            Altitude in meters.
        """
        # Layer 1 — Troposphere: inverse power law
        h_l1 = (self.T0 / self.L1) * (1 - (P / self.P0) ** (self.R * self.L1 / self.g0))

        # Layer 2 — Isothermal: inverse exponential
        h_l2 = self.H1 - (self.R * self.T2 / self.g0) * jnp.log(P / self.P1)

        # Layer 3 — Middle Stratosphere: inverse power law (negative lapse rate)
        h_l3 = self.H2 + (self.T2 / abs(self.L3)) * ((P / self.P2) ** (self.R * self.L3 / self.g0) - 1)

        return jnp.where(P >= self.P1, h_l1,
               jnp.where(P >= self.P2, h_l2,
                                       h_l3))