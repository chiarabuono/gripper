import numpy as np
from scripts import config as cfg
from dataclasses import dataclass

def hand_to_target(hand):
    """Map the hand position in the image to a target in world coordinates.

    The horizontal image position gives ``y``, the vertical one gives ``z``,
    and the apparent hand size is used as a depth cue for ``x``.

    Args:
        hand (Hand): Detected hand, with ``palm_center`` and ``size``.

    Returns:
        numpy.ndarray: Target position ``[x, y, z]`` in metres, inside the
        ranges defined in :mod:`hand_arm.config`.
    """
    
    cx, cy = hand.palm_center
    depth_t = np.clip((hand.size - cfg.HAND_SIZE_FAR) / (cfg.HAND_SIZE_NEAR - cfg.HAND_SIZE_FAR), 0, 1)
    x = lerp(*cfg.X_RANGE, depth_t)
    y = lerp(cfg.Y_RANGE[1], cfg.Y_RANGE[0], np.clip(cx, 0, 1))
    z = lerp(cfg.Z_RANGE[1], cfg.Z_RANGE[0], np.clip(cy, 0, 1))
    return np.array([x, y, z])

def lerp(a, b, t):
    return a + (b - a) * t

def desired_rot(roll, pitch, az):
    """pitch: +pi/2 = verso l'alto, 0 = orizzontale, -pi/2 = verso il basso.
       az: direzione orizzontale dell'approccio. roll: rotazione attorno all'asse di approccio."""
    a  = np.array([np.cos(pitch) * np.cos(az), np.cos(pitch) * np.sin(az), np.sin(pitch)])
    x0 = np.array([-np.sin(az), np.cos(az), 0.0])
    y0 = np.cross(a, x0)
    x  = np.cos(roll) * x0 + np.sin(roll) * y0
    y  = np.cross(a, x)
    return np.column_stack([x, y, a])

@dataclass(frozen=True)
class State:
    pass