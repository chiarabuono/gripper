# ik_step (pure math, no camera)
import mujoco
import numpy as np
from scripts import config as cfg

def ik_step(model, data, site_id, target, Rd, chain):
    """Perform one damped least-squares IK step on position and orientation.

    Computes :math:`\\Delta q = J^T (J J^T + \\lambda I)^{-1} e` and applies
    it, clipped to the joint limits.

    Args:
        model (mujoco.MjModel): Compiled model.
        data (mujoco.MjData): Scratch data that receives the new ``qpos``.
        site_id (int): End-effector site.
        target (numpy.ndarray): Desired position, shape ``(3,)``, in metres.
        Rd (numpy.ndarray): Desired rotation matrix, shape ``(3, 3)``.
        chain (Chain): Joint indices and limits of the arm.

    Note:
        ``data`` is modified in place.
    """
    pos_err = target - data.site_xpos[site_id]
    R = data.site_xmat[site_id].reshape(3, 3)
    ori_err = 0.5 * sum(np.cross(R[:, i], Rd[:, i]) for i in range(3))

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)

    J = np.vstack([jacp[:, chain.dof_ids], cfg.ORI_WEIGHT * jacr[:, chain.dof_ids]])
    err = np.concatenate([pos_err, cfg.ORI_WEIGHT * ori_err])

    dq = J.T @ np.linalg.solve(J @ J.T + cfg.IK_DAMPING * np.eye(6), err)
    data.qpos[chain.qpos_ids] = np.clip(data.qpos[chain.qpos_ids] + cfg.IK_STEP * dq, chain.lo, chain.hi) # clipped to join limits
    mujoco.mj_forward(model, data)

    #TODO: **No obstacles.** Collisions with the arm itself or with objects are not considered.

def solve_ik(sim, target, Rd):
    """ Important because it may not zero the error in the first cycle.

    Repeats ``ik_step`` ``IK_ITERS`` times per camera frame, and the
    final joint angles are sent as position targets to the actuators of the arm.
    """
    for _ in range(cfg.IK_ITERS):
        ik_step(sim.model, sim.ik_data, sim.site_id, target, Rd, sim.chain)
    return sim.ik_data.qpos[sim.chain.qpos_ids].copy()