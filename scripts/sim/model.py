"""
Simulation of the robot arm with its gripper.

Loads the arm and the gripper into a single MuJoCo model and wraps it in
:class:`ArmwithGripper`, which exposes the few operations the control loop
needs: reading the end-effector pose, sending commands and opening the viewer.
"""

from dataclasses import dataclass
import mujoco
import numpy as np

from scripts import config as cfg

@dataclass(frozen=True)
class Chain:
    """Indices of the joints that move the end-effector site, base to tip.

    Attributes:
        joint_ids: Joint indices.
        dof_ids: Jacobian columns / ``qvel`` indices.
        qpos_ids: ``qpos`` indices.
        lo: Lower joint limits, in radians.
        hi: Upper joint limits, in radians.
        act_ids: Actuator driving each joint.
    """
        
    joint_ids: np.ndarray
    dof_ids: np.ndarray     
    qpos_ids: np.ndarray     
    lo: np.ndarray          
    hi: np.ndarray
    act_ids: np.ndarray      

@dataclass(frozen=True)
class ArmwithGripper:
    """MuJoCo model of the arm with the gripper attached, plus its indices.


    Attributes:
        model: Compiled MuJoCo model (arm and gripper).
        data: State of the real simulation.
        ik_data: Scratch state where the inverse kinematics writes ``qpos``.
        site_id: End-effector site used as the IK target.
        chain: Joints between the base and the end-effector site.
        grip_act: Index of the gripper actuator.
        grip_range: ``(min, max)`` control range of the gripper actuator.
        close_at_max: ``True`` if the maximum control value closes the gripper.
        substeps: Physics steps advanced per call to :meth:`apply`.
    """

    model: mujoco.MjModel
    data: mujoco.MjData      
    ik_data: mujoco.MjData
    site_id: int
    chain: Chain
    grip_act: int
    grip_range: tuple
    close_at_max: bool = True
    substeps: int = 10       

    # ---- state queries ----
    def get_ee_pos(self):
        return self.data.site_xpos[self.site_id].copy()

    def get_q_current(self):
        return self.data.qpos[self.chain.qpos_ids].copy()

    def sync_ik(self):
        """Start the IK from the real arm pose (call once, not every frame)."""
        self.ik_data.qpos[:] = self.data.qpos
        mujoco.mj_forward(self.model, self.ik_data)

    def reset_home(self) -> None:
        """Put the arm and the gripper back at the home pose.

        Uses the first keyframe of the model if it has one, otherwise the default
        pose. Velocities and simulated time are reset, and the IK state is
        re-synchronised so it does not keep commanding the old pose.

        Note:
            The caller must also reset its own commands (``q_cmd``, target, grip),
            because they live outside the simulation.
        """
        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        else:
            mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)      # refresh site_xpos
        self.sync_ik()

    def apply(self, q_cmd, grip):
        """q_cmd: joint targets [rad]. grip: 1 = open, 0 = closed."""
        self.data.ctrl[self.chain.act_ids] = q_cmd
        closed = 1.0 - grip
        frac = closed if self.close_at_max else 1.0 - closed
        lo, hi = self.grip_range
        self.data.ctrl[self.grip_act] = lo + frac * (hi - lo)
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)


    def viewer(self, **kwargs):
        return mujoco.viewer.launch_passive(self.model, self.data, show_left_ui=False, show_right_ui=False, **kwargs)



def load_sim(arm_scene, gripper_xml, site_name):
    spec_arm = mujoco.MjSpec.from_file(str(arm_scene))
    spec_grip = mujoco.MjSpec.from_file(str(gripper_xml))
    spec_arm.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC

    spec_arm.attach(spec_grip, site=spec_arm.site("attachment_site"), prefix="grip_")

    model = spec_arm.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)

    site_id   = model.site(site_name).id
    joint_ids = chain_joints(model, site_id)
    act_ids   = actuators_of_joints(model, joint_ids)


    chain = Chain(
        joint_ids=joint_ids,
        dof_ids=model.jnt_dofadr[joint_ids],
        qpos_ids=model.jnt_qposadr[joint_ids],
        lo=model.jnt_range[joint_ids, 0],
        hi=model.jnt_range[joint_ids, 1],
        act_ids=act_ids,
    )

    grip_act  = next(i for i in range(model.nu) if i not in act_ids)   # first non-arm actuator

    sim = ArmwithGripper(model=model, data=data, ik_data=mujoco.MjData(model),
              site_id=site_id, chain=chain, grip_act=grip_act,
              grip_range=tuple(model.actuator_ctrlrange[grip_act]),
              close_at_max=cfg.CLOSE_AT_MAX)
    sim.sync_ik()

    return sim

def chain_joints(model, site_id):
    """Joint ids moving the site, ordered from base to tip (hinge/slide only)."""
    body = model.site_bodyid[site_id]
    ids = []
    while body != 0:                                   # 0 = world
        adr, n = model.body_jntadr[body], model.body_jntnum[body]
        ids = list(range(adr, adr + n)) + ids          # parents go first
        body = model.body_parentid[body]
    ids = [j for j in ids if model.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE,
                                                   mujoco.mjtJoint.mjJNT_SLIDE)]
    return np.array(ids)

def actuators_of_joints(model, joint_ids):
    """For each joint, the id of the actuator that drives it."""
    out = []
    for j in joint_ids:
        match = np.flatnonzero((model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
                               & (model.actuator_trnid[:, 0] == j))
        if len(match) == 0:
            raise RuntimeError(f"No actuator for joint {model.joint(j).name}")
        out.append(match[0])
    return np.array(out)