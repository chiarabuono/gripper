from pathlib import Path

# ---- Paths LOOK -------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
ARM_SCENE = ROOT / "mujoco_menagerie/fanuc_crx5ia/scene.xml"
GRIPPER_XML = ROOT / "mujoco_menagerie/robotiq_2f85_v4/2f85.xml"
LANDMARKER_PATH = ROOT / "assets/hand_landmarker.task"

# ---- Robot -------------------------------------------------------------
SITE_NAME = "attachment_site"
CLOSE_AT_MAX = True            # Robotiq: ctrl max = closed

# ---- Workspace [m] -----------------------------------------------------
X_RANGE = (0.15, 1.0)    # profondita' (davanti al robot)
Y_RANGE = (-0.5, 0.5)   # sinistra/destra
Z_RANGE = (0.10, 1.20)    # altezza

# ---- Hand mapping ------------------------------------------------------
HAND_SIZE_FAR, HAND_SIZE_NEAR = 0.08, 0.28   # fraction of image width
PINCH_CLOSED, PINCH_OPEN = 0.25, 1.20        # pinch_ratio, dimensionless

# ---- Filters (0 = frozen, 1 = no filter) -------------------------------
SMOOTHING = 0.25
GRIP_SMOOTHING = 0.3

# ---- Inverse kinematics ------------------------------------------------
IK_ITERS = 5
IK_DAMPING = 1e-2
IK_STEP = 0.5
ORI_WEIGHT = 0.5

ROLL_SIGN = 1             # use -1 if the gripper turns the wrong way
ROLL_GAIN = 1.0
ROLL_DEADZONE_DEG = 8     # ignore small tremors around zero
ROLL_MAX_DEG = 90
ROLL_OFFSET = 0.0                 # rotazione fissa delle piastre attorno all'asse di approccio