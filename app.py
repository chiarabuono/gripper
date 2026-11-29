"""
Controllo dell'end effector di un braccio robotico in MuJoCo tramite hand tracking.

Dipendenze:  pip install mujoco mediapipe opencv-python numpy
Uso:         python hand_control_mujoco.py      (ESC nella finestra webcam per uscire)

"""

import cv2
import os
import urllib.request

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import mujoco
import mujoco.viewer
import numpy as np

from scripts.camera import ComputerCamera, OutsideCamera 
from scripts.hand import HandTracker
import scripts.config as cfg
from scripts.sim.model import load_sim #, ArmwithGripper
from scripts.control.ik import solve_ik
from scripts.control.mapping import desired_rot, hand_to_target
 
PITCH_SIGN = -1 
ROLL_OFFSET = 0.0                 # rotazione fissa delle piastre attorno all'asse di approccio


from scripts.config import SMOOTHING, PINCH_CLOSED, PINCH_OPEN, GRIP_SMOOTHING, IK_ITERS, CLOSE_AT_MAX, SITE_NAME

def main():
    sim = load_sim(cfg.ARM_SCENE, cfg.GRIPPER_XML, cfg.SITE_NAME)
    camera, tracker = ComputerCamera(), HandTracker() # OutsideCamera()

    q_cmd = sim.get_q_current()          # hold the home pose until a hand appears
    target = sim.get_ee_pos()

    grip = 1.0                        # 1 = open, 0 = closed
    pitch = -np.pi / 2                # parte verso il basso

    with sim.viewer() as viewer:
        while viewer.is_running():

            if not camera.update_frame():
                if cv2.waitKey(1) & 0xFF == 27:
                    break
                continue    

            hand = tracker.detect(camera.frame)

            if hand:
                
                target = (1 - SMOOTHING) * target + SMOOTHING * hand_to_target(hand)
                g_raw = np.clip((hand.pinch_ratio - PINCH_CLOSED) / (PINCH_OPEN - PINCH_CLOSED), 0, 1)
                grip = (1 - GRIP_SMOOTHING) * grip + GRIP_SMOOTHING * g_raw

                az = np.arctan2(target[1], target[0])        # il gripper punta in direzione radiale
        
                Rd = desired_rot(ROLL_OFFSET, pitch, az)
                q_cmd = solve_ik(sim, target, Rd)
                hand.draw(camera.frame)

            sim.apply(q_cmd, grip)
            viewer.sync()
          
            cv2.imshow("Hand tracking (ESC per uscire)", camera.frame)
            if (cv2.waitKey(1) & 0xFF) == 27:
                break


    tracker.close()
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()