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
from scripts.control.mapping import update_Rd, ControlState
 
PITCH_SIGN = -1 



from scripts.config import SMOOTHING, PINCH_CLOSED, PINCH_OPEN, GRIP_SMOOTHING, IK_ITERS, CLOSE_AT_MAX, SITE_NAME

def main():
    sim = load_sim(cfg.ARM_SCENE, cfg.GRIPPER_XML, cfg.SITE_NAME)
    camera, tracker = ComputerCamera(), HandTracker() # OutsideCamera()
    state = ControlState(target=sim.get_ee_pos(), q_cmd=sim.get_q_current())

    with sim.viewer() as viewer:
        while viewer.is_running():

            if not camera.update_frame():
                if cv2.waitKey(1) & 0xFF == 27:
                    break
                continue    

            hand = tracker.detect(camera.frame)

            if hand:        
                Rd = update_Rd(state, hand)
                state.q_cmd = solve_ik(sim, state.target, Rd)
                hand.draw(camera.frame)


            sim.apply(state.q_cmd, state.grip)
            viewer.sync()
          
            cv2.imshow("Hand tracking (ESC per uscire)", camera.frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27: # ESC
                break
            elif key == ord("h"):
                sim.reset_home()
                state.q_cmd = sim.get_q_current()
                state.target = sim.get_ee_pos()
                state.grip = 1.0                 # open gripper


    tracker.close()
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()