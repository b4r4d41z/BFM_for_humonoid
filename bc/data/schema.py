STATE_ARM_DIM = 14
STATE_HAND_DIM = 12
STATE_FULL_DIM = 26

ACTION_ARM_DIM = 14
ACTION_HAND_DIM = 12
ACTION_FULL_DIM = 26

ARM_JOINT_NAMES = [
    "zarm_r1_joint",
    "zarm_r2_joint",
    "zarm_r3_joint",
    "zarm_r4_joint",
    "zarm_r5_joint",
    "zarm_r6_joint",
    "zarm_r7_joint",
    "zarm_l1_joint",
    "zarm_l2_joint",
    "zarm_l3_joint",
    "zarm_l4_joint",
    "zarm_l5_joint",
    "zarm_l6_joint",
    "zarm_l7_joint",
]

HAND_VALUE_NAMES = [
    "l_hand_cmd_0",
    "l_hand_cmd_1",
    "l_hand_cmd_2",
    "l_hand_cmd_3",
    "l_hand_cmd_4",
    "l_hand_cmd_5",
    "r_hand_cmd_0",
    "r_hand_cmd_1",
    "r_hand_cmd_2",
    "r_hand_cmd_3",
    "r_hand_cmd_4",
    "r_hand_cmd_5",
]

ACTION_TYPE = "absolute_joint_target"
GRIPPER_MODE = "real_robot_hand_values_to_sim_claw_bridge"
STATE_LAYOUT = "arm14_plus_hand12"
ACTION_LAYOUT = "arm14_absolute_plus_hand12_target"
HAND_OPEN_PROTOTYPE_6 = [0, 100, 0, 0, 0, 0]
HAND_CLOSED_PROTOTYPE_6 = [69, 99, 42, 44, 61, 60]
LEFT_HAND_SLICE = [14, 20]
RIGHT_HAND_SLICE = [20, 26]
