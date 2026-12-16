"""Serve the MolmoBot-DROID checkpoint over the Positronic session protocol, in MolmoBot's own Python environment.

The conventions follow MolmoBot's MolmoSpaces eval (``FrankaState8ClampAbsPosConfig``): two cameras
(``exo_camera_1``, ``wrist_camera``), an 8-D state of 7 joint positions and the first Robotiq finger joint, 16 absolute
joint targets per chunk of which 8 run at 15 Hz, a 0.2 rad per-step joint clamp and a gripper thresholded at 128/255.
The checkpoint reads two frames per camera, 8 control steps apart: the frame of the previous request and the current.

``exo_camera_1`` is the robot's left shoulder camera. Positronic's MolmoSpaces eval serves it with a mirrored right
shoulder camera as ``image.exterior`` and ``image.exterior_2``, in an order the run draws at random, so each session
picks the left one from its first frames with a linear score fit on recorded episodes (``side_weights.npy``).

The platform runs many episodes against one server at a time and charges each one the time its requests wait. The
server therefore takes requests on a pool of threads and generates the actions of the requests that wait together in
one batch, which the checkpoint answers as it answers each alone, up to bf16 rounding. Each request's wait is also
the robot's: the client asks for the next chunk LEAD_STEPS before the current one ends, and the action expert's
flow-matching loop, which kernel launches dominate, replays from CUDA graphs.

MolmoBot-DROID never trained on opening or closing articulated objects. When ``articulation_expert.pt`` sits next to
this module, sessions whose task starts with "open" use that action expert in place of the checkpoint's: the same VLM
features, with an action head fine-tuned on MolmoSpaces Franka open and close demonstrations. Close tasks keep the
checkpoint's expert, which already closes about half of them by pushing. A file that `lora_finetune.py` saved also
carries low-rank adapters for the LLM, which then apply to those sessions' VLM passes only.
"""

import argparse
import asyncio
import collections
import contextlib
import copy
import logging
import math
import re
import os
import queue
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

import numpy as np
from PIL import Image
from positronic_model_server.serialization import DEFAULT_JPEG_QUALITY
from positronic_model_server.server import Model, ModelServer, Session
from positronic_model_server.server_wire import ServedHostPort, Wire
from positronic_model_server.spec import component, parallel, sequence
from positronic_model_server.websocket_wire import WebsocketWire

logger = logging.getLogger(__name__)

# Positronic observation names.
JOINTS = 'robot_state.q'
GRIP = 'grip'
TASK = 'task'
EXTERIOR_IMAGE = 'image.exterior'
EXTERIOR_IMAGE_2 = 'image.exterior_2'
WRIST_IMAGE = 'image.wrist'
EXTERIORS = (EXTERIOR_IMAGE, EXTERIOR_IMAGE_2)

# The side score (higher means left shoulder) reads each exterior frame's edges, grey at SIDE_GREY_SIZE pooled over
# SIDE_POOL cells, as `side_fit.py` fit it. Colours called the wrong camera on all five real-robot episodes of the
# platform's check (the real room looks nothing like the sim's); edges fit on sim alone call every real frame right.
SIDE_GREY_SIZE = (128, 72)
SIDE_POOL = 4
SIDE_WEIGHTS = os.path.join(os.path.dirname(__file__), 'side_weights.npy')

# An action-expert state dict for open and close tasks (`ae_finetune.py` saves one), or that with LLM adapters
# (`lora_finetune.py`), used when the file exists, for tasks whose first word is one of ARTICULATION_VERBS; the verb
# 'pick-only' stands for the pick tasks with no place or put (a pick LoRA must not take pick-and-place).
ARTICULATION_EXPERT = os.path.join(os.path.dirname(__file__), 'articulation_expert.pt')
ARTICULATION_VERBS = tuple(os.environ.get('MOLMOBOT_ARTICULATION_VERBS', 'open').split(','))
# A second checkpoint for the pick-only tasks (see is_pick_only), loaded beside the main one when set: MolmoBot-Img-DROID
# picks better than MolmoBot-DROID (platform 88 vs ~75 of 116) and does worse on everything else.
PICK_CHECKPOINT = os.environ.get('MOLMOBOT_PICK_CHECKPOINT', '')
# serving-v32: the pick checkpoint as the main one plus a quantized difference (delta/make_pick_delta.py), in place of
# MOLMOBOT_PICK_CHECKPOINT. Beside pi0.5 the whole checkpoint did not fit (7.6 GiB beyond the shared vision backbone and
# token embedding, hybrid fit test 3), so the hybrid (v30, v31) ran without it and lost about 12 MolmoSpaces picks of 116.
# A directory with the pick checkpoint's config.yaml and pick_delta.pt.
PICK_DELTA = os.environ.get('MOLMOBOT_PICK_DELTA', '')
# Weights rebuilt per kernel when a delta matrix is rebuilt; bounds the temporary memory (16M weights: about 100 MiB).
DELTA_CHUNK = 16 * 2**20
LORA_TARGETS = ('att_proj', 'attn_out', 'ff_proj', 'ff_out')

# The flow-matching loop replays from a CUDA graph per (expert, input shapes), for the last FLOW_GRAPHS shapes; 0 runs it
# eagerly. On an A5000 the loop takes 105 ms replayed and 544 ms eager, of a 766 ms request. A capture takes about a
# second, so the features are padded to a multiple of FLOW_GRAPH_TOKENS and prompts of similar length share one.
FLOW_GRAPHS = int(os.environ.get('MOLMOBOT_FLOW_GRAPHS', '16'))
FLOW_GRAPH_TOKENS = 64

# Requests that wait together run as one batch of at most MAX_BATCH; 16 peaks near 17 GiB on the GPU. Smaller when the
# GPU is shared (MOLMOBOT_GPU_MEMORY_FRACTION): under a 14 GiB cap, batches of up to 11 ran out of memory for their
# flow graphs and fell back to the eager loop (hybrid fit test 4: 12 sessions p50 3.9 s); batches of 4 keep the graphs.
MAX_BATCH = int(os.environ.get('MOLMOBOT_MAX_BATCH', '16'))
# With a pick checkpoint the two models' weights take 17 GiB, which leaves room for batches of 4 (platform batches
# average 1.1 requests).
PICK_MAX_BATCH = int(os.environ.get('MOLMOBOT_PICK_MAX_BATCH', '4'))
# MOLMOBOT_GPU_MEMORY_FRACTION: once both checkpoints are loaded, PyTorch's allocator is capped at this share of the GPU
# (torch.cuda.set_per_process_memory_fraction) so that another model server in the same container (the pi0.5 RoboLab
# policy, 8.4 GB) keeps its room; a batch that does not fit under the cap goes one request at a time
# (_generate_or_split) instead of taking the other model's memory. Loading is not capped: the second checkpoint's load
# peaks at 15.2 GB before settling at 12 GB (hybrid fit test 11-09). 0 (the default) leaves the allocator free.
GPU_MEMORY_FRACTION = float(os.environ.get('MOLMOBOT_GPU_MEMORY_FRACTION', '0'))
# The hybrid (serving-v30, routing cues and hold steps from serving-v31): MOLMOBOT_PI05_WS names an openpi ``serve_policy.py`` websocket in the same container (the
# pi0.5 DROID joint-position checkpoint, msgpack with numpy arrays), and the episodes MOLMOBOT_PI05_ROUTE names go to
# it instead of MolmoBot: ``robolab`` (an arm that starts at ROBOLAB_HOME: RoboLab's 120 tasks, where pi0.5 scored
# 0.427 against MolmoBot's 0.218 on the platform), ``real`` (an arm that starts near the robot check's home pose), or
# both, comma-separated. '' serves everything with MolmoBot. The rig-side stack is the same for every session
# (declared before the task is known), so a pi0.5 chunk is followed by the hold that MolmoBot's moves get: the next
# observation is taken when the chunk has ended, as pi0.5's own rig does it.
PI05_WS = os.environ.get('MOLMOBOT_PI05_WS', '')
PI05_ROUTE = tuple(r for r in os.environ.get('MOLMOBOT_PI05_ROUTE', 'robolab').split(',') if r)
PI05_TIMEOUT_SEC = float(os.environ.get('MOLMOBOT_PI05_TIMEOUT_SEC', '10'))
PI05_WAIT_SEC = float(os.environ.get('MOLMOBOT_PI05_WAIT_SEC', '1500'))  # For the subprocess to load and compile.
# Steps the last target of a pi0.5 chunk is held while the next call runs. pi0.5's own rig holds nothing (it plays the
# whole chunk, then waits only for the answer), and RoboLab charges the wait to the episode: with the 8 steps of v30
# the arm issued 9.9 moving commands a second against 12.6 for pi0.5 alone (11-10). 1 is the least the stack plays.
PI05_HOLD_STEPS = int(os.environ.get('MOLMOBOT_PI05_HOLD_STEPS', '8'))  # 8 is EXECUTE_HORIZON, v30's hold.
# Joint safety (serving-v35, from the organisers' 10-13 November check of v27 on the real Franka): every answered
# joint target stays JOINT_LIMIT_MARGIN rad inside the Franka Panda's joint limits (every session: no simulated target
# came near them in v35's load test, smoke and RoboLab runs), and in a capped session consecutive targets differ by at
# most MAX_COMMAND_STEP rad on any joint (a cut step keeps its direction, so a jump becomes a ramp). In 30 real episodes
# the policy commanded joint 7 past its limit in 4 (up to 0.54 rad, 395 commands), joint 4 in 2, and 11 steps over
# 0.3 rad (one of 1.04 rad) in 7; the safety stop at 168 s of episode 001 followed both. The platform's period is 68 ms,
# so 0.15 rad per step is 2.2 rad/s (the limits are 2.2-2.6). serving-v35b: a step is measured from the previous
# answered target (the measured joints only for a session's first answer: the arm lags its commands, by over 0.15 rad
# at 14% of the 44475 real commands, p90 0.18, while consecutive commands differ by over 0.15 rad at 31 of them), and
# the cap applies only to the sessions STEP_CAP_SESSIONS names: ``real`` (the start pose within REAL_HOME_TOLERANCE
# of REAL_HOME, as all 30 real episodes, 0.05-0.13 rad, and none of the simulated ones), ``all`` or ``none``. v35's
# cap from the measured joints on every session cut 89 steps in 12 MolmoSpaces smoke sessions (planned first steps up
# to 1.2 rad from a lagging arm) and the simulated planner itself takes 0.16 rad steps. -1 and 0 turn them off.
FRANKA_Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
FRANKA_Q_MAX = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
JOINT_LIMIT_MARGIN = float(os.environ.get('MOLMOBOT_JOINT_LIMIT_MARGIN', '0.02'))
MAX_COMMAND_STEP = float(os.environ.get('MOLMOBOT_MAX_COMMAND_STEP', '0.15'))
STEP_CAP_SESSIONS = os.environ.get('MOLMOBOT_STEP_CAP_SESSIONS', 'real')  # real | all | none
# serving-v35d: the limit clip too applies only to the sessions JOINT_CLIP_SESSIONS names (real | all | none). v35c's
# MolmoSpaces credit run of 11-15 (315c23b24c2de275) clipped targets in 77 of 320 simulated sessions (open and close
# tasks above all: the simulated arm reaches past the real Panda's limits), and those task texts scored 0.43 against
# v27's 0.55 on the same texts, the others 0.75 against 0.73.
JOINT_CLIP_SESSIONS = os.environ.get('MOLMOBOT_JOINT_CLIP_SESSIONS', 'real')  # real | all | none
SAFETY_LOG_INTERVAL = int(os.environ.get('MOLMOBOT_SAFETY_LOG_INTERVAL', '50'))
# serving-v36c: the grip of a chunk with cut steps follows the plan (MOLMOBOT_GRIP_FOLLOW=1). v35c put the whole chunk's
# grip change off whenever any step was cut, which fits a policy that is over the cap only at a chunk's first step. The
# PolaRiS pi0.5 weights (v36b) plan steps over 0.15 rad all along a chunk: v36b's platform log of robolab.lab_v5 has 884
# put-offs in 38 sessions against 48 in 21 with the stock weights, and a gripper that never closes. With the switch on,
# the joint targets are exactly as before and only the grip of such a chunk changes: at each step where the capped arm
# is on the planned pose (within GRIP_FOLLOW_TOL of the limit-clipped plan) the grip is the planned one, where the arm
# lags it keeps its last value, and a chunk whose arm never gets back on the plan keeps the grip it started with.
GRIP_FOLLOW = os.environ.get('MOLMOBOT_GRIP_FOLLOW', '0') == '1'
GRIP_FOLLOW_TOL = float(os.environ.get('MOLMOBOT_GRIP_FOLLOW_TOL', '0.02'))
# serving-v36c: pi0.5's gripper value is cut at 0.5 step by step, so one or two low steps inside a grasp open the fingers
# for 70-130 ms. With MOLMOBOT_PI05_OPEN_DEBOUNCE=n (0: off) an open run of at most n steps that follows a closed step
# stays closed, inside a chunk and at its end (the next chunk decides). Local RoboLab runs of 11-28, 240 episodes each
# with the PolaRiS weights: 852 such runs and 140 objects lost within 20 frames of one without it, none with n=2;
# successes 59 and 61, so it removes the blips and does not change the score.
PI05_OPEN_DEBOUNCE = int(os.environ.get('MOLMOBOT_PI05_OPEN_DEBOUNCE', '0'))
# serving-v36f: closed-loop pi0.5 horizon (0 = keep full 15-step chunk), actual-joint step-cap reference (0 = keep
# last answered target, so held/unrouted sessions remain identical), and session scope (all | sim_lab).
PI05_HORIZON = int(os.environ.get('MOLMOBOT_PI05_HORIZON', '0'))
SAFE_ACTUAL_REF = os.environ.get('MOLMOBOT_SAFE_ACTUAL_REF', '0') == '1'
PI05_SCOPE = os.environ.get('MOLMOBOT_PI05_SCOPE', 'sim_lab')  # all | sim_lab (serving-v37: sim_lab when not set)
# serving-v37, on top of v36f: three more switches for the simulated lab sessions (SIM_LAB_START), all off by default.
#   MOLMOBOT_SIM_LAB_CAP=real|clip|none   the real arm's step cap and limit clip in a simulated lab session: both (real,
#       as v36e and v36f), the clip without the cap (clip), or neither (none). Nothing in a simulator needs the 0.15 rad
#       ramp, which 22-35% of the chunk starts of run 739acffa127b8272's lab episodes hit, mostly with the arm already
#       at the last command; the clip is worth keeping because RoboLab fails an episode whose arm leaves its range.
#   MOLMOBOT_PI05_DEBOUNCE_FULL=1         with a cut chunk (MOLMOBOT_PI05_HORIZON) the open runs are judged on the whole
#       plan before the cut: a release that starts in the last steps of the cut chunk and goes on in the plan opens
#       there, as planned, where the cut chunk alone would hold it for the next chunk as a two-step blip. Meant with
#       MOLMOBOT_SIM_LAB_CAP=clip or none: where the step cap cuts a chunk, `_safe` runs the grip rules once more on
#       the cut chunk alone and can still hold such a release back.
#   MOLMOBOT_SIM_LAB_MOLMO=pi05|molmobot  MolmoSpaces' lab tasks (the real gripper's reading at the simulated lab start)
#       served by pi0.5 (as v36e) or by MolmoBot (a probe: never measured).
SIM_LAB_CAP = os.environ.get('MOLMOBOT_SIM_LAB_CAP', 'real')
PI05_DEBOUNCE_FULL = os.environ.get('MOLMOBOT_PI05_DEBOUNCE_FULL', '0') == '1'
SIM_LAB_MOLMO = os.environ.get('MOLMOBOT_SIM_LAB_MOLMO', 'pi05')
if PI05_SCOPE not in ('all', 'sim_lab') or SIM_LAB_CAP not in ('real', 'clip', 'none') or SIM_LAB_MOLMO not in ('pi05', 'molmobot'):
    raise ValueError(f'unknown switch value: MOLMOBOT_PI05_SCOPE={PI05_SCOPE!r} MOLMOBOT_SIM_LAB_CAP={SIM_LAB_CAP!r} '
                     f'MOLMOBOT_SIM_LAB_MOLMO={SIM_LAB_MOLMO!r}')
# serving-v37g: MOLMOBOT_PI05_CLOSE_REAL=1 closes a real-arm session's pi0.5 connection when the session ends, as every
# other session's (serving-v37e kept it open, as v36e did). The unpublished lab tasks may start away from SIM_LAB_START
# (the organisers' reply of 13 Dec); such a session reads as a real arm, and each one left a connection (about 4 open
# files) behind on a container that can serve for days. Off by default (v37e's lifecycle). No answer changes.
PI05_CLOSE_REAL = os.environ.get('MOLMOBOT_PI05_CLOSE_REAL', '0') == '1'
PI05_IMAGE_SIZE = 224  # pi0.5's rig bounds the frames to 224 x 224 and the server codec pads them to that square.
# The robot check's start pose (five episodes, 11-02 to 11-06, within 0.1 rad of each other).
REAL_HOME = np.array([0.0, -0.33, 0.0, -1.6, 0.0, 1.55, 0.0])
REAL_HOME_TOLERANCE = 0.25
# Simulated lab tasks (MolmoSpaces and RoboLab lab_v5) all start at one fixed pose; recorded real-arm starts are >= 0.044 rad away.
SIM_LAB_START = np.array([-0.029, -0.267, -0.052, -1.645, -0.054, 1.579, 0.089], dtype=np.float32).astype(np.float64)
SIM_LAB_TOLERANCE = float(os.environ.get('MOLMOBOT_SIM_LAB_TOLERANCE', '0.0005'))
REQUEST_THREADS = 32
BATCH_LOG_INTERVAL = 200
# serving-v33: the time of every call, from this server's clock. The platform charges each episode the time its calls
# take and its logs are the only view of that time there (Stage 1's logs held none): a summary every
# CALL_LOG_INTERVAL calls per route (MolmoBot model calls, holds answered without the model, pi0.5 calls), one line for
# each call slower than SLOW_CALL_SEC, and the batch thread's generation times and request waits in its progress line.
CALL_LOG_INTERVAL = int(os.environ.get('MOLMOBOT_CALL_LOG_INTERVAL', '200'))
SLOW_CALL_SEC = float(os.environ.get('MOLMOBOT_SLOW_CALL_SEC', '2'))


def percentiles(values: list[float]) -> str:
    """'p50 A p95 B max C ms' of the milliseconds in `values`, or 'none'."""
    if not values:
        return 'none'
    values = sorted(values)
    return 'p50 %.0f p95 %.0f max %.0f ms' % (values[len(values) // 2], values[int(0.95 * (len(values) - 1))], values[-1])


class CallStats:
    """The call times of one route since its last summary, by kind, logged every CALL_LOG_INTERVAL calls."""

    def __init__(self, name: str):
        self._name = name
        self._lock = threading.Lock()
        self._ms: dict[str, list[float]] = {}
        self._totals: collections.Counter = collections.Counter()
        self._since = 0

    def add(self, kind: str, seconds: float) -> None:
        with self._lock:
            self._ms.setdefault(kind, []).append(seconds * 1000)
            self._totals[kind] += 1
            self._since += 1
            if self._since < CALL_LOG_INTERVAL:
                return
            parts = ['%s %d: %s' % (kind, len(values), percentiles(values)) for kind, values in sorted(self._ms.items())]
            total = sum(self._totals.values())
            self._ms.clear()
            self._since = 0
        logger.info('%s calls, last %d (%d so far): %s', self._name, CALL_LOG_INTERVAL, total, '; '.join(parts))


MODEL_CALLS = CallStats('MolmoBot')
PI05_CALLS = CallStats('pi0.5')
MODEL_INPUTS = (
    'input_ids',
    'attention_mask',
    'position_ids',
    'response_mask',
    'images',
    'image_masks',
    'token_pooling',
    'low_res_token_pooling',
    'states',
)

# Model-side field names.
STATE = 'state'
JOINT_POSITION = 'joint_position'

NUM_JOINTS = 7
FPS = 15.0  # MolmoBot's policy_dt_ms = 66.
EXECUTE_HORIZON = 8
# Inference time is charged to the episode, so the client asks for the next chunk this many steps before the current
# one ends and the robot keeps moving meanwhile. That chunk starts this many steps after its observation, so the
# session skips its first LEAD_STEPS actions. 0 waits for each chunk to end.
LEAD_STEPS = int(os.environ.get('MOLMOBOT_LEAD_STEPS', '8'))
# Tasks that keep the robot moving that way; on the platform (v5, 0.39) they gained (open 1 -> 13 of 30, close 12 -> 23)
# while pick-and-place, which needs a fresh view of the object, lost (51 -> 26 of 112). Other tasks alternate a chunk
# planned from a still robot with a hold, which the session answers without the model, as if the client waited.
# Actions a chunk planned from a still robot executes before its hold. The hold (EXECUTE_HORIZON steps) covers the
# next call and keeps the two frames EXECUTE_HORIZON steps apart, so a longer move only cuts how often the robot stops.
MOVE_STEPS = int(os.environ.get('MOLMOBOT_MOVE_STEPS', '16'))
# Steps of a hold on a pick-only task that does not follow a close. The client keeps the last target until a late answer
# arrives, so a shorter hold only stops the robot for the call itself: on the platform the stops took 0.46 s (median),
# about the whole hold. Locally 1 step sped up the picks both runs solved by 1.2 s (39 of 56 faster) but not
# pick-and-place (28 of 55, which lost 62 -> 58 of 72). A hold after a close keeps EXECUTE_HORIZON steps, for the fingers
# to shut before the arm moves on.
PICK_HOLD_STEPS = int(os.environ.get('MOLMOBOT_PICK_HOLD_STEPS', str(EXECUTE_HORIZON)))
# A hold-mode chunk that closes an open gripper ends at the close, so the arm stays put while the fingers shut and the
# next chunk is planned from the settled grasp instead of lifting what the fingers have not yet caught.
STOP_ON_CLOSE = os.environ.get('MOLMOBOT_STOP_ON_CLOSE', '0') == '1'
# The call after a close reads the fingers one step in, when a close on nothing (0.70 median) looks like a grasp (0.58):
# local picks shut on nothing 586 times against 222 grasps, and the policy went on to lift empty fingers. With this a
# close is followed by two holds, the first answered without the model, so the call comes EXECUTE_HORIZON steps after
# the close, when the fingers have settled (1.00 on nothing, 0.65 on an object) and its two frames are as far apart as
# the checkpoint's.
SETTLE_AFTER_CLOSE = os.environ.get('MOLMOBOT_SETTLE_AFTER_CLOSE', '0') == '1'
# A hold-mode chunk runs every ACTION_STRIDE-th of its MOVE_STEPS planned actions, so the arm covers the plan this many
# times faster. Pick episodes end at 20 to 30 s, and our successes took twice as long as the leader's.
ACTION_STRIDE = int(os.environ.get('MOLMOBOT_ACTION_STRIDE', '1'))
# A hold-mode close that STOP_ON_CLOSE ends a chunk at first moves the open gripper GRASP_DEPTH metres further along
# its approach axis, over GRASP_DEPTH_STEPS steps, and closes there. In RoboLab most grasps are fingertip grasps of an
# edge or a rim that slip out on the lift (125 of 189 grasps on six pick tasks slipped); deeper fingers hold more.
GRASP_DEPTH = float(os.environ.get('MOLMOBOT_GRASP_DEPTH', '0'))
GRASP_DEPTH_STEPS = int(os.environ.get('MOLMOBOT_GRASP_DEPTH_STEPS', '4'))
# On a pick-only task (a pick verb and no place or put), a hold-mode chunk that starts with the fingers closed on an
# object (grip state strictly between GRASP_LATCH_GRIP) keeps them closed whatever the model plans. Deeper grasps cut
# RoboLab slips (62 -> 41 to 53 per 18 episodes) but the policy reopened held objects more (26 -> 34 to 49).
# It doubled RoboLab pick successes (2 -> 4 of 18) but cost MolmoSpaces picks (158 -> 145 of 232): 'robolab' latches
# only episodes that start at ROBOLAB_HOME, '1' latches every pick-only episode.
GRASP_LATCH = os.environ.get('MOLMOBOT_GRASP_LATCH', '0')
GRASP_LATCH_GRIP = (0.12, 0.85)
PICK_VERBS = ('pick', 'grab', 'lift', 'grasp')
# Verbs that send a picked object somewhere when they start a later clause ("pick up the cup and drop it in the bin"):
# such a task is not pick-only. A verb counts only at the start of a clause, so an object called a "tea set" is still a
# pick. Every MolmoSpaces task seen so far uses "place" (or RoboLab's "put"), which the rule caught before serving-v32.
PLACE_VERBS = frozenset(
    ('place', 'put', 'drop', 'set', 'move', 'bring', 'carry', 'insert', 'stack', 'transfer', 'hang', 'throw', 'toss',
     'pour', 'leave', 'store', 'return', 'give', 'hand')
)
# Words before the verb that do not change the task ("please open the drawer", "can you close the fridge").
LEAD_WORDS = frozenset(('please', 'now', 'then', 'robot', 'can', 'could', 'would', 'will', 'you', 'kindly'))
# Verbs that open or close something when "open", "closed" or "shut" follows ("pull open the door", "push it shut").
OPEN_CLOSE_MOVES = frozenset(('pull', 'push', 'slide', 'swing'))
# The latch's counterpart for the other RoboLab tasks, which must let go to place: 'robolab' keeps the fingers closed on
# a held object until the flange has carried it CARRY_XY across or lifted it CARRY_RISE since the grasp. Of 80 RoboLab
# releases on the 73 tasks of at most 60 s, 44% let go within 5 cm across and 3 cm up, putting the object back down.
CARRY_GUARD = os.environ.get('MOLMOBOT_CARRY_GUARD', '0')
CARRY_XY = 0.05
CARRY_RISE = 0.03
# Every RoboLab episode starts at exactly this pose (196 of 196 locally), while MolmoSpaces randomises its start: none of
# 3361 local episodes came within 0.16 rad of it.
ROBOLAB_HOME = np.array([0.0, -np.pi / 5, 0.0, -4 * np.pi / 5, 0.0, 3 * np.pi / 5, 0.0])
ROBOLAB_HOME_TOLERANCE = 0.02
# What sends an episode down the ``robolab`` route (serving-v31). The organisers said on 11-09 that the hidden tasks may
# start from another pose, so the pose alone is not enough. Two cues that do not depend on each other, either one
# routes: the start pose within ROBOLAB_ROUTE_TOLERANCE of ROBOLAB_HOME (the nearest of 5630 local MolmoSpaces starts
# is 0.168 rad away, so 0.10 leaves room on both sides), and the first gripper reading: RoboLab's gripper reads exactly
# 0 at the start (784 of 784 local episodes), MolmoSpaces' reads 0.0036 (5630 of 5630), whatever the scene or the pose.
# MOLMOBOT_ROBOLAB_GRIP_CUE=0 turns the second cue off. A real gripper that reads exactly 0 at the start would take
# this route as well.
ROBOLAB_ROUTE_TOLERANCE = float(os.environ.get('MOLMOBOT_ROBOLAB_ROUTE_TOLERANCE', '0.10'))
ROBOLAB_GRIP_CUE = os.environ.get('MOLMOBOT_ROBOLAB_GRIP_CUE', '1') == '1'
ROBOLAB_GRIP_BELOW = 0.0018  # Half of MolmoSpaces' resting reading.
# serving-v35i: which environment an episode runs in is read from the gripper first, not from the start pose. The first
# gripper reading belongs to the simulator or the robot, not to the task: MolmoSpaces reads 0.0035920890513807535 (528
# of 528 local episodes to the last digit, 2647 local and 710 platform sessions to four digits), RoboLab exactly 0 (695
# local, 47 platform), the organisers' real Robotiq 3/255 = 0.0118 (35 of 35 check episodes, never lower in an episode's
# first 400 readings). The organisers pick the finalists on new tasks whose start poses may differ from the board's.
# With the pose rules alone a MolmoSpaces episode that starts within ROBOLAB_ROUTE_TOLERANCE of ROBOLAB_HOME (the
# nearest today is 0.168 rad away) or within REAL_HOME_TOLERANCE of REAL_HOME would go to pi0.5, which scores 0.2
# there, and a real arm that starts elsewhere would go to MolmoBot without the step cap and the limit clip.
# With MOLMOBOT_GRIP_ROUTE=1: MolmoSpaces' reading keeps the episode on MolmoBot and off the real-session safety
# whatever its pose; RoboLab's reading sends it down the ``robolab`` route (as the grip cue already did); a reading in
# REAL_GRIP_RANGE (2 to 12 counts of the Robotiq's 255: an open real gripper) makes it a real session, with the
# ``real`` route, the cap and the clip, whatever its pose. Any other reading (1/255 = 0.0039 is outside MolmoSpaces'
# band) falls back to the pose rules above, so nothing changes for it. Every recorded session keeps its route.
GRIP_ROUTE = os.environ.get('MOLMOBOT_GRIP_ROUTE', '0') == '1'
MOLMOSPACES_GRIP = 0.0035920890513807535
MOLMOSPACES_GRIP_TOLERANCE = 0.0002
REAL_GRIP_RANGE = (0.0058, 0.05)


def environment_of(first_grip: float) -> str | None:
    """The environment a first gripper reading belongs to ('robolab', 'molmospaces' or 'real'); None when it is none of
    the three recorded readings, or when MOLMOBOT_GRIP_ROUTE is off."""
    if not GRIP_ROUTE or not np.isfinite(first_grip):
        return None
    if abs(first_grip) < ROBOLAB_GRIP_BELOW:
        return 'robolab'
    if abs(first_grip - MOLMOSPACES_GRIP) < MOLMOSPACES_GRIP_TOLERANCE:
        return 'molmospaces'
    if REAL_GRIP_RANGE[0] < first_grip < REAL_GRIP_RANGE[1]:
        return 'real'
    return None
# Two frames of a robot that has not moved make the model plan to stay put, which keeps the frames identical: the arm
# freezes for the rest of the episode. When no joint moved more than this (rad) since the previous call, the call sends
# only the current frames, as the first call does, and the model plans a real move.
STILL_JOINT_DELTA = float(os.environ.get('MOLMOBOT_STILL_JOINT_DELTA', '0'))
CONTINUOUS_VERBS = tuple(os.environ.get('MOLMOBOT_CONTINUOUS_VERBS', 'open,close,shut').split(','))
# Seconds the batch thread sleeps after each batch, to mimic a slower GPU in local tests; 0 on the platform.
BATCH_DELAY = float(os.environ.get('MOLMOBOT_BATCH_DELAY', '0'))
# One answer later than 15 s fails the whole submission. A hold-mode or continuous call whose chunk is not generating
# LATENCY_GUARD_SEC after it arrived withdraws its request and answers a hold of the current pose instead; a chunk the
# batch thread has started is awaited up to ANSWER_LIMIT_SEC after the call arrived (a capture for a new batch shape, or
# a batch split after running out of memory, takes seconds), and past that the call answers the hold too and the chunk
# is dropped when it comes. 0 waits for every chunk.
LATENCY_GUARD_SEC = float(os.environ.get('MOLMOBOT_LATENCY_GUARD_SEC', '8'))
ANSWER_LIMIT_SEC = float(os.environ.get('MOLMOBOT_ANSWER_LIMIT_SEC', '12'))
# Steps of MolmoBot's flow-matching loop; 0 keeps the checkpoints' own (10). On the A5000 a call takes 346 ms with 10
# steps, 285 with 5 and 261 with 3 (12 ms a step; the rest is the VLM pass), and in hold mode the arm stands still for
# the call. Local A/B of 11-19 on 80 MolmoSpaces episodes, 10 vs 5 steps: 60 vs 62 successes (8 gained, 6 lost), the
# episodes both solved 0.5 s shorter, all episodes together 8% shorter. pi0.5 (its own subprocess) is not affected.
FLOW_STEPS = int(os.environ.get('MOLMOBOT_FLOW_STEPS', '0'))
# MolmoBot's token embedding (olmo/nn/llm.py, Embedding) joins its two tables on every forward,
# F.embedding(x, torch.cat([embedding, new_embedding])): a 744 MiB block and 3 ms a call. With 1 the tables are joined
# once after loading, the two parameters become views of the joined table (no second copy: the models stay at 10.90 GiB)
# and the module looks the tokens up in it; the vectors it returns are bitwise the same. v35g's gate of 11-20 failed
# twice in the smoke run at that block: right after a flow-graph capture it had to come from the GPU again, and
# our development GPU, which also holds the simulators, had 688 MiB left (the process was inside its own cap).
TOKEN_TABLE = os.environ.get('MOLMOBOT_TOKEN_TABLE', '0') == '1'
# The flow loop starts from Gaussian noise times this; below 1 the chunks keep nearer the most likely plan.
NOISE_SCALE = float(os.environ.get('MOLMOBOT_NOISE_SCALE', '1'))
MAX_JOINT_DELTA = 0.2
# The joint targets the robot gets change at most this fast (rad/s, any joint), measured from the last target it got:
# MAX_JOINT_DELTA bounds a chunk only from its own start, so a new chunk could jump away from the previous command (up
# to 59 rad/s at the switch in open and close tasks, 3-6 rad/s after a hold), and with ACTION_STRIDE 2 the commands run
# twice as fast as v9's did on the real arm (no safety stop there). On an impedance-controlled arm a jump in the target
# is a jump in torque. A step that is too large is split into intermediate targets, so the path and the pose where the
# gripper closes stay; at most a move's worth of targets. 0 leaves the commands as planned. Only for tasks that hold
# between moves (not CONTINUOUS_VERBS): those run ACTION_STRIDE; open and close run every planned step, as v9 did, and at
# 1.5 rad/s timed out (sim A/B of 80 episodes: open 5 -> 2 of 8, successes 9 -> 20 s; pick and place 54 -> 58 of 65).
# Nor for next-to tasks (is_next_to), which have 30 s for a pick and a carry: the platform scored v26 0 of 16 there, all
# timeouts, against 3-6 of 16 for the same model without the limit.
MAX_JOINT_SPEED = float(os.environ.get('MOLMOBOT_MAX_JOINT_SPEED', '0'))
# MOLMOBOT_SPEED_PHASE=approach: the limit by phase instead of by task. Every task that holds between moves, next-to
# included, moves at most MAX_JOINT_SPEED while its gripper is open (the approach and the grasp, where a steady arm
# matters on the real robot) and as planned once it has closed (the carry, which the limit made time out in next-to
# tasks); after a release the limit is back. '' (the default) keeps the per-task rule above. A/B: chain_phase.sh.
SPEED_PHASE = os.environ.get('MOLMOBOT_SPEED_PHASE', '')
# Real-time chunking (positronic 0.4.3's `rtc_schedule`): the client asks for the next chunk RTC_CALL_AFTER_SEC after
# the current one started, sending the commands still planned and the latency of the last call, and switches to the
# answer at the action due when it arrives; the answer's action 0 is due at its observation. The flow loop inpaints
# those commands into the new plan: fully over the steps that run before the answer arrives (the estimated latency),
# then fading out over RTC_BLEND_STEPS, so the switch does not jump. Every task then runs continuously, with no holds,
# no LEAD_STEPS skip and no ACTION_STRIDE. The robot runs the plan RTC_STRIDE (may be fractional) times faster: it
# executes the plan resampled every RTC_STRIDE steps, and the planned commands it sends back are resampled onto the
# plan's steps to be inpainted. The call spacing defaults to EXECUTE_HORIZON plan steps, the checkpoint's frame gap.
RTC = os.environ.get('MOLMOBOT_RTC', '0') == '1'
RTC_STRIDE = float(os.environ.get('MOLMOBOT_RTC_STRIDE', '1'))
RTC_CALL_AFTER_SEC = float(os.environ.get('MOLMOBOT_RTC_CALL_AFTER_SEC', str(EXECUTE_HORIZON / FPS / RTC_STRIDE)))
RTC_BLEND_STEPS = int(os.environ.get('MOLMOBOT_RTC_BLEND_STEPS', '4'))
# The estimate is the longest of the last 5 calls, capped here, as GR00T's `droid_rtc` does.
RTC_MAX_DELAY_SEC = 1.0
ACTION_PREFIX = 'action_prefix'
PREFIX_ACTIONS = 'actions'
OBSERVATION_OFFSET_SEC = 'observation_offset_sec'
ESTIMATED_LATENCY_SEC = 'estimated_latency_sec'
# Closed first-finger joint position, the MolmoSpaces unit of the gripper state; positronic's grip is closure in [0, 1].
GRIPPER_QPOS_CLOSED = 0.824033
ROBOTIQ_CLOSED = 255.0

# The wire form of positronic's `DROID_IMPEDANCE`, as the GR00T DROID image sends it.
DROID_IMPEDANCE = {
    'type': 'impedance',
    'kq': [40.0, 30.0, 50.0, 25.0, 35.0, 25.0, 10.0],
    'kqd': [4.0, 6.0, 5.0, 5.0, 3.0, 2.0, 1.0],
    'kx': [400.0, 400.0, 400.0, 15.0, 15.0, 15.0],
    'kxd': [37.0, 37.0, 37.0, 2.0, 2.0, 2.0],
    'frame': [0.0, 0.0, -0.155, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
}


def client_stack(
    *, cameras: tuple[str, ...], image_width: int, image_height: int, compress_images: bool, jpeg_quality: int
) -> dict:
    if RTC:
        schedule = component(
            'rtc_schedule',
            fps=FPS,
            call_after_sec=RTC_CALL_AFTER_SEC,
            latency_estimate={'statistic': 'max', 'last': 5, 'max_sec': RTC_MAX_DELAY_SEC},
        )
        action_args = {'commands_path': [ACTION_PREFIX, PREFIX_ACTIONS]}
        timing = [component('select_observation_fields', mapping={ESTIMATED_LATENCY_SEC: ESTIMATED_LATENCY_SEC})]
    else:
        schedule = component(
            'chunked_schedule',
            fps=FPS,
            horizon_sec=max(EXECUTE_HORIZON, MOVE_STEPS) / FPS,
            inference_lead=LEAD_STEPS / FPS,
        )
        action_args, timing = {}, []
    parts = [
        schedule,
        parallel(
            component('state_observation', state={STATE: {JOINTS: NUM_JOINTS, GRIP: 1}}, task_field=TASK),
            sequence(
                component('select_observation_fields', mapping={camera: camera for camera in cameras}),
                component(
                    'transform_images',
                    width=image_width,
                    height=image_height,
                    mode='bound',
                    paths=[[camera] for camera in cameras],
                ),
            ),
            sequence(
                component('set_control_mode', mode=DROID_IMPEDANCE),
                component(
                    'joint_position_action', joints_key=JOINT_POSITION, grip_key=GRIP, num_joints=NUM_JOINTS, **action_args
                ),
            ),
            *timing,
        ),
        component('split_action_chunk'),
    ]
    if compress_images:
        parts.append(component('encode_images', quality=jpeg_quality))
    return sequence(*parts)


# The Franka arm's modified Denavit-Hartenberg parameters (a, d, alpha), then the flange. RoboLab's ee pose sits
# 0.155 m along the flange's z axis, the gripper's approach axis, with the flange's orientation.
FRANKA_DH = (
    (0.0, 0.333, 0.0), (0.0, 0.0, -np.pi / 2), (0.0, 0.316, np.pi / 2), (0.0825, 0.0, np.pi / 2),
    (-0.0825, 0.384, -np.pi / 2), (0.0, 0.0, np.pi / 2), (0.088, 0.0, np.pi / 2), (0.0, 0.107, 0.0),
)


def flange_pose(joints: np.ndarray) -> np.ndarray:
    pose = np.eye(4)
    for (a, d, alpha), theta in zip(FRANKA_DH, (*joints, 0.0), strict=True):
        ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
        pose = pose @ np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1]])
    return pose


def along_approach(joints: np.ndarray, distance: float) -> np.ndarray:
    """Joints that move the gripper `distance` metres along its approach axis, keeping its orientation."""
    start = flange_pose(joints)
    goal = start[:3, 3] + distance * start[:3, 2]
    joints = joints.astype(np.float64).copy()
    for _ in range(5):
        pose = flange_pose(joints)
        # Small-angle rotation error, in the base frame.
        rotation = start[:3, :3] @ pose[:3, :3].T
        skew = (rotation - rotation.T) / 2
        error = np.concatenate([goal - pose[:3, 3], [skew[2, 1], skew[0, 2], skew[1, 0]]])
        jacobian = np.empty((6, NUM_JOINTS))
        for j in range(NUM_JOINTS):
            moved = joints.copy()
            moved[j] += 1e-6
            other = flange_pose(moved)
            turn = other[:3, :3] @ pose[:3, :3].T
            jacobian[:, j] = np.concatenate([other[:3, 3] - pose[:3, 3], [turn[2, 1], turn[0, 2], turn[1, 0]]]) / 1e-6
        joints += jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-6 * np.eye(6), error)
    return joints


def resample(values: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Rows of `values`, one per step, linearly interpolated at the fractional `steps`."""
    low = np.floor(steps).astype(int)
    high = np.minimum(low + 1, len(values) - 1)
    fraction = (steps - low)[:, None]
    return (1 - fraction) * values[low] + fraction * values[high]


def stretch(
    start: np.ndarray, targets: np.ndarray, grip: np.ndarray, held: float, step: float, longest: int
) -> tuple[np.ndarray, np.ndarray]:
    """The path from `start` through `targets` in steps of at most `step` (rad, any joint): a target further than that
    from the one before it gets evenly spaced targets on the way, which keep the grip of the one before (`held` for the
    first), so a close still waits for its pose. A path longer than `longest` steps keeps its first `longest`: the rest,
    and a close that waits there, come from the next chunk, planned from where the arm got (v27 and before kept
    `longest` evenly spaced targets instead, which let the steps grow past `step`)."""
    points, grips, previous = [], [], np.asarray(start, dtype=np.float64)
    for target, g in zip(targets, grip, strict=True):
        # 1e-6 steps of slack: a float32 target a hair past a whole number of steps does not get one more.
        n = max(1, math.ceil(np.max(np.abs(target - previous)) / step - 1e-6))
        points += [previous + (target - previous) * k / n for k in range(1, n + 1)]
        grips += [held] * (n - 1) + [g]
        previous, held = target, g
    if len(points) > longest:
        points, grips = points[:longest], grips[:longest]
    return np.array(points), np.array(grips, dtype=np.float64)


def task_words(task: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]", ' ', task.lower()).split()


def first_word(task: str) -> str:
    """The task's verb: the first word after any LEAD_WORDS, with "pull open ..." read as "open" and "push ... shut"
    as "close"."""
    words = task_words(task)
    while words and words[0] in LEAD_WORDS:
        words.pop(0)
    if not words:
        return ''
    if words[0] in OPEN_CLOSE_MOVES and len(words) > 1:
        for word in (words[1], words[-1]):
            if word == 'open':
                return 'open'
            if word in ('closed', 'shut'):
                return 'close'
    return words[0]


def is_articulation(task: str) -> bool:
    return first_word(task) in ARTICULATION_VERBS or ('pick-only' in ARTICULATION_VERBS and is_pick_only(task))


def is_pick_only(task: str) -> bool:
    if first_word(task) not in PICK_VERBS or set(task_words(task)) & {'place', 'put'}:
        return False
    for clause in re.split(r'\b(?:and|then)\b|[,;]', task.lower())[1:]:
        words = [word for word in task_words(clause) if word not in LEAD_WORDS and word != 'it']
        if words and words[0] in PLACE_VERBS:
            return False
    return True


def is_next_to(task: str) -> bool:
    return re.search(r'\b(?:next to|beside|adjacent to|alongside)\b', ' '.join(task_words(task))) is not None


def join_token_tables(*models) -> int:
    """Joins each model's two token-embedding tables once (see TOKEN_TABLE) and makes its embedding module look tokens
    up in the joined table; models that share the two parameters (the pick checkpoint shares the main one's) share the
    table too. Returns the joined tables' bytes; a model whose embedding has no second table is left as it is."""
    import torch  # noqa: PLC0415

    joined: dict[tuple[int, int], tuple] = {}
    olds = []  # Kept until the end, so that the ids above stay those of the parameters they were taken from.
    for model in models:
        wte = model.transformer.wte
        params = wte._parameters
        if params.get('embedding') is None or params.get('new_embedding') is None:
            continue
        old, new = params['embedding'], params['new_embedding']
        key = (id(old), id(new))
        if key not in joined:
            olds += [old, new]
            table = torch.cat([old.detach(), new.detach()], dim=0)
            rows = old.shape[0]
            joined[key] = (
                table,
                torch.nn.Parameter(table[:rows], requires_grad=False),
                torch.nn.Parameter(table[rows:], requires_grad=False),
            )
        table, params['embedding'], params['new_embedding'] = joined[key]

        def forward(x, logits=False, table=table, wte=wte):
            if logits:  # The tied output weights, as the module's own forward computes them.
                return torch.nn.functional.linear(x, wte.embedding, None)
            return torch.nn.functional.embedding(x, table)

        wte.forward = forward
    return sum(table.numel() * table.element_size() for table, _, _ in joined.values())


def share_parameters(main, other) -> int:
    """Point each parameter of `other` that equals `main`'s of the same name (shape, dtype and values) at `main`'s, so
    `other`'s copy is freed. Returns the number of shared parameter elements."""
    import torch  # noqa: PLC0415

    params = dict(main.named_parameters())
    shared = 0
    with torch.no_grad():
        for prefix, module in other.named_modules():
            for leaf, param in list(module._parameters.items()):
                same = params.get(f'{prefix}.{leaf}' if prefix else leaf)
                if param is None or same is None or same is param:
                    continue
                if param.shape == same.shape and param.dtype == same.dtype and torch.equal(param, same):
                    module._parameters[leaf] = same
                    shared += param.numel()
    torch.cuda.empty_cache()
    return shared


class PickDelta:
    """A pick model whose language-model matrices are the main model's plus a quantized difference: each is rebuilt
    into one scratch buffer just before it is used (a forward pre-hook) and the main model's is put back after (a
    forward hook), so the model keeps the digits (1.1 GiB as 'q5') instead of the weights (7.3 GiB). GPU_LOCK keeps
    generations one at a time, so one buffer serves every matrix. The pick model's other tensors are its own (the
    action expert, the norms: pick_delta.pt 'own') or the main model's (the vision backbone, the token embedding)."""

    LEVELS = {'q5': (0.0, 0.4528, -0.4528, 1.510, -1.510), 'q3': (0.0, 1.0, -1.0)}  # make_pick_delta.py's digits

    def __init__(self, model, main_model, data: dict, device):
        import torch  # noqa: PLC0415

        levels = torch.tensor(self.LEVELS[data['format']])
        codes = torch.arange(256)
        digits = torch.stack([(codes // len(levels) ** j) % len(levels) for j in range(data['per_byte'])], dim=1)
        self._lut = levels[digits].to(device, torch.bfloat16)  # a byte -> its per_byte levels
        main_params = dict(main_model.named_parameters())
        own, deltas = data['own'], data['deltas']
        self.own_bytes = 0
        for prefix, module in model.named_modules():
            for leaf, param in list(module._parameters.items()):
                if param is None:
                    continue
                name = f'{prefix}.{leaf}' if prefix else leaf
                if name in own:
                    tensor = own[name].to(device, torch.bfloat16)
                    module._parameters[leaf] = torch.nn.Parameter(tensor, requires_grad=False)
                    self.own_bytes += tensor.numel() * tensor.element_size()
                elif name in main_params and main_params[name].shape == param.shape:
                    module._parameters[leaf] = main_params[name]  # shared, or the base of a delta matrix
                else:
                    raise ValueError(f'{name} is neither in the delta file nor in the main model')
        left = [name for name, param in model.named_parameters() if param.is_meta]
        if left:
            raise ValueError(f'{len(left)} pick parameters were not filled, {left[:3]}')
        self._entries = {}
        largest = 0
        for name, entry in deltas.items():
            module = model.get_submodule(name.rsplit('.', 1)[0])
            self._entries[module] = (module.weight, entry['packed'].to(device), entry['scale'].to(device))
            largest = max(largest, module.weight.numel())
            module.register_forward_pre_hook(self._rebuild)
            module.register_forward_hook(self._restore)
        self._scratch = torch.empty(largest, dtype=torch.bfloat16, device=device)
        self.digit_bytes = sum(packed.numel() + scale.numel() * 2 for _, packed, scale in self._entries.values())
        # Low-rank differences (the action expert's, whose flow loop runs ten times a call inside a CUDA graph):
        # the main model's weight stays in place and the output gains x V^T U^T.
        self._lowrank = {}
        for name, entry in data.get('lowrank', {}).items():
            module = model.get_submodule(name.rsplit('.', 1)[0])
            self._lowrank[module] = (entry['u'].to(device), entry['v'].to(device))
            module.register_forward_hook(self._add_lowrank)
        self.lowrank_bytes = sum((u.numel() + v.numel()) * 2 for u, v in self._lowrank.values())

    def _rebuild(self, module, args) -> None:
        import torch  # noqa: PLC0415

        base, packed, scale = self._entries[module]
        rows, cols = base.shape
        out = self._scratch[: base.numel()].view(rows, cols)
        step = max(1, DELTA_CHUNK // cols)
        for row in range(0, rows, step):
            end = min(rows, row + step)
            levels = torch.nn.functional.embedding(packed[row:end].int(), self._lut).view(end - row, -1)[:, :cols]
            torch.addcmul(base[row:end], levels, scale[row:end, None], out=out[row:end])
        module._parameters['weight'] = out

    def _restore(self, module, args, output) -> None:
        module._parameters['weight'] = self._entries[module][0]

    def _add_lowrank(self, module, args, output):
        import torch  # noqa: PLC0415

        u, v = self._lowrank[module]
        return output + torch.nn.functional.linear(torch.nn.functional.linear(args[0], v), u)


def delta_pick_agent(main_agent, path: str):
    """A SynthManipMolmoInferenceWrapper for the pick checkpoint in `path` (make_pick_delta.py's output), built on
    `main_agent`'s model instead of loading a whole checkpoint."""
    import torch  # noqa: PLC0415
    from olmo.models.model_config import BaseModelConfig  # noqa: PLC0415
    from olmo.models.molmobot.inference_wrapper import SynthManipMolmoInferenceWrapper  # noqa: PLC0415

    class DeltaPickWrapper(SynthManipMolmoInferenceWrapper):
        def _load_checkpoint(self) -> None:  # The config half of the wrapper's own, then PickDelta for the weights.
            self.model_config = BaseModelConfig.load(os.path.join(self.checkpoint_path, 'config.yaml'), key='model')
            self.max_seq_len = self.model_config.llm.max_sequence_length
            self.action_horizon = getattr(self.model_config, 'action_horizon', 16)
            self.action_dim = getattr(self.model_config, 'action_dim', 7)
            self.n_obs_steps = getattr(self.model_config, 'n_obs_steps', 1)
            if self.num_flow_steps is None:
                self.num_flow_steps = getattr(self.model_config, 'flow_matching_num_steps', 10)
            if self.states_mode is not None:
                self.model_config.states_mode = self.states_mode
            with torch.device('meta'):
                self.model = self.model_config.build_model()
            self.model.to(torch.bfloat16)
            data = torch.load(os.path.join(self.checkpoint_path, 'pick_delta.pt'), map_location='cpu', weights_only=True)
            self.delta = PickDelta(self.model, main_agent.model, data, self.device)
            self.model.eval()

    return DeltaPickWrapper(checkpoint_path=path, num_flow_steps=FLOW_STEPS or None)


def side_feature(image: np.ndarray) -> np.ndarray:
    """Sobel gradient magnitude of the grey frame, mean-pooled and standardised."""
    small = np.asarray(Image.fromarray(image).convert('L').resize(SIDE_GREY_SIZE, Image.BOX), dtype=np.float32) / 255
    p = np.pad(small, 1, mode='reflect')
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])
    width, height = SIDE_GREY_SIZE
    pooled = np.hypot(gx, gy).reshape(height // SIDE_POOL, SIDE_POOL, width // SIDE_POOL, SIDE_POOL).mean(axis=(1, 3))
    return ((pooled - pooled.mean()) / (pooled.std() + 1e-6)).reshape(-1)


class FlowGraphs:
    """`generate_actions`' flow-matching loop, captured as CUDA graphs and replayed.

    A graph fixes the shapes and addresses of its tensors, so each action expert and padded shape of the VLM features
    (the prompt sets their length) gets its own capture. The features, one tensor per expert block, are most of the
    inputs' memory (36 x 16 x 896 x 2560 bf16 is 2.6 GiB), so every capture reads them from views of the same buffers,
    which grow to the largest batch seen and drop the captures when they do. Sharing these buffers and one memory pool
    is safe because only the batch thread replays the graphs, one at a time, and each answer is copied out at once.
    """

    def __init__(self, model, steps: int, capacity: int):
        import torch  # noqa: PLC0415

        self._model = model
        self._steps = steps
        self._capacity = capacity
        self._graphs: OrderedDict[tuple, tuple] = OrderedDict()
        self._pool = torch.cuda.graph_pool_handle()
        self._features: list = []
        self._eager = False

    def _reset(self) -> None:
        import torch  # noqa: PLC0415

        # A pool whose graphs are all gone cannot take new captures, so the next ones get a fresh pool.
        self._graphs.clear()
        self._features = []
        self._pool = torch.cuda.graph_pool_handle()
        torch.cuda.empty_cache()

    def _feature_views(self, layers: list, batch: int, tokens: int) -> list:
        import torch  # noqa: PLC0415

        size = batch * tokens * layers[0].shape[-1]
        if not self._features or self._features[0].numel() < size:
            self._reset()
            size = batch * max(tokens, 16 * FLOW_GRAPH_TOKENS) * layers[0].shape[-1]
            logger.info('Allocating flow features for %d x %d tokens', batch, size // batch // layers[0].shape[-1])
            # Zeros, not empty: padded tokens get zero attention weight, which a NaN in their values would still spoil.
            self._features = [torch.zeros(size, dtype=x.dtype, device=x.device) for x in layers]
        return [buffer[: batch * tokens * x.shape[-1]].view(batch, tokens, x.shape[-1]) for buffer, x in zip(self._features, layers)]

    def _flow(self, expert, layers, mask, states, noise, prefix, weights):
        import torch  # noqa: PLC0415

        trajectory = noise
        for i in range(self._steps):
            # Inpainting: before each step, the planned commands' share (`weights`, 0 without RTC) of every action moves
            # to where the training path puts those commands at this time, (1 - t) noise + t action.
            trajectory = trajectory + weights * ((1 - i / self._steps) * noise + (i / self._steps) * prefix - trajectory)
            t = torch.full((noise.shape[0],), i / self._steps, device=noise.device)
            velocity = expert(
                trajectory, t, layers, encoder_attention_mask=mask, state_embeddings=states,
                states_mode=self._model.config.states_mode,
            )
            trajectory = trajectory + (1.0 / self._steps) * velocity
        # The last step moves the inpainted actions too, so the plan blends into the planned commands once more at t = 1.
        return trajectory + weights * (prefix - trajectory)

    def _capture(self, expert, features: list, inputs: list):
        import torch  # noqa: PLC0415

        static = [None if x is None else x.clone() for x in inputs]
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            self._flow(expert, features, *static)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        # Thread-local: the request threads keep running while the batch thread captures, and in the default global
        # mode a capture-unsafe CUDA call of theirs (such as the allocator's event queries) aborts it. A platform run
        # lost a capture mid-episode this way; `__call__` falls back to the eager loop if one still fails.
        with torch.cuda.graph(graph, pool=self._pool, capture_error_mode='thread_local'):
            output = self._flow(expert, features, *static)
        return graph, static, output

    def __call__(self, expert, layers, mask, states, noise, prefix, weights):
        import torch  # noqa: PLC0415
        import torch.nn.functional as F  # noqa: PLC0415

        if mask is None or self._eager:
            return self._flow(expert, layers, mask, states, noise, prefix, weights)
        # Pad the batch to a power of two and the features to a multiple of FLOW_GRAPH_TOKENS, so that requests share
        # captures; the expert's cross-attention gives masked tokens exactly zero weight.
        size, length = layers[0].shape[:2]
        batch = 1 << (size - 1).bit_length()
        tokens = -(-length // FLOW_GRAPH_TOKENS) * FLOW_GRAPH_TOKENS
        mask = F.pad(mask, (0, tokens - length, 0, batch - size), value=False)
        states = F.pad(states, (0, 0) * (states.dim() - 1) + (0, batch - size))
        noise = F.pad(noise, (0, 0, 0, 0, 0, batch - size))
        prefix = F.pad(prefix, (0, 0, 0, 0, 0, batch - size))
        weights = F.pad(weights, (0, 0, 0, 0, 0, batch - size))
        inputs = [mask, states, noise, prefix, weights]
        key = (id(expert), batch, tokens, *(None if x is None else (tuple(x.shape), x.dtype) for x in inputs))
        try:
            features = self._feature_views(layers, batch, tokens)
            if key in self._graphs:
                self._graphs.move_to_end(key)
            else:
                logger.info('Capturing the flow loop for context %s', (batch, tokens))
                for view, x in zip(features, layers, strict=True):
                    view[:size, :length].copy_(x)
                self._graphs[key] = self._capture(expert, features, inputs)
                if len(self._graphs) > self._capacity:
                    self._graphs.popitem(last=False)
        except torch.OutOfMemoryError:
            logger.warning('Out of memory for the flow graphs; running the flow loop eagerly')
            self._reset()
            return self._flow(expert, layers, mask[:size, :length], *(x[:size] for x in inputs[1:]))
        except RuntimeError:
            # A failed capture would otherwise fail every later request, so the rest of the run goes without graphs.
            # No `_reset`: the allocator still counts the aborted capture, and `empty_cache` then asserts.
            logger.exception('Capturing the flow loop failed; running it eagerly from now on')
            self._eager = True
            self._graphs.clear()
            self._features = []
            return self._flow(expert, layers, mask[:size, :length], *(x[:size] for x in inputs[1:]))
        graph, static, output = self._graphs[key]
        for view, x in zip(features, layers, strict=True):
            view[:size, :length].copy_(x)
        for buffer, x in zip(static, inputs, strict=True):
            if buffer is not None:
                buffer.copy_(x)
        graph.replay()
        return output[:size].clone()


class LoraAdapters:
    """`lora_finetune.py`'s low-rank adapters on the LLM block linears, added to their outputs while enabled."""

    def __init__(self, model, state: dict):
        import torch  # noqa: PLC0415

        self.enabled = False
        scale = float(state['lora_scale'])
        device = next(model.parameters()).device
        count = 0
        for i, block in enumerate(model.transformer.blocks):
            for name in LORA_TARGETS:
                key = f'transformer.blocks.{i}.{name}.lora_a.weight'
                if key not in state:
                    continue
                a = state[key].to(device, torch.bfloat16)
                b = (scale * state[key.replace('lora_a', 'lora_b')].float()).to(device, torch.bfloat16)
                getattr(block, name).register_forward_hook(self._hook(a, b))
                count += 1
        logger.info('LoRA adapters on %d LLM linears (scale %.2f)', count, scale)

    def _hook(self, a, b):
        def hook(module, inputs, output):
            if not self.enabled:
                return output
            return output + ((inputs[0].to(a.dtype) @ a.T) @ b.T).to(output.dtype)

        return hook


class FairLock:
    """A lock handed to its waiters in the order they asked. A threading.Lock goes to whichever thread asks first once
    it is free, which is usually the thread that just released it: under load the main checkpoint's batch thread, going
    from one group to the next, took GPU_LOCK back while the pick checkpoint's waited up to 2 s (loadgen v25 at 6
    sessions; its groups generate in 0.6 s)."""

    def __init__(self):
        self._state = threading.Lock()
        self._waiters: collections.deque[threading.Lock] = collections.deque()
        self._held = False

    def acquire(self) -> bool:
        with self._state:
            if not self._held:
                self._held = True
                return True
            waiter = threading.Lock()
            waiter.acquire()
            self._waiters.append(waiter)
        waiter.acquire()  # Released by `release`, which hands the lock over held.
        return True

    def release(self) -> None:
        with self._state:
            if self._waiters:
                self._waiters.popleft().release()
            else:
                self._held = False

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()


# Held while a batch generates. With a pick checkpoint there are two batch threads, and a CUDA graph capture on one
# fails if the other launches work meanwhile; each takes it in turn.
GPU_LOCK = FairLock()


def safe_targets(targets: np.ndarray, start: np.ndarray, cap: float = MAX_COMMAND_STEP,
                 margin: float = JOINT_LIMIT_MARGIN) -> tuple[np.ndarray, int, int, float]:
    """`targets` (steps x NUM_JOINTS) kept `margin` (>= 0) inside the Franka joint limits and, with `cap` > 0, at
    most `cap` from `start` and then from each other, step by step; with the number of targets the limits changed, the
    number of steps cut, and the largest step planned."""
    out = np.array(targets, dtype=np.float64)
    limited = 0
    # serving-v35j: a target that is not finite holds the previous pose, joint by joint, and counts as a cut step. np.clip
    # and the size test below both let NaN through, and a NaN reference then switched the cap off for the rest of the
    # session (CPU repro of 11-21: the next chunk moved 0.60 rad in one step against the 0.15 rad cap).
    held = np.asarray(start, dtype=np.float64).reshape(-1)[:out.shape[1]].copy()
    nonfinite = 0
    for i in range(len(out)):
        bad = ~np.isfinite(out[i])
        if bad.any():
            out[i][bad] = held[bad]
            nonfinite += 1
        held = out[i]
    if margin >= 0:
        clipped = np.clip(out, FRANKA_Q_MIN + margin, FRANKA_Q_MAX - margin)
        limited = int((np.abs(clipped - out) > 1e-9).any(axis=1).sum())
        out = clipped
    capped, largest = 0, 0.0
    if cap > 0:
        previous = np.asarray(start, dtype=np.float64)
        for i in range(len(out)):
            step = out[i] - previous
            size = float(np.abs(step).max())
            largest = max(largest, size)
            if size > cap:
                out[i] = previous + step * (cap / size)
                capped += 1
            previous = out[i]
    return out, limited, capped + nonfinite, largest


def follow_grip(planned, safe, grip, was_closed: bool, margin: float, tol: float) -> np.ndarray:
    """The grip of a chunk whose steps were cut (serving-v36c): the planned value at each step where `safe`, the
    targets the arm gets, is within `tol` of the limit-clipped `planned` ones, and the last value elsewhere
    (`was_closed` before the first such step). A planned target or grip that is not finite is never followed."""
    planned = np.asarray(planned, dtype=np.float64)
    if margin >= 0:
        planned = np.clip(planned, FRANKA_Q_MIN + margin, FRANKA_Q_MAX - margin)
    with np.errstate(invalid='ignore'):
        on_plan = np.abs(np.asarray(safe, dtype=np.float64) - planned).max(axis=1) <= tol
    out = np.empty(len(grip), dtype=np.float64)
    current = float(was_closed)
    for i in range(len(grip)):
        if on_plan[i] and np.isfinite(grip[i]):
            current = float(grip[i] > 0.5)
        out[i] = current
    return out


def debounce(grip, was_closed: bool, n: int) -> tuple[np.ndarray, int, int]:
    """`grip` with its open runs of at most `n` steps that follow a closed step (or `was_closed`) kept closed
    (serving-v36c), with the number of such runs inside the chunk and at its end. Longer runs open as planned.
    Applying it twice gives the same as once."""
    out = np.array(grip, dtype=np.float64, copy=True)
    inner = tail = 0
    closed = bool(was_closed)
    i = 0
    while i < len(out):
        if out[i] > 0.5:
            closed = True
            i += 1
            continue
        j = i
        while j < len(out) and out[j] <= 0.5:
            j += 1
        if closed and j - i <= n:
            out[i:j] = 1.0
            inner += j < len(out)
            tail += j == len(out)
        else:
            closed = False
        i = j
    return out, int(inner), int(tail)


class GripStats:
    """Counts what serving-v36c's two grip rules did, over all sessions, and logs the totals now and then."""

    def __init__(self):
        self._lock = threading.Lock()
        self.chunks = self.inner = self.tail = 0
        self.cut = self.planned = self.later = self.put_off = 0

    def debounced(self, inner: int, tail: int) -> None:
        with self._lock:
            self.chunks += 1
            self.inner += inner
            self.tail += tail
            if self.chunks % 500 == 0:
                logger.info('Grip debounce: %d pi0.5 chunks, open runs kept closed: %d inside a chunk, %d at its end',
                            self.chunks, self.inner, self.tail)

    def followed(self, how: str) -> None:
        """`how`: 'planned' (the grip as planned), 'later' (changed later in the chunk) or 'put_off' (next chunk)."""
        with self._lock:
            self.cut += 1
            setattr(self, how, getattr(self, how) + 1)
            if self.cut % 50 == 0:
                logger.warning('Grip under the step cap: %d chunks with a grip change and cut steps: as planned in %d, later in '
                               'the chunk in %d, put off to the next chunk in %d', self.cut, self.planned, self.later, self.put_off)


GRIP_STATS = GripStats()


def close_later(conn) -> None:
    """Closes a pi0.5 connection on a thread of its own (serving-v35k): the close handshake waits for the subprocess
    (up to websockets' close_timeout, 10 s), and the answer that follows a failure must not wait with it."""
    if conn is None:
        return

    def close():
        with contextlib.suppress(Exception):
            conn.close()

    threading.Thread(target=close, name='pi05-close', daemon=True).start()


def real_start(first_joints: np.ndarray) -> bool:
    """Whether an episode starts where the organisers' real Franka does (REAL_HOME within REAL_HOME_TOLERANCE)."""
    return bool(np.abs(np.asarray(first_joints, dtype=np.float64)[:NUM_JOINTS] - REAL_HOME).max() < REAL_HOME_TOLERANCE)


def sim_lab_start(first_joints: np.ndarray) -> bool:
    """Whether an episode starts at the simulated lab tasks' fixed pose (SIM_LAB_START within SIM_LAB_TOLERANCE)."""
    return bool(np.abs(np.asarray(first_joints, dtype=np.float64)[:NUM_JOINTS] - SIM_LAB_START).max() < SIM_LAB_TOLERANCE)


def lab_safety(real: bool, sim_lab: bool) -> tuple[bool, bool]:
    """Whether a session gets the step cap, and whether it gets the limit clip (serving-v37): a real session gets
    both, except a simulated lab one under MOLMOBOT_SIM_LAB_CAP=clip (the clip alone) or none (neither)."""
    capped = bool(real and not (sim_lab and SIM_LAB_CAP in ('clip', 'none')))
    clipped = bool(real and not (sim_lab and SIM_LAB_CAP == 'none'))
    return capped, clipped


def step_cap_for(real: bool) -> float:
    """The step cap of a session that does (`real`) or does not start at REAL_HOME, by STEP_CAP_SESSIONS."""
    if MAX_COMMAND_STEP <= 0 or STEP_CAP_SESSIONS == 'none':
        return 0.0
    return MAX_COMMAND_STEP if STEP_CAP_SESSIONS == 'all' or (STEP_CAP_SESSIONS == 'real' and real) else 0.0


def joint_margin_for(real: bool) -> float:
    """The limit margin of a session that does (`real`) or does not start at REAL_HOME, by JOINT_CLIP_SESSIONS (-1: no clip)."""
    if JOINT_LIMIT_MARGIN < 0 or JOINT_CLIP_SESSIONS == 'none':
        return -1.0
    return JOINT_LIMIT_MARGIN if JOINT_CLIP_SESSIONS == 'all' or (JOINT_CLIP_SESSIONS == 'real' and real) else -1.0


class SafetyStats:
    """Counts the targets the joint safety changed, over all sessions, and logs the totals now and then."""

    def __init__(self):
        self._lock = threading.Lock()
        self.limited = self.capped = self.events = 0

    def add(self, limited: int, capped: int) -> None:
        with self._lock:
            self.limited += limited
            self.capped += capped
            self.events += 1
            if self.events % SAFETY_LOG_INTERVAL == 0:
                logger.warning('Joint safety totals: %d answers changed, %d targets clipped to the limits, %d steps cut',
                               self.events, self.limited, self.capped)


SAFETY = SafetyStats()


class ActionBatcher:
    """Generate the action chunks of concurrent requests in batches, on one thread that owns the GPU.

    `SynthManipMolmoInferenceWrapper.get_action_chunk` for many requests at once: each request's thread preprocesses
    its own example, and the batch thread collates the examples that wait, grouped by their number of frames and by
    action expert: the checkpoint's own (key None) or an alternative one from `experts`, which the batch thread
    swaps into the model for that group's generation.
    """

    def __init__(
        self,
        agent,
        max_batch: int,
        experts: dict | None = None,
        adapters: dict | None = None,
        flow: FlowGraphs | None = None,
    ):
        self._agent = agent
        self._max_batch = max_batch
        self._experts = {None: agent.model.action_expert, **(experts or {})}
        self._adapters = adapters or {}  # Expert name -> LoraAdapters enabled for its groups' VLM passes.
        # Another batcher's graphs, given, share their feature buffers and pool with it (GPU_LOCK keeps the replays
        # one at a time); the captures stay apart, keyed by expert.
        if flow is None and FLOW_GRAPHS > 0:
            flow = FlowGraphs(agent.model, agent.num_flow_steps, FLOW_GRAPHS)
        self._flow = flow
        # The normalizer `_unnormalize_action` inverts, which maps RTC prefixes into the model's action space.
        post = agent.action_postprocessor
        self._action_normalizer = None if post is None else post._get_normalizer(post.action_normalizers, agent.norm_repo_id)
        self._requests: queue.Queue[tuple[tuple[int, str | None], dict, tuple | None, Future]] = queue.Queue()
        self._preprocess_lock = threading.Lock()
        self._batches = 0
        self._batched = 0
        self._generate_ms: list[float] = []  # Of the batches since the last progress line.
        self._wait_ms: list[float] = []  # Of the requests answered since then: queued to answered.
        # The warm-up's calls while a list (MolmoBotModel.__init__), for `warm_batches`.
        self._recorded: list | None = None
        threading.Thread(target=self._run, name='molmobot-batch', daemon=True).start()

    def action_chunk(
        self,
        images: list[np.ndarray],
        task: str,
        state: np.ndarray,
        expert: str | None = None,
        prefix: tuple[np.ndarray, np.ndarray] | None = None,
        deadline: float | None = None,
        limit: float | None = None,
    ) -> np.ndarray | None:
        """The unnormalized action chunk; `prefix` holds actions (unnormalized) that the chunk's first ones should match
        and the weight of each, which the flow loop inpaints. None when the batch thread had not started the chunk by
        `deadline` (a `time.monotonic()` instant), counting the wait for the preprocessing lock: the request is
        withdrawn; and None when the chunk it started had not come by `limit`: the chunk is dropped."""
        agent = self._agent
        if self._recorded is not None:
            self._recorded.append((images, task, state, expert))
        example = {'style': 'demo', 'question': task, 'image': images if len(images) > 1 else images[0]}
        timeout = -1 if deadline is None else max(0.0, deadline - time.monotonic())
        if not self._preprocess_lock.acquire(timeout=timeout):
            return None
        try:
            example['state'] = agent._prepare_state(state)
            processed = agent.preprocessor(example)
            if prefix is not None and self._action_normalizer is not None:
                prefix = (self._action_normalizer.normalize(prefix[0]), prefix[1])
        finally:
            self._preprocess_lock.release()
        answer: Future = Future()
        queued = time.monotonic()
        self._requests.put(((len(images), expert), processed, prefix, answer))
        if deadline is not None:
            try:
                return self._answered(answer.result(timeout=max(0.0, deadline - time.monotonic())), queued)
            except FutureTimeout:
                if answer.cancel():
                    return None
        try:  # Generating already: it usually finishes within a second or two.
            return self._answered(answer.result(timeout=None if limit is None else max(0.0, limit - time.monotonic())), queued)
        except FutureTimeout:
            return None

    def _answered(self, chunk: np.ndarray, queued: float) -> np.ndarray:
        self._wait_ms.append((time.monotonic() - queued) * 1000)
        return chunk

    def has_expert(self, name: str) -> bool:
        return name in self._experts

    def warm_batches(self) -> int:
        """Generates the calls recorded since `_recorded` was set as batches of every padded size up to the largest,
        largest first, with two frames per camera as well for a two-frame checkpoint (the warm-up's still arm reads
        one); the number of generations. Warmed one call at a time, the first batch of two grew the flow features,
        which drops every capture, and captured its shapes while concurrent sessions queued behind it: the v32 gate's
        load test held a call at the guard when 12 sessions started at once (11-11). Twice over, so that the shapes a
        growth dropped are captured again."""
        calls, self._recorded = self._recorded or [], None
        if self._flow is None:
            return 0
        agent = self._agent
        variants = []
        for images, task, state, expert in calls:
            variants.append((images, task, state, expert))
            if agent.n_obs_steps > 1 and len(images) == 2:
                variants.append(([frame for frame in images for _ in range(2)], task, state, expert))
        import torch  # noqa: PLC0415

        sizes = [1 << i for i in range((self._max_batch - 1).bit_length(), -1, -1)]
        done = 0
        for _ in range(2):
            for size in list(sizes):
                for images, task, state, expert in variants:
                    examples = []
                    for _ in range(size):
                        example = {'style': 'demo', 'question': task, 'image': images if len(images) > 1 else images[0]}
                        example['state'] = agent._prepare_state(state)
                        examples.append(agent.preprocessor(example))
                    try:
                        with GPU_LOCK:
                            self._generate(examples, expert, [None] * size)
                    except torch.OutOfMemoryError:
                        # Such a batch splits when it comes (`_generate_or_split`); no use warming it.
                        logger.warning('Out of memory warming batches of %d; not warming them', size)
                        torch.cuda.empty_cache()
                        sizes.remove(size)
                        break
                    done += 1
        return done

    def flow_graphs(self) -> int:
        return 0 if self._flow is None else len(self._flow._graphs)

    def _run(self) -> None:
        while True:
            requests = [self._requests.get()]
            while len(requests) < self._max_batch:
                try:
                    requests.append(self._requests.get_nowait())
                except queue.Empty:
                    break
            for key in sorted({key for key, _, _, _ in requests}, key=str):
                # Each group turns running just before it generates, once it holds the GPU, so a request behind an
                # earlier group or the other checkpoint's batch can still be withdrawn; a withdrawn one is dropped.
                with GPU_LOCK:
                    group = [
                        (processed, prefix, answer)
                        for group_key, processed, prefix, answer in requests
                        if group_key == key and answer.set_running_or_notify_cancel()
                    ]
                    if not group:
                        continue
                    started = time.monotonic()
                    try:
                        chunks = self._generate_or_split(group, key[1])
                    except Exception as error:
                        for _, _, answer in group:
                            answer.set_exception(error)
                        continue
                for (_, _, answer), chunk in zip(group, chunks, strict=True):
                    answer.set_result(chunk)
                self._count(len(group), time.monotonic() - started)
            if BATCH_DELAY:
                time.sleep(BATCH_DELAY)

    def _generate_or_split(self, group: list, expert: str | None) -> list:
        """The group's chunks; when the batch runs out of GPU memory, one request at a time."""
        import torch  # noqa: PLC0415

        try:
            return list(self._generate([processed for processed, _, _ in group], expert, [prefix for _, prefix, _ in group]))
        except torch.OutOfMemoryError:
            if len(group) == 1:
                raise
            logger.warning('Out of memory for a batch of %d; generating them one at a time', len(group))
            torch.cuda.empty_cache()
            return [self._generate([processed], expert, [prefix])[0] for processed, prefix, _ in group]

    def _generate(self, examples: list[dict], expert: str | None, prefixes: list) -> np.ndarray:
        import torch  # noqa: PLC0415
        from olmo.torch_util import move_to_device  # noqa: PLC0415

        agent = self._agent
        batch = move_to_device(agent.collator(examples), agent.device)
        inputs = {name: batch[name] for name in MODEL_INPUTS if batch.get(name) is not None}
        agent.model.action_expert = self._experts[expert]
        adapters = self._adapters.get(expert)
        if adapters is not None:
            adapters.enabled = True
        try:
            with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=agent.use_bfloat16):
                if self._flow is None:  # Without the graphs, no inpainting either.
                    actions = agent.model.generate_actions(**inputs, num_steps=agent.num_flow_steps, last_logits_only=True)
                else:
                    actions = self._generate_graphed(inputs, prefixes)
        finally:
            agent.model.action_expert = self._experts[None]
            if adapters is not None:
                adapters.enabled = False
        return agent._unnormalize_action(actions.detach().float().cpu().numpy())

    def _generate_graphed(self, inputs: dict, prefixes: list):
        """`generate_actions` with its flow loop replayed by `FlowGraphs`, inpainting each example's prefix."""
        import torch  # noqa: PLC0415

        model = self._agent.model
        inputs = dict(inputs)
        states = model.adapt_state_based_on_mode(inputs.pop('states'))
        mask = model._get_encoder_attention_mask(inputs['input_ids'], inputs.get('attention_mask'))
        # The expert reads only the layer states; the language-model head would otherwise score every token (3.8 GiB
        # of logits at a batch of 16).
        _, layers = model._run_backbone(
            collect_layer_hidden_states=True, output_hidden_states=False, last_logits_only=True, **inputs
        )
        layers = model._select_layer_states(layers)
        shape = (layers[0].shape[0], model.config.action_horizon, model.config.action_dim)
        # Drawn on the CPU: a capture that fails leaves the CUDA generator expecting one, and every later draw on it
        # then raises "Offset increment outside graph capture".
        noise = NOISE_SCALE * torch.randn(shape)
        prefix, weights = torch.zeros(shape), torch.zeros(shape[:2] + (1,))
        for row, guide in enumerate(prefixes):
            if guide is not None:
                actions, weight = (torch.as_tensor(np.asarray(x, dtype=np.float32)) for x in guide)
                prefix[row, : len(actions), : actions.shape[1]] = actions
                weights[row, : len(weight), 0] = weight
        device = layers[0].device
        return self._flow(model.action_expert, layers, mask, states, noise.to(device), prefix.to(device), weights.to(device))

    def _count(self, size: int, generated: float) -> None:
        self._batches += 1
        self._batched += size
        self._generate_ms.append(generated * 1000)
        if self._batches % BATCH_LOG_INTERVAL == 0:
            generates, self._generate_ms = self._generate_ms, []
            waits, self._wait_ms = self._wait_ms, []
            # The first words stay as they were: probe/batch_rate.py reads them from the platform's logs.
            logger.info('%d batches, %.2f requests per batch; last %d: generate %s, request wait %s',
                        self._batches, self._batched / self._batches, len(generates), percentiles(generates), percentiles(waits))


class ConcurrentModelServer(ModelServer):
    """`ModelServer.serve` with a pool of model threads instead of one, so that concurrent requests can batch."""

    def serve(self, wires: Sequence[Wire], on_ready: Callable[[], None] | None = None) -> None:
        if not wires:
            raise ValueError('At least one transport is required')
        if self._worker is not None:
            raise RuntimeError('This server is already running')
        with ThreadPoolExecutor(max_workers=REQUEST_THREADS, thread_name_prefix='model') as worker:
            self._worker = worker
            try:
                asyncio.run(self._run(wires, on_ready))
            except KeyboardInterrupt:
                logger.info('Server interrupted')
            finally:
                self._worker = None
                self._stop = Future()


def _pack_array(obj):
    if isinstance(obj, np.ndarray):
        return {b'__ndarray__': True, b'data': obj.tobytes(), b'dtype': obj.dtype.str, b'shape': obj.shape}
    if isinstance(obj, np.generic):
        return {b'__npgeneric__': True, b'data': obj.item(), b'dtype': obj.dtype.str}
    return obj


def _unpack_array(obj):
    if b'__ndarray__' in obj:
        return np.ndarray(buffer=obj[b'data'], dtype=np.dtype(obj[b'dtype']), shape=obj[b'shape'])
    if b'__npgeneric__' in obj:
        return np.dtype(obj[b'dtype']).type(obj[b'data'])
    return obj


def pi05_image(frame: np.ndarray) -> np.ndarray:
    """A camera frame as pi0.5's server sees it: bounded to PI05_IMAGE_SIZE (the rig's TransformImages BOUND), then
    padded to the square (the codec's TransformImages PAD), both bilinear."""
    height, width = frame.shape[:2]
    scale = min(1.0, PI05_IMAGE_SIZE / width, PI05_IMAGE_SIZE / height)
    bounded = frame if scale == 1.0 else np.asarray(
        Image.fromarray(frame).resize((int(width * scale), int(height * scale)), resample=Image.Resampling.BILINEAR)
    )
    if bounded.shape[0] == bounded.shape[1] == PI05_IMAGE_SIZE:
        return bounded
    output = np.zeros((PI05_IMAGE_SIZE, PI05_IMAGE_SIZE, 3), dtype=np.uint8)
    y, x = (PI05_IMAGE_SIZE - bounded.shape[0]) // 2, (PI05_IMAGE_SIZE - bounded.shape[1]) // 2
    output[y : y + bounded.shape[0], x : x + bounded.shape[1]] = bounded
    return output


class Pi05Policy:
    """openpi's ``serve_policy.py`` over its websocket: msgpack messages with numpy arrays, the server's metadata first,
    then one answer per observation. One connection per session; the subprocess answers them in turn."""

    EXTERIOR = 'observation/exterior_image_1_left'
    WRIST = 'observation/wrist_image_left'
    JOINTS = 'observation/joint_position'
    GRIPPER = 'observation/gripper_position'
    PROMPT = 'prompt'
    ACTIONS = 'actions'

    def __init__(self, url: str):
        import msgpack  # noqa: PLC0415

        self._url = url
        self._packer = msgpack.Packer(default=_pack_array)
        self._unpackb = lambda data: msgpack.unpackb(data, object_hook=_unpack_array)

    def connect(self, wait_sec: float):
        """A connection, once the subprocess accepts one and has sent its metadata (within `wait_sec`)."""
        from websockets.sync.client import connect  # noqa: PLC0415

        deadline = time.monotonic() + wait_sec
        while True:
            # Every wait, the handshake's and the metadata's, ends by the deadline (serving-v35c; the metadata wait was
            # a fixed 60 s, so a subprocess that accepted a connection and sent nothing stalled a session's call for
            # up to 70 s against the 10 s meant).
            left = max(1.0, deadline - time.monotonic())
            conn = None
            try:
                conn = connect(self._url, compression=None, max_size=None, open_timeout=min(10.0, left))
                return conn, self._unpackb(conn.recv(timeout=max(1.0, deadline - time.monotonic())))
            except Exception as e:  # noqa: BLE001  (refused, reset, timeout: the subprocess is still loading)
                close_later(conn)
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'pi0.5 subprocess at {self._url} not ready: {e}') from e
                time.sleep(min(5.0, max(0.1, deadline - time.monotonic())))

    def infer(self, conn, observation: dict, timeout: float) -> np.ndarray:
        """The (steps, 8) action chunk: 7 absolute joint positions and a gripper channel per step."""
        conn.send(self._packer.pack(observation))
        answer = conn.recv(timeout=timeout)
        if isinstance(answer, str):
            raise RuntimeError(f'pi0.5 subprocess error: {answer[:500]}')
        return np.asarray(self._unpackb(answer)[self.ACTIONS], dtype=np.float64)

    def observation(self, joints: np.ndarray, grip: float, exterior: np.ndarray, wrist: np.ndarray, task: str) -> dict:
        return {
            self.JOINTS: np.asarray(joints, dtype=np.float32).reshape(NUM_JOINTS),
            self.GRIPPER: np.asarray([grip], dtype=np.float32),
            self.EXTERIOR: pi05_image(np.asarray(exterior, dtype=np.uint8)),
            self.WRIST: pi05_image(np.asarray(wrist, dtype=np.uint8)),
            self.PROMPT: task,
        }

    def warm_observation(self) -> dict:
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        return self.observation(np.zeros(NUM_JOINTS), 0.0, frame, frame, '')


class MolmoBotSession(Session):
    # The hybrid's route (serving-v30), with defaults for sessions built without __init__ (the probe tests).
    _pi05: 'Pi05Policy | None' = None
    _remote = None
    _routed = False
    _sim_lab = False
    _real_arm = False  # serving-v37e: a real-arm session (see close), decided at its first observation.
    _cap = step_cap_for(False)  # This session's step cap (serving-v35b), decided at its first observation.
    _margin = JOINT_LIMIT_MARGIN  # This session's limit margin (serving-v35d), decided at its first observation; -1 none.
    _reference: 'np.ndarray | None' = None  # The last answered target, the step cap's reference after the first answer.

    def __init__(
        self,
        agent,
        batcher: ActionBatcher,
        client_stack: dict,
        side_weights: np.ndarray | None,
        pick: tuple | None = None,
        pi05: 'Pi05Policy | None' = None,
    ):
        super().__init__(client_stack)
        self._agent = agent
        self._pi05 = pi05  # The hybrid's pi0.5 server; routed sessions (see PI05_ROUTE) use it instead of the model.
        self._remote = None  # This session's connection to it, once routed.
        self._routed = False
        self._sim_lab = False
        self._real_arm = False
        self._cap = step_cap_for(False)
        self._margin = joint_margin_for(False)
        self._reference = None
        self._batcher = batcher
        self._pick = pick  # (agent, batcher) of the pick checkpoint, which takes over a pick-only episode.
        self._side_weights = side_weights
        self._exterior: str | None = None if side_weights is not None else EXTERIOR_IMAGE
        self._previous: list[np.ndarray] | None = None
        self._previous_joints: np.ndarray | None = None  # The joints at the previous model call.
        self._expert: str | None = None
        self._continuous = False
        self._speed_limit = False  # MAX_JOINT_SPEED applies to this episode.
        self._holds: list[tuple[np.ndarray, np.ndarray, int]] = []  # Answered in order, without the model.
        self._closed = False  # The last grip command; a held object can stop the fingers well short of closed.
        self._commanded: np.ndarray | None = None  # The last joint targets the robot got.
        self._latch = False
        self._pick_only = False
        self._carry = False
        self._grasp_at: np.ndarray | None = None  # The flange position at the start of the current hold.
        self._grasp_peak = 0.0  # Its highest rise since.

    def close(self) -> None:
        """Lets go of this session's pi0.5 connection once the session has ended (serving-v37e). ModelServer calls this
        after the session's last answer. Until v37d no session closed its connection: on the platform the subprocess
        logged 158 to 183 connections opened and none closed per run, and the seat that served two runs in a row went
        silent after its 241st (5577c1554d5ac90e, both RoboLab parts errored); in the CPU repro each open connection
        kept about 4 files open in this process, and at the soft limit of 1024 sessions failed from about the 250th.
        A real-arm session keeps its connection, as in v36e: its route and lifecycle stay exactly v36e's.
        serving-v37g: with MOLMOBOT_PI05_CLOSE_REAL=1 a real-arm session closes its connection too."""
        if getattr(self, '_real_arm', False) and not PI05_CLOSE_REAL:
            return
        remote, self._remote = getattr(self, '_remote', None), None
        try:
            close_later(remote)
        except Exception as error:  # noqa: BLE001  (no thread to close it on: it stays open, as before v37e)
            logger.warning('pi0.5 connection left open at the end of its session: %s', error)

    def _left_exterior(self, observation: dict) -> str:
        first, second = (np.asarray(observation[camera], dtype=np.uint8) for camera in EXTERIORS)
        margin = float(self._side_weights @ (side_feature(first) - side_feature(second)))
        exterior = EXTERIOR_IMAGE if margin > 0 else EXTERIOR_IMAGE_2
        logger.info('Left shoulder camera: %s (margin %.2f)', exterior, margin)
        return exterior

    def _v36f_active(self) -> bool:
        """Whether serving-v36f's horizon/reference rule applies to this session (routed to pi0.5 and in scope)."""
        return bool(getattr(self, '_routed', False) and (PI05_SCOPE != 'sim_lab' or getattr(self, '_sim_lab', False)))

    def infer(self, observation: dict) -> dict:
        """`_infer` timed (serving-v33): the platform charges the episode this call's time."""
        started = time.monotonic()
        held = bool(getattr(self, '_holds', None)) and not RTC  # Answered from the holds, without a model call.
        was_closed = bool(getattr(self, '_closed', False))  # The grip the robot has before this answer.
        try:
            unmeasured = self._unmeasured(observation, was_closed)
            if unmeasured is not None:
                return unmeasured
            return self._safe(self._infer(observation), observation, was_closed, held=held)
        finally:
            took = time.monotonic() - started
            route = 'pi0.5' if self._routed else 'MolmoBot'
            (PI05_CALLS if self._routed else MODEL_CALLS).add('hold' if held else 'model', took)
            if took > SLOW_CALL_SEC:
                logger.warning('Slow call: %.2f s (%s %s) for task %r', took, route, 'hold' if held else 'model', observation.get(TASK, ''))

    _unmeasured_calls = 0

    def _unmeasured(self, observation, was_closed: bool):
        """None when the observation's joints are finite. Else no model runs on it and nothing is planned from it
        (serving-v35k): after an answered target the arm holds that target, with the grip it has; before any, there is
        no pose to hold and the call fails, so no motion is commanded and the session is not set up (route, step cap
        and limit clip are chosen from the first observation) on a pose nobody measured. v35j took the model's first
        target as the pose there: 3.85 rad commanded in the CPU repro, 7 of 15 targets past the joint limit."""
        if not isinstance(observation, dict) or observation.get(STATE) is None:
            return None
        state = np.asarray(observation[STATE], dtype=np.float64).reshape(-1)
        joints = state[:NUM_JOINTS]
        what = None
        first = getattr(self, '_previous', None) is None  # Before the session is set up.
        grip = float(state[NUM_JOINTS]) if state.size > NUM_JOINTS else float('nan')
        if joints.size != NUM_JOINTS or not np.isfinite(joints).all():
            what = 'not finite'
        elif (first and not (np.isfinite(grip) and 0.0 <= grip <= 1.0)) or not np.isfinite(grip):
            # serving-v35m: the first gripper reading decides the environment, and with it the route, the step cap and
            # the limit clip, for the whole session. On a reading that is missing or not finite v35l decided by the
            # pose alone: a real arm away from REAL_HOME became a session without the clip (3.00 rad commanded against
            # the 2.8973 limit in the CPU repro, also after the reading came back). So nothing is decided on such an
            # observation. serving-v35n: nor on a first reading outside [0, 1], which no gripper gives (-0.01 and 1.1
            # switched the clip off the same way). And before the set-up the answer is an empty chunk (v35m held the
            # measured pose with the grip channel at 0, an "open" command to a gripper whose state is not known: an
            # arm that starts holding something would drop it): no command at all, no model, no session state, and
            # the client asks again with its next observation (positronic's schedules retry at once on an empty
            # chunk; the short sleep keeps that from spinning). After the set-up the last answered target is held
            # with the grip the session commanded last, as for joints.
            what = 'without a valid gripper reading'
            if first:
                self._unmeasured_calls += 1
                if self._unmeasured_calls == 1 or self._unmeasured_calls % 50 == 0:
                    logger.warning('First observation without a valid gripper reading (%r, %d calls): no command, the session '
                                   'is not set up, for task %r', grip, self._unmeasured_calls, observation.get(TASK, ''))
                time.sleep(0.05)
                return {JOINT_POSITION: np.zeros((0, NUM_JOINTS), dtype=np.float64), GRIP: np.zeros(0, dtype=np.float64)}
        else:
            # serving-v35l: in a session with the limit clip (a real arm) a reading outside the Franka's hard limits is
            # not a pose the arm has either. v35k measured the step cap from it: from 3.10 rad the hold's first command
            # was 2.95 rad, past the 2.8973 limit, in the CPU repro. MolmoSpaces' arm does leave these limits, and its
            # sessions have no clip, so nothing changes for them.
            margin = self._margin
            if first:  # As `_infer` will decide it.
                environment = environment_of(grip)
                margin = joint_margin_for(lab_safety(environment == 'real' or (environment != 'molmospaces' and real_start(joints)),
                                                     environment != 'molmospaces' and sim_lab_start(joints))[1])
            if margin >= 0 and ((joints < FRANKA_Q_MIN) | (joints > FRANKA_Q_MAX)).any():
                what = 'outside the joint limits'
        if what is None:
            return None
        self._unmeasured_calls += 1
        last = self._reference if self._reference is not None else getattr(self, '_commanded', None)
        if last is None or not np.isfinite(np.asarray(last, dtype=np.float64)).all():
            raise ValueError(f'joint state is {what} and no target has been answered yet: no command')
        if self._unmeasured_calls == 1 or self._unmeasured_calls % 50 == 0:
            logger.warning('Joint state is %s (%d calls of this session): holding the last target for task %r',
                           what, self._unmeasured_calls, observation.get(TASK, ''))
        last = np.asarray(last, dtype=np.float64)
        return {JOINT_POSITION: np.repeat(last[None], EXECUTE_HORIZON, 0), GRIP: np.full(EXECUTE_HORIZON, float(was_closed))}

    _safety = (0, 0)  # This session's targets clipped to the limits and steps cut (serving-v35).
    _deferred = 0  # This session's grip changes put off because the chunk's steps were cut (serving-v35c).
    _followed = 0  # Those that were made in the chunk all the same, where the arm was on the plan (serving-v36c).

    def _safe(self, result, observation, was_closed: bool = False, *, held: bool = False):
        """`result` with its joint targets through `safe_targets`, the steps measured from this session's last
        answered target (the observation's measured joints before the first answer, or for pi0.5 model chunks when
        MOLMOBOT_SAFE_ACTUAL_REF=1 so impedance lag does not pull new chunks back toward unreached targets) with the
        session's cap; an answer without targets, or a first answer without a state, passes as it is.

        serving-v35c: a changed answer also becomes what the session plans from: its last target is the next
        `_commanded` and the pose the pending holds keep (a hold no longer ramps on towards the uncut target). And when
        steps were cut the arm ends short of the planned pose, so a grip change in that chunk (`was_closed` is the grip
        before it) is put off: the chunk keeps the grip it started with, and the next chunk, planned from where the arm
        really is, closes or opens."""
        if not isinstance(result, dict) or not isinstance(observation, dict):
            return result
        targets, state = result.get(JOINT_POSITION), observation.get(STATE)
        if targets is None or (state is None and self._reference is None) or (self._margin < 0 and self._cap <= 0):
            return result
        targets = np.asarray(targets)
        if targets.ndim != 2 or targets.shape[1] != NUM_JOINTS:
            return result
        measured = None
        if state is not None:
            m = np.asarray(state, dtype=np.float64).reshape(-1)[:NUM_JOINTS]
            if m.size != NUM_JOINTS or not np.isfinite(m).all():
                if self._reference is None:
                    raise ValueError('no finite pose to measure the joint targets from: no command')
            elif self._margin < 0 or ((m >= FRANKA_Q_MIN) & (m <= FRANKA_Q_MAX)).all():
                measured = m
        if SAFE_ACTUAL_REF and self._v36f_active() and not held and measured is not None:
            start = measured
        elif self._reference is not None:
            start = self._reference
        elif measured is not None:
            start = measured
        else:
            start = np.asarray(state, dtype=np.float64).reshape(-1)[:NUM_JOINTS]
        if start.size != NUM_JOINTS or not np.isfinite(start).all():  # serving-v35k: `_unmeasured` answers these before a model runs; never plan from one.
            raise ValueError('no finite pose to measure the joint targets from: no command')
        safe, limited, capped, largest = safe_targets(targets, start, self._cap, self._margin)
        if not np.isfinite(safe).all():  # Cannot be, with a finite start; nothing unchecked goes to the arm.
            raise ValueError('joint targets are not finite after the safety: no command')
        if self._margin >= 0 and ((safe < FRANKA_Q_MIN - 1e-9) | (safe > FRANKA_Q_MAX + 1e-9)).any():
            # serving-v35l: cannot be, from a start inside the limits; the returned command itself is checked all the same.
            raise ValueError('joint targets are outside the joint limits after the safety: no command')
        self._reference = np.array(safe[-1], dtype=np.float64)
        if not limited and not capped:
            return result
        first = self._safety == (0, 0)
        self._safety = (self._safety[0] + limited, self._safety[1] + capped)
        SAFETY.add(limited, capped)
        result = dict(result)
        result[JOINT_POSITION] = safe
        end = np.array(safe[-1], dtype=np.float64)
        if getattr(self, '_commanded', None) is not None:
            self._commanded = end.copy()
        holds = getattr(self, '_holds', None)
        if holds:
            self._holds = [(end.copy(), grip, steps) for _, grip, steps in holds]
        deferred = ''
        grip = result.get(GRIP)
        if capped and grip is not None:
            grip = np.asarray(grip, dtype=np.float64).reshape(-1)
            if len(grip) and (grip != float(was_closed)).any():
                kept = np.full(len(grip), float(was_closed))
                if GRIP_FOLLOW and len(grip) == len(safe):
                    # serving-v36c: the grip changes where the capped arm is on the plan. The debounce runs once more
                    # after it (pi0.5 sessions): following only some steps of an open run can leave a short one.
                    kept = follow_grip(targets, safe, grip, was_closed, self._margin, GRIP_FOLLOW_TOL)
                    if self._routed and PI05_OPEN_DEBOUNCE > 0:
                        kept = debounce(kept, was_closed, PI05_OPEN_DEBOUNCE)[0]
                result[GRIP] = kept
                self._closed = bool(kept[-1] > 0.5)
                if holds:
                    self._holds = [(t, np.full_like(np.asarray(g, dtype=np.float64), kept[-1]), n) for t, g, n in self._holds]
                what = 'close' if not was_closed else 'open'
                if (kept != float(was_closed)).any():
                    # Not a put-off: the grip changed in this chunk, at the planned steps or later.
                    same = bool((kept == (grip > 0.5)).all())
                    self._followed += 1
                    GRIP_STATS.followed('planned' if same else 'later')
                    deferred = ', the grip %s %s' % (what, 'as planned' if same else 'at step %d of %d, where the arm is on the plan'
                                                     % (int(np.argmax(kept != float(was_closed))) + 1, len(kept)))
                else:
                    self._deferred += 1
                    GRIP_STATS.followed('put_off')
                    deferred = ', the grip %s put off to the next chunk' % what
        if first or deferred or sum(self._safety) % SAFETY_LOG_INTERVAL < limited + capped:
            logger.warning('Joint safety: %d of %d targets clipped to the limits, %d steps cut to %.2f rad (largest planned '
                           '%.2f rad; session totals %d, %d%s) for task %r', limited, len(targets), capped, self._cap,
                           largest, self._safety[0], self._safety[1], deferred, observation.get(TASK, ''))
        return result

    def _infer(self, observation: dict) -> dict:
        arrived = time.monotonic()
        deadline = arrived + LATENCY_GUARD_SEC if LATENCY_GUARD_SEC > 0 else None
        limit = arrived + ANSWER_LIMIT_SEC if ANSWER_LIMIT_SEC > 0 else None
        if self._exterior is None:
            self._exterior = self._left_exterior(observation)
        if self._previous is None:
            # The first observation of the episode; with a fixed exterior camera there is no side choice before it.
            task = observation.get(TASK, '')
            self._continuous = first_word(task) in CONTINUOUS_VERBS
            self._speed_limit = MAX_JOINT_SPEED > 0 and not self._continuous and (SPEED_PHASE == 'approach' or not is_next_to(task))
            first_joints = np.asarray(observation[STATE], dtype=np.float64).reshape(-1)[:NUM_JOINTS]
            robolab = bool(np.abs(first_joints - ROBOLAB_HOME).max() < ROBOLAB_HOME_TOLERANCE)
            first_state = np.asarray(observation[STATE], dtype=np.float64).reshape(-1)
            first_grip = float(first_state[NUM_JOINTS]) if first_state.size > NUM_JOINTS else float('nan')
            environment = environment_of(first_grip)
            # A real session by its gripper whatever the pose; never one when the gripper is MolmoSpaces'.
            real = environment == 'real' or (environment != 'molmospaces' and real_start(first_joints))
            self._sim_lab = environment != 'molmospaces' and sim_lab_start(first_joints)
            self._real_arm = bool(real and not self._sim_lab)  # serving-v37e: it keeps its pi0.5 connection (close; v37g: switch)
            capped, clipped = lab_safety(real, self._sim_lab)  # serving-v37: MOLMOBOT_SIM_LAB_CAP
            self._cap = step_cap_for(capped)
            self._margin = joint_margin_for(clipped)
            if self._margin >= 0:
                logger.info('Joint clip %.2f rad inside the limits for task %r (robot-check start: %s)', self._margin, task, real)
            if self._cap > 0:
                logger.info('Step cap %.2f rad for task %r (robot-check start: %s, %.3f rad away)', self._cap, task, real,
                            float(np.abs(first_joints - REAL_HOME).max()))
            if self._pi05 is not None:
                home_distance = float(np.abs(first_joints - ROBOLAB_HOME).max())
                near = home_distance < ROBOLAB_ROUTE_TOLERANCE
                open_zero = ROBOLAB_GRIP_CUE and abs(first_grip) < ROBOLAB_GRIP_BELOW
                # The gripper's reading, when it is one of the three known ones, decides alone; else the pose and the cue.
                to_robolab = (near or open_zero) if environment is None else environment == 'robolab'
                self._routed = (
                    ('robolab' in PI05_ROUTE and to_robolab) or ('real' in PI05_ROUTE and real) or 'all' in PI05_ROUTE
                )
                if self._sim_lab and environment == 'real' and SIM_LAB_MOLMO == 'molmobot':
                    self._routed = False  # serving-v37: MolmoSpaces' lab tasks on MolmoBot
                if self._sim_lab and (SIM_LAB_CAP != 'real' or SIM_LAB_MOLMO != 'pi05' or PI05_DEBOUNCE_FULL):
                    logger.info('Simulated lab start for task %r (serving-v37: cap and clip %s, MolmoSpaces lab tasks %s, '
                                'debounce on the whole plan %s)', task, SIM_LAB_CAP, SIM_LAB_MOLMO, PI05_DEBOUNCE_FULL)
                logger.info(
                    '%s for task %r (RoboLab home %.3f rad away: %s, first grip %.4f: %s, robot-check start: %s, gripper says %s)',
                    'pi0.5' if self._routed else 'MolmoBot', task, home_distance, near, first_grip, open_zero, real, environment,
                )
                if self._sim_lab and self._routed and (PI05_HORIZON > 0 or SAFE_ACTUAL_REF):
                    logger.info('Simulated lab session for task %r (horizon %d, actual ref %s, scope %s)',
                                task, PI05_HORIZON, SAFE_ACTUAL_REF, PI05_SCOPE)
            self._pick_only = is_pick_only(task)
            if self._pick_only and self._pick is not None:
                self._agent, self._batcher = self._pick
                logger.info('Pick checkpoint for task %r', task)
            self._latch = self._pick_only and (GRASP_LATCH == '1' or GRASP_LATCH == 'robolab' and robolab)
            if self._latch:
                logger.info('Grasp latch for task %r (RoboLab start: %s)', task, robolab)
            self._carry = CARRY_GUARD == 'robolab' and robolab and not self._pick_only and not self._continuous
            if self._carry:
                logger.info('Carry guard for task %r', task)
            if self._batcher.has_expert(ARTICULATION_EXPERT) and is_articulation(task):
                self._expert = ARTICULATION_EXPERT
                logger.info('Articulation expert for task %r', task)
        current = [np.asarray(observation[camera], dtype=np.uint8) for camera in (self._exterior, WRIST_IMAGE)]
        state = np.asarray(observation[STATE], dtype=np.float32).reshape(-1)
        joints = state[:NUM_JOINTS]
        model_state = np.concatenate([joints, state[NUM_JOINTS:] * GRIPPER_QPOS_CLOSED]).astype(np.float32)
        if not self._holds:
            still = (
                STILL_JOINT_DELTA > 0
                and self._previous_joints is not None
                and np.abs(joints - self._previous_joints).max() < STILL_JOINT_DELTA
            )
            if self._agent.n_obs_steps > 1 and self._previous is not None and not still:
                images = [frame for pair in zip(self._previous, current, strict=True) for frame in pair]
            else:
                images = current
                if still:
                    logger.info('Still arm (%.4f rad since the last call): one frame', np.abs(joints - self._previous_joints).max())
            self._previous_joints = joints.copy()
        first = self._previous is None
        self._previous = current

        if RTC:
            return self._infer_rtc(observation, images, model_state, joints)
        if self._holds:
            # This observation starts a move whose chunk the robot already has; the robot holds its end while the
            # next chunk comes from the observation at the start of the (last) hold.
            targets, grip, steps = self._holds.pop(0)
            return {JOINT_POSITION: np.repeat(targets[None], steps, 0), GRIP: np.repeat(grip, steps)}
        if self._routed:
            return self._infer_pi05(observation, joints, state)
        actions = self._batcher.action_chunk(
            images, observation.get(TASK, ''), model_state, self._expert, deadline=deadline, limit=limit
        )
        if actions is None:
            logger.warning('No chunk within %.1f s: holding the current pose', time.monotonic() - arrived)
            self._commanded = joints.astype(np.float64)
            return {JOINT_POSITION: np.repeat(joints.astype(np.float64)[None], EXECUTE_HORIZON, 0),
                    GRIP: np.full(EXECUTE_HORIZON, float(self._closed))}
        # The first chunk, and every chunk of a robot that holds while it waits, starts from the observed pose.
        skip = LEAD_STEPS if self._continuous and not first else 0
        previous = joints.astype(np.float64) if skip == 0 else np.asarray(actions[skip - 1, :NUM_JOINTS], dtype=np.float64)
        actions = actions[skip : skip + (EXECUTE_HORIZON if self._continuous else MOVE_STEPS)]
        if not self._continuous:
            actions = actions[ACTION_STRIDE - 1 :: ACTION_STRIDE]

        targets = np.asarray(actions[:, :NUM_JOINTS], dtype=np.float64)
        for t in range(len(targets)):
            delta = targets[t] - previous
            scale = np.max(np.abs(delta) / MAX_JOINT_DELTA)
            if scale > 1:
                targets[t] = previous + delta / scale
            previous = targets[t]
        grip = (actions[:, NUM_JOINTS] > ROBOTIQ_CLOSED / 2).astype(np.float64)
        low, high = GRASP_LATCH_GRIP
        if self._latch and self._closed and low < state[NUM_JOINTS] < high and not grip.all():
            logger.info('Holding (grip %.2f): the fingers stay closed', state[NUM_JOINTS])
            grip[:] = 1
        if self._carry:
            holding = self._closed and low < state[NUM_JOINTS] < high
            position = flange_pose(joints.astype(np.float64))[:3, 3]
            if not holding:
                self._grasp_at = None
            elif self._grasp_at is None:
                self._grasp_at, self._grasp_peak = position, 0.0
            if self._grasp_at is not None:
                self._grasp_peak = max(self._grasp_peak, position[2] - self._grasp_at[2])
                carried = np.linalg.norm(position[:2] - self._grasp_at[:2]) >= CARRY_XY or self._grasp_peak >= CARRY_RISE
                if not carried and not grip.all():
                    logger.info('Not carried yet (grip %.2f): the fingers stay closed', state[NUM_JOINTS])
                    grip[:] = 1
        if STOP_ON_CLOSE and not self._continuous and not self._closed and grip.any():
            end = int(np.argmax(grip)) + 1
            targets, grip = targets[:end], grip[:end]
            if GRASP_DEPTH > 0:
                deep = along_approach(targets[-1], GRASP_DEPTH)
                fractions = np.arange(1, GRASP_DEPTH_STEPS + 1)[:, None] / GRASP_DEPTH_STEPS
                targets = np.concatenate([targets, targets[-1] + fractions * (deep - targets[-1])])
                # Open until the deepest target, which closes.
                grip = np.zeros(len(targets))
                grip[-1] = 1
        # By phase, a closed gripper (the carry, up to and including the release) moves as planned.
        if self._speed_limit and not (SPEED_PHASE == 'approach' and self._closed):
            start = joints.astype(np.float64) if self._commanded is None else self._commanded
            longest = max(EXECUTE_HORIZON, MOVE_STEPS) if LEAD_STEPS > 0 else EXECUTE_HORIZON
            targets, grip = stretch(start, targets, grip, float(self._closed), MAX_JOINT_SPEED / FPS, longest)
        self._commanded = targets[-1].copy()
        closes = bool(grip[-1]) and not self._closed
        self._closed = bool(grip[-1])
        if LEAD_STEPS > 0 and not self._continuous:
            short = PICK_HOLD_STEPS if self._pick_only else EXECUTE_HORIZON
            if not closes:
                steps = [short]
            elif SETTLE_AFTER_CLOSE:
                steps = [EXECUTE_HORIZON, short]
            else:
                steps = [EXECUTE_HORIZON]
            self._holds = [(targets[-1], grip[-1:], n) for n in steps]
        return {JOINT_POSITION: targets, GRIP: grip}

    def _pi05_chunk(self, request: dict) -> np.ndarray:
        """pi0.5's chunk for `request` within PI05_TIMEOUT_SEC in all, or an exception at that time (serving-v35l).

        The connection (when there is none), the send and the answer run on a thread of their own and this call waits for
        it until the deadline. websockets' send has no timeout: v35k gave the answer the time left before the send, so a
        send that took 6 s was followed by a 10 s wait (16 s in the CPU repro; the platform allows 15 s). A call that is
        given up lets go of its connection, which is closed apart; so does one that fails."""
        deadline = time.monotonic() + PI05_TIMEOUT_SEC
        remote = self._remote
        box: dict = {}
        lock, finished = threading.Lock(), threading.Event()

        def call():
            conn = remote
            try:
                if conn is None:
                    conn, _ = self._pi05.connect(max(0.1, deadline - time.monotonic()))
                    box['conn'] = conn
                left = deadline - time.monotonic()
                if left <= 0.05:
                    raise TimeoutError('pi0.5 connection took the whole answer time')
                box['actions'] = self._pi05.infer(conn, request, left)
            except BaseException as e:  # noqa: BLE001
                box['error'] = e
            finally:
                with lock:
                    finished.set()
                    if box.get('given up'):
                        close_later(box.get('conn'))

        threading.Thread(target=call, name='pi05-call', daemon=True).start()
        finished.wait(max(0.0, deadline - time.monotonic()))
        with lock:
            if not finished.is_set():
                box['given up'] = True
                self._remote = None
                close_later(remote)
                close_later(box.get('conn'))
                raise TimeoutError(f'pi0.5 gave no answer within {PI05_TIMEOUT_SEC:.0f} s')
        conn = box.get('conn', remote)
        if 'error' in box:
            self._remote = None
            close_later(conn)
            raise box['error']
        self._remote = conn
        return box['actions']

    def _infer_pi05(self, observation: dict, joints: np.ndarray, state: np.ndarray) -> dict:
        """pi0.5's chunk for this observation (its rig's cameras: image.exterior and the wrist), with the hold that
        follows a move; when the subprocess fails to answer, the arm holds its pose and the next call reconnects."""
        task = observation.get(TASK, '')
        try:
            # serving-v35j: the connection and the answer share one deadline. Each had PI05_TIMEOUT_SEC of its own, so a
            # slow subprocess held a call for up to twice that (19 s in the CPU repro; the platform allows 15 s).
            # serving-v35l: `_pi05_chunk` holds the connection, the send and the answer to that one deadline.
            actions = self._pi05_chunk(
                self._pi05.observation(joints, float(state[NUM_JOINTS]), observation[EXTERIOR_IMAGE], observation[WRIST_IMAGE], task))
            if not np.isfinite(actions).all():
                raise ValueError('pi0.5 chunk with non-finite values')
        except Exception:  # noqa: BLE001
            logger.exception('pi0.5 gave no chunk: holding the current pose')
            # serving-v35j: a late answer must not be read as the next call's. serving-v35k: the session lets go of the
            # connection first and the close runs apart, so a subprocess that does not answer the close cannot delay the hold.
            remote, self._remote = self._remote, None
            close_later(remote)
            self._commanded = joints.astype(np.float64)
            return {JOINT_POSITION: np.repeat(joints.astype(np.float64)[None], EXECUTE_HORIZON, 0),
                    GRIP: np.full(EXECUTE_HORIZON, float(self._closed))}
        if actions.ndim != 2 or actions.shape[1] != NUM_JOINTS + 1:
            raise ValueError(f'pi0.5 chunk of shape {actions.shape}, expected (steps, {NUM_JOINTS + 1})')
        cut = PI05_HORIZON > 0 and self._v36f_active() and len(actions) > PI05_HORIZON
        whole = None
        if cut and PI05_DEBOUNCE_FULL and PI05_OPEN_DEBOUNCE > 0:
            # serving-v37: the open runs are judged on the whole plan, before the cut.
            whole = debounce((actions[:, NUM_JOINTS] > 0.5).astype(np.float64), bool(self._closed), PI05_OPEN_DEBOUNCE)[0]
        if cut:
            actions = actions[:PI05_HORIZON]
        targets = np.ascontiguousarray(actions[:, :NUM_JOINTS])
        grip = (actions[:, NUM_JOINTS] > 0.5).astype(np.float64)  # The deployment binarizes the gripper at 0.5.
        if whole is not None:
            kept = whole[:len(grip)]
            changed = kept != grip
            runs = int(np.count_nonzero(np.diff(np.concatenate([[False], changed]).astype(int)) == 1))
            tail = int(bool(changed[-1]))
            GRIP_STATS.debounced(runs - tail, tail)
            grip = kept
        elif PI05_OPEN_DEBOUNCE > 0:  # serving-v36c; `_closed` is still the grip before this answer.
            grip, inner, tail = debounce(grip, bool(self._closed), PI05_OPEN_DEBOUNCE)
            GRIP_STATS.debounced(inner, tail)
        self._commanded = targets[-1].copy()
        self._closed = bool(grip[-1])
        self._holds = [(targets[-1], grip[-1:], PI05_HOLD_STEPS)]
        return {JOINT_POSITION: targets, GRIP: grip}

    def _infer_rtc(self, observation: dict, images: list[np.ndarray], model_state: np.ndarray, joints: np.ndarray) -> dict:
        # The warm-up observation carries no RTC fields; it plans as a first call does.
        context = observation.get(ACTION_PREFIX) or {PREFIX_ACTIONS: [], OBSERVATION_OFFSET_SEC: 0.0}
        planned = context[PREFIX_ACTIONS]
        # The prefix starts with the action running at the observation; any that ended before it are dropped, so the
        # rest line up with the new plan's actions from 0.
        planned = planned[math.floor(round(-context[OBSERVATION_OFFSET_SEC] * 1e9) * FPS / 1e9) :]
        closed = bool(np.ravel(planned[0][GRIP])[0] > 0.5) if planned else self._closed
        frozen, guide = 0, None
        if planned:
            commands = np.asarray(
                [[*np.ravel(action[JOINT_POSITION]), np.ravel(action[GRIP])[0] * ROBOTIQ_CLOSED] for action in planned],
                dtype=np.float64,
            )
            # The steps that run before the answer arrives: the client skips them, and the rest continue from them.
            frozen = min(len(planned), math.ceil(round(observation[ESTIMATED_LATENCY_SEC] * 1e9) * FPS / 1e9))
            # The same in plan steps: those due at or before the last frozen command, then the blend.
            held = math.floor((frozen - 1) * RTC_STRIDE + 1e-9) + 1 if frozen else 0
            count = min(math.floor((len(planned) - 1) * RTC_STRIDE + 1e-9) + 1, held + RTC_BLEND_STEPS)
            weights = np.ones(count, dtype=np.float32)
            weights[held:] = 1 - np.arange(1, count - held + 1) / (RTC_BLEND_STEPS + 1)
            guide = (resample(commands, np.arange(count) / RTC_STRIDE).astype(np.float32), weights)
        actions = self._batcher.action_chunk(images, observation.get(TASK, ''), model_state, self._expert, guide)
        actions = resample(np.asarray(actions, dtype=np.float64), np.arange(0, len(actions) - 1 + 1e-9, RTC_STRIDE))
        if frozen:
            # Inpainting lands near the frozen commands, not on them; the plan continues from them exactly.
            actions[:frozen] = commands[:frozen]

        targets = np.asarray(actions[:, :NUM_JOINTS], dtype=np.float64)
        previous = targets[frozen - 1] if frozen else joints.astype(np.float64)
        for t in range(frozen, len(targets)):
            delta = targets[t] - previous
            scale = np.max(np.abs(delta) / MAX_JOINT_DELTA)
            if scale > 1:
                targets[t] = previous + delta / scale
            previous = targets[t]
        grip = (actions[:, NUM_JOINTS] > ROBOTIQ_CLOSED / 2).astype(np.float64)
        if STOP_ON_CLOSE and not closed and grip.any():
            # The chunk ends at the close; the robot holds it until the next answer, planned from the settling grasp.
            end = int(np.argmax(grip)) + 1
            targets, grip = targets[:end], grip[:end]
        self._closed = bool(grip[-1])
        return {JOINT_POSITION: targets, GRIP: grip}


class MolmoBotModel(Model):
    def __init__(
        self,
        checkpoint: str,
        *,
        pick_side: bool,
        image_width: int,
        image_height: int,
        compress_images: bool,
        jpeg_quality: int,
    ):
        from olmo.models.molmobot.inference_wrapper import SynthManipMolmoInferenceWrapper  # noqa: PLC0415

        logger.info('Loading MolmoBot checkpoint %s', checkpoint)
        self._agent = SynthManipMolmoInferenceWrapper(checkpoint_path=checkpoint, num_flow_steps=FLOW_STEPS or None)
        logger.info('Flow steps: %d (MOLMOBOT_FLOW_STEPS=%d)', self._agent.num_flow_steps, FLOW_STEPS)
        self._batcher = ActionBatcher(self._agent, PICK_MAX_BATCH if PICK_CHECKPOINT or PICK_DELTA else MAX_BATCH, *self._load_experts())
        self._pick = None
        if PICK_DELTA:
            logger.info('Loading the pick checkpoint as the main one plus %s', PICK_DELTA)
            agent = delta_pick_agent(self._agent, PICK_DELTA)
            logger.info('The pick checkpoint holds %.2f GiB of its own tensors, %.2f GiB of difference digits and '
                        '%.2f GiB of low-rank differences', agent.delta.own_bytes / 2**30,
                        agent.delta.digit_bytes / 2**30, agent.delta.lowrank_bytes / 2**30)
        elif PICK_CHECKPOINT:
            logger.info('Loading the pick checkpoint %s', PICK_CHECKPOINT)
            agent = SynthManipMolmoInferenceWrapper(checkpoint_path=PICK_CHECKPOINT, num_flow_steps=FLOW_STEPS or None)
            # MolmoBot-DROID and MolmoBot-Img-DROID have the same vision backbone and token embedding (0.83B parameters,
            # 1.7 GB in bf16); without sharing them the two models and the batches do not fit in 24 GB.
            logger.info('The pick checkpoint shares %.2fB parameters', share_parameters(self._agent.model, agent.model) / 1e9)
        if PICK_DELTA or PICK_CHECKPOINT:
            # The shared graphs run the flow loop with the main model's settings.
            ours, theirs = (
                (a.num_flow_steps, a.model.config.states_mode) for a in (agent, self._agent)
            )
            if ours != theirs:
                raise ValueError(f'The pick checkpoint flows differently (steps, states mode): {ours} vs {theirs}')
            self._pick = (agent, ActionBatcher(agent, PICK_MAX_BATCH, flow=self._batcher._flow))
        if TOKEN_TABLE:
            import gc  # noqa: PLC0415
            import torch  # noqa: PLC0415

            gc.collect()
            torch.cuda.empty_cache()  # The join needs its 744 MiB once; loading leaves garbage behind (see below).
            models = [self._agent.model] + ([self._pick[0].model] if self._pick else [])
            joined = join_token_tables(*models)
            gc.collect()
            torch.cuda.empty_cache()
            logger.info('Token tables joined: %.2f GiB looked up without the per-call copy (%d models), %.2f GiB '
                        'allocated now', joined / 2**30, len(models), torch.cuda.memory_allocated() / 2**30)
        if GPU_MEMORY_FRACTION > 0:
            import gc  # noqa: PLC0415
            import torch  # noqa: PLC0415

            # Loading leaves tensors behind that only a collection frees (17.3 GiB allocated right after both loads,
            # 12 GiB once settled: hybrid fit test 2); the cap must come after they are gone.
            before = torch.cuda.memory_allocated()
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            total = torch.cuda.get_device_properties(0).total_memory
            allocated, reserved = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
            torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION)
            # A warning so that it shows in logs that keep only warnings (probe/loadgen.py).
            logger.warning('GPU memory capped at %.0f%% (%.2f GiB): %.2f GiB allocated after loading, %.2f GiB after '
                           'collecting (%.2f reserved)', GPU_MEMORY_FRACTION * 100, GPU_MEMORY_FRACTION * total / 2**30,
                           before / 2**30, allocated / 2**30, reserved / 2**30)
            if allocated > GPU_MEMORY_FRACTION * total:
                logger.warning('The models alone (%.2f GiB) exceed the cap: generation will fail', allocated / 2**30)
        self._pi05 = None
        if PI05_WS:
            self._pi05 = Pi05Policy(PI05_WS)
            logger.info('Waiting for the pi0.5 subprocess at %s (routes: %s)', PI05_WS, PI05_ROUTE)
            logger.info('Grip rules (serving-v36c): follow the plan under the step cap %s (tolerance %.3f rad), pi0.5 open '
                        'debounce %d steps', 'on' if GRIP_FOLLOW else 'off', GRIP_FOLLOW_TOL, PI05_OPEN_DEBOUNCE)
            logger.info('pi0.5 loop (serving-v36f): horizon %d steps (0=full), step-cap reference %s, scope %s',
                        PI05_HORIZON, 'actual joints' if SAFE_ACTUAL_REF else 'last target', PI05_SCOPE)
            logger.info('Simulated lab sessions (serving-v37): cap and clip %s, MolmoSpaces lab tasks %s, debounce on the '
                        'whole plan %s', SIM_LAB_CAP, SIM_LAB_MOLMO, 'on' if PI05_DEBOUNCE_FULL else 'off')
            if PI05_CLOSE_REAL:
                logger.info('pi0.5 connections (serving-v37g): closed when their session ends, real-arm sessions too')
            else:
                logger.info('pi0.5 connections (serving-v37e): closed when their session ends; real-arm sessions keep theirs')
            started = time.monotonic()
            conn, meta = self._pi05.connect(PI05_WAIT_SEC)
            chunk = self._pi05.infer(conn, self._pi05.warm_observation(), 600.0)
            conn.close()
            logger.info('pi0.5 ready after %.0f s: chunk %s, server %s', time.monotonic() - started, chunk.shape, str(meta)[:200])
        self._side_weights = np.load(SIDE_WEIGHTS) if pick_side else None
        cameras = (*EXTERIORS, WRIST_IMAGE) if pick_side else (EXTERIOR_IMAGE, WRIST_IMAGE)
        self._stack_args = {
            'cameras': cameras,
            'image_width': image_width,
            'image_height': image_height,
            'compress_images': compress_images,
            'jpeg_quality': jpeg_quality,
        }
        super().__init__(metadata={'type': 'molmobot', 'checkpoint_id': os.path.basename(checkpoint.rstrip('/'))})

        logger.info('Warming MolmoBot before binding listeners')
        tasks = ['pick up the object']
        if self._pick is not None:  # The pick task warms the pick checkpoint; this one warms the main checkpoint.
            tasks.append('put the object in the bowl')
        if self._batcher.has_expert(ARTICULATION_EXPERT):
            tasks.append('open the drawer.')
        batchers = [self._batcher] + ([self._pick[1]] if self._pick is not None else [])
        for batcher in batchers:
            batcher._recorded = []
        for task in tasks:
            session = self.prepare_session({})
            state = np.zeros(NUM_JOINTS + 1, dtype=np.float32)
            state[NUM_JOINTS] = 2 * ROBOLAB_GRIP_BELOW  # MolmoSpaces' resting reading: a zero would warm pi0.5 instead.
            observation = {
                STATE: state,
                TASK: task,
                **{camera: np.zeros((image_height, image_width, 3), dtype=np.uint8) for camera in cameras},
            }
            for _ in range(2):  # The first call reads one frame per camera, later calls read two.
                result = session.infer(observation)
            # An RTC chunk runs until the next answer replaces it, so its length varies (a close ends it early). In hold
            # mode the second call answers a hold, PICK_HOLD_STEPS long for a pick that did not close, and a close
            # ends a move early; neither is longer than a move.
            shape = result[JOINT_POSITION].shape
            longest = max(EXECUTE_HORIZON, MOVE_STEPS) if LEAD_STEPS > 0 else EXECUTE_HORIZON
            if shape[1:] != (NUM_JOINTS,) or not (0 < shape[0] if RTC else 0 < shape[0] <= longest):
                raise ValueError(f'Unexpected action chunk shape {result[JOINT_POSITION].shape}')
        started = time.monotonic()
        generations = sum(batcher.warm_batches() for batcher in batchers)
        # A warning so that it shows in logs that keep only warnings (probe/loadgen.py).
        logger.warning('Warmed %d batches in %.0f s: %d flow graphs', generations, time.monotonic() - started,
                       self._batcher.flow_graphs())
        logger.info('MolmoBot is warm')

    def _load_experts(self) -> tuple[dict, dict]:
        """The alternative action experts and the LLM adapters that go with them, by name."""
        import torch  # noqa: PLC0415

        if not os.path.exists(ARTICULATION_EXPERT):
            return {}, {}
        logger.info('Loading the articulation action expert %s', ARTICULATION_EXPERT)
        state = torch.load(ARTICULATION_EXPERT, map_location='cpu', weights_only=True)
        adapters = {}
        if 'lora_scale' in state:
            adapters[ARTICULATION_EXPERT] = LoraAdapters(self._agent.model, state)
            state = {k.removeprefix('action_expert.'): v for k, v in state.items() if k.startswith('action_expert.')}
        expert = copy.deepcopy(self._agent.model.action_expert)
        expert.load_state_dict(state, strict=True)
        return {ARTICULATION_EXPERT: expert.eval()}, adapters

    def prepare_session(self, params: dict) -> MolmoBotSession:
        return MolmoBotSession(
            self._agent, self._batcher, client_stack(**self._stack_args), self._side_weights, self._pick, self._pi05
        )

    def close(self) -> None:
        del self._agent


# serving-v37e: the open-file limit and the logs of a long-lived seat. Docker starts a container with a soft limit of
# 1024 open files (our gate container: soft 1024, hard 524288); the platform's limits are unknown. The soft limit
# is raised to OPEN_FILES (or the hard limit, if lower). On EMFILE, asyncio logs a traceback for every pending accept
# (2047 a second in the CPU repro); those records pass once per RATE_LIMIT_SEC. Every RESOURCE_LOG_SEC (0: never) a
# line records the open files, threads and resident memory of this process.
OPEN_FILES = 65536
RATE_LIMIT_SEC = 30.0
try:
    RESOURCE_LOG_SEC = float(os.environ.get('MOLMOBOT_RESOURCE_LOG_SEC') or '300')
except ValueError:
    RESOURCE_LOG_SEC = 300.0


class RateLimitFilter(logging.Filter):
    """Passes one record whose message contains `text` per `every` seconds, with the count of those it dropped."""

    def __init__(self, text: str, every: float):
        super().__init__()
        self._text, self._every, self._last, self._dropped = text, every, -math.inf, 0
        self._lock = threading.Lock()

    def filter(self, record: logging.LogRecord) -> bool:
        if self._text not in str(record.msg):
            return True
        with self._lock:
            now = time.monotonic()
            if now - self._last < self._every:
                self._dropped += 1
                return False
            dropped, self._dropped, self._last = self._dropped, 0, now
        if dropped:
            record.msg = f'{record.msg} [and {dropped} more like it in the last {self._every:.0f} s]'
        return True


def open_files() -> int:
    try:
        return len(os.listdir('/proc/self/fd'))
    except OSError:
        return -1


def resident_mib() -> float:
    try:
        with open('/proc/self/statm') as statm:
            return int(statm.read().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 2**20
    except (OSError, ValueError, IndexError):
        return -1.0


def harden_process() -> None:
    """The soft open-file limit raised, asyncio's EMFILE tracebacks rate limited, and the resource line started
    (serving-v37e). None of it changes an answer."""
    import resource  # noqa: PLC0415

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = OPEN_FILES if hard == resource.RLIM_INFINITY else min(hard, OPEN_FILES)
    if soft != resource.RLIM_INFINITY and soft < target:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        except (ValueError, OSError) as error:
            logger.warning('The open-file limit stays %d: %s', soft, error)
    # A warning so that it shows in logs that keep only warnings.
    logger.warning('Open-file limit %d (soft was %d, hard %d), %d open now (serving-v37e)',
                   resource.getrlimit(resource.RLIMIT_NOFILE)[0], soft, hard, open_files())
    logging.getLogger('asyncio').addFilter(RateLimitFilter('out of system resource', RATE_LIMIT_SEC))
    if RESOURCE_LOG_SEC > 0:
        def report() -> None:
            while True:
                time.sleep(RESOURCE_LOG_SEC)
                logger.info('Resources (serving-v37e): %d open files, %d threads, %.0f MiB resident', open_files(),
                            threading.active_count(), resident_mib())

        threading.Thread(target=report, name='resource-log', daemon=True).start()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default=os.environ.get('MOLMOBOT_CHECKPOINT', '/opt/molmobot-ckpt'))
    parser.add_argument(
        '--single-exterior',
        dest='pick_side',
        action='store_false',
        help='Read image.exterior alone, as the left shoulder camera, for an eval that serves no right shoulder camera.',
    )
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--image-width', type=int, default=640)
    parser.add_argument('--image-height', type=int, default=360)
    parser.add_argument('--no-compress-images', dest='compress_images', action='store_false')
    parser.add_argument('--jpeg-quality', type=int, default=DEFAULT_JPEG_QUALITY)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    try:
        harden_process()
    except Exception:  # noqa: BLE001  (best effort: nothing in it may stop the model from loading)
        logger.exception('serving-v37e: process hardening failed; serving without it')

    def load() -> MolmoBotModel:
        return MolmoBotModel(
            args.checkpoint,
            pick_side=args.pick_side,
            image_width=args.image_width,
            image_height=args.image_height,
            compress_images=args.compress_images,
            jpeg_quality=args.jpeg_quality,
        )

    server = ConcurrentModelServer(load, auth_token=os.environ.get('AUTH_TOKEN'))
    server.serve([WebsocketWire(served_address=ServedHostPort(host=args.host, port=args.port))])


if __name__ == '__main__':
    main()
