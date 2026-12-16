"""The grip switches, the lab-scene switches and the connection switch as the image's own environment gives them (run
without overriding them). CPU only."""
import logging, os, sys
logging.disable(logging.CRITICAL)
sys.path.insert(0, '/tmp/srv')
from molmobot_serving import server as S
print('environment:', {k: os.environ.get(k) for k in ('MOLMOBOT_GRIP_FOLLOW', 'MOLMOBOT_PI05_OPEN_DEBOUNCE', 'MOLMOBOT_GRIP_FOLLOW_TOL', 'MOLMOBOT_GRIP_ROUTE')})
assert S.GRIP_FOLLOW is True and S.PI05_OPEN_DEBOUNCE == 2 and abs(S.GRIP_FOLLOW_TOL - 0.02) < 1e-9, (S.GRIP_FOLLOW, S.PI05_OPEN_DEBOUNCE, S.GRIP_FOLLOW_TOL)
print('PASS (image switches: grip follow %s, tolerance %.3f rad, pi0.5 open debounce %d steps)' % (S.GRIP_FOLLOW, S.GRIP_FOLLOW_TOL, S.PI05_OPEN_DEBOUNCE))
# v37e: the five switches of the simulated lab scenes (Dockerfile, second last ENV block).
lab = (S.PI05_SCOPE, S.PI05_HORIZON, S.SAFE_ACTUAL_REF, S.PI05_DEBOUNCE_FULL, S.SIM_LAB_CAP)
assert lab == ('sim_lab', 8, True, True, 'clip'), lab
print('PASS (lab switches: scope %s, horizon %d, measured-joint reference %s, debounce on the whole plan %s, cap %s)' % lab)
# v37g: real-arm sessions close their pi0.5 connection when they end (Dockerfile, last ENV block).
assert S.PI05_CLOSE_REAL is True, S.PI05_CLOSE_REAL
print('PASS (real-arm sessions close their pi0.5 connection: %s)' % S.PI05_CLOSE_REAL)
