# Two policies behind one port: team Chans in the Nebius x Positronic Physical AI Competition

Published 16 December 2026, updated 20 December with the finale result (section 6.4). Entries closed on
13 December.

**In one minute**

- One Docker image runs two public policies and picks one per episode from the first observation: MolmoBot for the
  MolmoSpaces standard tasks, pi0.5 for RoboLab, the lab scenes and the real arm.
- No model was trained for it. Its pi0.5 weights are a weighted average of two public checkpoints, 0.75 of the
  PolaRiS checkpoint and 0.25 of the stock one (section 4.2).
- On the board it scored 0.650 Combined, fourth of 69 at the close. That was the third of three draws of the final
  image (0.642, 0.615 and 0.650). The organisers' final simulation run on unpublished tasks gave it 0.570, the
  third-highest Total of the 14 finalists.
- In the finale on the real Franka it solved 29 of 53 episodes and left in an earlier robot round. On the same
  tasks, the other finalists' success rates predict 32.6 (section 6.4).
- The final image is on Docker Hub by digest, and a rebuild from this repository matched it file for file
  (section 9).

## 1. Summary

The competition scores one Docker image in simulation and, for the finalists, on a real Franka arm. In its final
form the simulated score has four parts: standard tasks and lab-scene tasks, in MolmoSpaces and in RoboLab. The lab
scenes copy the organisers' real robot cell. The image gets one 24 GB GPU slice with a quarter of the card's compute,
serves up to 12 sessions at once, and must answer every call within 15 seconds.

No single public model was good at everything. On the first stage-2 board the pi0.5 DROID baseline scored 0.21 on
MolmoSpaces and 0.48 on RoboLab, while MolmoBot, which was trained only on MolmoSpaces data, scored 0.68 on
MolmoSpaces in our image. On the organisers' 120-task RoboLab check, MolmoBot scored 0.22 against pi0.5's 0.43.

Our entry therefore runs two policies in one container and picks one per episode:

| Environment | Policy | How the episode is recognised |
|---|---|---|
| MolmoSpaces, standard tasks | MolmoBot-DROID with our serving layer, plus a second MolmoBot checkpoint for pick-only tasks | first gripper reading 0.003592 |
| RoboLab, standard tasks | pi0.5 DROID joint-position policy in a subprocess | first gripper reading 0, arm at RoboLab's home |
| Lab scenes of both simulators | the same pi0.5, planning again every 8 steps, with a joint-limit clip and no step cap | the one fixed start pose of every lab scene, arm still |
| Real Franka | the same pi0.5, with a per-command step cap and a joint-limit clip | first gripper reading 3/255, or the real arm's home pose |

No model was trained for the final image. Its pi0.5 weights are a weighted average of two public checkpoints
(section 4.2). Everything else described here is serving: how observations are timed, how action chunks are played,
how two models share 24 GB, and how the server stays inside the latency limit.

Results on the board:

| Stage | Image | What changed | MolmoSpaces | RoboLab | Combined |
|---|---|---|---|---|---|
| Stage 1, first submission | stock pi0.5 | | 0.169 | | |
| Stage 1, best | v27 | MolmoBot with our serving layer | 0.719 | | |
| Stage 2, first set | v35d | pi0.5 added for RoboLab | 0.684 | 0.436 | 0.560 |
| Stage 2, final set | v35n | real-session safety hardened | 0.552 | 0.456 | 0.504 |
| Stage 2, final set | v36b | PolaRiS pi0.5 checkpoint (section 4.2) | 0.543 and 0.648 | 0.492 and 0.499 | 0.518 and 0.573 |
| Stage 2, final set | v36c | grip rules under the step cap | 0.629 | 0.512 | 0.570 |
| Stage 2, final set | v36e | mixed pi0.5 checkpoint | 0.600 and 0.657 | 0.600 and 0.577 | 0.600 and 0.617 |
| Stage 2, final set | v36f | lab scenes: plan every 8 steps, step cap counted from the measured joints | 0.648 | 0.592 | 0.620 |
| Stage 2, final set | v37c | lab scenes: no step cap, clip kept | 0.705, 0.629 and 0.686 | 0.580, 0.577 and 0.619 | 0.642, 0.603 and 0.652 |
| Stage 2, final set | v37d | shorter pi0.5 prompt in simulated sessions | 0.657 | 0.532 | 0.595 |
| Stage 2, final set | v37e | v37c with the connection leak fixed | 0.724 | 0.574 | 0.649 |
| Stage 2, final set | v37g, the final entry | v37e, and real-arm sessions close their pi0.5 connection too | 0.676, 0.638 and 0.657 | 0.607, 0.592 and 0.643 | 0.642, 0.615 and 0.650 |

Rows with several numbers are one image submitted several times, in order. The board keeps each team's latest scored
submission, so the third v37g run is the final entry; at the close it ranked fourth of 69 entries. The second v37c run lost both RoboLab
parts to a server fault (section 8.1); the organisers re-ran those parts, and the row shows the re-run. From v36f on, the real-arm
path is v36e's, unchanged. The pi0.5 baseline scores 0.392 on the final set. The scores of the first and the final set
are not comparable: the final set adds the lab scenes and a stricter success check. Section 7 explains how the spread
between repeats shaped most of our decisions.

In the finale on the real Franka, the final image solved 29 of 53 episodes and left in an earlier robot round. The
organisers' final simulation run on unpublished tasks gave it 0.570, the third-highest Total of the 14 finalists
(section 6.4).

How much each main claim rests on:

| Claim | Evidence | Section |
|---|---|---|
| Neither public model was good at everything | one board or check run per model and simulator | 1 |
| The 0.25 mix beats both parent checkpoints on RoboLab | 3 or 4 local runs of 240 episodes per checkpoint; the weight was chosen on the best mix run | 4.2 |
| The lab-scene switches help | seven board runs of the new serving code against two of the old; about 1.4 standard deviations of one run, likely but not proven | 6.3 |
| The connection fix removes the long-run fault | a 4.5-hour local soak of 5,829 sessions; no server fault in the four board runs since | 8.1 |
| Fine-tuning on our own successes does not transfer | one full and one LoRA fine-tune, each tested on 40 tasks it had not seen | 5.3 |
| The mix helps on the real arm | not tested: the finale ran the mix alone | 6.4 |
| The finale result | 53 episodes in one finale | 6.4 |

## 2. The rules that shaped the design

- **One container for everything.** MolmoSpaces and RoboLab sessions arrive at the same container at the same time, in
  any mix. The finale uses the same image. Both models must be loaded together.
- **The simulator clock runs while the policy computes.** A slow answer is not free. It is time the arm spends
  standing still.
- **One late answer fails the whole submission.** The limit is 15 seconds for a call.
- **The finalists are chosen on tasks nobody has seen.** The organisers said the start pose, the scenes and the camera
  images may differ from the board's. Anything fitted to the board's episodes is worth little.
- **The real robot decides the prizes.**
- **The final entry is the last scored submission, not the best one.** A submission that scores lower replaces a
  better one. From 8 December the board also shows each team's final entry instead of its best run.
- **The finalists' run is long.** After the close the organisers run each final image again on unpublished tasks,
  at least 300 simulator episodes per team. Section 8.1 is about what that length can break.

The evaluation set changed on 25 November. Since then each simulator pools 105 episodes: 50 standard tasks and 55
tasks in lab scenes. The MolmoSpaces standard tasks use a stricter success check that must hold at every step for one
second. A simulator's score is its successes over 105 episodes, except that RoboLab's standard tasks count their mean
subtask score (a partly done task earns part of an episode): RoboLab = (50 x standard mean subtask score + lab
successes) / 105. Combined is the mean of the two simulators. Sections 3 and 5.1 were measured on the earlier set of
320 MolmoSpaces episodes, except where a row says otherwise.

## 3. MolmoSpaces: serving MolmoBot under a running clock

MolmoBot-DROID predicts 16 joint-position targets from two frames taken 8 steps apart, at 15 Hz. A simulator
usually waits for the policy. On the platform the clock keeps running, a call takes 0.3 to 0.7 seconds, and that
changes what works.

### 3.1 The camera

The platform serves two shoulder cameras under the names `image.exterior` and `image.exterior_2`, in random order.
MolmoBot was trained on the left one only. Reading `image.exterior` blindly, the first image scored 0.32 in a local
run where that name held the right camera, against 0.85 on a pick-only set with the left camera.

The server picks the left camera at the first observation with a small linear classifier on a 64 x 36 thumbnail. The
first version used colour features. It was right on 98% of held-out simulated scenes and wrong on all five episodes of
the first real-robot check, because the real room looks nothing like the simulated ones. A version fitted on edge
features, still on simulation only, is right on every real frame we have.

### 3.2 Moving and holding

Three ways of playing chunks were tried on the platform.

| Mode | What it does | Result |
|---|---|---|
| Wait | Play 8 steps, stop, call the model, repeat | 0.416 |
| Continuous | Ask for the next chunk 8 steps early and keep moving | 0.391. Open rose from 1 to 13 of 30 and close from 12 to 23 of 30, but pick-and-place fell from 51 to 26 of 112 |
| Hybrid | Continuous for open and close tasks. For the rest, a chunk planned from a still robot, then a hold that the server answers without the model | 0.572 to 0.719, depending on the refinements below |

Pick-and-place needs a fresh view of the object from a robot that is not moving. Opening and closing furniture is the
opposite: stopping breaks the motion. The first word of the task text selects the mode.

Refinements of the hybrid mode, each one switch in the server:

- **Longer moves.** A move plays 16 planned steps before its hold instead of 8. The two frames stay 8 steps apart.
- **Stride 2.** A move plays every second planned step, so 16 planned steps take 8 commands and the arm covers the
  plan in half the time. The hold that follows is unchanged, and the model call happens during it.
- **Stop on close.** A chunk that closes the gripper ends at the close. The next chunk is planned from the settled
  grasp, not from a lift of fingers that have not caught anything yet.
- **Settle after close.** One step after a close, fingers shut on nothing read 0.70 and fingers on an object 0.58.
  Eight steps later they read 1.00 and 0.65. The call after a close therefore waits one model-free hold.
- **Still-frame fix.** Two identical frames make the model plan to stay still, which keeps the frames identical. When
  no joint has moved since the previous call, the server sends one frame, as on the first call.
- **Short holds for pick-only tasks.** The client keeps the last target until a late answer arrives, so a one-step
  hold stops the arm only for the call itself. Picks that both arms of the A/B solved got 1.2 seconds faster.
  Pick-and-place did not, and keeps the eight-step hold.

### 3.3 A second checkpoint for pick-only tasks

MolmoBot is published in a second, single-frame variant, `allenai/MolmoBot-Img-DROID`, which picks better than the
two-frame checkpoint. Sending pick-only tasks to it was worth about 14 of the 116 pick-only episodes: a hybrid image
without it scored 75 of 116 there, with it 89. On RoboLab it helped pick-only tasks and no others, so only pick-only
tasks go to it.

Two full MolmoBot checkpoints do not fit beside pi0.5. Together they hold 17.3 GiB and pi0.5 holds 8.2 GiB. The
configurations show that the two-frame checkpoint was trained for 50,000 more steps from a step of the run that
produced the single-frame one, so the two are close. We store the pick checkpoint as a difference from the main one:

- The language model's weight differences are quantised to five levels per weight, three weights per byte, with one
  scale per row. Many differences are exactly zero in bf16, so zero is one of the levels.
- The action expert's difference is stored as a rank-128 factorisation.
- A forward pre-hook rebuilds each matrix as main plus difference into one scratch buffer while a pick batch runs.

This costs 1.5 GiB of GPU memory instead of 7.6 GiB. In a closed-loop A/B on 116 local pick episodes the rebuilt
checkpoint solved 86 and the real one 84. The rebuild adds about 90 ms to a pick call, and the episodes both solved
took a median 0.4 seconds longer.

### 3.4 Latency

A call is 224 ms of vision-language backbone plus 12 ms per flow-matching step on our RTX A5000. Batching barely
helps when the GPU is compute-bound: in an earlier load test 2 requests took 589 ms and 4 took 1063 ms.

- **CUDA graphs for the flow loop.** Graphs are captured per batch size and context length at warm-up, with a
  fallback to eager execution if a capture fails in the middle of a run.
- **Five flow steps instead of ten.** A lone call drops from 346 ms to 285 ms. Over 80 local episodes, run twice per
  setting, five steps solved 62 and 62, ten steps 60 and 55.
- **A hidden 744 MiB allocation.** MolmoBot's token embedding concatenates its two tables on every forward pass. That
  is a 744 MiB block and 3 ms per call. Under memory pressure it failed with an out-of-memory error in the middle of
  an episode. The server joins the tables once at load and makes the original parameters views of the joined table.
  The outputs are bitwise equal, and the mixed-load memory peak fell by 682 MiB.
- **Guards.** A call whose chunk has not started generating after 8 seconds, or is still generating after 12, is
  answered with a hold of the current pose. The guard has not fired in any platform log we have. It exists because
  one late answer fails the submission.

### 3.5 Where the time goes

The board publishes every team's replays. We measured how long the wrist camera stays still in 24 pick-and-place
episodes that we and three other top-five teams all solved.

| Team | Pick-and-place duration | of which standing still |
|---|---|---|
| Ours | 21.8 s | 6.9 s |
| Team A | 13.7 s | 0.8 s |
| Team B | 16.8 s | 3.0 s |
| Team C | 15.8 s | 2.1 s |

Our arm moves about as fast as the others while it moves. It loses its time in the stops for model calls: about 10
stops in these episodes, each around half a second. Every failure of every top team is a timeout, and our successes are spread evenly
up to the time limit, so time saved should turn some timeouts into successes. We have not found a way to remove the
stops without losing the fresh, still view that pick-and-place needs.

## 4. RoboLab: pi0.5 behind the same port

### 4.1 Serving

On the organisers' first check, our MolmoBot image scored 0.22 on RoboLab's 120 tasks, and the pi0.5 baseline 0.43.
The hybrid image starts openpi's policy server for `pi05_droid_jointpos` as a subprocess on the loopback interface.
The MolmoBot server proxies routed sessions to it.

- **Memory.** MolmoBot is capped at 13.4 GiB with PyTorch's per-process memory fraction, so a burst splits into
  smaller batches where it would otherwise run out of memory. pi0.5 holds 8.2 to 8.4 GiB. The peak under a mixed load
  of 6 pi0.5 and 6 MolmoBot sessions is 22,561 MiB of the slice's 24,192 MiB.
- **Start order.** pi0.5 starts first. MolmoBot loads, waits for it and warms both before the port opens.
- **Batched pi0.5.** A variant of the openpi server stacks concurrent requests into batches of 1, 2 or 4 and compiles
  all three sizes before the port opens, so no session pays for a compilation.
- **One-step hold after a pi0.5 chunk.** With the 8-step hold we first used, the arm waited 34% of the time. A
  one-step hold stops it only for the call. On 36 local tasks this moved the mean subtask score from 0.344 to 0.507,
  against 0.465 for pi0.5 alone.

### 4.2 A better checkpoint, then a mix of two

The PolaRiS project publishes a pi0.5 DROID joint-position checkpoint: the DROID checkpoint trained for 1,000 more
steps on 90% DROID data and 10% simulated data from its own scenes. Those scenes are not RoboLab's. It has the same
shape as the stock checkpoint, so it is a drop-in replacement.

The local RoboLab comparisons in this section use one fixed set of 40 tasks, 6 episodes each, 240 episodes per run.
The set was drawn at random from the RoboLab tasks outside the 40 of the first stage-2 board. One run takes 13 hours
on our GPU.

| pi0.5 weights | Successes of 240 |
|---|---|
| Stock DROID checkpoint, three runs | 42, 44 and 54 |
| PolaRiS checkpoint, two runs | 56 and 59 |
| PolaRiS with the open-debounce rule of section 6.2, two runs | 61 and 61 |
| 0.75 PolaRiS + 0.25 stock, with the open debounce, four runs | 87, 74, 75 and 86 |

The first two PolaRiS runs agree task by task with a correlation of 0.67. A paired test over the 40 tasks gives
p = 0.036 for PolaRiS against stock. Two of the four mix runs carried a small change that measured as no effect: 75
with the shorter prompt padding of section 5.4, 86 with the start noise of the flow scaled by 0.6. Means: stock
46.7, PolaRiS 59.2 (all four PolaRiS runs, with and without the debounce), mix 80.5. The debounce alone did not
change the score (section 6.2). Each of the 16 pairings of a mix run with a PolaRiS run favours the mix, by 13 to 31.

The idea of averaging the two was not ours. On 29 November we asked Gemini 4 Carbon (Google) to review our plans, and
it proposed two things: this mix, and the shorter pi0.5 prompt of section 5.4.

The two checkpoints differ by 0.67% in relative norm, so they sit in one basin and a weighted average of their
parameters is a valid model. `tools/soup.py` computes `(1 - alpha) PolaRiS + alpha stock` on a CPU in a few minutes.

| alpha | Result |
|---|---|
| 0 (PolaRiS, with the open debounce like the mixes) | 61 of 240 |
| 0.25 | 87 of 240. Against alpha 0: 17 tasks up, 5 down, 18 the same |
| 0.125 | 70 of 240 |
| 0.35 | 72 of 240 |
| 0.5 | Stopped after 22 tasks: 45 of 132, where alpha 0.25 had 55 and alpha 0 had 43 |
| 1 (stock) | 42 of 240 |

The gain is gone at 0.5. At 0.125 and 0.35 one run each gave 70 and 72, below all four runs at 0.25, so we kept
0.25.

We also mixed one part of the model at a time, at alpha 0.25 with the rest left at PolaRiS. The language model alone
solved 65 and 70 of 240, the action expert alone 66, the vision encoder alone 60. The language model gives about 40%
of the full mix's gain over PolaRiS, repeatably; no single part comes close to the full mix.

On the board the mix carried over to the standard RoboLab tasks. That part scored 0.565 to 0.660 over ten runs with
the mix, leaving out the image with the shorter prompt, and 0.515, 0.448 and 0.454 with PolaRiS alone. The lab-scene
part did not move with the weights: 34 and 29 of 55 in v36e's two runs, 28, 30 and 29 with PolaRiS alone.

Why a quarter of the older weights helps this much, we do not know. We see that PolaRiS plans larger steps (2.8% of
its commanded steps exceed 0.15 rad, against 0.5% for the stock checkpoint) and opens the gripper for shorter runs
(a median of 12 steps before a release that advances the task, against 63). The mix may keep PolaRiS's better task
progress with some of the stock checkpoint's steadiness. That is a guess, and we did not test it.

## 5. What did not work

We list these with their numbers because most of our time went here.

### 5.1 MolmoSpaces

| Change | Result |
|---|---|
| Continuous execution for all tasks | Pick-and-place fell from 51 to 26 of 112 |
| Real-time chunking, blending a new chunk into the running one at 1.4 times plan speed | 65 against 76 of 116 picks, and slower successes |
| Halving the flow-matching noise scale | 57 against 63 of 106, open 1 of 10 |
| LoRA fine-tune of MolmoBot on 7,528 scripted pick demonstrations | 55 against 85 of 116. The base model already fits these demonstrations |
| Latching a grasp until the object is lifted | Doubled RoboLab picks from 2 to 4 of 18 but cost MolmoSpaces picks, 158 to 145 of 232. Kept for RoboLab starts only |
| Removing the 1.5 rad/s joint speed cap | 60 against 60 of 80 |
| The same on the 57 hardest pick episodes of the final set, where 9 of 21 platform successes ended in the last quarter of the time limit | 26 against 22 of 57, with 14 episodes gained and 10 lost. The episodes both solved took 15.2 against 15.0 seconds, so nothing got faster |
| Stride 3 | 55 against 60 of 80 |
| Three flow steps | 60 against 60 of 80 |

### 5.2 RoboLab

Where pi0.5 fails: of 194 failed episodes in one 240-episode run of the stock checkpoint, the arm never grabbed a
target in 28, grabbed one and made no further progress in 89, and made partial progress in 66; the other 11 were in
tasks whose progress record has no grab step. Objects that were
lifted and then lost: 155 slipped out of a gripper that was commanded closed, and 105 were released by the policy. An
earlier, smaller classification of ours had blamed the choice of the wrong object. That was overstated. Holding and
carrying lose more episodes than selection does.

Each of the following was one change, paired with the same reference run on the same tasks.

| Change | Successes against the reference | Mean subtask score |
|---|---|---|
| The task's longer, more specific instruction as the prompt | 12 against 12 | 0.323 against 0.346 |
| Play 8 of the 15 steps of each chunk, as openpi's DROID example does | 11 against 12 | 0.328 against 0.323 |
| End a chunk at the gripper close | 7 against 12 | 0.317 against 0.330 |
| The other shoulder camera | 13 against 12 | 0.367 against 0.323. On the platform 0.407 and 0.420 against 0.436 |
| A crop of the exterior image around the table | 0 of 13 on wrong-object tasks | stopped early |
| The medoid of four sampled chunks | 7 against 10 | 0.260 against 0.307 |
| Play chunks without stopping, fetching the next plan 8 steps ahead and blending its first 2 targets (6 tasks, 36 episodes) | 3 against 17 | 0.249 against 0.620 |

None of them helped. The last one lost on all six tasks. With the plan fetched ahead, every chunk the arm plays is
the second half of a plan made from a view about half a second old. The board's replays suggest why other teams score higher on RoboLab. Four of the top six have
success sets that resemble the GR00T N1.7 baseline's more than pi0.5's, and they solve the tasks that sort red
objects into a bin, which pi0.5 misses. A third model does not fit in our 24 GB.

### 5.3 Fine-tuning pi0.5 on its own successes

We fine-tuned pi0.5 on the successful episodes of our own local RoboLab runs, twice.

| Run | On the 40 tasks its training episodes came from | On 40 other RoboLab tasks |
|---|---|---|
| Full fine-tune, 194 successful episodes, 5,000 steps | 73 against 46 of 240 | 63 against 72 of 240 |
| LoRA, 329 successful episodes, 4,000 steps | not run | 34 against 42 of 240 |

Each cell is the fine-tuned model against the stock checkpoint. The LoRA run was trained on episodes from 80 tasks
and tested on the 40 tasks of section 4.2.

The full fine-tune looked like our largest gain until we ran it on tasks it had not seen. There it was worse than the
stock checkpoint, with 8 tasks up and 10 down. The finalists are re-run on unseen tasks, so we did not ship it. Half
of the 40 training tasks had no successful episode to learn from, and the training set was skewed to a few easy tasks.

The held-out run cost 21 hours of our only GPU. It was the most useful measurement of the season.

After both full runs we found a bug in our training setup. The policy's action vector is padded from 8 to 32 values,
and the stock checkpoint expects -1 in the padded values after normalisation. Our targets held 0 there, so a large
part of the training went into relearning 24 values that serving throws away: the stock checkpoint's loss on our data
was 5.75 with 0 and 0.055 with -1. The LoRA run had the fix and was still worse on unseen tasks. A full fine-tune with
the fix needs a rented GPU (the first run used 77.7 GB of GPU memory) and was never run.

### 5.4 A faster pi0.5 call that we did not ship

openpi pads every prompt to 200 tokens. The longest of the 388 task texts we have seen is 64 tokens. Padding to 96
makes a lone pi0.5 call 19% faster (147 to 119 ms) and a batch of four 31% faster (378 to 262 ms). The outputs are
not bit-equal to the stock path, but they differ less than the stock path differs from itself between batch sizes,
and no gripper decision changed in 360 test calls. A later 13-hour local run with it solved 75 of 240, inside the
spread of the mix runs. We then tried it on the board in simulated sessions only (v37d), together with leaving out
the masked third image. The RoboLab standard part fell to a mean subtask score of 0.517, against 0.658 and 0.660
for the same serving code without it. Two tasks that every earlier run of the mix had solved went to zero. We dropped
it the same day: the faster calls did not buy successes.

## 6. The real robot

The organisers ran the top teams' images on a real Franka twice during the season and sent each team its recordings.

| Check | Our image | Our result | All teams | Public models |
|---|---|---|---|---|
| 2 November submissions, 5 tasks | MolmoBot | 2 of 5 | 5 of 45 | |
| 10 November submissions, 10 tasks, 3 episodes each | MolmoBot | 3 of 30, 4 safety stops | 10 of 300, 33 safety stops | 21 of 50, on 9 of the tasks |

What the recordings showed, and what we changed:

- **The wrong camera.** The colour-based classifier of section 3.1 chose the mirrored camera in all five episodes of
  the first check.
- **Commands past the joint limits.** In one episode joint 7 was commanded 0.54 rad beyond its limit for 200
  commands, and a single step jumped 1.04 rad. The simulated arm reaches past the real Panda's limits, so simulation
  never taught the policy to respect them.
- **Speed.** Stride 2 had doubled the commanded joint speed since the first check.

The server now clips every target to the joint limits with a 0.02 rad margin and caps the step between consecutive
commands at 0.15 rad. A cut step keeps its direction, so a jump becomes a ramp. A first gripper reading that is
missing or not a number is answered with an empty chunk, so the arm gets no command at all.

These limits apply to real sessions only. When we first applied the clip to every session, it fired in 77 of 320
simulated MolmoSpaces sessions, mostly open and close tasks, and those task texts scored 0.43 against 0.55 before.

Since the second check the real robot is routed to pi0.5. MolmoBot was trained in simulation only and solved 3 of 30.
The public DROID-trained models solved 21 of 50 on the same arm.

From late November teams could run their own image on the organisers' arm for platform credits. We ran each
candidate on the same two tasks, two episodes each.

| Image | pi0.5 weights | Result | Episode durations |
|---|---|---|---|
| v35n | stock | 4 of 4 | 13 to 16 s |
| v36b | PolaRiS | 4 of 4 | 13 to 49 s |
| v36c | PolaRiS, with the grip rules of section 6.2 | 4 of 4 | 16 to 26 s |
| v36e | mix | 4 of 4 | 15 to 25 s |

Four episodes on two tasks are a check that the image moves the arm sensibly and safely. They say little about its
success rate. On 7 December we spent the competition credits on a longer rehearsal of v36e: the ten tasks of the
organisers' November check, one episode each, 90 seconds per episode. Seven were judged a success, with no safety
stop; on the same tasks our November entry had solved 3 of 30. The final entry v37g sends the real arm the same
commands as v36e (section 6.3); it only closes the pi0.5 connection when a real-arm session ends (section 8.1).
Neither v37e nor v37g has run on the real arm.

### 6.1 Telling the three environments apart

The first images recognised RoboLab by its start pose, and the real robot by the home pose seen in the checks. After
the organisers warned that hidden tasks may start elsewhere, we looked for a signal that belongs to the environment
and not to the task. The first gripper reading is one.

| Environment | Recorded sessions | First gripper reading |
|---|---|---|
| Real Franka with Robotiq | 35 | 0.011765, which is 3/255 |
| MolmoSpaces | 3,357 | 0.003592 |
| RoboLab | 742 | 0 |

The reading decides. The start pose is used only for a reading that is none of the three. With pose rules alone, a
MolmoSpaces episode that happened to start near RoboLab's home would have gone to pi0.5, and a real arm that started
away from its usual home would have gone to MolmoBot without the safety limits.

The lab scenes of the final evaluation set copy the real cell closely enough that our server takes them for the real
robot. MolmoSpaces lab sessions report the real gripper's first reading, and RoboLab lab sessions start at the real
arm's home pose. Both go to pi0.5, and up to v36e they ran with the real arm's step cap and joint clip on. That is
110 of the 210 board episodes. We did not plan this, and we never measured MolmoBot in the MolmoSpaces lab scenes.
It meant that the real-robot safety also shaped the simulated score, which sections 6.2 and 6.3 are about.

The harness also sends a text field that names the simulator, and it is empty on the real robot. We learned of it
late and did not use it: a field the harness fills could change, and section 6.3 found a signal in the observations
themselves.

### 6.2 The gripper under the step cap

The first version of the step cap put a chunk's gripper change off to the next chunk whenever any step of the chunk
was cut. With the stock pi0.5 checkpoint that was rare: about 2 put-offs per lab session. PolaRiS plans larger steps,
and one platform log of v36b showed 884 put-offs in 38 lab sessions, about 23 per session. The gripper rarely closed
when the policy wanted it to.

The final image uses two rules instead.

- **Follow.** The joint commands are exactly what the cap produced before. The gripper follows the plan at each step
  where the capped arm is within 0.02 rad of the planned pose, and keeps its last value otherwise. A grip change is
  put off only when the arm never reaches the plan within the chunk. In a local run with the cap forced on, 650
  chunks had both a grip change and a cut step: the grip changed as planned in 539, later in the same chunk in 101,
  and was put off in 10.
- **Open debounce.** PolaRiS often opens the gripper for one or two steps in the middle of a grasp. An open run of at
  most two steps after a closed step stays closed. In a paired run this removed all 852 such blips and all 140
  object losses that followed one within 20 frames. The score did not change, 61 against 59 of 240: the blips
  were a symptom of failing episodes more than their cause. We kept the rule because it removes pointless
  gripper motion on the real arm.

On the board, the MolmoSpaces lab part went from 28 and 31 of 55 to 35 with these rules. The RoboLab lab part did
not move. On the real arm the cap rarely engages at all: 0 to 3 capped steps per episode in the last two checks,
against about 76 per simulated MolmoSpaces lab session. These rules matter for the simulated lab scenes far more
than for the robot.

### 6.3 Lab scenes, told apart from the real arm

Four days before the close, the lab parts were where we lost to the top two teams. From the public replays aligned
by task text, they solved 45 and 43 of the 55 MolmoSpaces lab episodes against our 35, and 34 and 36 of the 55
RoboLab ones against our 29: 15 more of the 110 lab episodes each, about 0.07 Combined. Every failed lab episode of ours ran to the time
limit with the arm still moving. The tasks we missed and they solved are drawer closing, taking objects out of
containers, flipping and compound instructions, which the public pi0.5 rarely solves either. That is model capability,
and there was no time to train it. What serving could still change was the real-arm safety that the lab scenes ran
under.

Reading the recordings again, we found what we had missed for two weeks, since the lab scenes arrived on 25 November. All 110 lab sessions of one run, in both
simulators, start at one joint vector, `[-0.029, -0.267, -0.052, -1.645, -0.054, 1.579, 0.089]`, with joint
velocities exactly zero. Real sessions start at 26 distinct poses, 0.05 to 0.125 rad from the real home, with
velocity noise of 0.0007 to 0.009. The nearest recorded real start is 0.044 rad from the lab pose, 88 times the
tolerance we use. A session that starts at that pose is a simulated lab scene; anything else keeps the v36e path.

Each lab change below is a switch that acts only in such sessions. The v37e and v37g rows add the leak fix of
section 8.1, which changes no answer: v37e applies it to every session except real-arm ones, v37g to every session. A CPU test replays 4,735 starts (4,659 recorded, 61 of them real, and 76 synthetic)
and checks that with the switches on every non-lab start gets the same route, cap, clip and answer as v36e.

| Image | Switches in lab scenes | Combined | Lab successes of 110 (MolmoSpaces + RoboLab) |
|---|---|---|---|
| v36e | none | 0.600 and 0.617 | 32 + 34 and 35 + 29 |
| v36f | pi0.5 plays the first 8 of its 15 steps, then plans again; the step cap counts from the measured joints | 0.620 | 36 + 31 |
| v37c | as v36f, plus no step cap (the joint clip stays), and the open debounce of section 6.2 runs over the whole plan before the cut | 0.642, 0.603 and 0.652 | 38 + 28, 37 + 31 and 37 + 32 |
| v37e | as v37c, plus the fix of section 8.1 | 0.649 | 43 + 32 |
| v37g | as v37e, with the fix extended to real-arm sessions | 0.642, 0.615 and 0.650 | 37 + 34, 34 + 32 and 36 + 36 |

v36f alone did nothing we could measure, and its MolmoSpaces lab successes took longer, a median 37.8 seconds
against 26.0. In v36e the cap had cut the first step of 22% of the MolmoSpaces lab chunks and 35% of the RoboLab
ones, and counting it from the measured joints barely reduced the cuts. With the cap lifted, MolmoSpaces lab
successes rose from 35 and 32 to between 34 and 43 (38, 37, 37, 43, 37, 34 and 36 over seven runs), and their median
time came back to 27.5 seconds. RoboLab lab went from 29 and 34 to between 28 and 36. v37c, v37e and v37g send the
same actions in simulation, so their seven runs measure one serving code: Combined mean 0.636 against 0.609 for
v36e's two. The gain is about 1.4 standard deviations of a single run, so we call it likely, not proven.

The 8-step horizon did not help on RoboLab's standard tasks (section 5.2). In the lab scenes it did not hurt, and it
re-decides the 27% (MolmoSpaces) and 37% (RoboLab) of grip changes that fall at steps 9 to 15 of a plan
with a fresh view. We kept it there and nowhere else.

The real-arm path is unchanged, so the rehearsal of section 6 still describes it. The lab switches rely on the fixed
start pose of the published lab scenes. If the unpublished tasks start their lab scenes elsewhere, those sessions get
the v36e path. In v37g they also close their pi0.5 connection when they end (section 8.1).

### 6.4 The finale

From 15 to 17 December the organisers ran each finalist's final image on their Franka, in rounds. A run counted as
a success when the robot finished the task within 2 minutes. Teams that left in an earlier round ran 12 to 76
episodes; the six teams of the last rounds ran about 180 each. The organisers publish every episode with its three
camera views: [our 53 episodes](https://app.positronic.ro/v/I8JQ_WVdVaUOMwkCXchWiA/). The
[project page](https://kcsgoodboy.github.io/projects/phail-two-policies/) shows all 53 side by side at 6x speed.

Our image solved 29 of 53 (55%, Wilson 95% interval 41 to 67%) and left in an earlier round. The operators labelled
the other 24 as 14 failures, 7 out of time and 3 safety stops. The successes took 9 to 84 seconds, a median of 21;
one took longer than a minute.

Each of our 17 tasks also ran for other finalists in the same early rounds (their first 53 episodes), 12 to 60
times. Their pooled success rate on each task gives what an average finalist would have scored on our 53 episodes:

| Task | Ours | Expected from the other finalists | Their success rate |
|---|---|---|---|
| Remove the pen from the storage box and put it on the table | 1 of 4 | 3.2 | 79% of 48 |
| Remove the pen from the cup and put it on the storage box | 1 of 4 | 2.3 | 58% of 48 |
| Place the fork in the cup | 1 of 4 | 2.1 | 53% of 49 |
| Remove the spoon from the drawer | 2 of 4 | 3.0 | 76% of 46 |
| Put the bowl in the open drawer | 2 of 5 | 2.8 | 57% of 60 |
| Pick up the marker from the book and put it in the box | 0 of 4 | 0.4 | 10% of 48 |
| Put the orange cup inside the blue cup and then put the yellow cup inside the orange cup | 2 of 4 | 1.7 | 42% of 48 |
| Pick up the spoon from the basket and put it on the table | 4 of 4 | 3.7 | 92% of 48 |
| Put the marker in the bowl | 3 of 3 | 2.5 | 83% of 36 |
| Put the spoon in the bowl | 3 of 4 | 2.4 | 60% of 48 |
| Pick up the spoon and put it on the table | 4 of 4 | 3.2 | 79% of 48 |
| Put the spoon in the basket | 4 of 4 | 2.8 | 71% of 48 |
| Five tasks run once: flip over the plate, move the pen to the right, pick up the spoon from the bowl and put it in the cup, move the mug forward, put the fork in the bowl | 2 of 5 | 2.4 | 48% of 60 |
| All 53 | 29 of 53 | 32.6 | |

We had 3.6 fewer successes than expected, about 1.1 standard deviations if episodes are independent. The first
four rows lost 5.7 against expectation, more than the whole gap; the spoon tasks won some of it back. Three of those
four rows take an object out of a container, the kind of task we also missed in the simulated lab scenes
(section 6.3).

**Simulation did not predict the robot.** Across the 14 finalists, the Spearman correlation of the real-robot
success rate with the organisers' final simulation run is -0.36 (permutation p 0.20), and with the board Total at
the close -0.16 (p 0.58). Our image had the third-highest final simulation Total (0.570) and the tenth success rate
on the robot. Fourteen teams with different methods cannot show why, but part of our own case is simple: on the real
arm our image runs pi0.5 alone. MolmoBot, which serves the MolmoSpaces standard tasks, and the lab-scene switches of
section 6.3 do not run there by design. The finale's server log, which we will ask the organisers for, would confirm
the route, camera and step-cap decisions of every session.

**The rehearsal.** The rehearsal of section 6 solved 7 of 10 with v36e, whose real-arm path the final image keeps,
on the ten tasks of the November check with a 90-second limit. 7 of 10 and 29 of 53 do not differ significantly
(Fisher's exact test, p 0.49): at a true rate of 55%, 7 or more of 10 happens about one time in four.

**What the finale cannot tell.** It ran one configuration, so it cannot say whether the weight mix, chosen on
RoboLab (section 4.2), helped or hurt on the real arm. We have planned a test that can: the three pi0.5 checkpoints
of section 4.2 (stock, PolaRiS and the mix) on the organisers' Franka, 10 episodes each on three tasks, every block
of three running each checkpoint once. We assign the checkpoints to the three places of a block at random, and the
platform draws the order in which the places run. We pre-registered the test on 21 December 2026, before its first
episode ([study/PREREGISTRATION.md](study/PREREGISTRATION.md)). Its limit is 90 seconds per episode; our longest
finale success took 84.

## 7. Measuring small effects

Most of our changes are worth one to three percent. The measurements are noisier than that, and it took us too long
to act on it.

- **The platform.** One image submitted five times scored 213, 215, 230, 220 and 214 of 320 on MolmoSpaces. Our best
  stage-1 score, 0.719, is the 230 in that list. On the first stage-2 set, v35d scored 0.560 and v35f, which only
  changed the real-arm route, 0.542; v35e, the same with RoboLab's other camera, scored 0.549.
- **The final set.** v36b scored 0.518 and 0.573. v36e scored 0.600 and 0.617, and between those two runs 47 of the
  210 episodes changed their outcome. A single part moves by 3 to 5 episodes between runs of one image. The serving
  code of the final entry (v37c, v37e and v37g send the same actions in simulation) scored 0.642, 0.603, 0.652, 0.649,
  0.642, 0.615 and 0.650 (mean 0.636, standard deviation 0.019); the six runs without a server fault have a mean of
  0.642 and a standard deviation of 0.014. The last run is the final entry. v37e's MolmoSpaces lab part, 43 of 55,
  was a high draw: the six other runs of the same code scored 34 to 38 there.
- **The spread is per task.** Over those runs, 74 of the 160 pass-or-fail tasks changed outcome at least once. The
  spread of each part is what independent task outcomes predict from each task's own success rate, and we found no
  factor that lifts or sinks a whole run: the MolmoSpaces and RoboLab scores of a run correlate at -0.55. Every failed
  MolmoSpaces lab episode ran to the time limit, while the successes of the tasks that change outcome finish at a
  median 23% of it. Those failures are stuck, not slow.
- **Load is part of the draw.** The platform decides which sessions share our container, and that changes from run
  to run. Because the clock runs while the policy computes, a busier container turns into more timeouts.
- **Local A/B runs.** Two runs of the same setting on the same 80 episodes differed by 6 episodes gained and 6 lost.
  Two runs of the reference scored 60 and 55. Six RoboLab trials of one setting had mean subtask scores from 0.31 to
  0.45.

What we do about it:

- Pair every comparison episode by episode, and report gains and losses separately. A net change that is small
  beside the number of flips is noise.
- Compare durations of the episodes both arms solve. They are far less noisy than success counts.
- Split total time into solved and failed episodes before calling something faster. An 8% drop in total time between
  ten and five flow steps came from fewer failures, each of which runs to the time limit. The solved episodes were not
  faster.
- Treat a single platform score as one draw. We resubmit an old image only when a new one scores below the band of
  the old one's repeats.
- Test a learned change on tasks it was not fitted to (section 5.3).
- Stop when the remaining candidates are smaller than the spread. In the last two weeks each open idea was worth 0.01
  to 0.04 by our own estimate, against a spread of about 0.05 between repeats. We froze the real-arm path and spent
  the last platform credits on a real-arm check of it.
- Stop drawing once the board keeps the latest run. Two days before the close, a review of what could still raise the
  score found nothing checkable in time, and we stopped submitting v37e. On the last day we sent v37g for a
  robustness reason (section 8.1). Its first run scored 0.642, and we then drew it twice more: 0.615, which put the
  board's final entry lower for two hours, and 0.650. Extra draws of one image change the board, not the finalists'
  run, which runs that same image again. By our spread a fourth draw would have landed below 0.650 with a
  probability of about 0.70.
- Do not expect the board to resolve small gains. With a standard deviation of about 0.014 per run, telling a 0.01
  gain from noise takes about 20 board runs per version. Only paired local runs can do that.

## 8. Engineering practice

- **Every behaviour is a switch.** Each change is an environment variable with the previous behaviour as its default.
  An image is the previous image plus one file and one `ENV` line, so an A/B is two containers of one image.
- **CPU tests in the image.** Eleven test scripts run inside the built image without a GPU. They cover routing, the
  joint safety, the pick difference format, text rules, the latency guards, warm-up and the token table. One of them
  replays 4,423 recorded episode starts and checks that each takes the same route as before the change. The
  repository carries the five that matter for the final image (`tests/`); the recorded starts, the gate and the soak
  driver below depend on our recordings and build host and are not published.
- **A gate before every push.** A load test at 1, 6 and 12 sessions, a 10-episode run in the simulator, and a mixed
  pi0.5 and MolmoBot load with limits on peak memory and latency. An image that fails is not pushed. One did fail
  twice, and that is how the 744 MiB allocation was found.
- **Pinned digests.** A tag is submitted by digest, and a tag whose digest differs from its pin is refused.

### 8.1 A leak that only a long run finds

On 10 December we sent the same v37c image a second time. It ran in a container that had already served the first
run. Partway through, both RoboLab parts failed, and for about two hours the board showed 0.314 for us. Our log ended
without an error line. The organisers re-ran the two failed parts without counting a submission.

An automated review of 34 improvement ideas, each one checked by two LLM agents prompted to refute it, refuted 27 and found the likely
cause. `MolmoBotSession` had no `close()`. The model server awaits `session.close()` after the last answer, and the
base class does nothing there, so each session's websocket connection to the pi0.5 subprocess stayed open for the
container's life. Every image since November did this. All 28 policy logs we had show pi0.5 connections opened and
none closed. A fresh container sees 158 to 183 sessions in one run, so it never got far. The failed run reused its
container, and its log ends right after the 241st connection opened. A CPU reproduction with the default soft limit
of 1,024 open files failed after 257 sessions, at the ready handshake of a new session. The finalists' run plays at
least 300 simulator episodes per team on one image, about three quarters of them on pi0.5, so it would have crossed
that point.

v37e is v37c with four additions, all in `server.py`:

- `close()` closes the session's pi0.5 connection. Real-arm sessions keep v36e's behaviour.
- At start the soft open-file limit is raised to the hard limit, at most 65,536, with a warning line in the log.
- Repeated "too many open files" errors from the event loop are logged once per 30 seconds, not flooded.
- A line every five minutes records open files, threads and memory, so a slow leak would show in the logs.

The gate gained a sessions test: the server started as on the platform, then 380 sessions (300 RoboLab-like, 60 lab,
20 real arm) in 101 seconds. No errors; every connection closed except the 20 real-arm ones. On the board v37e opened
and closed 167 connections. After the board run we soaked the image locally for 4.5 hours under a mixed load, six
sessions at a time: 5,829 sessions and 174,870 calls without a failure, 2,914 pi0.5 connections opened and 2,914
closed, open files between 44 and 62, threads between 10 and 19. Memory rose from 6,643 to 6,678 MiB in the first three
hours and then stayed flat; the GPU peak was 22,348 of 24,192 MiB.

The platform log of the failed run has no "too many open files" line, so the leak is the likely cause of that
failure, not a proven one. The lesson stands either way: test the image for as long as the final run will last.

On the day of the close the organisers answered two questions that bear on this. In the finalists' run, a part whose
server crashes or stops answering ends without a score and is not run again. And the unpublished tasks may start
from other poses. A lab scene that starts away from the fixed pose of section 6.3 reads as a real arm, and v37e,
like v36e, kept a real-arm session's pi0.5 connection open, about four open files each. In the CPU reproduction
v37e failed at the default soft limit after 257 such sessions. We could not learn the platform's limit: its logs do
not include our start-up lines.

v37g closes real-arm sessions' connections too, behind one switch, `MOLMOBOT_PI05_CLOSE_REAL=1`. Nothing else
changes: a replay of 4,819 session starts, 160 of them lab scenes away from the fixed pose, gives the same route,
cap, clip and answer with the switch on and off. With it on, 1,000 of 1,000 such sessions closed their connection
and the open files stayed flat. The gate's sessions test, now 420 sessions with 20 real-arm and 40 off-pose lab
sessions, opened and closed 421 connections. The three board runs of v37g logged no error and at most 106 open
files.

### 8.2 Compute and cost

Almost every run in this write-up ran on one local RTX A5000 with 24 GB. We rented cloud GPUs six times, paid from
Nebius credit we already had on our own account:

| Date | What | Machine | Hours | Cost |
|---|---|---|---|---|
| 4 and 5 November | LoRA fine-tune of MolmoBot on pick demonstrations | H100, spot | 6.6 | about $7 |
| 6 November | The 47 longest RoboLab tasks with our MolmoBot image (the rest ran locally); preempted five times | L40S, spot | about 13 | about $12 |
| 13 November | MolmoSpaces with 2 s of added delay per call | L40S, on demand | 4.6 | about $9 |
| 21 November | Full fine-tune of pi0.5, first run (section 5.3) | H100, on demand | 4.8 | about $22 |
| 23 November | Second fine-tune, first try: the upload was too slow, no training | H100, on demand | 6.3 | about $28 |
| 23 November | Second fine-tune, second try: trained, the checkpoint was lost | H100, spot | 5.5 | about $7 |

Together about $85; about $6 of the credit was left after 23 November. Costs are our estimates from the hourly
prices, not invoices. The real-arm runs and a few hosted simulator runs used Positronic platform credits, which the
organisers handed out to teams.

The competition also offered $100 of Nebius credit to the first 50 teams with a scored submission, but it did not
reach us within the competition period, so we could not use it for more runs, which was a pity.

### 8.3 Our mistakes

- **Not watching a transfer.** The first try of the second fine-tune uploaded 36 GB to the rented H100 at about
  1 MiB/s. We did not measure the rate in the first minutes, and after 6.3 hours, about $28, 24 GB had arrived and
  training had not started.
- **No check at the end of training.** The second try trained in two hours. Its checkpoint then came back at
  0.7 MiB/s, and the timer we had set to cap the cost deleted the machine, and with it the disk, when 6.9 of 12.4 GB
  had arrived. A check planned for the end of training, or an upload to object storage, would have kept it.
- **A wrong price.** We planned the first fine-tune with $3 an hour for an on-demand H100. The price was $4.50, so it
  cost about $22, not $14.
- **The padding bug** of section 5.3, found only after both full fine-tunes had run.
- **The wrong camera** on the real arm (section 3.1): 98% right on simulated scenes, wrong in all five real episodes.
- **The connection leak** of section 8.1, in every image since November. A failed board run found it, not a test.
- **The lab scenes' fixed start pose** (section 6.3) was in our recordings for two weeks before we read it.

### 8.4 What we would tell the next team

- Count a board score as one draw. Sending the same image again draws again (section 7).
- Run the image for as long as the final run will last. Our connection leak needed more sessions than one board run
  brings (section 8.1).
- Watch the recordings, not only the scores. The lab scenes' fixed start pose was in ours for two weeks (section 6.3).
- Check every classifier on real frames. Ours picked the right camera on 98% of simulated scenes and the wrong one
  in all five real episodes (section 3.1).
- Clip and cap the commands for the real arm from the start. Simulation never taught the policy the real joint
  limits (section 6).
- When simulation chooses something for the real arm, plan how to check it on the real arm. Our weight mix was
  never compared there, and the finale cannot tell whether it helped (section 6.4).
- Watch the first minutes of every cloud transfer, and decide before training how the result leaves the machine
  (section 8.3).

## 9. Reproducing the entry

The repository holds the serving code of the final entry, v37g, the two tools that prepare weights, and one
Dockerfile. In `server.py` we reworded two comments that named our build host; the code is the submitted file's.
v37e is v36e with a new `server.py` and five `ENV` switches (`MOLMOBOT_PI05_HORIZON=8`,
`MOLMOBOT_SAFE_ACTUAL_REF=1`, `MOLMOBOT_PI05_SCOPE=sim_lab`, `MOLMOBOT_SIM_LAB_CAP=clip`,
`MOLMOBOT_PI05_DEBOUNCE_FULL=1`). v37g is v37e with a new `server.py` again and one more switch,
`MOLMOBOT_PI05_CLOSE_REAL=1`. The image contains:

- MolmoBot at commit 33c0ca77 with the DROID checkpoint from `allenai/MolmoBot-DROID` and the tokenizer of
  Qwen3-4B-Instruct.
- The pick checkpoint in the difference format of section 3.3, made by `tools/make_pick_delta.py`.
- openpi in its own Python environment, with the pi0.5 weights of section 4.2: `tools/soup.py` with alpha 0.25 on
  the PolaRiS checkpoint and `pi05_droid_jointpos`.
- Our server, `serving/molmobot_serving/server.py`, the batched pi0.5 server, and the entry script that starts both.

The Dockerfile lists the environment of the final image, every switch that differs from its default, grouped by
what it does.
The submitted images were built in steps, each from the previous image. The single Dockerfile states the same content
in one build. We first wrote it for v36e and built it end to end on 2 December; the result matched the submitted v36e
image: the same environment, 370 files and 385 packages. For v37e only `server.py` and the five switches changed. We
built the v37e form end to end on 12 December, with the submitted `server.py` (before the two comments were
reworded), and compared it with the submitted v37e image: the same 34 environment variables, the same hashes for all
370 files and 6 links of code and weights, and the same 385 installed packages. The rebuilt image started on a GPU
and opened its port after about 170 seconds without an error. The submitted v37g was built from the submitted v37e
image with its `server.py` and the one switch. On 14 December we built the v37g form of the Dockerfile end to end in
the same way and compared it with the submitted v37g image: the same 35 environment variables, 370 files, 6 links and
385 packages. It too opened its port after about 170 seconds. None of the rebuilds was scored. `README.md` lists checksums
of the two weight folders you make, so a rebuild can be checked before it is built into an image.

The repository holds no weights. The mixed pi0.5 checkpoint can be rebuilt from the two public ones in a few minutes
on a CPU.

The submitted image itself is on Docker Hub, weights included:

```
docker pull kcsgoodboy/molmobot-droid@sha256:4ae79cf966dad42057161e752d962cea95d6c94abca24d50c4b9343c3b05f5af
```

It is the image the organisers scored as our final entry (tag `v37g`). It is about 40 GB to download and 90 GB on
disk, and needs one GPU with 24 GB. The weights inside it carry their own terms (`NOTICE`).

## 10. Acknowledgements and licences

This work is serving code around other people's models. MolmoBot and MolmoSpaces are by the Allen Institute for AI.
openpi and pi0.5 are by Physical Intelligence. The PolaRiS checkpoint is by the PolaRiS authors. RoboLab and the
DROID dataset made the pi0.5 side possible. The Positronic team built the platform, ran the real robot for us, and
answered our questions in detail.

The code in the repository is under Apache-2.0. MolmoBot, openpi and positronic are Apache-2.0 and PolaRiS is MIT.
The pi0.5 weights build on PaliGemma and carry their own terms. The repository gives the recipe of the mix, and the
submitted image on Docker Hub contains the weights. `NOTICE` lists the parts. We used no code or model weights from
other competition teams; section 6.4 uses their published finale results for comparison only.

Most of the code, the experiment scripts and the first drafts of this write-up were written by Claude Code
(Anthropic), working under our direction on our machines. The reviews of section 8.1 were Claude agents too. The mix
of section 4.2 was proposed by Gemini 4 Carbon (Google). We decided what to try, what to submit, what to spend and
when to stop, and we checked the numbers in this write-up against the run records.

## 11. References

- Physical Intelligence et al. π0.5: a Vision-Language-Action Model with Open-World Generalization.
  arXiv:2504.16054, 2025.
- A. Khazatsky et al. DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset. arXiv:2403.12945, 2024.
- A. Jain et al. PolaRiS: Scalable Real-to-Sim Evaluations for Generalist Robot Policies. arXiv:2512.16881, 2025.
- Y. Yadav et al. Robust Finetuning of Vision-Language-Action Robot Policies via Parameter Merging.
  arXiv:2512.08333, 2025. It interpolates the weights of a policy before and after fine-tuning, the closest prior
  work to our mix that we know of.
- Y. Kim et al. MolmoSpaces: A Large-Scale Open Ecosystem for Robot Navigation and Manipulation. arXiv:2602.11337,
  2026.
- A. Deshpande et al. MolmoB0T: Large-Scale Simulation Enables Zero-Shot Manipulation. arXiv:2603.16861, 2026.
- J. X. Yang et al. RoboLab: A High-Fidelity Simulation Benchmark for Analysis of Task Generalist Policies.
  arXiv:2604.09860, 2026.
- S. Arkhangelskiy et al. PhAIL: Real-Robot Policy Benchmarking from First Principles. arXiv:2612.16633, 2026.

## 12. Citing this write-up

```bibtex
@misc{chans2026twopolicies,
  title        = {Two policies behind one port: team {Chans} in the {Nebius x Positronic} Physical {AI} Competition},
  author       = {Kang, Chanseok},
  year         = {2026},
  howpublished = {\url{https://github.com/goodboychan/phail-two-policies}},
  note         = {Competition write-up, updated 20 December 2026}
}
```
