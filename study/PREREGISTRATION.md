# Pre-registration: a 75/25 weight mix of two pi0.5 checkpoints against its two parents on a real Franka

Team Chans (Chanseok Kang). Version of 21 December 2026, as registered.

**Status: registered, not yet filed.** The registration is the commit that adds this file to our public repository (github.com/goodboychan/phail-two-policies), made before the first study episode runs. The date of that public commit is the date of the registration. After registration, the sections above "Filing record" are not changed; every later change is added to Deviations with a date and a reason.

**Before registration** (each item is either done or recorded in this file):

1. Ask the platform:
   - whether the operator and the person who judges success can see endpoint names or image references;
   - how the plan resolver draws the episode order;
   - whether the three episodes of a block can share one clutter layout;
   - whether a plan with 30 task entries and 90 endpoint names is acceptable to run (how many containers it starts, and the operator's load).

   *Recorded, 21 December 2026.* For the second and third items we have no answer beyond the platform's email of 4 December 2026, which section 3 quotes; section 3 states what we do not know as limits. On the first item we have the platform's statements of 4 and 21 December 2026 ("Blinding on the rig" in section 3). The platform answered the fourth item on 21 December 2026 ("The platform's answer on the plan's shape" in section 3).
2. Make the endpoint names carry no information about the arm, and record the assignment only as hashes, to be opened after grading.

   *Done, 21 December 2026* (section 3).
3. Fill in the authors, and update the hashes of the scripts in section 5 if they change.

   *Done, 21 December 2026.*

## 1. Background

We compare three checkpoints of the pi0.5 DROID policy (joint-position actions):

| Arm | Weights | Image (docker.io/kcsgoodboy/molmobot-droid@) |
|---|---|---|
| `droid` | stock `pi05_droid_jointpos` | `sha256:de9b772c9fbf419cdfb10dce7d3dbf6798f9c1c69a9eb77094e7e32e0fd71b02` |
| `polaris` | the PolaRiS co-trained checkpoint (arXiv 2512.16881) | `sha256:0c081d88f868377c106105c14b5b4d5274d9edb87409d5a6b1f05753e3679f1b` |
| `mix` | weighted average, 0.75 of the PolaRiS checkpoint and 0.25 of `pi05_droid_jointpos` (`tools/soup.py`) | `sha256:78ee39a1902f2d77da5ceaa0c4ede8cdef2332014a311dfe61cc3b2aded621b2` |

The `mix` image is our competition image v36e and the `polaris` image is v36c. The `droid` image was built from our earlier image v35n, which holds the stock checkpoint, with v36e's serving code and settings added on top. A file comparison of the three images (`study_prep.sh`, 4 December 2026) found differences only in the pi0.5 checkpoint directory. Their configurations (entrypoint, command, environment) are identical.

The statements in this section about earlier runs, image comparisons and dates are ours. The files that support them (`decomp-1207.txt`, `study_prep.sh`, the platform's emails) are kept with the study; a reader cannot check all of them from this repository alone.

**Simulator results.** These are local RoboLab runs: 40 tasks with 6 episodes each, so 240 episodes per run.

| Arm | All runs | Mean | Runs with the study's serving code and settings | Mean |
|---|---|---|---|---|
| `droid` | 42, 44, 54 | 46.7 (19.4%) | 44, 54 | 49.0 |
| `polaris` | 56, 59, 61, 61 | 59.25 (24.7%) | 61 | 61.0 |
| `mix` | 87, 75, 86, 74 | 80.5 (33.5%) | 87, 74 | 80.5 |

- **The other runs used earlier serving code or test settings:**
  - one `droid` run and one `polaris` run used older serving code;
  - two `polaris` runs used image v36b, one of them with a gripper test setting;
  - one `mix` run used different batching code;
  - one `mix` run scaled the start noise by 0.6.

  Details are in `decomp-1207.txt`.
- **How the weight 0.25 was chosen.** It was chosen during the competition on the run that scored 87. The only run with the study's code made after that choice scored 74.
- **Other weights.**
  - Single runs at weights 0.125 and 0.35 scored 70 and 72.
  - A run at 0.5 was stopped after 132 episodes. On the 22 tasks it finished, it had 45 successes against 55 for the 0.25 run.
- The simulator order of the run means is `droid` < `polaris` < `mix`. It is an order of means over 40 tasks under the mixed settings above. It does not say that `mix` is ahead on every task (E1 names one where it is behind).
- This study is the first planned comparison of the three checkpoints under matched conditions on the real arm, and the first real-arm run on these three tasks for any of them.

The PolaRiS paper uses co-trained checkpoints to evaluate policies in simulation; its real-world rollouts are of the policies being evaluated. We have not found an independently published real-arm result for the co-trained checkpoint itself. Our own earlier real-arm runs of it are in the next table (8 episodes).

**Real-arm results we had before registration.** All ran on the same platform and rig as this study.

| Date (2026) | Image | Weights | Tasks | Limit | Judged a success |
|---|---|---|---|---|---|
| 26 November | v35n | stock checkpoint | `move-mug-left`, `cube-out-of-the-bowl`, 2 episodes each | 120 s | 4 of 4 |
| 28 November | v36b | PolaRiS checkpoint | the same two tasks, 2 episodes each | 120 s | 4 of 4 |
| 29 November | v36c (the `polaris` image) | PolaRiS checkpoint | the same two tasks, 2 episodes each | 120 s | 4 of 4 |
| 1 December | v36e (the `mix` image) | the mix | the same two tasks, 2 episodes each | 90 s | 4 of 4 |
| 7 December | v36e (the `mix` image) | the mix | the ten tasks of the organisers' November robot check, 1 episode each | 90 s | 7 of 10 |
| 14 to 16 December | v37g, our final competition entry | the mix | the competition finale: 53 episodes over 17 instructions | 120 s | 29 of 53 |

- v35n and v36b are earlier images, not images of this study. v37g serves real-arm sessions with the same weights and the same inference and action code as v36e. This is from our own build of v37g, which changed how simulation sessions are served and added the closing of the pi0.5 connection when a real-arm session ends.
- So before registration we had 67 real-arm episodes of the `mix` arm's policy (4, 10 and 53), 4 episodes of the `polaris` image, 4 episodes of the PolaRiS checkpoint in an earlier image, and 4 episodes of the stock checkpoint in an earlier image. The `droid` image itself has not run on the real arm.
- None of these runs used the study's three tasks. In the finale, the instructions nearest to them were "Put the marker in the bowl" (3 of 3), "Put the spoon in the bowl" (3 of 4) and "Pick up the spoon from the bowl and put it in the cup" (0 of 1).
- No run compared the arms under the same conditions.
- **Finale records received before registration.** On 21 December 2026 the organisers sent us a table of the 53 finale episodes (start time, instruction, verdict, the operator's reason for stopping, notes) and our container's log for 44 of them. The dates in the finale row above are from that table. The limit and the episode lengths below are from the public replays of the finale, where the longest episodes last 120.0 s.
  - Of the 24 episodes not judged a success, the operator stopped 12 because the arm had moved an object that was not part of the task, 5 ran to the 120 s limit, the operator stopped 3 because the task could no longer be done and 3 for safety, and 1 has no reason recorded.
  - The 29 successes took 9 to 84 s (median 21 s).
  - Two of the 12 episodes stopped for a moved object carry the verdict `Ran out of time`. Section 4 counts `Fail` and `Ran out of time` the same way, so this does not change an outcome.
  - In all 44 logged episodes the container served the session with the pi0.5 policy and the real-arm settings.
  - These records concern the `mix` arm's policy only. After reading them we changed no hypothesis, test, task, sample size or limit.
- **How the three tasks were chosen.** They were fixed on 4 December 2026. `marker-in-mug` and `sponge-in-bowl` are the tasks of the example rig plan that the organisers sent to teams. `put-spoon-in-mug` has a simulator counterpart, on which the mix was the weakest arm (E1). No real-arm result of ours on these three tasks existed then or exists now.
- **What was fixed when.**
  - The three images, the three tasks, 10 episodes per arm and task, and the 90 s limit were fixed in our plan file of 4 December 2026, before the rehearsal of 7 December and the finale.
  - The hypotheses, tests and second-round rules were first drafted on 15 December 2026.
  - The finale results were published on 18 December. On 19 December we added the rows of the table in section 2 for results in which `mix` is behind, and changed the second-round rule from "H1 rejected with `mix` ahead, H2 not rejected" to "H1 rejected in either direction, H2 not rejected". The hypotheses, the tests, alpha, the tasks and the sample size did not change.
  - On 21 December, after an outside review of the draft, we changed how the plan is laid out and who draws the assignment (section 3), and we:
    - stated what the primary test assumes (section 5);
    - softened the first row of the table in section 2;
    - added the adjudication manifest (section 4);
    - replaced the run-order check (section 5);
    - added a third model fit to S3;
    - stopped printing the H2 test when H1 is not rejected;
    - tightened the scripts' checks.
  - Later on 21 December, after a second outside review, we:
    - stated the null hypothesis of H1 and H2 as the one the test controls, and reworded the table of section 2 to match;
    - made the choice of the attempt that counts a fixed rule on the platform's verdict words, applied by the script (section 4);
    - bound the analysis to the plan file, to the platform's answer and to the outcomes frozen before grading (section 5);
    - added rules for a refused, cancelled or interrupted filing (section 3).
  - After a third outside review the same day, we tightened the wording of the statistical conditions (section 5), made the scripts refuse incomplete or inconsistent downloads, required the server log for the one exception of section 4, and bound the grades in the analysis to the committed score sheets. One kind of incomplete download is not refused: an episode folder without statics is listed and cannot count (section 4).
  - After a fourth outside review the same day, we:
    - made a folder without statics unable to count in any case, and made the scripts refuse a record that names a key twice, an episode id that is not 32 lowercase hexadecimal characters, and an attempt of a study task under a name that is not in the plan;
    - required a quoted line of the server log for the exception, made its result independent of the order in which exceptions are entered, and added the log to what we publish;
    - made `regrade` and `merge` compare the full set of source videos with the set that was coded;
    - made the analysis check the resolved list of clutter objects and check each score sheet against its key row by row;
    - narrowed several statements of sections 3 to 7 to what the scripts and the randomisation give.
  - Through the changes of 21 December, the arms compared, the primary test, alpha, the fixed sequence, the tasks, the sample size and the second-round rules stayed the same. No study episode had run.

## 2. Questions and hypotheses

Primary, tested in this fixed order:

- **H1.** `mix` against `droid`. Null hypothesis: exchanging the two checkpoints changes no episode's result (the sharp null of section 5). Alternative: it changes some (two-sided; the simulator predicts that `mix` succeeds more often).
- **H2.** `mix` against `polaris`, with the same null and alternative for this pair. H2 is tested only if H1 is rejected.

Earlier drafts worded H1 and H2 as "the success rate of `mix` differs from that of `droid`" (or `polaris`). The test does not hold its error rate for every way in which pooled success rates can be equal, so the null is now stated as the one it does control (section 5).

What a rejection would support. In the table, "X ahead of Y" means: the null for that pair is rejected, and X won more of the discordant pairs than Y. Every claim is about these three tasks on this rig.

| Result | Claim |
|---|---|
| H1 rejected with `mix` ahead, H2 not rejected | `mix` ahead of `droid`. The study does not show whether `mix` differs from `polaris`. |
| H1 and H2 rejected, both with `mix` ahead | `mix` ahead of both parents |
| H1 rejected with `mix` ahead, H2 rejected with `polaris` ahead | `mix` ahead of `droid`, `polaris` ahead of `mix` |
| H1 rejected with `droid` ahead, H2 not rejected | `droid` ahead of `mix`. The study does not show whether `mix` differs from `polaris`. |
| H1 rejected with `droid` ahead, H2 rejected with `mix` ahead | `droid` ahead of `mix`, `mix` ahead of `polaris` |
| H1 and H2 rejected, both with `mix` behind | both parents ahead of `mix` |

If H1 is rejected and H2 is not estimable (section 5), the claim about `mix` and `droid` stands and the study says nothing about `mix` and `polaris`.

Limits of every row:

- A rejection is evidence against the sharp null of that pair, under the conditions of section 5 and with the test's error rate. "Ahead" describes the observed direction of the discordant pairs. Neither the rejection nor that direction establishes the sign or the size of an average effect of the checkpoint.
- The effect sizes of section 5 describe the differences seen in these episodes.
- Carryover from one episode to the next, or a judge who can tell the arms apart, could also cause a rejection.
- The study compares three fixed checkpoints. A difference between two of them does not by itself show that co-training or weight averaging caused it.
- None of these results tests the weight 0.25 against other weights.
- A rejection is about the three tasks pooled. It does not show a difference on each task.
- When H2 is not rejected, the study has not shown that `mix` and `polaris` are equal. When H1 is not rejected, H2 is not tested at all.

Secondary. These are reported without multiplicity correction and labelled exploratory.

- S1. `polaris` against `droid`, with the same test and the same kind of null hypothesis.
- S2. The comparisons on the step score (section 4).
- S3. A conditional logistic model with arm and block terms (section 5), fitted three ways: without slot position, with one slot effect for all tasks, and with a slot effect for each task.
- S4. The observed order of the three arms' pooled success rates, and whether it matches the simulator order. This is descriptive and not a test.
- S5. Success by task and arm, and by slot position (first, second or third in the block of three), for each task and for all three tasks together, with all arms counted together. With it, the number of scheduled episodes of each arm in each slot. This is descriptive and not a test.
- If H1 is not rejected, H2 is not tested. For `mix` against `polaris` we then report only the number of pairs and the mean paired difference with its bootstrap interval. We report no p-value, no exact interval and no count of discordant pairs for it. In the sensitivity analysis of section 5, an H2 that is not tested is not reported at all.

Exploratory. These are stated now so they cannot be chosen after the fact.

- E1. In the simulator the mix was the weakest arm on the spoon task: 0.8 successes per 6 episodes against 2.0 for `droid` and 2.5 for `polaris` (SpoonInMugTask). We will report which arm has strictly the fewest successes on `put-spoon-in-mug`, and report a tie as a tie. If the arms have unequal numbers of judged episodes on that task, we report the counts and name no weakest arm. With 10 episodes per arm this is descriptive only.
- E2. Time to success, by arm. Our earlier downloads from this rig hold no success mark, and their videos do not play in real time. E2 is reported only if a rule that reads a time for every success from the download is added to Deviations before the manifest is frozen, because the time is a column of the frozen table of outcomes.

## 3. Design

- **Shape of the plan.**
  - The study has 90 episodes: 3 tasks, 10 blocks per task, 3 episodes per block. Each block runs every arm once.
  - The plan lists every block as its own task entry: 10 entries for each task, 30 in all.
  - Each entry has three endpoints, and each endpoint runs one episode. Every endpoint has its own name, so the plan has 90 names. Entry k of a task has the names `<letter><k>-1`, `<letter><k>-2` and `<letter><k>-3`, for example `s01-1`, `s01-2`, `s01-3`. The letter is `s` for `sponge-in-bowl`, `m` for `marker-in-mug` and `p` for `put-spoon-in-mug`.
  - All entries state the same scene seed.
- **Assignment of arms to names.**
  - For each block, we assigned the three arms to the block's three names by a random permutation. Each of the six permutations has the same probability, and the 30 draws are independent. The random numbers come from `os.urandom` (`make_blind_plan.py`, 21 December 2026).
  - The assignment is kept out of this repository until grading is finished.
  - The names tell nothing about the arm: the same name pattern is used in every block, and which arm gets which name differs from block to block at random.
- **Records of the assignment.** Two hashes fix it now:
  - sha256(salt ‖ `s01-1=<arm>,s01-2=<arm>,...,p10-3=<arm>`) = `ecb412399d075fae39eec8037dbe35f5f0aa0fa4393ef51b4323f29fb5214f5f`. The names are in plan order, the salt is 32 random bytes and the text is ASCII. `prereg_analysis.py` refuses an assignment that does not give this hash.
  - A copy of the plan file to be filed has sha256 `ae230266c248d45acff30c17b9493906e08878c99b09088a4a4d5cc38ad57242`. It differs from the file to be filed in three ways: the account id is replaced, the comment lines at its top are others, and one of them holds a random nonce. It holds the image reference of every name.
  - After grading we publish the assignment, the salt and that plan file (section 8). The analysis does not run without that plan file: it checks the file's SHA-256 against this record, and that every name's image in it is the image of its arm in section 1.
  - What these records cannot show: that the file we publish later is the file the platform received. The platform's answer to a filing does not repeat the image references.
- **Plan files in this repository.**
  - `study_plan.public.yaml` (sha256 `443fd8e6ce2d5d6a2e2db71751a87a43a1302d288a521fd3a92c65e6db130a88`) is the plan to be filed, with our account id and the image references replaced by placeholders. Apart from the comment lines at its top, those are its only differences from the file to be filed.
  - `study_plan.prefiling.resolved.json` (sha256 `20b926a2dff1640fc2fb77beb50055a50a9f842b2c72bea3cc6661c7008e0248`) is the platform's answer to one read-only resolve of that plan on 21 December 2026, published unchanged. Nothing was filed. It shows that the platform accepts the plan, quotes 315 credits and gives each task one camera side and one clutter set. Its episode order is not the order of the study (next item). In the canonical form of the next item its resolved plan has sha256 `79165d5f1eedc78f6ff42c84d45b6d1528dd9c61bdf57860b0296357962a20ab`.
- **Filing.**
  - The platform draws the episode order of each entry when the plan is filed, and it may draw the scene again. The order and the scene that count are the ones in the platform's answer to the first filing that it accepts and runs.
  - We check that answer with `prereg_analysis.py planhash`. It stops unless the answer has the registered shape (section 5). It prints the SHA-256 of the answer's resolved plan in a canonical form: JSON with sorted keys, no spaces, UTF-8. This hash does not depend on how a file is laid out.
  - In a public commit we then add to "Filing record": that SHA-256, the time of filing, the answer's resolved plan as a file, and the camera side and clutter set of each task. We make the commit as soon as the filing returns. If an episode starts before the commit, the Filing record says so.
  - Our commit cannot prove on its own that this is the first answer. The platform keeps its own record of every filing, and under condition P below the test does not depend on the order drawn.
  - If the platform refuses the filing, nothing runs. We change only what the refusal names, record the change in Deviations, and file again.
  - If the accepted answer does not have the registered shape, or if a fault that concerns all episodes is found before any episode has run (for example an image that does not start), we ask the platform to cancel the plan. We record this in the Filing record, repair the fault, and file again with the same names, assignment and seed.
  - If the repair changes an image or the plan file, the hashes of this section no longer fit. Before we file again, Deviations gets the new image reference, the new hash of the plan file and the new hash of `prereg_analysis.py`, which holds these values. The assignment and its hash stay.
  - Once an episode of the study has run, we do not file again in round 1 and we do not stop the run. If the run stops before all 90 episodes are done and the platform cannot resume the same plan, the episodes that did not run are missing.
  - If we notice only after an episode has run that the answer does not have the registered shape, the registered analysis cannot be done. We then report the episodes as a description, without the tests, and say why.
  - If the answer gives a task more than one camera side or clutter set, the study runs as filed, and the Filing record and the analysis output say so.
- **Rig.** Positronic Franka, private evaluation, production policy preset, 90 s limit per episode, scene seed `chans-study-1`. Quoted at 315 credits.
- **Tasks.** `sponge-in-bowl`, `marker-in-mug` and `put-spoon-in-mug`.
  - The plan fixes for each task: the start pose (nominal), the camera vantage (DROID), the side of the external camera and the set of clutter objects. In the read-only resolve all ten entries of a task had the same camera side and the same clutter set: right and 5 objects for `sponge-in-bowl`, left and 8 objects for `marker-in-mug`, left and 6 objects for `put-spoon-in-mug`.
  - The plan allows 4 to 8 clutter objects per episode and does not fix where they are placed.
  - We do not know whether the three episodes of a block share one clutter layout, or how the scene is reset between episodes. The downloaded data may not show it. We record what they show.
- **Order inside a block.**
  - The platform draws the order in which the three names of an entry run. We cannot set it in the plan.
  - The order of the arms in a block follows from two draws: ours (which arm has which name) and the platform's (which name runs first, second, third).
  - We do not rely on the platform's draw being uniform. In two earlier read-only resolves of a plan with three endpoints (4 and 21 December 2026), its orders looked uneven: on 21 December one order filled 5 of the 10 blocks in two of the three tasks. Under uniform, independent draws the probability that at least two of three tasks have an order in 5 or more blocks is 2.42%. We computed this after seeing the draw, so it is weak evidence, and it is the reason for the design above.
  - The platform described its draw on 4 December 2026 for a plan with three endpoints: "On each task, the episodes of the endpoints interleave in a random order that the plan draws once. With the same count for each endpoint, each group of three episodes runs each checkpoint one time, in a new random order for each group."
- **What our own assignment gives.** Call condition P: the whole set of orders that the platform draws for the 30 entries is independent of our whole assignment. In words, the platform's draw does not use which image a name points to. It may depend on the names, on their order in the plan and on the platform's own random numbers in any way, and its 30 orders may depend on each other.
  - Under P, the order of the three arms in each block is uniform over the six orders, and independent between blocks, however the platform draws. The reason: given any set of orders of the names, each of our permutations is still uniform and they are still independent.
  - P is an assumption. The platform receives the image references, so we cannot exclude that its draw uses them. We know of no reason why it would.
  - With P, for the slots as they are scheduled, a slot effect that is fixed and the same whichever arm runs cannot favour one arm systematically. P alone does not give this balance if episodes are disrupted or go missing in a way that depends on the arm.
- **Blinding on the rig.** The operator and the person who judges success should not know which arm is running.
  - The names and the plan's alias (`chans study 1`) carry no arm information.
  - The platform wrote on 4 December 2026: "The operator does not see which checkpoint serves an episode." and "The operator at the robot or a trained labeler decides the result of each episode."
  - The platform wrote on 21 December 2026: "the platform already keeps the policy names from the operator and from the labellers. They do not see which policy runs an episode."
  - These are the platform's statements; we cannot check them ourselves. The statement of 21 December does not name image references. We read "They do not see which policy runs an episode" as covering them. Section 1 lists the image of each arm, so a person who did see the image reference of an episode could tell its arm.
- **The platform's answer on the plan's shape** (email of 21 December 2026, to our questions about a plan with 30 task entries and 90 endpoint names).
  - "The platform starts one container for each image, not one for each endpoint name." So the plan starts three containers.
  - "The start-up time counts neither against the 90-second limit of an episode nor against your credits: an episode starts only when its policy is ready, and we charge only for the recorded episode."
  - "The 30-entry plan is fine. Please list the 10 entries of each task one after the other: all 10 of the first task, then all 10 of the second, then the third." The plan already lists them this way: entries 1 to 10 are `sponge-in-bowl`, 11 to 20 `marker-in-mug`, 21 to 30 `put-spoon-in-mug` (`study_plan.public.yaml`).

## 4. Outcomes

**Primary outcome.** Success or failure of each scheduled episode, from the platform's verdict. Nobody on our side judges it.

- **The verdict of an attempt** is read the way the platform's own client reads it: the final label after review if there is one, else the provisional verdict, else the operator's score.
- **Scored attempts.** `Success` is a success. `Fail`, `Ran out of time` and `Safety` are failures. So a safety stop counts as a failure.
- **Attempts that are not scored.** `System`, `Discarded`, `UNSCORED`, no verdict, and any word outside this list. These are the platform's words for a fault of the rig or the platform, an attempt that the operator discarded, and an attempt that nobody scored. Such an attempt does not count.
- **One exception.** If our own server failed during an attempt that is not scored, the attempt counts as a failure. The preparer (section 9) decides this from our server log, writes down what the log shows and quotes the line of the log that shows the failure. If we do not have the log of an attempt, the exception is not used for it. An attempt whose folder holds no statics takes no exception.
- **Which attempt counts.** The first attempt of a scheduled episode, in order of start time, that is scored or falls under the exception. Later attempts do not count.
- **Missing.** An episode is missing only if none of its attempts counts.
- **No reviews.** The platform lets a team ask for a review of a score. We ask for none before the analysis is published. A score that the platform changes on its own before the manifest is frozen is in the download and counts.

**Inventory and manifest.** These rules are applied by `blind_coding.py`, not by hand.

- `manifest` writes an inventory of every downloaded attempt as the download holds it: task, endpoint name, verdict and where it was read from, start time, episode id, clutter set, camera side and the operator's notes. It records the inventory's SHA-256. We publish that hash in a commit right after the download.
- An episode folder that holds no statics is listed in the inventory with the verdict source "no statics". It can never count, also when an edit in the folder names a task and an endpoint, and the Filing record gives the number of such folders. Such a folder is set aside before the attempts of an episode are ordered and before names are checked against the plan; if an edit names its episode, it is still included in that episode's number of attempts. One of our four earlier downloads from this rig holds one.
- The script stops, and no inventory is written, if the download holds an episode folder without metadata, an episode id that is not 32 lowercase hexadecimal characters, an id twice, a start time that is not a positive number, an edit other than a change of statics, a record that names a key twice, an endpoint name of the plan under another task, or an attempt of a study task under a name that is not in the plan. We then ask the platform and make a new download.
- It then writes the manifest: the inventory plus, for each attempt, whether it counts, its primary outcome and the reason, all filled by the rules above. The exception is entered with `override`, which needs the attempt's id, a note, the server log and a line quoted from that log that shows the failure. The script checks only that the log holds the quoted text; whether the line shows a failure of our server is the preparer's judgement, open to a reader. A copy of the log is kept with its SHA-256 in a list of exceptions. The list, with the notes and the quoted lines, is published with the manifest, and the logs are published after grading. If a log holds a credential or an address, we publish it with those lines replaced and say which; the recorded SHA-256 is that of the unchanged log. Which attempt counts depends only on which exceptions are entered, not on the order of entry. An exception for a later attempt is refused once an earlier attempt of the episode counts.
- `check`, `code`, `regrade` and `merge` stop unless the inventory has its recorded hash, the statics and metadata of the download still give that inventory, every exception has its log, and the manifest is exactly what the rules give for the inventory and the exceptions. A manifest with a row removed or changed by hand is refused.
- We take the creation time that the download records for an episode as its start time. We have not confirmed this reading with the platform. If an episode has several attempts and the download does not order them (a missing or repeated time), none of them counts and the episode is missing.
- `code` freezes the manifest and the exceptions, and writes the table of outcomes and a list with the SHA-256 of every source video. `regrade` stops unless the source videos of every drawn episode are exactly those in that list (no camera missing or added, every hash the same), and it uses the crop of `code`. `merge` checks the same for every coded episode.
- **Last download before the freeze.** The scripts compare only the download on our disk with its inventory. They cannot see a change on the platform that we have not downloaded. So immediately before `code` freezes the manifest, we download the run again into a new folder and run `manifest` on it in a new private folder.
  - If the new inventory has the same SHA-256 as the published one, the first download is used.
  - If it differs, the new download replaces the first. We publish the new inventory's hash with the reason in Deviations, enter any exception again, and keep the first inventory for publication.
  - The time of this last download is the cutoff. We record it in the Filing record, and we take up no change that the platform makes after it; the analysis uses the frozen records.
- We publish in a commit before the key is opened: the SHA-256 of the inventory, the manifest, the table of outcomes, the two keys and the freeze record. The files themselves follow after grading, with the list of source-video hashes. `analyse` takes the hashes of the table and of the keys, and stops if the table it is given differs from the frozen one in anything but the grades. It does not take the hashes of the inventory, the manifest or the freeze record; a reader checks those against the published files.
- The freeze record is a file on the preparer's machine and could be altered there. What holds us to it are the published hashes.

**Step score (secondary).** The highest step reached, from 0 to 4. The target object is the sponge, the marker or the spoon; the receptacle is the bowl or the mug.

1. Any part of the gripper touches the target object.
2. The target object is held: it moves with the closed gripper.
3. The target object is lifted: while held, it touches nothing but the gripper.
4. At the end of the episode the target object rests in the receptacle and the gripper does not hold it:
   - the sponge lies on the inner surface of the bowl, not only on the rim;
   - the marker or spoon has its lower end inside the mug.

How steps are scored:

- Steps 1 to 3 count if they happen at any time. Step 4 is judged on the end state and counts even if steps 2 and 3 were not seen.
- An episode in which the gripper never touches the target object scores 0, unless step 4 holds.
- When a grader is unsure between two steps, the lower step is scored.

**Grading procedure**, in this order:

1. The preparer looks at the first, middle and last frame of every camera of every counted episode (`blind_coding.py contact`). If a camera shows a clock, a name or any other overlay, a crop that removes it is applied to that camera in all episodes of both gradings. The Filing record notes what was found. In an episode of our run of 7 December on this rig, the three cameras showed no overlay.
2. The coding script (`blind_coding.py code`) gives each counted episode that has a video a random code and writes its videos (wrist and two exterior cameras) under that code.
   - Every video is decoded and encoded again. The script checks that the new file holds one video stream and no metadata tag other than the encoder's own, and that it does not contain the episode's id or path.
   - The episodes are processed in a random order of their own, so the order in which the folders were made says nothing about the schedule.
   - The code-to-episode key, the inventory, the manifest and the table of outcomes go to a private folder that the grader does not open. The script prints counts and hashes only. If the video step fails, the details go to a private log.
   - A counted episode without any video keeps its primary outcome and gets no step score.
3. The grader gets only the folder of coded videos and the blank score sheet, grades every coded episode in the random order of the sheet, and commits all grades. The grader has not seen the platform's verdicts or the manifest.
4. The script issues fresh-coded copies of 18 episodes, drawn by `prereg_analysis.py regrade` from the coded episodes with a fixed seed (all of them if fewer than 18 were coded). The codes differ from all codes of the first pass. The grader grades them again a week later, still blind, and commits these grades.
5. Only then is the key opened and the episode table filled in. The script needs the score sheets of both gradings. It refuses a sheet with a missing, repeated or out-of-range grade, or whose codes, order or tasks are not those issued, row by row. Before it prints any result, the analysis refuses a table in which a coded episode has no first grade, whose second grades are not exactly the drawn episodes, or whose grades are not those of the two score sheets it is given, placed by the keys. It checks each sheet against its key row by row (codes, order, tasks, a step from 0 to 4), and that the key names each coded episode once under the table's name. That the sheets it is given are the committed ones is for a reader to check against the commits of step 3 and of the second grading.

Limits of the grading:

- The grader sees the videos, and so can often see whether an episode succeeded. The step score is blind to the arm and to the platform's verdict, not to what happened.
- The second grading is by the same grader. It measures how repeatable that grader's scores are, and the grader may remember episodes. It is not a check by an independent grader.
- The videos of our earlier downloads play faster than real time: an episode that ran to the 90 s limit holds 2,700 frames and plays in 27 s. The grader may slow them down.

**Time to success.** See E2 in section 2. Failures are censored at 90 s.

## 5. Analysis

All analysis is done by `prereg_analysis.py` (sha256 `0044aafb5357e1834b535582b582be9b92e0e9741e6192eed2b40dd15927eaad` at registration), run with Python 3.12, standard library only. The manifest and the coding are done by `blind_coding.py` (sha256 `d838d22ca4eb00b0fc760ace165a55d70145058dc389df4f68929c0601d58470`), and the assignment and plan files by `make_blind_plan.py` (sha256 `d3d734af3c469651ca90b912739b5405d27b0608032b2d77f85b217df20d503b`).

- **Fixed seeds.** The bootstrap and the draw of the re-graded episodes use a fixed seed, so the same table always gives the same output. The assignment of arms to names, the codes and the order of the score sheet use the operating system's random numbers and are not reproducible; they are fixed by the hashes of section 3 and by the keys.
- **Input checks.** `analyse` stops, before it prints any result, unless all of these hold:
  - the platform's answer has the canonical SHA-256 given on the command line (the one in the Filing record);
  - the plan has the registered shape: the Franka rig, the three tasks, ten entries each, three endpoints of one episode each, the registered names, every entry's order a permutation of its own names; the 90 s limit, the production preset, the nominal start pose, the DROID vantage and 4 to 8 clutter objects, with no other limit or preset on an endpoint. The camera side and the clutter set of each task are reported, not checked (section 3);
  - the assignment gives the first hash of section 3 and gives every block each arm once;
  - the plan file as filed has the second hash of section 3, and every name's image in it is the image of its arm;
  - the episode table has exactly one row per scheduled episode, with the plan's name in each place, no value out of range and no column twice;
  - the episode table equals the table of outcomes frozen before grading (section 4) in everything but the grades;
  - both gradings are complete: every coded episode has a first grade, and the episodes with a second grade are exactly the drawn ones;
  - the grades in the table are those of the two score sheets it is given, placed by the two keys, and the keys have their published hashes (that the sheets are the committed ones is checked by a reader, section 4).

  There is no way to run the analysis of round 1 without the registered assignment, the plan file, the frozen table of outcomes, the score sheets and the keys. For a second round the script checks the plan, the assignment, the plan file and a frozen table of outcomes in the same way, before any result of either round is printed; it has no step grading for a second round.
- **Commands.**
  - `template` prints the empty table.
  - `analyse` runs everything below.
  - `regrade` draws the episodes for the second grading. It needs no assignment, so it runs while the assignment is still closed.

**Primary test.**

- **Pairs.** For H1, each block in which both `mix` and `droid` have an outcome gives one pair.
- **Test.** The two-sided exact sign test on the discordant pairs, which is the exact McNemar test, at alpha 0.05.
- **Fixed sequence.** H2 uses the same test on `mix` and `polaris` and is tested only if H1 is rejected. When each test holds its level, this keeps the family-wise error rate of round 1 at or below 0.05.
- **Conservative.** With 5 or fewer discordant pairs the test cannot reject at all. Six discordant pairs all won by one arm give p = 0.03125.

**What the test assumes.**

- **The null hypothesis it controls exactly** is the sharp one for the pair: exchanging `mix` and `droid` within blocks, in any combination of blocks, would change no result of any episode of the study. "Result" means an episode's outcome and what decides whether it has one: whether the episode runs, which attempt counts, and how it is judged. Effects on later episodes are included.
- **The condition.** We assume that our assignment is independent, jointly, of the platform's orders and of everything else that shapes the results apart from the checkpoints themselves: the scenes, the operator, and the mechanisms that decide which episodes run, are observed, are scored and are stopped. Condition P of section 3 is the part of this about the orders. Drawing the assignment with a random number generator before filing supports the assumption. We cannot check how the platform uses the assignment afterwards, beyond running the image a name points to.
- **Why the test is exact then.** Given the platform's orders, the slots in which `polaris` runs and everything else, the two possible placements of `mix` and `droid` in a block are equally likely, independently between blocks. Under the sharp null the results of all slots are the same for every placement. So the set of discordant pairs is fixed, and each of them is won by `mix` with probability one half, independently of the others. Given the number of discordant pairs, the number won by `mix` is therefore binomial with probability one half. The argument does not need the outcomes of different blocks to be independent of each other.
- **The other comparisons.** The same holds for H2, with `mix` and `polaris`, and for S1, with `polaris` and `droid`.
- **Sufficient, not necessary.** Our uniform, independent permutations are sufficient for this argument. Other ways of assigning could also give it.
- **What it does not cover.** The sharp null is stronger than "equal success rates". Equal rates pooled over three different tasks do not make each discordant pair a fair coin: one task could favour `mix` and another `droid`, and the two could cancel in the pooled rate. The test would also hold its level under a model in which blocks are independent and, in every block, the two directions of discordance are equally likely. We do not claim that this model holds.
- **How we therefore read a rejection.** A rejection of H1 is evidence against this sharp null, given the condition and with the test's error rate. The arm that won more discordant pairs is reported as ahead; that is a description of the observed direction. Neither establishes the sign or the size of an average effect. The effect sizes below describe the differences seen in these episodes. A rejection could also come from carryover between episodes or from a judge who can tell the arms apart (section 3). Either violates the sharp null if exchanging the arms would then change a recorded result, without being a difference in the checkpoints' own performance.

**Effect sizes.**

- **Mean paired difference.** The mean, over the blocks in which both arms have an outcome, of the difference in success (1, 0 or −1), each block with equal weight. With no missing episode each task has weight one third. With missing episodes a task's weight is its share of the available pairs, and the output gives the number of pairs by task. It comes with a 95% percentile bootstrap interval (10,000 draws; blocks resampled within task).
  - This interval is descriptive and can disagree with the test near the boundary.
  - The exact test decides.
- **Discordant share.** The share of discordant pairs won by `mix`, with its exact (Clopper-Pearson) 95% interval, printed to four decimals.
  - The interval excludes one half exactly when the test rejects. The script's self-test checks this for every case up to 45 discordant pairs.
  - It covers a probability with at least 95% when, given the number of discordant pairs, the number won by `mix` is binomial with that probability. Independent discordant pairs with one common probability are sufficient for that. The randomisation argument gives the binomial distribution at one half only, so away from one half we report the interval as a description.
  - With no discordant pair the share is not defined and is reported so.

**Secondary analyses.**

- **Step score.** The same pairs on the step score, with an exact two-sided sign-flip test of the summed differences. It is exact under the corresponding sharp null for the grades, given the same condition on the assignment as the primary test, with the same two conditions: exchanging the two arms would change no episode's recorded grade, and not whether an episode is graded. Exchanging the two arms in a block then flips the sign of the block's difference. Only blocks in which both episodes have a grade contribute. It is not a test of equal mean scores in general.
- **Conditional logistic model.** logit P(success) = arm effect + block offset, with `droid` as reference.
  - The block offsets are removed by conditioning on each block's number of successes. So only blocks with at least two episodes and mixed outcomes contribute.
  - It follows the additive log-odds idea of the PhAIL paper (arXiv 2612.16633), with our block in place of its session. That paper fits a regularised additive model; the conditional fit is our adaptation.
  - A second fit adds slot position with one effect for all tasks. A third fit adds a slot effect for each task. With 30 blocks the third fit may not be estimable.
  - Wald 95% intervals are approximate.
  - A fit that does not converge, has a singular information matrix, or in which one arm always wins (separation) is reported as not estimable.
- **Grading checks.** The number of episodes where step 4 and the primary outcome disagree, and agreement between the first and second grade on the re-graded episodes (exact agreement and linearly weighted kappa).
- **Run order.** The episode table holds, for each counted attempt, its position among all recorded attempts of its task by start time, and the number of attempts of its scheduled episode.
  - A block "ran as planned" if each of its three episodes has an outcome from its only attempt, and those three attempts are consecutive among all recorded attempts of the task, in the planned slot order.
  - The output gives the number of blocks that ran as planned and the number of scheduled episodes with more than one attempt.
  - If some block did not run as planned, the fixed sequence is repeated on the blocks that did, as a sensitivity analysis. H2 is shown there only if H1 was rejected both in the primary analysis and there.
  - A sensitivity result is never the basis of a claim of section 2 and never decides about a second round.
  - If the download does not order the attempts of a task that has a judged episode, the output says that the check was not run. A task without a judged episode has no block that ran as planned.
- **Missing episodes.** Missing episodes are listed. A missing episode removes only the pairs and model terms that need it; the other episodes of its block stay in.
  - If no block has an outcome for both `mix` and `droid`, H1 is reported as not estimable, H2 is not tested, and no second round follows.
  - If H1 is rejected and no block has an outcome for both `mix` and `polaris`, H2 is reported as not estimable and no second round follows.

## 6. Power, and how we will read the result

Exact power of the primary test at alpha 0.05, from `prereg_analysis.py power`. The rows assume independent blocks, within a block independent outcomes of the two arms, and for each arm one success probability in every block.

| Gap in success rate | 30 pairs (this study) | 45 pairs (a second round) |
|---|---|---|
| 14 points (57% vs 43%) | 0.13 | 0.19 |
| 20 points (60% vs 40%) | 0.25 | 0.38 |
| 30 points (65% vs 35%) | 0.55 | 0.75 |
| 36 points (68% vs 32%) | 0.73 | 0.90 |

Correlation within a block can move the power either way, because it changes the number of discordant pairs. An example at the simulator's rates for `mix` and `polaris` with 30 pairs: 0.067 with independent outcomes, and 0.045 with the largest possible positive association.

At the simulator's mean success rates (19.4%, 24.7%, 33.5%), with independent outcomes, H1 would be rejected with probability 0.15, and H1 and H2 together with probability 0.03. These figures hold under the same assumptions as the table; a gap of that size in the pooled rates alone does not fix the probability of a rejection. If the real success probabilities are like the simulator's rates and those assumptions hold, this study will very likely not reject H1, and H2 will very likely not be tested. Therefore:

- We call a result that does not reject H1 inconclusive and report its intervals. We never describe it as evidence of no difference or of equivalence. H2 is then untested, and we say so; we do not say that it failed.
- Our claims are limited to the table in section 2.
- We report the result whichever way it comes out, and we state this power in the paper.

## 7. Second round

Round 1 is the confirmatory study. A second round runs only if the platform grants the credits, and only under these rules:

| Round 1 result | Round 2 |
|---|---|
| H1 not rejected | `mix` against `droid` only; primary hypothesis H1 |
| H1 rejected in either direction, H2 not rejected | `mix` against `polaris` only; primary hypothesis H2 |
| H1 and H2 both rejected, in any direction | no second round |
| H1 or H2 not estimable (section 5) | no second round |

**Set-up.**

- A second round keeps the three tasks, the 90 s limit and the production preset, and uses scene seed `chans-study-2`.
- It runs 15 blocks of two per task (90 episodes). The script refuses a round-2 plan of any other shape.
- It is laid out and blinded like round 1: one task entry per block, a name of its own for every endpoint, and the two arms assigned to each block's two names at random by us.
- At registration `make_blind_plan.py` and `blind_coding.py` handle round 1 only. `prereg_analysis.py` already checks a round-2 plan, assignment, plan file and frozen table of outcomes; it has no step grading for round 2. Before a second round's assignment is drawn, the scripts are extended to its shape, and their new hashes go into Deviations. A second round has a step score only if that extension includes it.
- Before it is filed, Deviations gets the salted hash of its assignment and the SHA-256 of its plan file with the account id replaced. After it is filed, the Filing record gets the canonical SHA-256 of the platform's answer. Its inventory, manifest and table of outcomes are frozen and their hashes published as in round 1. `analyse` takes four of these hashes (the assignment's, the plan file's, the platform answer's and the table of outcomes'), checks them against the files it is given, checks every name's image against its arm, and prints them. The hashes of the inventory and the manifest are checked by a reader against the published files, not by `analyse`.

**Analysis.**

- It is analysed on its own with the same test at alpha 0.05. `analyse` derives the round-2 hypothesis from the round-1 rows and stops if the round-2 arms do not match it.
- Analyses that pool the two rounds are descriptive only, because round 2 runs only after certain round-1 results.

**Error rate across rounds.** A hypothesis can be tested once in each round. If each round's test holds its level of 0.05 and the rounds are independent, the chance of at least one false rejection of that hypothesis over both rounds is at most 1 − 0.95² ≈ 0.0975. This is a bound for one hypothesis across rounds. It is separate from the family-wise rate of round 1. A hypothesis rejected only in round 2 will be reported with this bound.

## 8. What we will publish

- The episode table and the full output of `prereg_analysis.py`.
- The coded step grades and, once grading is finished: the keys, the inventory, the manifest, the list of exceptions with their server logs (section 4), the list of source-video hashes, the freeze record, the assignment with its salt, and the plan file of section 3 with its image references.
- Video clips or frames only with any person cut out or blurred, and only as the platform's terms allow.
- The results in our open write-up and in a short paper, whichever way they come out.

Until grading is finished, the private plan files, the assignment, the keys, the inventory, the manifest and the preparation log stay out of the repository, including its history.

## 9. Tools and roles

- **Author and grader.** Chanseok Kang makes the decisions in this plan and grades the videos. The author does not open the private folder, which holds the assignment, the private plan files, the inventory, the manifest, the keys and the table of outcomes, before the key is opened. The author sees the grader's folders, and the counts and hashes that the scripts print.
- **Preparer.** Claude Code (Anthropic), run by the author, wrote this plan and the scripts under the author's direction. It ran the draw of the assignment on 21 December 2026 and printed only its hashes. It will run the filing, the download, the inventory, the manifest and the coding.
  - The only judgement it makes about an episode is the exception of section 4, from our server log, with a note and a kept copy of the log.
  - It can read the private folder. It has not displayed the assignment, and it does not open the assignment or the private plan files between the filing and the freezing of the manifest.
  - It does not show the author the assignment, a verdict of an episode, or any table by arm before the key is opened.
- **Review.** The draft of 19 December was reviewed by a separate Claude agent. Four drafts of 21 December were reviewed by a model of another vendor (OpenAI, through Codex); the changes that followed are listed in section 1.
- **Self-tests.** `prereg_analysis.py selftest` checks the statistics against known values and checks that invalid plans, assignments and tables are refused. `blind_coding.py selftest` runs the inventory, the manifest and the coding on made-up downloads, checks that changed manifests, inventories and downloads are refused, that incomplete downloads are refused or, for a folder without statics, listed as unable to count, and, where PyAV is installed, passes a tagged video through the real video step. On 21 December 2026 we also passed the three camera videos of one episode of an earlier run on this rig through the video step: the frame counts were unchanged and no metadata tag was left but the encoder's own.

## Appendix A. The plan's entries, and the order in the read-only resolve

Entry k of a task holds the names `<letter><k>-1`, `-2` and `-3` (section 3). The table gives, for each block, the order in which the read-only resolve of 21 December 2026 ran the three names, by their last digit (`study_plan.prefiling.resolved.json`). It is a record of that resolve only. The order of the study is the one in the platform's answer to the filing (section 3), and it goes into the Filing record.

| Block | sponge-in-bowl | marker-in-mug | put-spoon-in-mug |
|---|---|---|---|
| 1 | 2, 3, 1 | 3, 1, 2 | 3, 1, 2 |
| 2 | 2, 1, 3 | 3, 1, 2 | 2, 3, 1 |
| 3 | 3, 2, 1 | 2, 3, 1 | 2, 1, 3 |
| 4 | 2, 1, 3 | 3, 1, 2 | 3, 1, 2 |
| 5 | 2, 1, 3 | 1, 2, 3 | 1, 3, 2 |
| 6 | 3, 1, 2 | 1, 3, 2 | 1, 2, 3 |
| 7 | 3, 2, 1 | 2, 1, 3 | 2, 3, 1 |
| 8 | 2, 3, 1 | 3, 2, 1 | 1, 2, 3 |
| 9 | 2, 3, 1 | 1, 2, 3 | 1, 3, 2 |
| 10 | 3, 1, 2 | 1, 2, 3 | 2, 3, 1 |

Which arm a name stands for is not public before grading, so this table says nothing about the order of the arms.

## Filing record

### Round 1, filed 21 December 2026 at 15:31 UTC (22 December, 00:31 in Korea)

- **Filing.** We sent one filing request, at 2026-12-21T15:31:22Z, with client `positronic` 0.4.18. The platform's record gives 2026-12-21T15:32:43Z as the time it received the plan (alias `chans study 1`). The Deviations entry of 22 December was committed before it, at 2026-12-21T15:26:28Z.
- **No answer to the request itself.** Our client waits 30 seconds for an answer and got none. We sent no second request. The platform's list of our submissions showed the plan within two minutes, with 315 credits reserved. We read the platform's record of the submission at 2026-12-21T15:39:45Z and use its resolved plan in place of the answer (Deviations).
- **Shape and hash.** `prereg_analysis.py planhash` accepts the resolved plan of that record: it has the registered shape. Its canonical SHA-256 is `7c8e47d94323ff242a207fa43079eb104a7e1cbd999595ae2a0ea3a709bc610d`.
- **The resolved plan as a file.** `study_plan.round1.filed.resolved.json` (sha256 `704287e9642e757aca65a2c66e016b1fe56697ba7307a18c48b685cdf2186031`) holds the `resolved` part of the record, unchanged, with the record's alias, its time of receipt and the time we read it.
- **The plan file.** We filed the plan file of section 3. It states no `min_vram_gb`.
- **Quote.** 18,900,000,000,000 units, 315 credits, for 90 episodes.
- **Camera side and clutter set.** Each task has one camera side and one clutter set, the same in its ten entries. They are the sides and sets of the read-only resolve of 21 December.

| Task | Camera side | Clutter set |
|---|---|---|
| `sponge-in-bowl` | right | Jell-O Chocolate Pudding box, Windex Spray bottle, Magazine, Plastic plum, Pen |
| `marker-in-mug` | left | Hammer, Network switch, Teddy bear, Colored Wood Block, Maxwell House Coffee can, Sock pair, Soft dice, Table Cloth |
| `put-spoon-in-mug` | left | LEGO Duplo, Extra large t-shirt, Plastic plum, Coaster, Whiteboard marker, Soft dice |

- **Order.** The order in which the platform runs the three names of each block, by their last digit. Which arm a name stands for is not public before grading.

| Block | sponge-in-bowl | marker-in-mug | put-spoon-in-mug |
|---|---|---|---|
| 1 | 2, 1, 3 | 1, 2, 3 | 3, 2, 1 |
| 2 | 2, 3, 1 | 1, 2, 3 | 3, 2, 1 |
| 3 | 2, 1, 3 | 3, 2, 1 | 2, 3, 1 |
| 4 | 3, 2, 1 | 3, 2, 1 | 2, 1, 3 |
| 5 | 1, 3, 2 | 1, 3, 2 | 3, 1, 2 |
| 6 | 3, 1, 2 | 1, 3, 2 | 1, 3, 2 |
| 7 | 2, 1, 3 | 1, 3, 2 | 3, 1, 2 |
| 8 | 3, 2, 1 | 1, 2, 3 | 2, 3, 1 |
| 9 | 3, 2, 1 | 3, 1, 2 | 2, 3, 1 |
| 10 | 1, 3, 2 | 2, 3, 1 | 1, 3, 2 |

- **State when this record was written.** Read at 2026-12-21T15:40:47Z: status `pending`, 0 of 90 episodes done, no run started. No episode had started.

### Round 1, the run and the first download, 21 December 2026 (22 December in Korea)

- **Run.** The platform's record gives 2026-12-21T16:39:28Z as the start of the run. Our status reads, which show counts and states only, gave 89 of 90 episodes done at 2026-12-21T19:00:35Z and the status `finished` with 90 of 90 done at 2026-12-21T19:03:36Z. The platform did not end the plan and its record names no reason. The exception of the first Deviations entry was not used.
- **Charge.** 15,210,000,000,000 units (253.5 credits) of the 315 credits reserved.
- **First download.** Started at 2026-12-21T19:05:41Z and ended at 2026-12-21T19:44:18Z, with client `positronic` 0.4.18: 4,512 files, 1.8 GiB by `du`.
- **Inventory.** `blind_coding.py manifest` (sha256 `d838d22ca4eb00b0fc760ace165a55d70145058dc389df4f68929c0601d58470`, unchanged), given the download and the resolved plan file above, ran at 19:44 UTC and printed one line: "attempts found 90; scheduled episodes 90, of them without an attempt 0, with several attempts 0, with an attempt that counts 90; attempts that cannot be ordered 0; verdict words outside the platform's vocabulary: 0; inventory sha256 02a9b4ba9b00cd5801f87a5fd9f766c7adf5bbb7abe8e95ed499999b58b5e731".
- **The inventory's SHA-256** is `02a9b4ba9b00cd5801f87a5fd9f766c7adf5bbb7abe8e95ed499999b58b5e731`.
- **Episode folders without statics.** None. The download holds 90 episode folders, each with statics and metadata.
- **Runs.** The download holds the episodes in 9 attempt folders of 10 episodes each, and each folder holds one task: `sponge-in-bowl` in folders 1, 3 and 5, `marker-in-mug` in 2, 4 and 6, `put-spoon-in-mug` in 7, 8 and 9. The three folders of a task hold its episodes 1 to 10, 11 to 20 and 21 to 30 in plan order. So 6 of the 30 blocks, blocks 4 and 7 of each task, have their three episodes in two folders. The first episode started at 2026-12-21T17:14:21Z and the last at 2026-12-21T19:00:05Z, by the creation times in the download.
- **Two stations.** The statics hold two values of `workspace_bounds`, and the videos show two rooms. The statics do not name a station; that there are two is our reading. All 30 `sponge-in-bowl` episodes have the first value and all 30 `marker-in-mug` episodes the second. Of the `put-spoon-in-mug` episodes, the 20 of folders 7 and 8 have the first value and the 10 of folder 9 the second, and the videos show the clutter of this task laid out differently in the two rooms. Folders 1 to 6 alternate between the two values and overlap in time (folder 1 from 17:14:21Z, folder 2 from 17:18:12Z).
- **One block on two stations.** Block 7 of `put-spoon-in-mug` has two episodes with one value and one episode with the other. The other 29 blocks have one value each. Section 3 said that we did not know whether the three episodes of a block share one layout; in this block they do not. The tests are run as registered.
- **Overlays.** `blind_coding.py contact` wrote the first, middle and last frame of each of the three cameras of all 90 counted episodes (finished at 2026-12-21T20:05:00Z), and the preparer looked at all of them. No camera shows a clock, a name or any other overlay; the only text is printed on objects on the table. No crop is applied.
- **Exceptions.** None entered.
- **What has been shown.** The script printed only the line above. No verdict has been displayed, and the assignment and the private plan files have not been opened since the filing.

### Round 1, the last download and the freeze, 21 December 2026 (22 December in Korea)

- **Last download before the freeze.** Started at 2026-12-21T20:36:18Z and ended at 2026-12-21T21:19:12Z, with the same client, into a new folder: 4,530 files. This is the cutoff. We take up no change that the platform makes after it. A change that the platform made while this download ran may or may not be in it.
- **Its inventory.** `blind_coding.py manifest`, run on the last download in a new private folder, printed the same line as for the first download, with the same inventory SHA-256, `02a9b4ba9b00cd5801f87a5fd9f766c7adf5bbb7abe8e95ed499999b58b5e731`. So the first download is used, as registered.
- **What differs between the two downloads.** Nothing that the inventory holds. We compared the two folders file by file (this comparison is not a registered step).
  - No file of the first download is missing in the last. Of the 4,512 files that both hold, 4,505 have the same SHA-256. The 7 others are `links.md` and the `edits.jsonl` of 6 episode folders.
  - The last download holds 18 files more: `data_annotation.delivered.parquet`, `data_annotation.state.parquet` and `data_annotation.timing.json` in each of those 6 episode folders.
  - In each of those 6 folders `edits.jsonl` keeps the lines of the first download and has two more. The 12 new lines are changes of statics. Together they set `data_annotation.label` six times and `eval.final_label` six times, and nothing else.
  - So the platform was annotating episodes while we downloaded: 3 episode folders held annotation files in the first download and 9 in the last. The 6 newly annotated episodes have the same verdict, read from the same place, in both inventories.
  - A label that the platform sets after the cutoff is not taken up; the analysis uses the frozen records.
- **Where the verdicts were read from.** `eval.final_label` for all 90 attempts.
- **Freeze.** `blind_coding.py code` (sha256 `d838d22ca4eb00b0fc760ace165a55d70145058dc389df4f68929c0601d58470`, unchanged) ran on the first download from 2026-12-21T21:19:12Z to 2026-12-21T22:36:57Z, with no crop and no exception, and printed one line. We give it here with the path of the grader's folder left out: "coded 90 episodes into [the grader's folder]; scheduled episodes with an outcome 90, missing 0, with an outcome but no video 0; the key and the table are in the private folder. To publish before the key is opened: inventory sha256 02a9b4ba9b00cd5801f87a5fd9f766c7adf5bbb7abe8e95ed499999b58b5e731, manifest sha256 8d195cfda1a72d973fdc50420963bd5c0ce6fb915aea8178d4351eb513cf1640, table of outcomes sha256 1ade5839e68aa060fd2f14e8ff1937a94af11a157b84d81d11b7ec114977b401, key sha256 20c725c52ae915cb6b5c9cca12b9dd048b2579c2703f46185ee69f19fac2bdcc, freeze record sha256 09b8b5cfa26c565d27d2513d467b44092ff90be07863527faee705aa46fc9b46".
- **Hashes published before the key is opened.**
  - Inventory: `02a9b4ba9b00cd5801f87a5fd9f766c7adf5bbb7abe8e95ed499999b58b5e731`
  - Manifest: `8d195cfda1a72d973fdc50420963bd5c0ce6fb915aea8178d4351eb513cf1640`
  - Table of outcomes: `1ade5839e68aa060fd2f14e8ff1937a94af11a157b84d81d11b7ec114977b401`
  - Key of the first grading: `20c725c52ae915cb6b5c9cca12b9dd048b2579c2703f46185ee69f19fac2bdcc`
  - Freeze record: `09b8b5cfa26c565d27d2513d467b44092ff90be07863527faee705aa46fc9b46`
  - The key of the second grading does not exist yet. `regrade` writes it and adds its hash to the freeze record, so the freeze record then has a new hash. We publish both in a commit when `regrade` has run, before the key is opened.
- **The grader's folder.** 90 coded folders, each with the three videos (270 videos), and a blank score sheet of 90 rows, 30 per task. The blank score sheet has sha256 `1ee7efef0f41630d535a289d12470093c558e7e81e9ba1c3535816577b9ea4b8`.
- **What has been shown.** The scripts printed only the lines above. No verdict and no table by arm has been displayed. The assignment and the private plan files have not been opened since the filing. The grader has been given the grader's folder and nothing from the private folder.

### Round 1, step grading by language models, 22 December 2026

This is the addition of the Deviations entry of 22 December 2026. It is not a registered step.

- **Script and input.** `agent_grading.py` with sha256 `56fae19a224a789779837b119c7c4cf9a0ccb805e9e06e4d4225f170472d335b`, as published with the Deviations entry, on the grader's folder of the first grading and its blank score sheet (sha256 `1ee7efef0f41630d535a289d12470093c558e7e81e9ba1c3535816577b9ea4b8`).
- **Frames.** Made from 2026-12-22T00:59:02Z to 2026-12-22T01:02:26Z: 755 images for the 90 coded folders.
- **Requests.** All four models ran at the same time, from 2026-12-22T01:02:26Z. Each asked the 90 episodes once. Every request gave an answer that counts at the first try, so no request was repeated and no episode is without a grade.
- **Score sheets.** Each has the 90 rows of the blank score sheet, in its order, with a step in every row.
  - `gpt-6.2-sol`, ended 01:06:00Z: sha256 `8316f39f6eed549b62d55db36b3f485c22b8cfecf7ccf9785d28fcbb49f1bf47`
  - `claude-sonnet-5-5`, ended 01:06:36Z: sha256 `5b8e15c0a2c81b12b8689e58d2bfb30f94601de6385496e9a28f68b36517fbba`
  - `gemini-4-neon`, ended 01:08:44Z: sha256 `9af4a3dd5889f4e62001d9f18e83fa56693af720dc561f271f7dfadb5e4040ce`
  - `gemini-robotics-er-2-preview`, ended 01:05:49Z: sha256 `05e16b4ffa004be69f228b98c7788dc064291f6d4bec399dc367d5f695a28ab4`
- **Models that answered.** The Gemini API named `gemini-4-neon` and `gemini-robotics-er-2-preview` as the model version of every answer, and Claude Code named `claude-sonnet-5-5` as the only model of every run. Codex CLI was called with `gpt-6.2-sol`; our log holds no model name from its answers.
- **What has been shown.** The script printed the counts and hashes above. The preparer checked the logs by counts (requests, images, exit codes, tokens, the number of different steps a model used, notes that match words for missing images), and read part of one sentence of one note, which matched those words, to see that it did not report missing images. No grade and no note of a model has been shown to the human grader, who had committed no grade when the models ran.

### Round 1, the first grading by the human grader, 22 December 2026

- **Grades.** The grader graded the 90 coded episodes of the first grading in the order of the score sheet. The first grade was saved at 2026-12-22T09:11:47Z and the last at 2026-12-22T09:49:46Z. The filled score sheet is `study/grades/round1_first/score_sheet.csv`, with sha256 `8a3e33276da4c51f5d024a3f076510829cdac94762502aadeb7e5b630c151417`. It has the 90 rows of the blank score sheet (sha256 `1ee7efef0f41630d535a289d12470093c558e7e81e9ba1c3535816577b9ea4b8`), in its order, with a step from 0 to 4 in every row. 13 rows have a note.
- **Viewer.** The grader used a viewer that is not a registered tool: `study/grade_server.py`, with sha256 `26d7f8ee1edb84468bf0256f4aaa83aa0078ace674282a3c0b56a0afcf8b4d1a`, written by the preparer on the day of the grading. It serves the grader's folder to a browser and reads nothing else. It shows the three videos of one coded episode side by side with the task name, the target object, the receptacle and the step text of section 4, plays them at 0.5, 1, 2 or 3.3 times real time (3.3 times is the speed of the files as stored), and writes each grade to a copy of the score sheet. It takes a grade only for the first episode without a grade, or a change to an episode graded before. Before the grading it was tried on five episodes of the run of 7 December, not on a study episode.
- **Log.** The viewer's log is `study/grades/round1_first/journal.jsonl`, with sha256 `f0d778a9640fd6b96bbdd625f6f1239cf886b1cb773215e4d9910dd30325f018`: 92 lines, one per saved grade with its time. 90 are first grades, saved in the order of the sheet. 2 are later saves of an episode graded before; both changed the note and neither changed the step.
- **Questions to the preparer.** Before or during the grading the grader asked the preparer two questions about the rubric. To the first, the preparer gave the step text and the scoring rules of section 4 in Korean. To the second, whether an object that was picked up and moved but did not reach the receptacle scores 2 or 3, the preparer answered from section 4: 3 if at some time the held object touched nothing but the gripper, 2 if it never left the table, and the lower step if unsure. The preparer had not read a grade or a note of a model, or a verdict, when answering.
- **What has been shown.** The preparer checked the filled score sheet and the log by counts and hashes and has not read the grades or the notes. The preparer has shown the grader no grade and no note of a model. The key has not been opened, and the assignment and the private plan files have not been opened since the filing.

### Round 1, the copies for the second grading, 22 December 2026

- **Order.** The first grading was committed first (commit `a4ce0d38a3da03ae28d72ae9e192af7e6a908445`). The copies for the second grading were made after it.
- **Script.** `blind_coding.py regrade` (sha256 `d838d22ca4eb00b0fc760ace165a55d70145058dc389df4f68929c0601d58470`, unchanged; `prereg_analysis.py` sha256 `0044aafb5357e1834b535582b582be9b92e0e9741e6192eed2b40dd15927eaad`, unchanged) ran on the frozen private folder from 2026-12-22T09:53:58Z to 2026-12-22T10:09:12Z and printed one line. We quote it with the path of the grader's folder left out:

  > coded 18 episodes for the second grading into [the grader's folder]; to publish before the key is opened: second key sha256 33193af03a45aa98ef3402e6b77866c3805c34f2b6b37d06b6322edbe37103bd, freeze record sha256 8f32d54c28a23ee3922ed21e642c9166fa193a01f5f73da28f9e0e37e09d589d

- **Hashes.** The key of the second grading has sha256 `33193af03a45aa98ef3402e6b77866c3805c34f2b6b37d06b6322edbe37103bd`. The freeze record now names this key too, and has sha256 `8f32d54c28a23ee3922ed21e642c9166fa193a01f5f73da28f9e0e37e09d589d` (before: `09b8b5cfa26c565d27d2513d467b44092ff90be07863527faee705aa46fc9b46`). The key of the first grading, the table of outcomes and the manifest have the hashes of the freeze.
- **The grader's folder of the second grading.** 18 coded folders, each with the three videos (54 videos), and a blank score sheet of 18 rows, 6 per task, with sha256 `0e2dc38ad768f3e42e79ed528bbf5729cd5ce218a39d1af7fe41fb53907c0c5e`. No code in it is a code of the first grading.
- **When it is graded.** A week after the first grading: on or after 29 December 2026.
- **What has been shown.** The script printed only the line above. The keys have not been opened. No verdict and no table by arm has been displayed, and the assignment and the private plan files have not been opened since the filing.

### Round 1, step grading of the second-grading copies by language models, 22 December 2026

This belongs to the addition of the Deviations entry of 22 December 2026. It is not a registered step.

- **Script and input.** `agent_grading.py` with sha256 `56fae19a224a789779837b119c7c4cf9a0ccb805e9e06e4d4225f170472d335b`, unchanged, on the grader's folder of the second grading and its blank score sheet (sha256 `0e2dc38ad768f3e42e79ed528bbf5729cd5ce218a39d1af7fe41fb53907c0c5e`).
- **Frames.** Made from 2026-12-22T10:10:41Z to 2026-12-22T10:11:21Z: 150 images for the 18 coded folders.
- **Requests.** All four models ran at the same time, from 2026-12-22T10:11:21Z. Each asked the 18 episodes once. Every request gave an answer that counts at the first try, so no request was repeated and no episode is without a grade.
- **Score sheets.** Each has the 18 rows of the blank score sheet, in its order, with a step in every row.
  - `gpt-6.2-sol`, ended 10:12:00Z: sha256 `2595116547ea2e5a26ddef861f6894afc8e578b172e41b50f188a96f556697ec`
  - `claude-sonnet-5-5`, ended 10:12:26Z: sha256 `81cbedf4c89c3ad14d73b709298eec7f844b5937cbe0dd8bc57571f817ac8a92`
  - `gemini-4-neon`, ended 10:12:25Z: sha256 `95fdf1407d0f949bbb5043cc22406241f0b46692bf4cdf8bc917456c045fa69d`
  - `gemini-robotics-er-2-preview`, ended 10:12:05Z: sha256 `2849281caa814d8f9672fc9eff703b147a681ef20844b7966dda95d8b5d44b94`
- **Models that answered.** As in the first run: the Gemini API named `gemini-4-neon` and `gemini-robotics-er-2-preview` as the model version of every answer, and Claude Code named `claude-sonnet-5-5` as the only model of every run. Codex CLI was called with `gpt-6.2-sol`; our log holds no model name from its answers.
- **What has been shown.** The script printed the counts and hashes above. The preparer checked the logs by counts (requests, images, exit codes, the number of different steps a model used, notes that match words for missing images, of which there were none). No grade and no note of a model has been shown to the human grader, who has not yet graded the second-grading copies.

### Round 1, the script for the model-grading numbers, 22 December 2026

This belongs to the addition of the Deviations entry of 22 December 2026. It is not a registered analysis.

- **Script.** `study/agent_agreement.py`, with sha256 `b4bd6ff1fb98b486cda25479a184c7cfc2dd46628c1dcc03129ecf330d60a25c`. It is published here before the key is opened, as the Deviations entry says. It runs after `blind_coding.py merge`, on the merged episode table. Before it prints anything it runs the checks of `prereg_analysis.py` on its inputs: the plan against its hash, the assignment against its commitment, the table against the table of outcomes frozen before grading, the human grader's score sheets against the table and the keys, and both gradings complete. A model's grades are placed by the key of the grading, as the human grader's are.
- **What it prints.** The numbers named in the Deviations entry, for each model, with `gemini-robotics-er-2-preview` under its own heading. Beside Cohen's kappa with quadratic weights it prints kappa with linear weights, the weights of the registered repeatability check.
- **A choice made before any grade was read.** The step-score comparisons with a model's grades are computed for the pairs for which the registered analysis prints a step score: mix against droid and polaris against droid always, mix against polaris only if the registered test of H1 rejects. They are computed by the registered `compare` on a table that holds the model's grades in place of the human grader's.
- **How it was written and checked.** The preparer wrote it without having read a grade or a note of a model or of the human grader, or a verdict. It has been run only on made-up data (its `selftest`). An outside model (`gpt-6.3-astra` through Codex CLI) reviewed it twice, with the registered script and the Deviations entry and nothing else. The first review found that the tables of the two repeat gradings were not printed and that the table was not checked against the frozen table of outcomes. Both were fixed, and the second review found no defect.

### The three new simulator runs, 22 to 24 December 2026

This belongs to the addition of the Deviations entry of 22 December 2026 about the simulator. It is not a registered step, and its numbers are not registered results.

- **Queue.** `study/sim3_q.sh` (sha256 `5bab728fe9531735ca8b123a68dd3d5f61ff385cf568980682d5fe33389fdd49`, unchanged) was started once, at 2026-12-22T11:34:49Z, after the Deviations entry was published (commit `5adf14b548a800ce150198b5d19a00f7503cd634`). It ended by itself at 2026-12-24T02:40:47Z. It was not started again, its stop file was not used, and it wrote nothing to its error file. No try was stopped or started by hand.
- **Tries.** The first try of each arm counts, so no second try was made.

  | Arm | Run | Started | Ended | Minutes | Episode records | With a success mark |
  |---|---|---|---|---|---|---|
  | `droid` | `rl-sim3-droid` | 2026-12-22T11:34:49Z | 2026-12-23T00:38:15Z | 783 | 240 | 240 |
  | `polaris` | `rl-sim3-polaris` | 2026-12-23T00:38:15Z | 2026-12-23T13:50:30Z | 792 | 240 | 240 |
  | `mix` | `rl-sim3-mix` | 2026-12-23T13:50:30Z | 2026-12-24T02:40:47Z | 770 | 240 | 240 |

- **The queue's log.** `study/sim3/queue_log.txt`, 8 lines, sha256 `b463d1347583de0f5885c674452d9aab533e820a88abfba9ae74af1f6f826353`. It names the image digest that each try used; they are the registered digests of section 1.
- **Analysis.** `study/sim_compare.py` (sha256 `825ddc7155232f2ebe201d0bee7cb2b4f7860de4e40879fbb00c0868de64b16d`, unchanged) ran once on the machine of the runs, at 2026-12-24T02:56:04Z, on the queue's log and the episode records. It refused nothing. Its report is `study/sim3/report.txt`, 64 lines, sha256 `1f31296a0e15795cffdc543c940c8d22a6bb4babf775419af62ac323b2fb7f6f`.
- **Totals.** Successes of 240: `droid` 45 (18.8%), `polaris` 62 (25.8%), `mix` 75 (31.2%).
- **Tests over the 40 tasks** (exact two-sided sign test over the unequal tasks, as declared).

  | Pair | Ahead | Behind | Equal | p | Share of the unequal tasks won [exact 95%] | Difference of the totals | Mean per task, of 6 [bootstrap 95%] |
  |---|---|---|---|---|---|---|---|
  | Hs1, `mix` against `droid` | 18 | 2 | 20 | 0.0004 | 0.9000 [0.6830, 0.9877] | +30 | +0.75 [+0.42, +1.10] |
  | Hs2, `mix` against `polaris` | 13 | 5 | 22 | 0.0963 | 0.7222 [0.4652, 0.9031] | +13 | +0.33 [-0.07, +0.72] |
  | Ss1, `polaris` against `droid` | 13 | 9 | 18 | 0.5235 | 0.5909 [0.3635, 0.7929] | +17 | +0.42 [-0.03, +0.93] |

  Hs1 is rejected at 0.05, with `mix` ahead. Hs2 was therefore tested, and it is not rejected at 0.05. Ss1 is secondary and without correction.
- **Order.** The order of the totals is `droid` < `polaris` < `mix`. This is the order of section 1.
- **SpoonInMugTask.** Successes of 6: `droid` 3, `polaris` 2, `mix` 3.
- **By task.** The successes of each arm on each of the 40 tasks are in the report.
- **A second count.** The preparer counted the success marks of the 720 episode records once more, with a few lines that do not use the analysis script. The totals (45, 62, 75) and the SpoonInMugTask numbers (3, 2, 3) are the same.
- **The episode records.** They stay on the machine of the runs. For each run, the `sha256sum` lines of its 240 `static.json` files, sorted by path, have this sha256: `droid` `c8289c6aa1f9535930d99c168a46a1283d23bef9a0bdc69c311ee362e281b0a2`, `polaris` `d899982867222c6cd951e1b5da15213ea22eada084e34137d0ade4274f2abb3c`, `mix` `e78aaeda16e9d133e50b378687f573ee62c6e811b3aac9aab870a981420d3460`.
- **How to read it.** The limits of the Deviations entry hold: one run per arm, and a test that counts tasks. The rejection of Hs1 says that these two runs differ in more tasks one way than the other. Runs of the same arm in section 1 differ by up to 13 successes of 240, which is the size of the difference of the totals of `mix` and `polaris` here.
- **What has been shown.** These simulator numbers are not blind to the arm, and the human grader has seen them before the second grading. The coded folders of the second grading name no arm. For the real arm nothing has changed: the keys have not been opened, no verdict and no table by arm has been displayed, and the assignment and the private plan files have not been opened since the filing. The parts "Beside the real arm" of the Deviations entry are made after the key is opened.

## Deviations

### 22 December 2026, before filing: a plan that the platform ends after a failed start

Section 3 says: "Once an episode of the study has run, we do not file again in round 1 and we do not stop the run."

On 22 December 2026 the platform wrote about an image that fails to start: "The plan does not stop. The platform starts that image once more, and meanwhile the episodes of your ready images run. If the second start also fails, each episode of that image ends with an error, and each episode gets up to 3 tries. When one episode has used its 3 tries, the platform ends the whole plan, cancels the episodes that did not run, and sends you a mail with the error."

Under the registered rule such a plan would leave one arm without an episode. We add one exception, fixed before filing:

- It applies only if the platform itself ends the plan, its mail names a failed start of an image, and no episode of that image was recorded.
- The episodes that the ended plan recorded are published with their records. They are part of no test.
- We repair the fault and file the whole plan again, all 90 episodes, with the same names, assignment and seed. If the repair changes an image or the plan file, Deviations gets the new hashes before the new filing.
- The exception can be used once.

The condition does not depend on a result of an arm that ran. In every other case the registered rule stays.

### 22 December 2026 in Korea (21 December, 15:39 UTC), at filing: the platform's record in place of its answer

Section 3 says: "The order and the scene that count are the ones in the platform's answer to the first filing that it accepts and runs." Our client got no answer to the filing request within its 30 seconds, and the platform accepted the plan. We did not send the request again, because a second request could have filed the plan twice. The order and the scene that count are those of the platform's record of this submission, read 8 minutes after the request (Filing record). Nothing else changes.

### 22 December 2026, after the freeze and before any grade is known: language models also grade the steps (an addition)

This entry adds a measurement that is not registered. It changes no registered outcome, test or procedure. The registered step score stays the grade of the human grader (section 4), and the tests of section 5 are run on it as registered.

**What is added.** Four language models grade the coded episodes of the first grading on the step rubric of section 4, each alone. We report how their grades agree with the human grader's. Everything that comes from these grades is reported as exploratory and labelled as not registered.

**State when this entry was written.** The manifest is frozen (Filing record). The human grader has the grader's folder and has committed no grade. No model has been shown a frame of a study episode. The key has not been opened, and the assignment and the private plan files have not been opened since the filing.

**Graders.** One request per episode, each request independent of all others, one run per model:

- `gpt-6.2-sol` (OpenAI), through `codex exec` of Codex CLI 0.179.0, reasoning effort medium, read-only sandbox, with the images attached;
- `claude-sonnet-5-5` (Anthropic), through Claude Code 2.1.353 in print mode, with the Read tool only, which it uses to open the images;
- `gemini-4-neon` (Google), through the Gemini API (`v1beta`, `generateContent`), default settings;
- `gemini-robotics-er-2-preview` (Google), in the same way. This is a preview model for robot scenes, and we report it apart from the three others.

**What a model gets.** The task name of the score sheet, the target object and the receptacle of that task, the step rubric and the scoring rules of section 4 word for word, and still frames of the episode's three coded videos. It gets no episode id, no endpoint name, no verdict, no other episode and nobody's grade. The frames go to OpenAI, Anthropic and Google.

**Frames.** One row for every 60th frame from frame 0 (2 seconds on the rig, which records 30 frames a second), and a last row with the last frame of each camera. A row shows the wrist camera and the two exterior cameras side by side, 640 by 360 pixels each, with the time printed on it. Three rows make one image, so a 90-second episode gives 16 images.

**An answer that counts.** A JSON object with a step from 0 to 4, a note of one sentence, and the time printed on the last row. The time is the check that the model received the images: a model that did not get them cannot name it. A request is repeated, at most twice, only if it gave no answer that counts. It is never repeated because of the step or the note of an answer. An episode without an answer that counts has no grade from that model, and we report how many there are.

**Script.** `agent_grading.py` (sha256 `56fae19a224a789779837b119c7c4cf9a0ccb805e9e06e4d4225f170472d335b`) holds the request text, the frame rule, the model names and the rule above.

**Trial before this entry.** The script was tried on 5 episodes of our run of 7 December on this rig. They have other tasks, and the target object and receptacle of those tasks were filled in.

- In the first trial the images did not reach two of the three tools. One model then answered step 0 for all five episodes, in the required form. The check on the printed time was added because of that.
- In the second trial all four models gave an answer that counts for all 5 episodes at the first request.
- Between the trials we changed how the images are passed to the tools and added the check. We did not change the rubric text, the frame rule or the models, and nothing was changed to bring the models' grades closer to anyone's.

**Order and blinding.**

- The preparer runs the models on a machine that holds the grader's folder. That machine holds the assignment, but neither the key nor the inventory, so nothing on it links a coded folder to an episode, an arm or a verdict.
- The script prints counts and the SHA-256 of each model's score sheet. We publish these hashes in a commit before the key is opened.
- The human grader sees no grade and no note of a model before both human gradings are committed.
- When the 18 fresh-coded episodes of the second grading are issued, each model grades them once in the same way. This gives each model's agreement with itself.

**What we will report**, for each model and labelled as not registered:

- the number of episodes with a grade;
- against the human grader's first grades, over the episodes that both graded: the share of equal grades, Cohen's kappa with quadratic weights, and the table of grades against grades;
- the same between the model's two gradings of the 18 episodes, beside the same for the human grader's two gradings;
- how often a grade of 4 and the platform's verdict of success go together, for the human grader and for each model;
- the step-score comparisons of section 5 computed again with the model's grades in place of the human grader's, beside the registered results. These are descriptions. No hypothesis of section 2 is tested with them.

The script for these numbers is added, with its hash, before the key is opened.

**Limits.**

- A model sees frames 2 seconds apart and the human grader sees the videos. A difference between them mixes what was seen with how it was judged.
- Each model runs in its vendor's own tool, which adds instructions of its own. The three tools differ.
- A model's answer can differ from run to run. We run each model once.
- The model names are those served on the day of the run. A vendor can change or withdraw a model, the preview model above all.
- Five trial episodes cannot show how well the models grade.

### 22 December 2026, after the first grading and before the key is opened: the three images are run again in the simulator (an addition)

This entry adds a measurement that is not registered. It changes no registered outcome, test or procedure, and no claim of section 2.

**Why.** S4 sets the order of the arms on the real arm beside the simulator order of section 1. That order comes from runs made under mixed settings, and the weight 0.25 was chosen on one of them. We add one new run of each arm, all three made the same way from the study's images and declared here before any of them is started.

**State when this entry was written.** The real-arm run has finished and the manifest is frozen. The first grading is committed and the second is not yet done. The key has not been opened, no verdict and no table by arm has been displayed, and the assignment and the private plan files have not been opened since the filing. We know the simulator results of section 1. By our records, four of its runs were made from 5 to 7 December with the images of the three arms, after the weight was chosen: `droid` 44 and 54, `polaris` 61 and `mix` 74 of 240. Section 1 lists them among the runs with the study's serving code.

**Runs.** Three runs on the machine that made the runs of section 1, in the order `droid`, `polaris`, `mix`.

- Image: the registered digest of the arm (section 1). The queue script checks the digest before it starts a run.
- Size: the 40 tasks of section 1 with 6 episodes each, 240 episodes. The task names are in the analysis script.
- Launcher: the one that made the runs of section 1 with the study's serving code. It starts the image, a RoboLab server with 6 clones of the scene, and 6 clients that each run the 40 tasks once. Its files are kept with the study: `chain_refn.sh` (sha256 `9869a5f5dc18d2e0051309cbb9f47465ebf88bd8dd76a1c3297b99cc0c4b05e8`), the entry script of its proxy (`d08bc9ffff6e8bc90f6c68358fc63d1cb77ffd37f6ab19a03f54025cc6b7cd9b`), the check `rl_done.py` (`2466cc8552f259a34146848356e4720a0dc9ee5cdc7586789275754f94a9a243`) and the task list (`aae76fd86afa54fdc35046e538cbdce27fde18a6f7771977578b2f3fc610d9ea`). The client is positronic 0.4.4.
- Queue: `study/sim3_q.sh`, with sha256 `5bab728fe9531735ca8b123a68dd3d5f61ff385cf568980682d5fe33389fdd49`, published with this entry. It checks these four hashes and the image digest, starts the tries one after another, writes every try to its log before it starts and its verdict when it ends, and applies the rule below. Only one queue can run at a time.
- Seeds: there are none to set. The RoboLab server has no seed option, and the policy draws its actions without a fixed seed. The episodes of two arms are therefore not paired one to one. The unit of the comparison is the task.

**A run that counts.** Each arm gets at most two tries, and the queue script decides by two checks alone:

- `rl_done.py` passes: each of the six clients holds exactly one episode of each of the 40 tasks and ended with exit code 0;
- the six client folders hold 240 episode records, and all 240 have a success mark.

The script writes a line to its log when it starts a try, and a line with its verdict when the try has ended and been checked. The log is the record: the arm's run is the first try whose end line says that it counts. A try that was started and has no such line has failed, whatever the reason: a check that failed, a try that was cut short, or a fault that kept the script from checking it or from writing the line. After a failed first try the script starts the second, in full and under a new name; no episode of the first try is used, and we report it. Every try has a time limit of 17 hours, set when it starts. We do not stop a try by hand, and only the queue script starts one. A try that anything cuts short, the time limit or a failure of the machine, has failed and is one of the two tries. If the queue itself ends early, through a failure of the machine or through its stop file (which ends it between two tries, if the machine is needed), we start the same script again; it reads its log and goes on with the tries that are left, so a try that was started is never made again, and a try whose end line says that it counts stays the arm's run. If both tries fail, the arm has no run. No try is made because of a score.

**Analysis.** `study/sim_compare.py`, with sha256 `825ddc7155232f2ebe201d0bee7cb2b4f7860de4e40879fbb00c0868de64b16d`, published with this entry. It takes the run of each arm from the queue's log and prints nothing before the queue has ended. It reads the episode records again and refuses to report if a run that the queue counted has a missing, repeated or unknown task, an episode without a success mark, a record that names a key twice, or an episode record that is the same file as another; we would then report that refusal and no result. For a pair of arms and a task, the difference is the number of successes of the first arm minus that of the second, each out of 6.

- Hs1, `mix` against `droid`: the exact two-sided sign test over the tasks whose difference is not zero, at 0.05.
- Hs2, `mix` against `polaris`: the same test, made only if Hs1 is rejected. If it is not made, we report for this pair only the difference of the totals and the mean difference per task with its bootstrap interval: no count of tasks ahead or behind, no share and no p-value.
- Ss1, `polaris` against `droid`: the same test, without correction.
- A comparison with an arm that has no run is not estimable. If Hs1 is not estimable, Hs2 is not tested.
- For each tested pair: the number of tasks ahead, behind and equal, the share of the unequal tasks won with its exact interval (not defined if no task is unequal), the difference of the totals, and the mean difference per task with a percentile bootstrap interval over tasks (10,000 resamples, the seed of section 5).
- The order of the three totals, with equal totals shown as equal, and whether it is the order of section 1. The successes of each arm on SpoonInMugTask. The successes of each arm on every task.

What the test assumes. It holds its error rate if, when the two checkpoints do not differ, each unequal task is as likely to fall to one arm as to the other, and the tasks fall independently of each other. The first holds if exchanging the two checkpoints changes nothing. The second we cannot check with one run per arm: something that acts on a whole run would move all its tasks together, and the test would count it as a difference between the checkpoints. A rejection therefore says that the two runs differ in more tasks one way than the other. "Ahead" means that an arm won more of the unequal tasks. It gives neither the sign nor the size of the difference of the totals, which we report beside it.

**Beside the real arm.** After the key is opened we set these beside the registered results, as descriptions:

- the order of the three totals of these runs beside the order of the pooled success rates on the real arm (S4 itself stays as registered, against the order of section 1);
- for each pair whose two arms have a run, the sign of the difference of the totals in these runs beside the sign of the mean paired difference on the real arm. Both numbers are reported whether the pair is tested or not;
- the successes of each arm on SpoonInMugTask beside those on `put-spoon-in-mug` (E1).

We compute no measure of agreement between the simulator and the real arm, and make no test of it.

**Order.** The runs are started after this entry is published. The preparer starts the queue. The runs are not blind to the arm and need not be: the simulator marks success itself. Their results go into the Filing record when the queue has ended.

**Limits.**

- One run per arm, so an arm and its run cannot be told apart (see "What the test assumes"). In section 1, runs of the same arm differ by up to 13 successes of 240.
- The six episodes of a task in a run use six clones of one scene, stepped together in one process, so they may not be six independent tries. This is why the test counts tasks and not episodes. A rejection is about these 40 tasks in this setup.
- The 40 simulator tasks are not the three tasks of the real arm. Only SpoonInMugTask has a counterpart among them. Whether the two orders agree is a single observation, and it does not show that the simulator predicts the real arm, or that it does not.
- The runs are made after the real-arm run, by people who know the earlier simulator results. Declaring the runs, the rule for a run that counts and the tests here, before the first run starts, is the protection we have.

### 25 December 2026, before the second grading and before the key is opened: the day of the key, open choices fixed, and descriptions added

This entry has three parts. Part A fixes when and in what order the key is opened; section 4 names no day. Part B fixes choices that sections 2 and 7 leave open. Part C adds descriptions that are not registered. B1 narrows the second-round rule of section 7 and is a deviation. Nothing else that is registered changes: no outcome, no test, no other procedure, and no claim of section 2.

**State when this entry was written.**

- The real-arm run has finished and the manifest is frozen. The first grading is committed. The second grading is not done.
- The key has not been opened. The preparer has displayed no verdict and no table by arm, and has not opened the assignment or the private plan files since the filing.
- The score sheets of the four models are sealed. Nobody has read a grade of a model. On 22 December the preparer read part of one sentence of one model's note, to see that it did not report missing images (Filing record); no other note of a model has been read. The preparer has not read the grades or the notes of the human grader.
- The author has graded all 90 coded episodes once and so has seen what happened in each, without its arm. We know the simulator results of section 1 and of 22 to 24 December (45, 62 and 75 of 240).
- Since the run, the author has seen no verdict of the platform for a study episode. This is the author's statement of 25 December.
- On 25 December an AI review of the public repository, without access to the private folders, proposed additions. This entry takes up some of them.

**Part A. The key.**

Section 4 says: "Only then is the key opened and the episode table filled in." It names no day.

1. The second grading is done on or after 29 December 2026 and committed, as registered.
2. The key is not opened before 5 January 2027, 00:00 UTC.
3. Nothing is added to Deviations between 3 January 2027, 00:00 UTC and the opening of the key, except the record of a fault. An analysis that is first described after the key is opened is reported as made with the results known.
4. Before the key is opened, in this order:
   - (a) the second grading, committed;
   - (b) the guess and the cause of part C (C4, C5), with the SHA-256 of their sheet committed;
   - (c) the recording lengths of part C (C3), with the SHA-256 of their file committed;
   - (d) a snapshot of this repository by a third party, with its address and time in the Filing record;
   - (e) a rehearsal: `additions_after_key.py selftest --keep DIR` builds a made-up study of the real shape (90 episodes, 18 re-graded, a made-up assignment, model sheets) in a folder of its own through `blind_coding.py` (`manifest`, `code`, `regrade`, `merge`) and runs `prereg_analysis.py analyse`, `agent_agreement.py` and the script of part C on it, one after the other. The Filing record says whether it ran through.
5. After the key is opened: `merge` and `analyse` run with the registered hashes. The output of `analyse` is committed by itself, with its SHA-256, before any other script reads the table. Then `agent_agreement.py` runs, then the script of part C, and each output is committed. The script of part C stops unless the guess sheet and the file of recording lengths have the SHA-256 values of 4 (b) and 4 (c), and unless the models are the four of the entry of 22 December, each in its group and with the score sheets whose SHA-256 the Filing record gives. With the outputs we publish the guess sheet and its journal, the file of recording lengths, the station of every episode as the script read it, and the models' score sheets.
6. If a registered script stops on the real inputs, we use no line that it printed. The check that failed and the reason go into Deviations before anything is changed, and an outside model reviews the change. A change to how an input is read leaves the analysis as registered only if the changed script takes the same outcomes, grades and assignment from the inputs that the registration describes; the entry says what is read differently, and the outside model checks this. A change to a test or a statistic is reported as not as registered. The unchanged script and what it printed are kept.
7. Until the key is opened, the author opens no page, replay or mail of the platform that shows a verdict of a study episode. If it happens, the Filing record says what was seen and when.

**Part B. Choices that sections 2 and 7 leave open.**

B1. The second round. Section 7 says: "A second round runs only if the platform grants the credits, and only under these rules". It gives no day and does not say what "grants" covers. We fix:

- **When a second round is possible.** Only in the cases in which the table of section 7 gives one. This entry adds no case.
- **The request.** In each such case, in either branch, we ask the platform once, after the output of the registered analysis is committed. The mail gives the round-1 results as the analysis prints them. Its date and what it shared go into the Filing record.
- **The decision.** The second round is filed if the platform grants credits after that request and, on 15 February 2027, our account can reserve the platform's quote for the round-2 plan, using only the credits specified below. Without a grant after the request there is no second round, whatever the account holds, and we say so. Nothing else decides: not the size or the direction of a round-1 estimate, and not a sensitivity result.
- **Which credits pay.** Only credits that the platform granted for this study: those of the grant after the request and, with them, what is left of the platform's grant of 320 credits of December 2026. We count the charge of round 1, 253.5 credits, against that grant, so 66.5 credits of it are left. The 6.60 credits that the account held before that grant are not used for a second round, and we buy none.
- **What this changes.** Section 7 names no day and no request. The day, the single request and the need for a grant after it narrow section 7. They cannot give a second round where section 7 gives none.
- **A limit.** The platform decides about the grant with the round-1 results in hand, because the request shows them. Whether a second round exists can therefore depend on those results through the platform's decision. We say this wherever a second round is reported.

B2. Step score in a second round. Section 7 says: "A second round has a step score only if that extension includes it." It will not. After the key is opened the author knows which arm made each episode of round 1 and could recognise an arm in round 2, so a step score graded by the author would not be blind in the way round 1 is. A second round has the primary outcome only.

B3. The conditional logistic model. Section 2 names three fits: "without slot position, with one slot effect for all tasks, and with a slot effect for each task." All three are in the output. The fit without slot position is the one we cite when we cite one.

B4. The model graders. `gemini-robotics-er-2-preview` stays reported apart, as declared on 22 December. The step-score lines that `agent_agreement.py` prints for a model are read by the rule of C6 and in no other way.

**Part C. Descriptions that are added.** They are not registered. Every number by arm is computed after the key is opened, by `study/additions_after_key.py` (sha256 `77294b8a1a462a84cfc37e383b4ae96c6965bb7dc032fbd92357ed187ab64c9a`), which is published with this entry and has run on made-up data only. None of them is a test of section 2, and none decides about a second round.

C1. The two stations. The Filing record says: "Block 7 of `put-spoon-in-mug` has two episodes with one value and one episode with the other." The script reads the value of `workspace_bounds` of every counted attempt from the download. It stops unless that block is the only one with two values, and unless every episode lies in the folder of the download that the Filing record gives its place in the plan order of its task, with the value that the Filing record gives that folder (for this task: folders 7 and 8 with one value, folder 9 with the other). The report prints the station of every episode of this task.

- For each pair of arms that the registered analysis tests (`mix` against `droid`; `polaris` against `droid`; `mix` against `polaris` only if H1 is rejected), the 29 pairs that are left without that block: how many pairs have both successes, only the first, only the second, and neither, and the mean paired difference. No p-value and no interval.
- If H2 is not tested, `mix` against `polaris` gets only the number of pairs and the mean paired difference.
- The successes on `put-spoon-in-mug` by value of `workspace_bounds`: all arms together (of 20 and of 10 episodes), and by arm.
- `sponge-in-bowl` ran on one station and `marker-in-mug` on the other, so for these two a task and its station cannot be told apart. We state this as a limit.

C2. The platform's words. By arm and task, the number of counted attempts with each verdict word (`Success`, `Fail`, `Ran out of time`, `Safety`). For the attempts with `Ran out of time`, the first grades of the human grader, by arm. The operator's notes as the inventory holds them, word for word, by arm. We do not sort the notes into kinds.

C3. The length of the recording. E2 is not reported. Section 2 says: "E2 is reported only if a rule that reads a time for every success from the download is added to Deviations before the manifest is frozen, because the time is a column of the frozen table of outcomes." No such rule was added before the manifest was frozen.

- What is added is another measurement. For each coded folder of the first grading we take the number of frames of each of its three videos. The recording length is the number of frames of the wrist video divided by 30; section 4 says of our earlier downloads from this rig that "an episode that ran to the 90 s limit holds 2,700 frames".
- The preparer computes it before the key is opened, from the coded folders alone, with `study/additions_blind.py` (sha256 `a0a1f1c8ebc04d2f5bc76aa9d02f0ce2c2a549f1ec62602f82029391630ccc62`). The number of frames is the number of samples of the video track, read from the sample table of the coded copy. The script prints the number of folders and the SHA-256 of its file, and nothing else. That hash goes into the Filing record before the key is opened.
- After the key is opened, by arm: the number of episodes with the verdict `Success`, and the median, the shortest and the longest recording among them; the same for the other episodes.
- This is the length of a recording. It is not the time to success: a recording can go on after the task is done, until the operator stops it. We make no test with it and draw no survival curve.

C4. Can the grader tell the arms apart? Section 2 lists "a judge who can tell the arms apart" among the limits.

- After the second grading is committed and before the key is opened, the grader watches the 90 coded episodes of the first grading once more, in the order of the score sheet, and records for each: a guess of the arm (`droid`, `polaris` or `mix`; one must be given), how sure (1, 2 or 3), and what the guess rests on (motion, outcome, both, neither). A guess cannot be changed once it is saved.
- The viewer is `study/guess_server.py` (sha256 `7ee4c946eed7d1370ee19a12d59865618e0bdca3c73bc67517f20b346c88204b`). It shows the same coded folder as the first grading and writes a sheet of its own. It shows the words of this entry, each with a short Korean gloss that is in the script. The SHA-256 of the filled sheet is committed before the key is opened.
- After the key is opened: the table of guesses against arms, and the number of right guesses of 90. The reference is our own assignment: the arms of each block exchanged in every way that it could have been drawn, each way equally likely, with the guesses and the grades held as they are. The script computes the exact distribution of the number of right guesses under it, and the share of it at or above the number seen. This share is a reference, not a test of section 2.
- The same for the episodes that the grader graded 4 and for those graded below 4, and the table of guesses against the platform's verdict. The number of right guesses by sureness and by what the guess rests on, without a reference.
- How to read it. The grader built the three images, knows the simulator order and has seen what happened in every episode. A guess can follow the outcome. If the arms differ in success, right guesses can rise above one in three without any cue from the motion. The exchange holds the guesses and the grades fixed, and both can depend on the arm; the two parts by grade do not isolate what the motion gives away either. A number above chance therefore does not show by itself that the motion gives the arm away, and a number at chance does not show that the platform's operator or labeller could not tell.

C5. Why an episode failed. In the same sitting, for every episode whose first grade is below 4, the grader records one cause: the first of this list that applies. The viewer asks for it only after the guess of that episode is saved, and does not say before whether the episode was graded below 4. The cause column and the viewer's journal show which episodes were graded below 4; the preparer does not open them, or the address at which the viewer gives its state, before the key is opened. Only one viewer can write to a sheet at a time.

1. Another object: the gripper grasped or carried an object that is not the target.
2. Missed the receptacle: the target was released or dropped at or above the receptacle and did not end in it.
3. Dropped on the way: the target was held and left the gripper away from the receptacle.
4. Held at the end: the target was still in the gripper when the recording ended.
5. No grasp: the gripper touched the target and never held it.
6. No touch: the gripper never touched the target.
7. Cannot tell.

After the key is opened we report the number of episodes with each cause, by arm. No test.

Frames in the paper. For each arm, one episode judged a success and one not, drawn by the script with the seed of section 5, are the episodes whose frames or clips we show, under the rule of section 8. A frame or clip that we choose by hand is captioned as chosen by hand.

C6. The model graders, by arm. A model and the human grader did not see the same thing. The human grader saw the videos, with the rubric in Korean and two answers from the preparer (Filing record). A model saw still frames 2 seconds apart with the English text of section 4, inside its vendor's tool, which adds instructions of its own (entry of 22 December). The human grader is one grader and not the truth. This holds for every number that sets a model beside the human grader.

- **Unchanged under a model.** For a model and a pair of arms for which the registered analysis prints a step score, the step-score result is "unchanged under the model" if two things hold. The exact sign-flip test on the model's grades gives the same decision at 0.05 as on the human grader's grades. The mean paired difference of the steps has the same sign (a difference of zero is its own sign). This says that the decision and the sign are the same, and nothing more: not that the size of the difference is the same, and not that a model could stand in for the human grader. It is not a test of section 2. `agent_agreement.py` prints up to 12 such p-values, four models times three pairs.
- **Difference from the human grader, by arm.** For each model and each arm: the mean of the model's grade minus the human grader's first grade, and the number of episodes in which the two differ. For each model, the largest difference between two arms of that mean, with the share of 10,000 random exchanges of the arms within blocks (the seed of section 5) that give a difference at least as large. The share is an estimate from those 10,000 exchanges, not an exact value. It is about the means of the signed differences only: a model that is one step above the human grader in half of the episodes of one arm, one step below in the other half, and equal everywhere else gives a share of 1. A large share therefore does not show that a model treats the arms alike.

C7. The simulated copies of the real cell. These are board results that we had seen before this entry.

- Beside its standard tasks, the competition's board ran 55 tasks in simulated copies of the real cell, in each of two simulators. Up to the `mix` image our server served these tasks through the code path of the real arm.
- RoboLab part, successes of 55. PolaRiS checkpoint: 29 and 30 (image v36b, two runs) and 28 (the `polaris` image). The mix: 34 and 29 (the `mix` image, two runs). The means are 29.0 and 31.5, a difference of 2.5 of 55. With three runs and two, this does not separate the two.
- MolmoSpaces part, successes of 55. PolaRiS checkpoint: 28 and 31 (v36b) and 35 (the `polaris` image). The mix: 32 and 35.
- The stock checkpoint ran there only with earlier serving code (25 and 23 of 55, image v35n, one run of each part), so it cannot be set beside these.
- Our later entries serve the mix with other code for these scenes. Their results (RoboLab part: 28 to 36 of 55 in eight runs) are not set beside the real arm either.
- After the key is opened we set these numbers beside the real arm for `mix` and `polaris` as they stand. We compute nothing from them.

C8. How many simulator references there are. Four will stand beside the real arm: the order of section 1 (S4, as registered), the three runs of 22 to 24 December, the board results of C7, and the runs of the entry of this date "the three images on 40 other simulator tasks, five runs each in a drawn order". With four references, that one of them agrees with the real arm is weak. We compute no measure of agreement and make no test of it.

**What a reader should count.** Outside the registered analysis these additions print by-arm tail shares of a reference distribution: up to 12 exact p-values from `agent_agreement.py`, 3 exact shares from C4 and 4 estimated shares from C6. The paper states this count beside the two confirmatory tests.

**What the hashes cannot show.** That a draw was the first one, that nobody looked early, and that the published scripts are the ones that ran. The entry gives the order of the steps and the files; the rest rests on our word.

**Review.** The scripts and this text were reviewed four times on 25 December 2026 by a model of another vendor (OpenAI `gpt-6.3-astra`, through Codex CLI): three reviews, then a fourth of the changes. What it required was changed. After the fourth review the reader of the queue's log in `sim4_compare.py` was made stricter in the two ways that it recommended, and two sentences of the entry on the key (the author's statement in the state paragraph and the credits in B1) were reworded as it proposed. These last changes were not reviewed again.

### 25 December 2026, before the key is opened and before any of these runs is started: the three images on 40 other simulator tasks, five runs each in a drawn order (an addition)

This entry adds a measurement that is not registered. It changes no registered outcome, test or procedure, and no claim of section 2.

**Why.** The entry of 22 December names two limits of its own runs. The first: "One run per arm, so an arm and its run cannot be told apart". The second is in section 1: the weight 0.25 "was chosen during the competition on the run that scored 87", a run on the same 40 tasks on which the arms were compared afterwards. These runs answer both: several runs of each arm in an order drawn at random, on 40 tasks that had no part in the choice of the weight.

**State when this entry was written.** The real-arm run has finished and the manifest is frozen. The first grading is committed and the second is not yet done. The key has not been opened. The preparer has displayed no verdict and no table by arm, and has not opened the assignment or the private plan files since the filing; what the author has seen since the run is stated in the entry of this date on the key. We know the simulator results of section 1 and of 22 to 24 December.

**The tasks.** RoboLab has 120 tasks. During the competition we split them into three lists of 40 that share no task: the 40 tasks of the competition's first board, the 40 tasks of section 1, and 40 others. These runs use the 40 others. Their names are in `study/sim4_tasks.json` (sha256 `c760e3db7b892e4486104dc497d289ac60660ba89df39a98c11b57eac4c65298`, a copy of our file of 22 November).

What we know about these 40 tasks:

- **Before the weight was chosen.** Two runs of all 40 tasks, on 22 and 23 November, with earlier serving code: the stock checkpoint, 72 of 240, and a fine-tuned checkpoint that is not part of this study, 63 of 240 (WRITEUP, section 5.3). Other runs of ours between 1 and 15 November hold single episodes of some of these tasks. All of this was before 26 November, the day we first had the PolaRiS checkpoint. The weight was then chosen on runs on the 40 tasks of section 1; no run on these 40 tasks was part of that choice.
- **The competition's board.** The final board ran 50 RoboLab tasks, and 15 of them are among these 40: `BananaOnPlateTask`, `BowlStackingLeftOnRightTask`, `CubesAndBlocksInBinTask`, `FoodPacking2BoxesTask`, `FoodPacking2CansTask`, `FruitsGreenLimesOnPlateTask`, `FruitsMovingOrangeOrLimeTask`, `FruitsOnPlate3Task`, `GrabAFruitTask`, `MarkerInMugTask`, `MouseOnKeyboardTask`, `OneBottleInSquarePailTask`, `RubiksCubeTask`, `StackYellowOnRedTask` and `UtensilsInMugTask`. The board scored our entries on them, the `polaris` and the `mix` image among them, one episode a task, and we saw those scores by task. The board never scored a mix of ours with another weight: every image that we submitted after the `polaris` image holds the mix of section 1.
- **After the competition.** Between 15 and 18 December, for another study of ours that is not published, the image of our final entry ran each of the 120 RoboLab tasks three times, with three clones of the scene. It serves the mixed checkpoint of this study with later serving code (section 1: "v37g, our final competition entry"). On these 40 tasks it had 44 successes of 120, and we saw them by task. Other runs of that study on some of these tasks replaced the policy by a programmed controller on part or all of the tasks.
- **So:** the mix has run on all 40 tasks, three episodes each, with other serving code than the `mix` image. The PolaRiS checkpoint has run on 15 of them, on the board, one episode each, and on the other 25 not at all. The stock checkpoint has run on all 40 with earlier serving code only. No run on these tasks set two of the three images of this study side by side under the same conditions, except the board on its 15 tasks.

**Runs.** Fifteen runs on the machine that made the runs of section 1: five of each arm.

- Image: the registered digest of the arm (section 1). The queue script checks the digest before it starts a run.
- Size: the 40 tasks with 6 episodes each, 240 episodes a run.
- Order: one order of the 15 runs, drawn once by the preparer on 25 December 2026 at 11:36 UTC with the operating system's random numbers, every order equally likely. It is `study/sim4_order.txt` (sha256 `f6417bd812e70aec80ca75f5f5537825073243b12378f8731e166f82e41016e1`), published with this entry: `droid` at places 1, 4, 5, 6 and 8, `polaris` at 2, 3, 7, 11 and 12, `mix` at 9, 10, 13, 14 and 15. The first draw is the one that counts; we cannot prove that it was the first.
- Launcher: `chain_refh.sh` (sha256 `9d7df492fb27c6f9984075b6caf9ed95c8cafb80ca871a2f5f344e823bfe852c`), our file of 22 November that made the two runs of November on these tasks. It differs from `chain_refn.sh`, the launcher of the entry of 22 December, in the two lines that name the task list, and in nothing else. The entry script of its proxy and the check `rl_done.py` are the files of 22 December, with the hashes given there. The client is positronic 0.4.4.
- Queue: `study/sim4_q.sh` (sha256 `f7aebafef089f276c406737a4054ad2dfd789774061ac690695393dc15c04729`), published with this entry. It checks these hashes, the order file and the image digest, and starts the runs one after another in the drawn order. Only one queue can run at a time.
- Seeds: there are none to set, as on 22 December.

**A run that counts.** The rule of 22 December holds for each of the 15 places in the order. A place gets at most two tries, and the queue script decides by the same two checks alone: `rl_done.py` passes, and the six client folders hold 240 episode records, all with a success mark. A second try is made right after a failed first try, in the same place, in full and under a new name. Every try has a time limit of 17 hours. We do not stop a try by hand, and only the queue script starts one. The queue's log is the record. If both tries of a place fail, that place has no run. No try is made because of a score.

**What we read while the queue runs.** The queue's log and the number of episode records. We read no success mark and make no count of successes before the queue has ended. The launcher writes each client's score into the output file of its try, and the clients write their episodes into their own logs; we do not open these files before the queue has ended.

**Analysis.** `study/sim4_compare.py` (sha256 `8a7e2c412d64bd52e7f4c916fdce654da67bf215602a19c62ede1f212e6e92d2`), published with this entry. It prints nothing before the queue has ended, and it makes the checks of `sim_compare.py` on the episode records. The unit is the run: its total is its number of successes of 240.

- Hr1, `mix` against `droid`: the exact two-sided permutation test on the run totals, at 0.05. The statistic is the difference of the two arms' mean totals. The p-value is the share of all ways of dividing the runs of the two arms into two groups of the sizes seen whose difference is at least as large in absolute value.
- Hr2, `mix` against `polaris`: the same test, made only if Hr1 is rejected. If it is not made, we report for this pair the totals of the runs and the difference of the means, and no p-value.
- Sr1, `polaris` against `droid`: the same test, without correction.
- If a place has no run, the test uses the runs that exist. The p-value is never below 2/252 = 0.0079 with five runs of each arm, 2/70 = 0.029 with four and four, 1/126 = 0.0079 with five and four, and 1/35 = 0.029 with four and three (with groups of different sizes the two directions are not mirror images). These are lower bounds: equal totals among the runs can raise the smallest p-value that is possible, up to 1 when all totals are equal. For each pair that is tested, the script prints the smallest p-value that its totals can give.
- No test uses a run that was made before this entry.

What the test assumes. The 15 places in time were given to the arms by a draw in which every order was equally likely, and nothing else about a place (the machine, the launcher, the time, a pause of the queue) depends on which arm the draw gave it. Take a pair of arms and the places of those two arms, with the places of the third arm as drawn. The null of the test is sharp: under every way of giving those places to the two arms, every run would have the total that it had, and the same places would have a run; this includes any effect of one run on a later one. Under this null, given the totals and the numbers of runs of the two arms, every division of the runs into two groups of those sizes is equally likely, and the test rejects with probability at most 0.05. The null is sufficient for this; that the two arms have equal mean totals is not. Something that acts on a whole run (the state of the machine, the time) is covered by the draw. Hr2 is tested only if Hr1 is rejected: the probability of rejecting any true null of the two is at most 0.05 over the whole sequence, which is not a statement given that Hr1 was rejected. A rejection is evidence against the sharp null for these 40 tasks in this setup. It gives neither the size of the difference on other tasks nor on the real arm.

Power, from a simulation under assumptions we cannot check in advance (`study/sim4_power.py`, sha256 `f25edec0a4a66c4863b82e9e6dfb7ec0b49002012aedb44f702a08f7c945630f`, published with this entry). Five complete runs of each arm; run totals drawn independently as rounded normal numbers with the same standard deviation in both arms, around 60 successes in one arm and 60 plus the difference in the other; 1,500 simulated pairs of arms for each cell. Each number is the share of pairs in which the test of that one pair rejects. With a standard deviation of 6, a difference of 15 successes is rejected in 0.91 of them, one of 13 in 0.82 and one of 10 in 0.59. With a standard deviation of 7 these are 0.82, 0.67 and 0.48. A standard deviation and a difference do not fix the power by themselves; other distributions of the totals give other numbers. These are not probabilities for Hr2, which is tested only after Hr1 is rejected. The standard deviations of the runs of one arm in section 1 and on 22 to 24 December were 5.3, 2.4 and 6.5.

Descriptions, without a test:

- every run's total, in the order of the runs, and the mean and the standard deviation of each arm's totals;
- for each task, each run's successes, and each arm's successes over its runs; for each pair of arms, the number of tasks on which the first arm has a higher share of successes, a lower share and the same share, without a p-value;
- each arm's successes on the 25 tasks that the board did not run and on the 15 that it did;
- each arm's successes on `MarkerInMugTask` and on `UtensilsInMugTask`.

**Beside the real arm.** After the key is opened and the queue has ended, as descriptions:

- the order of the three arms' mean totals beside the order of the pooled success rates on the real arm. S4 stays as registered, against the order of section 1; this is a further reference (see the entry of this date on the key, C8);
- for each pair, the sign of the difference of the mean totals beside the sign of the mean paired difference on the real arm;
- each arm's successes on `MarkerInMugTask` beside those on `marker-in-mug`. The entry of 22 December says of the 40 tasks of section 1 that only `SpoonInMugTask` has a counterpart on the real arm. This list holds a second task with the name of a real-arm task. We have not checked how far the two scenes are alike.

We compute no measure of agreement between the simulator and the real arm, and make no test of it.

**Order.** The runs are started after this entry is published. The entry is published before the key is opened, so the runs are declared without the real-arm result. Runs that end after the key is opened are made with it known. The rules above leave one thing to decide while they run: the stop file of the queue lets us pause it between two tries, for example when the machine is needed for other work. A pause is decided without a look at a result, and the log shows it. The Filing record gives the time of the first start, of the end of the queue and of the opening of the key, and the results when the queue has ended.

**What is published.** The queue's log and the output of `sim4_compare.py`, which holds every run's successes by task. The episode records stay on our machine. Hashes do not show that the draw was the first one, that no file was opened early, or that the published scripts are the ones that ran.

**Limits.**

- The six episodes of a task in a run use six clones of one scene, as on 22 December. The run-level test does not need them to be independent.
- The 40 tasks are fixed. They are not a sample of tasks, and a rejection is about these tasks.
- The tasks are new to the choice of the weight, not to the mix: its checkpoint ran on all 40 in December, and we know that it had 44 successes of 120 there and the stock checkpoint 72 of 240 in November. The two numbers come from different serving code and different numbers of clones.
- On 15 of the 40 tasks we knew board results of the `polaris` and `mix` images. The description by 25 and 15 tasks shows whether the two parts differ.
- The draw put the five `mix` runs into the last seven places and four of the five `droid` runs into the first six. The test takes the draw into account. A drift of the machine over the days of the queue would still fall on the arms unevenly in this one order; the totals are printed in the order of the runs so that a reader can see one.
- One machine and one simulator.
- The runs are made after the real-arm run, by people who know the earlier simulator results. Declaring the tasks, the order, the rule for a run that counts and the tests before the first run starts is the protection we have.

**Review.** The scripts and this text were reviewed four times on 25 December 2026 by a model of another vendor (OpenAI `gpt-6.3-astra`, through Codex CLI): three reviews, then a fourth of the changes. What it required was changed. After the fourth review the reader of the queue's log in `sim4_compare.py` was made stricter in the two ways that it recommended, and two sentences of the entry on the key (the author's statement in the state paragraph and the credits in B1) were reworded as it proposed. These last changes were not reviewed again.
