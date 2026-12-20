# Two policies behind one port

The entry of team Chans to the Nebius x Positronic Physical AI Competition (competition.phail.ai), season
October to December 2026. One Docker image serves MolmoBot-DROID for MolmoSpaces tasks and a pi0.5 DROID
joint-position policy for RoboLab tasks, the lab-scene tasks of both simulators, and the real Franka arm.

Results: 0.650 Combined on the board, fourth of 69 at the close; 0.570 in the organisers' final simulation run on
unpublished tasks, the third-highest of the 14 finalists; 29 of 53 episodes in the finale on the real Franka, out in
an earlier robot round (`WRITEUP.md`, section 6.4).

`WRITEUP.md` explains what the image does, what each part was worth, what did not work, what it cost and where we
went wrong. A shorter project page with figures: https://kcsgoodboy.github.io/projects/phail-two-policies/
A three-minute video of the approach and the results: https://youtu.be/eXL1K3-mbcQ

## The submitted image

The image the organisers scored as our final entry is on Docker Hub, weights included:

```
docker pull kcsgoodboy/molmobot-droid@sha256:4ae79cf966dad42057161e752d962cea95d6c94abca24d50c4b9343c3b05f5af
docker run --gpus all -p 8000:8000 kcsgoodboy/molmobot-droid@sha256:4ae79cf966dad42057161e752d962cea95d6c94abca24d50c4b9343c3b05f5af
```

It is tag `v37g`, about 40 GB to download and 90 GB on disk. It needs one GPU with 24 GB and answers on port 8000
once both models are warm. The weights inside carry their own terms: see `NOTICE`. To build the same image from
public sources instead, follow the next sections.

## Contents

| Path | What it is |
|---|---|
| `serving/molmobot_serving/server.py` | The policy server: routing, chunk play, batching, latency guards, real-session safety. The file of the final image (v37g). Two comments that named our build host were reworded; the code is identical to the submitted file (md5 048007ca2c6f8bcd824c3e644685f843) |
| `serving/pi05_batched.py` | openpi's policy server with concurrent requests answered in one batch |
| `serving/hybrid_entry.sh` | Entrypoint: starts pi0.5 on the loopback, then the MolmoBot server on port 8000 |
| `serving/molmobot_serving/side_weights.npy` | The linear classifier that picks the left shoulder camera |
| `tools/soup.py` | Mixes two pi0.5 checkpoints: `out = (1 - alpha) A + alpha B`, CPU only |
| `tools/make_pick_delta.py` | Stores MolmoBot-Img-DROID as a difference from MolmoBot-DROID (1.5 GiB instead of 7.6 GiB on the GPU) |
| `tests/` | CPU checks of the grip rules, the real-session safety and the image's switches, as run during development |
| `Dockerfile` | The final image as one build from public sources |
| `relfacts.py` | Prints an image's environment, file hashes and installed packages. Run it in two images and diff the outputs to compare a rebuild with the submitted image |
| `LICENSE`, `NOTICE` | Apache-2.0 for this repository; the third-party parts and their terms |

## Building

The steps, with commits, revisions and checkpoint locations, are in the header of `Dockerfile`. In short:

1. Check out positronic and build its stock pi0.5 DROID policy image. It carries the stock `pi05_droid_jointpos`
   checkpoint.
2. Fetch the MolmoBot-DROID checkpoint and the Qwen3-4B-Instruct tokenizer files.
3. Make the pick difference from MolmoBot-Img-DROID with `tools/make_pick_delta.py`.
4. Fetch the PolaRiS checkpoint and mix it with the stock one:
   `tools/soup.py <PolaRiS> /opt/positronic/checkpoints/pi05_droid_jointpos/0 0.25 <out>`.
   `soup.py` runs inside the pi0.5 image's Python environment, on CPU.
5. Build `Dockerfile` with the `serving` and `weights` build contexts.
6. Optionally run `relfacts.py` in your image and in ours and diff the two outputs.

The image needs one GPU with 24 GB. It answers on port 8000 with the Positronic policy API once both models are warm,
which takes several minutes.

## Status

- The submitted image was built in steps, each one `FROM` the previous image. `Dockerfile` states the same content as
  one build. Its v36e form was built end to end on 2 December and matched the submitted v36e image. Its v37e form was
  built end to end on 12 December, with the submitted `server.py`, and matched the submitted v37e image: the same 34
  environment variables, the same hashes for all 370 files and 6 links, the same 385 packages. It started on a GPU
  and opened its port after about 170 seconds.
- The final image, v37g, was built on 13 December `FROM` the submitted v37e image with two changes: its `server.py`
  and one environment variable, `MOLMOBOT_PI05_CLOSE_REAL=1`. Before it was pushed we checked that its environment
  differs from v37e's by that one variable and that every other serving file is unchanged. The v37g form of
  `Dockerfile` (v37e's plus the last ENV block) was built end to end on 14 December, with the submitted `server.py`,
  and matched the submitted v37g image: the same 35 environment variables, the same hashes for all 370 files and 6
  links, the same 385 packages. It started on a GPU and opened its port after about 170 seconds, without a traceback.
- `tests/safety_fix_test.py` and `tests/image_switches_test.py` need only the server package and the image's
  environment. `tests/grip_rules_test.py` also loads the older server shipped in our v36b image, to compare with it.
  On 12 December all three passed with the v37e `server.py` (the two first in the v37e image). On 14 December the two
  first passed again in the v37g image with this repository's `server.py`.
  `tests/grip_route_test.py` replays recorded episode starts and `tests/follow_equiv_test.py` compares with a
  development launcher; those inputs are not in this repository.
- Comments in the code name our image versions (v30, v35n and so on). Apart from the two reworded comments in
  `server.py`, the files under `serving/` are byte for byte those of the submitted image.

## Checking the weights you make

The two folders made in steps 3 and 4 should match ours. For each, in the folder:
`LC_ALL=C find . -type f | LC_ALL=C sort | xargs md5sum | md5sum`

| Folder | Files | md5 of the list |
|---|---|---|
| `pick-delta/` | 2 | `0053d51eed8ce8e9ced4b04836ee3b0c` |
| `pi05-mix/` | 19 | `89f0e5beb936693623db579442e93e8e` |

`pick_delta.pt` alone has md5 `9a89e12dcd87f7404c4dfacdd4fff08f`.

## Licence

Apache-2.0 for everything in this repository. The repository holds no model weights; the image on Docker Hub does, and
they carry their own terms: see `NOTICE`.

## How this was made

Most of the code, the experiment scripts and the first drafts of the write-up were written by Claude Code (Anthropic)
under our direction. The weight mix was proposed by Gemini 4 Carbon (Google). What to try, what to submit, what to
spend and when to stop were our decisions; `WRITEUP.md` section 10 has the details.
