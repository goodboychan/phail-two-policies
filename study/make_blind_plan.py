#!/usr/bin/env python3
"""Draws the assignment of arms to endpoint names for the study and writes the plan files. Prints no assignment.

The plan lists every block of three episodes as its own task entry. Entry k of a task has three endpoints named
<task letter><block, two digits>-<1, 2 or 3>, for example s01-1, s01-2, s01-3 (s = sponge-in-bowl, m = marker-in-mug,
p = put-spoon-in-mug). Each name runs one episode. For each block, the three arms are assigned to the three names by
a uniform random permutation, drawn independently for each block from os.urandom.

  draw      draw the assignment once into private/endpoint_map.json; refuses to overwrite
  plans     write study_plan.filed.yaml (private: account id and images), private/study_plan.unblinded.yaml
            (images, no account id; published after grading) and study_plan.public.yaml (neither)
  commit    print the two public records: the salted SHA-256 commitment of the assignment, and the SHA-256 of
            private/study_plan.unblinded.yaml
  verify    verify --map FILE --salt HEX --commit HEX (for use after unblinding); FILE is a JSON object name -> arm

Commitment: sha256(salt || "s01-1=<arm>,s01-2=<arm>,...,p10-3=<arm>"), names in plan order, salt = 32 random bytes,
the text in ASCII.
"""
import argparse, hashlib, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PRIV = os.path.join(HERE, "private")
MAPF = os.path.join(PRIV, "endpoint_map.json")
UNBLINDED = os.path.join(PRIV, "study_plan.unblinded.yaml")
ARMS = ("droid", "polaris", "mix")
TASKS = (("sponge-in-bowl", "s"), ("marker-in-mug", "m"), ("put-spoon-in-mug", "p"))
BLOCKS = 10
ALIAS = "chans study 1"
SCENE_SEED = "chans-study-1"


def block_names(letter, block):
    return [f"{letter}{block:02d}-{i}" for i in (1, 2, 3)]


def all_names():
    return [n for _, letter in TASKS for b in range(1, BLOCKS + 1) for n in block_names(letter, b)]


def commitment(mapping, salt_hex):
    text = ",".join(f"{n}={mapping[n]}" for n in all_names())
    return hashlib.sha256(bytes.fromhex(salt_hex) + text.encode("ascii")).hexdigest()


def uniform_below(n):
    """Uniform integer in 0..n-1 from os.urandom, by rejection."""
    while True:
        x = os.urandom(1)[0]
        if x < 256 - 256 % n:
            return x % n


def cmd_draw(args):
    if os.path.exists(MAPF):
        sys.exit("private/endpoint_map.json exists; not drawing again")
    os.makedirs(PRIV, exist_ok=True)
    os.chmod(PRIV, 0o700)
    mapping = {}
    for _, letter in TASKS:
        for b in range(1, BLOCKS + 1):
            arms = list(ARMS)
            for i in range(len(arms) - 1, 0, -1):  # Fisher-Yates
                j = uniform_below(i + 1)
                arms[i], arms[j] = arms[j], arms[i]
            mapping.update(zip(block_names(letter, b), arms))
    salt = os.urandom(32).hex()
    d = {"mapping": mapping, "salt_hex": salt, "commitment_sha256": commitment(mapping, salt),
         "plan_nonce_hex": os.urandom(32).hex(),
         "scheme": 'sha256(salt || "s01-1=<arm>,s01-2=<arm>,...,p10-3=<arm>"), names in plan order'}
    fd = os.open(MAPF, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(d, f, indent=1)
    print("drawn; commitment", d["commitment_sha256"])


def load():
    d = json.load(open(MAPF))
    m = d["mapping"]
    assert commitment(m, d["salt_hex"]) == d["commitment_sha256"]
    assert list(m) == all_names()
    for _, letter in TASKS:
        for b in range(1, BLOCKS + 1):
            assert sorted(m[n] for n in block_names(letter, b)) == sorted(ARMS)
    return d


def body(org_text, img):
    lines = [f"request_type: {{type: private_eval, org: {org_text}}}", "rig_shape: franka", f"alias: {ALIAS}",
             "episodes_per_endpoint: 1", "cap_per_episode_sec: 90", "policy_preset: production",
             f"scene_seed: {SCENE_SEED}", "tasks:"]
    for task, letter in TASKS:
        for b in range(1, BLOCKS + 1):
            lines += [f"  - task_id: {task}", "    endpoints:"]
            lines += [f'      - {{name: {n}, kind: image, wire: websocket, image: "{img(n)}"}}'
                      for n in block_names(letter, b)]
    return "\n".join(lines) + "\n"


def write_private(path, text):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.chmod(path, 0o600)


def cmd_plans(args):
    d = load()
    old = open(os.path.join(HERE, "study_plan.yaml")).read()  # private: the plan of 4 December, arms by name
    org = re.search(r"org: (\S+?)\}", old).group(1)
    image = {m.group(1): m.group(2)
             for m in re.finditer(r'name: (\w+), kind: image, wire: websocket, image: "([^"]+)"', old)}
    assert sorted(image) == sorted(ARMS)
    by_name = lambda n: image[d["mapping"][n]]
    write_private(os.path.join(HERE, "study_plan.filed.yaml"),
                  "# PRIVATE. The plan as filed: holds the account id and the name-to-image assignment.\n"
                  "# Not for the public repository. The grader does not open this file before the key is opened.\n"
                  + body(org, by_name))
    write_private(UNBLINDED,
                  "# PRIVATE until grading is finished, then published unchanged. The plan as filed, with the\n"
                  "# account id replaced. Its SHA-256 is recorded in PREREGISTRATION.md section 3.\n"
                  f"# nonce: {d['plan_nonce_hex']}\n" + body("<omitted>", by_name))
    with open(os.path.join(HERE, "study_plan.public.yaml"), "w") as f:
        f.write("# Team Chans, real-arm study (PREREGISTRATION.md). The plan to be filed, with two kinds of value replaced:\n"
                "# the account id, and the image reference of every endpoint. Each image is one of the three of\n"
                "# section 1 of PREREGISTRATION.md. Which image a name stands for is fixed by the two hashes in\n"
                "# section 3 and is published after grading.\n"
                + body("<omitted>", lambda n: "<omitted until grading is finished>"))
    print("written study_plan.filed.yaml (private), private/study_plan.unblinded.yaml and study_plan.public.yaml")


def cmd_commit(args):
    print("assignment commitment", load()["commitment_sha256"])
    print("unblinded plan sha256", hashlib.sha256(open(UNBLINDED, "rb").read()).hexdigest())


def no_duplicate_keys(pairs):
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        sys.exit("the assignment file names a key twice")
    return dict(pairs)


def cmd_verify(args):
    m = json.load(open(args.map), object_pairs_hook=no_duplicate_keys)
    m = m["mapping"] if isinstance(m.get("mapping"), dict) else m
    ok = sorted(m) == sorted(all_names()) and len(args.salt) == 64
    ok = ok and all(sorted(m[n] for n in block_names(letter, b)) == sorted(ARMS)
                    for _, letter in TASKS for b in range(1, BLOCKS + 1))
    ok = ok and commitment(m, args.salt) == args.commit.lower()
    print("commitment OK" if ok else "commitment MISMATCH")
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("draw").set_defaults(fn=cmd_draw)
    sub.add_parser("plans").set_defaults(fn=cmd_plans)
    sub.add_parser("commit").set_defaults(fn=cmd_commit)
    p = sub.add_parser("verify"); p.add_argument("--map", required=True); p.add_argument("--salt", required=True)
    p.add_argument("--commit", required=True); p.set_defaults(fn=cmd_verify)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
