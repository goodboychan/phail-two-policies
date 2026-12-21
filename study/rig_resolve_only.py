# Resolve only: validates a plan file and asks the platform for its resolved form and credit quote.
# Calls PlatformClient.resolve_plan ("The plan as it would run, with nothing filed.") and nothing else.
# Files nothing, spends nothing, never prints the key or an image. usage: rig_resolve_only.py <plan.yaml> <out.json>
import sys, json, collections, yaml
from positronic.cli.account.gateway import gateway
from platform_client.eval_plan import EvalPlan, Endpoint

d = yaml.safe_load(open(sys.argv[1]).read())
try:
    with gateway() as c:
        plan = EvalPlan[Endpoint].model_validate(d)
        r = json.loads(c.resolve_plan(plan).model_dump_json())
except BaseException as e:
    print('FAILED', type(e).__name__, str(e)[:900])
    sys.exit(1)
res = r.get('resolved') or r
units = (res.get('credit_quote') or {}).get('total_units')
print('quote total_units', units, 'credits', None if units is None else units / 60e9)
print('episodes_total', res.get('episodes_total'), 'task entries', len(res.get('tasks', [])),
      'quote lines', len((res.get('credit_quote') or {}).get('lines') or []), 'top-level keys', sorted(r))
by = collections.defaultdict(list)
for t in res.get('tasks', []):
    names = [e.get('name') for e in t.get('endpoints') or []]
    order = [str(x.get('endpoint') if isinstance(x, dict) else x) for x in t.get('episode_order', [])]
    by[t.get('task_id')].append((''.join(str(names.index(o) + 1) if o in names else '?' for o in order),
                                 (t.get('external_cameras') or {}).get('side'),
                                 tuple(map(str, t.get('clutter_objects') or [])), t.get('cap_per_episode_sec'),
                                 t.get('start_pose'), t.get('camera_vantage'), t.get('policy_preset'),
                                 tuple(e.get('episodes') for e in t.get('endpoints') or [])))
for task, nodes in by.items():
    print(task, 'entries', len(nodes), '| order as listed positions:', ' '.join(n[0] for n in nodes))
    print('   camera sides', sorted(set(n[1] for n in nodes)), '| distinct clutter sets', len(set(n[2] for n in nodes)),
          '| clutter sizes', sorted(set(len(n[2]) for n in nodes)), '| cap', sorted(set(n[3] for n in nodes)),
          '| start', sorted(set(n[4] for n in nodes)), '| vantage', sorted(set(n[5] for n in nodes)),
          '| preset', sorted(set(n[6] for n in nodes)), '| episodes per endpoint', sorted(set(n[7] for n in nodes)))
open(sys.argv[2], 'w').write(json.dumps(r, indent=1))
print('written', sys.argv[2])
