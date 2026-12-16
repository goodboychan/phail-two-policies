"""openpi's ``serve_policy.py`` for the hybrid image, with the observations that wait together answered in one batch.

openpi's WebsocketPolicyServer runs every connection's ``infer`` on one executor thread, one observation at a time, so
RoboLab sessions that ask at once queue behind each other (Stage 2 runs up to 12 sessions in one container, and the
platform charges each episode the time its requests wait). pi0.5's ``sample_actions`` takes a batch: here each
connection's observation goes through the policy's input transforms on its own, the waiting ones are stacked and padded
to a power of two up to PI05_MAX_BATCH (one compiled program per size, all compiled before the port opens), sampled
together with noise of their own, and split again through the output transforms. The wire protocol is openpi's:
msgpack-numpy, the metadata first, then one answer per observation.
Usage (in the pi0.5 image's /.venv, from /openpi): python pi05_batched.py --port P --config C --dir D
"""

import argparse
import asyncio
import concurrent.futures
import logging
import os
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as _model
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config
from openpi_client import msgpack_numpy
import websockets.asyncio.server as _server
import websockets.frames

logger = logging.getLogger('pi05_batched')
MAX_BATCH = int(os.environ.get('PI05_MAX_BATCH', '4'))


def sizes(largest: int) -> list[int]:
    """The padded batch sizes: powers of two below `largest`, and `largest`."""
    return sorted({min(1 << i, largest) for i in range(largest.bit_length() + 1)})


class BatchedPolicy:
    def __init__(self, policy, largest: int):
        self._policy, self._sizes = policy, sizes(largest)
        self._rng = jax.random.key(0)

    def infer(self, observations: list[dict], noise: list[np.ndarray] | None = None) -> list[dict]:
        """The answers to `observations`, as the policy's own ``infer`` gives each (`noise`, one per observation, for
        the probe's comparison)."""
        inputs = [self._policy._input_transform(jax.tree.map(lambda x: x, obs)) for obs in observations]
        size = next(s for s in self._sizes if s >= len(inputs))
        # Padding repeats the last observation; its answers are dropped.
        padded = inputs + [inputs[-1]] * (size - len(inputs))
        batch = jax.tree.map(lambda *xs: jnp.asarray(np.stack([np.asarray(x) for x in xs])), *padded)
        kwargs = dict(self._policy._sample_kwargs)
        if noise is not None:
            kwargs['noise'] = jnp.asarray(np.stack(noise + [noise[-1]] * (size - len(noise))))
        self._rng, rng = jax.random.split(self._rng)
        started = time.monotonic()
        actions = np.asarray(self._policy._sample_actions(rng, _model.Observation.from_dict(batch), **kwargs))
        infer_ms = (time.monotonic() - started) * 1000
        state = np.asarray(batch['state'])
        outputs = []
        for i in range(len(inputs)):
            out = self._policy._output_transform({'state': state[i], 'actions': actions[i]})
            out['policy_timing'] = {'infer_ms': infer_ms, 'batch': len(inputs), 'padded': size}
            outputs.append(out)
        return outputs


class BatchedServer:
    def __init__(self, policy: BatchedPolicy, port: int, metadata: dict, warm: dict, largest: int):
        self._policy, self._port, self._metadata, self._warm, self._largest = policy, port, metadata, warm, largest
        # One thread runs the batches in turn: the policy keeps its rng between them.
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix='policy-infer')
        self._pending: asyncio.Queue | None = None

    async def run(self):
        loop = asyncio.get_running_loop()
        for size in self._policy._sizes:
            # Each padded size compiles before the port opens, so no session pays for a compilation.
            started = time.monotonic()
            await loop.run_in_executor(self._executor, self._policy.infer, [self._warm] * size)
            logger.info('Warm-up batch of %d took %.1f s', size, time.monotonic() - started)
        self._pending = asyncio.Queue()
        batcher = asyncio.create_task(self._batches())
        async with _server.serve(self._handler, '0.0.0.0', self._port, compression=None, max_size=None,
                                 process_request=_health_check) as server:
            await server.serve_forever()
        batcher.cancel()

    async def _batches(self):
        loop = asyncio.get_running_loop()
        while True:
            group = [await self._pending.get()]
            while len(group) < self._largest and not self._pending.empty():
                group.append(self._pending.get_nowait())
            try:
                outputs = await loop.run_in_executor(self._executor, self._policy.infer, [obs for obs, _ in group])
            except Exception as e:  # noqa: BLE001  (each waiting connection reports it)
                for _, future in group:
                    future.set_exception(e)
                continue
            for (_, future), out in zip(group, outputs):
                future.set_result(out)

    async def _handler(self, websocket: _server.ServerConnection):
        logger.info('Connection from %s opened', websocket.remote_address)
        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(self._metadata))
        while True:
            try:
                obs = msgpack_numpy.unpackb(await websocket.recv())
                started = time.monotonic()
                future = asyncio.get_running_loop().create_future()
                await self._pending.put((obs, future))
                action = await future
                action['server_timing'] = {'infer_ms': (time.monotonic() - started) * 1000}
                await websocket.send(packer.pack(action))
            except websockets.ConnectionClosed:
                logger.info('Connection from %s closed', websocket.remote_address)
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(code=websockets.frames.CloseCode.INTERNAL_ERROR,
                                      reason='Internal server error. Traceback included in previous frame.')
                raise


def _health_check(connection, request):
    if request.path == '/healthz':
        return connection.respond(200, 'OK\n')
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--dir', required=True)
    args = parser.parse_args()
    train_config = _config.get_config(args.config)
    policy = _policy_config.create_trained_policy(train_config, args.dir)
    metadata = dict(policy.metadata, config=args.config, directory=args.dir)
    server = BatchedServer(BatchedPolicy(policy, MAX_BATCH), args.port, metadata,
                           _policy_config.make_example_observation(train_config), MAX_BATCH)
    asyncio.run(server.run())


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, force=True)
    main()
