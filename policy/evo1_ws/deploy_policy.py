import json
import asyncio
import numpy as np
import websockets


def _walk(obj, prefix="root"):
    items = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            items.extend(_walk(v, f"{prefix}.{k}"))
    elif isinstance(obj, (list, tuple)):
        if len(obj) > 0 and not isinstance(obj[0], (dict, list, tuple)):
            items.append((prefix, obj))
        else:
            for i, v in enumerate(obj):
                items.extend(_walk(v, f"{prefix}[{i}]"))
    else:
        items.append((prefix, obj))
    return items


def _to_uint8_rgb(img):
    arr = np.asarray(img)

    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)

    if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
        arr = np.transpose(arr, (1, 2, 0))

    if arr.ndim != 3:
        raise ValueError(f"Expected image ndim=3, got shape={arr.shape}")

    if arr.shape[-1] == 4:
        arr = arr[..., :3]

    if arr.shape[-1] != 3:
        raise ValueError(f"Expected image last channel=3, got shape={arr.shape}")

    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            if arr.max() <= 1.0:
                arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
            else:
                arr = arr.clip(0, 255).astype(np.uint8)
        else:
            arr = arr.clip(0, 255).astype(np.uint8)

    return arr


def _pick_three_images(observation):
    walked = _walk(observation)
    image_dict = {}

    for path, value in walked:
        try:
            arr = np.asarray(value)
        except Exception:
            continue

        if arr.ndim == 3:
            if arr.shape[-1] in (3, 4) and arr.shape[0] >= 32 and arr.shape[1] >= 32:
                image_dict[path] = arr
            elif arr.shape[0] in (3, 4) and arr.shape[1] >= 32 and arr.shape[2] >= 32:
                image_dict[path] = arr

    preferred = [
        "root.observation.head_camera.rgb",
        "root.observation.left_camera.rgb",
        "root.observation.right_camera.rgb",
    ]

    fallback = [
        "root.observation.head_camera.rgb",
        "root.observation.front_camera.rgb",
        "root.observation.left_camera.rgb",
    ]

    chosen_paths = None
    if all(p in image_dict for p in preferred):
        chosen_paths = preferred
    elif all(p in image_dict for p in fallback):
        chosen_paths = fallback
    else:
        keys = sorted(image_dict.keys())
        if len(keys) < 3:
            raise KeyError(f"Cannot find 3 valid images, only found: {keys}")
        chosen_paths = keys[:3]

    return [_to_uint8_rgb(image_dict[p]) for p in chosen_paths]


def _pick_state(observation):
    # 强制优先取双臂 14 维 qpos 向量
    try:
        vec = np.asarray(observation["joint_action"]["vector"], dtype=np.float32).reshape(-1)
        if vec.shape[0] == 14:
            return vec
    except Exception:
        pass

    walked = _walk(observation)
    candidates = []
    for path, value in walked:
        try:
            arr = np.asarray(value, dtype=np.float32).reshape(-1)
        except Exception:
            continue
        if arr.ndim == 1 and 1 <= arr.shape[0] <= 64:
            candidates.append((path, arr))

    # 退化情况下优先找名字带 vector / qpos / joint 的
    def score(item):
        path, arr = item
        s = 0
        path = path.lower()
        if "vector" in path:
            s += 100
        if "qpos" in path:
            s += 80
        if "joint" in path:
            s += 60
        if arr.shape[0] == 14:
            s += 50
        return s

    if not candidates:
        raise KeyError("Cannot find valid state vector in observation")

    candidates = sorted(candidates, key=score, reverse=True)
    return candidates[0][1]


class Evo1WSModel:
    def __init__(self, usr_args):
        self.ws_uri = usr_args.get("ws_uri", "ws://127.0.0.1:9000")
        self.action_chunk_exec = int(usr_args.get("action_chunk_exec", 10))
        self.max_state_dim = int(usr_args.get("max_state_dim", 24))
        self.task_to_embodiment = usr_args.get("task_to_embodiment", {})
        self.obs_cache = []
        self.current_task_name = None
        self.current_instruction = None

    def set_task(self, task_name, instruction):
        self.current_task_name = task_name
        self.current_instruction = instruction

    def update_obs(self, obs):
        self.obs_cache.append(obs)
        if len(self.obs_cache) > 1:
            self.obs_cache = self.obs_cache[-1:]

    def reset(self):
        self.obs_cache = []
        self.current_task_name = None
        self.current_instruction = None

    def _encode_payload(self, obs):
        images = _pick_three_images(obs)
        state = _pick_state(obs)

        state_dim = len(state)
        if state_dim > self.max_state_dim:
            raise ValueError(f"state dim {state_dim} > max_state_dim {self.max_state_dim}")

        state_pad = np.pad(state, (0, self.max_state_dim - state_dim), constant_values=0)
        action_mask = [1] * state_dim + [0] * (self.max_state_dim - state_dim)

        task_name = self.current_task_name
        if task_name is None:
            raise ValueError("current_task_name is None")

        embodiment_id = int(self.task_to_embodiment[task_name])

        payload = {
            "image": [img.tolist() for img in images],
            "image_mask": [1, 1, 1],
            "state": state_pad.astype(float).tolist(),
            "action_mask": [action_mask],
            "prompt": self.current_instruction,
            "embodiment_id": embodiment_id,
        }
        return payload, state_dim

    async def _infer_async(self, payload):
        async with websockets.connect(self.ws_uri, max_size=100_000_000) as ws:
            await ws.send(json.dumps(payload))
            result = await ws.recv()
            return json.loads(result)

    def get_action(self):
        if len(self.obs_cache) == 0:
            raise RuntimeError("obs_cache is empty")

        obs = self.obs_cache[-1]
        payload, state_dim = self._encode_payload(obs)

        action_chunk = asyncio.run(self._infer_async(payload))
        action_chunk = np.asarray(action_chunk, dtype=np.float32)

        # Evo-1 server 返回 [T, 24]，这里裁成环境真正需要的 state_dim
        exec_n = min(self.action_chunk_exec, len(action_chunk))
        actions = action_chunk[:exec_n, :state_dim]

        # qpos 链路这里必须是 14 维
        if actions.shape[1] != 14:
            raise ValueError(f"Expected qpos action dim = 14, got {actions.shape[1]}")

        return actions


def encode_obs(observation):
    return observation


def get_model(usr_args):
    return Evo1WSModel(usr_args)


def eval(TASK_ENV, model, observation):
    obs = encode_obs(observation)
    instruction = TASK_ENV.get_instruction()
    task_name = TASK_ENV.task_name if hasattr(TASK_ENV, "task_name") else None
    if task_name is None:
        raise AttributeError("TASK_ENV.task_name not found")

    model.set_task(task_name, instruction)

    if len(model.obs_cache) == 0:
        model.update_obs(obs)

    actions = model.get_action()

    for action in actions:
        TASK_ENV.take_action(action, action_type='qpos')
        observation = TASK_ENV.get_obs()
        obs = encode_obs(observation)
        model.update_obs(obs)


def reset_model(model):
    model.reset()
