"""Dynamic, collision-checked ATLAS-6R pick-and-place controller."""

from __future__ import annotations

import heapq
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sdk" / "python"))

from atlas_client import AtlasClient  # noqa: E402


SPEED = 1.0
# The route is planned for the TCP, but the collision envelope also includes
# the held module. Include its half-diagonal plus a small clearance in XY.
SAFE_MARGIN = 0.105


def _data(reply: dict[str, Any], label: str) -> dict[str, Any]:
    if not reply.get("ok"):
        raise RuntimeError(f"{label} failed: {reply.get('code')} {reply.get('message', '')}")
    return reply.get("data", {})


def _point(p: list[float], z: float | None = None) -> list[float]:
    return [float(p[0]), float(p[1]), float(p[2] if z is None else z)]


def _obstacle_vertices(obstacle: dict[str, Any], margin: float) -> list[tuple[float, float]]:
    """Return conservative XY bypass points derived from obstacle geometry."""
    pos = obstacle["position"]
    if obstacle.get("type") == "cylinder":
        radius = float(obstacle.get("radius", 0.0)) + margin
        return [
            (pos[0] + radius * math.cos(i * math.pi / 4),
             pos[1] + radius * math.sin(i * math.pi / 4))
            for i in range(8)
        ]

    sx, sy = obstacle["size"][:2]
    yaw = float(obstacle.get("yaw", 0.0))
    # Axis-aligned bounding box of the rotated obstacle, expanded for the load
    # and clearance. The collision checker remains the final authority.
    hx = (abs(math.cos(yaw)) * sx + abs(math.sin(yaw)) * sy) / 2 + margin
    hy = (abs(math.sin(yaw)) * sx + abs(math.cos(yaw)) * sy) / 2 + margin
    return [
        (pos[0] + dx * hx, pos[1] + dy * hy)
        for dx, dy in ((-1, -1), (-1, 1), (1, -1), (1, 1))
    ]


def _safe_height(obstacles: list[dict[str, Any]]) -> float:
    """Choose a low collision-clearance band, including under overhead ducts."""
    floor_z, ceiling_z = 0.40, 1.04
    clearance = 0.06  # half the carried module height plus a small margin
    forbidden: list[tuple[float, float]] = []
    for obstacle in obstacles:
        if obstacle.get("type") != "box" or "size" not in obstacle:
            # Tall cylinders are handled by lateral routing rather than flying over.
            continue
        center_z = float(obstacle["position"][2])
        half_height = float(obstacle["size"][2]) / 2
        forbidden.append((center_z - half_height - clearance,
                          center_z + half_height + clearance))

    forbidden.sort()
    merged: list[list[float]] = []
    for low, high in forbidden:
        if not merged or low > merged[-1][1]:
            merged.append([low, high])
        else:
            merged[-1][1] = max(merged[-1][1], high)

    gaps: list[tuple[float, float]] = []
    cursor = floor_z
    for low, high in merged:
        if low - cursor >= 0.10:
            gaps.append((cursor, min(low, ceiling_z)))
        cursor = max(cursor, high)
    if ceiling_z - cursor >= 0.10:
        gaps.append((cursor, ceiling_z))

    # Prefer the lowest viable band to reduce lift and joint travel. A little
    # inset from its lower edge retains margin from the preceding obstacle.
    if gaps:
        low, high = gaps[0]
        return round(min(high - 0.04, low + 0.08), 4)
    return 0.62


def _choose_ik(client: AtlasClient, pose: dict[str, Any], seed: list[float]) -> list[float] | None:
    reply = client.solve_ik(pose, {"seedJoints": seed})
    if not reply.get("ok"):
        return None
    result = reply["data"]
    candidates = result.get("allSolutions") or [result.get("joints")]
    candidates = [q.get("joints") if isinstance(q, dict) else q for q in candidates]
    candidates = [q for q in candidates if q]
    if not candidates:
        return None
    return min(candidates, key=lambda q: sum((float(a) - float(b)) ** 2 for a, b in zip(q, seed)))


def _plan_xy_route(
    client: AtlasClient,
    start_joints: list[float],
    start_xy: list[float],
    goal_xy: list[float],
    z: float,
    yaw: float,
    obstacles: list[dict[str, Any]],
) -> list[list[float]]:
    """Visibility graph over sensed obstacle bounds, with swept checks per edge."""
    xy_nodes: list[tuple[float, float]] = [(float(start_xy[0]), float(start_xy[1])),
                                           (float(goal_xy[0]), float(goal_xy[1]))]
    for obstacle in obstacles:
        xy_nodes.extend(_obstacle_vertices(obstacle, SAFE_MARGIN))

    # Deduplicate near-identical graph vertices while preserving order.
    unique: list[tuple[float, float]] = []
    for node in xy_nodes:
        if all(math.dist(node, old) > 0.015 for old in unique):
            unique.append(node)

    poses = [client.create_top_down_pose([x, y, z], yaw) for x, y in unique]
    joints: list[list[float] | None] = []
    for pose in poses:
        q = _choose_ik(client, pose, start_joints)
        if q is None:
            joints.append(None)
            continue
        collision = _data(client.check_collision(q), "pose collision check")
        joints.append(None if collision.get("colliding") else q)

    if joints[0] is None or joints[1] is None:
        raise RuntimeError("Could not find collision-free IK for a route endpoint")

    # Validate every candidate edge with full swept arm/load collision checking.
    graph: list[list[tuple[int, float]]] = [[] for _ in unique]
    for i in range(len(unique)):
        if joints[i] is None:
            continue
        for j in range(i + 1, len(unique)):
            if joints[j] is None:
                continue
            # A modest distance bound keeps the graph local; obstacle corners
            # are close enough to connect around barriers without long jumps.
            distance = math.dist(unique[i], unique[j])
            if distance > 0.82:
                continue
            swept = _data(client.check_collision({"fromJoints": joints[i], "toJoints": joints[j]}),
                          "swept collision check")
            if not swept.get("colliding", False):
                graph[i].append((j, distance))
                graph[j].append((i, distance))

    distances = [math.inf] * len(unique)
    previous: list[int | None] = [None] * len(unique)
    distances[0] = 0.0
    queue: list[tuple[float, int]] = [(0.0, 0)]
    while queue:
        cost, node = heapq.heappop(queue)
        if cost != distances[node]:
            continue
        if node == 1:
            break
        for neighbor, length in graph[node]:
            # Joint-space movement is the safety checked path; this distance
            # cost favors shorter, deterministic Cartesian routes.
            candidate = cost + length
            if candidate < distances[neighbor]:
                distances[neighbor] = candidate
                previous[neighbor] = node
                heapq.heappush(queue, (candidate, neighbor))

    if not math.isfinite(distances[1]):
        raise RuntimeError("No collision-free route found through sensed obstacle layout")
    indices = [1]
    while indices[-1] != 0:
        parent = previous[indices[-1]]
        if parent is None:
            raise RuntimeError("Route reconstruction failed")
        indices.append(parent)
    indices.reverse()
    return [joints[i] for i in indices[1:] if joints[i] is not None]


def _move_joints(client: AtlasClient, joints: list[float], label: str) -> None:
    reply = client.move_joints(joints, {"speedScale": SPEED})
    _data(reply, label)


def _move_pose(client: AtlasClient, position: list[float], yaw: float, label: str) -> None:
    pose = client.create_top_down_pose(position, yaw)
    reply = client.move_to_pose(pose, {"mode": "joint", "speedScale": SPEED})
    _data(reply, label)


def run_mission(client: AtlasClient) -> None:
    env = _data(client.scan_environment(), "environment scan")
    state = _data(client.get_robot_state(), "robot state")
    objects = env.get("objects", [])
    target_id = env.get("destination", {}).get("targetObjectId", "EM-01")
    obj = next((item for item in objects if item.get("id") == target_id), None)
    if obj is None:
        raise RuntimeError(f"Target object {target_id!r} is absent from environment scan")

    obstacles = env.get("obstacles", [])
    safe_z = _safe_height(obstacles)
    yaw = float(obj.get("yaw", 0.0))

    # One sensor read is used for the grasp target. In the bounded-noise case
    # its maximum XY error remains inside the specified 32 mm grasp envelope.
    sensed_obj = _data(client.get_object_pose(target_id), "object pose read")
    grasp = _point(sensed_obj["position"])

    destination = env["destination"]
    place = _point(destination["position"])
    place[2] = float(destination.get("surfaceZ", place[2] - 0.04)) + 0.04

    current_joints = list(state["joints"])
    current_tcp = _point(state["endEffectorPose"]["position"])
    # Clear the current posture before horizontal travel, then route to source.
    _move_pose(client, [current_tcp[0], current_tcp[1], safe_z], 0.0, "initial lift")
    lifted_state = _data(client.get_robot_state(), "state after initial lift")
    current_joints = list(lifted_state["joints"])
    source_route = _plan_xy_route(client, current_joints, current_tcp, grasp, safe_z,
                                  yaw, obstacles)
    for q in source_route:
        _move_joints(client, q, "move along source route")

    _move_pose(client, [grasp[0], grasp[1], safe_z], yaw, "source alignment")
    _move_pose(client, grasp, yaw, "lower to module")

    # Always inspect the grasp. The injected fault is transient: open and retry
    # once at the same sensed pose, with no compensating XY bias.
    first_grasp = client.close_gripper()
    gripper = _data(client.inspect_gripper(), "gripper inspection")
    if not first_grasp.get("ok") or gripper.get("holdingObjectId") != target_id:
        fault_code = first_grasp.get("code", "")
        if fault_code not in ("GRIPPER_SLIP_FAULT", "OBJECT_NOT_IN_RANGE"):
            raise RuntimeError(f"Grasp failed: {fault_code} {first_grasp.get('message', '')}")
        _data(client.open_gripper(), "open gripper for retry")
        _move_pose(client, grasp, yaw, "retry grasp alignment")
        retry = client.close_gripper()
        gripper = _data(client.inspect_gripper(), "gripper inspection after retry")
        if not retry.get("ok") or gripper.get("holdingObjectId") != target_id:
            raise RuntimeError(f"Grasp retry failed: {retry.get('code')} {retry.get('message', '')}")

    _move_pose(client, [grasp[0], grasp[1], safe_z], yaw, "lift module")
    held_state = _data(client.get_robot_state(), "state with module held")
    held_joints = list(held_state["joints"])
    destination_route = _plan_xy_route(client, held_joints, grasp, place, safe_z,
                                       yaw, obstacles)
    for q in destination_route:
        _move_joints(client, q, "move loaded along destination route")

    _move_pose(client, [place[0], place[1], safe_z], yaw, "destination alignment")
    _move_pose(client, place, yaw, "lower to destination")
    _data(client.open_gripper(), "release module")
    final_gripper = _data(client.inspect_gripper(), "final gripper inspection")
    if final_gripper.get("holdingObjectId") is not None:
        raise RuntimeError("Module is still held after release")

    status = _data(client.get_mission_status(), "mission status")
    print(f"[python-controller] scenario={env.get('scenarioId')} success={status.get('success')} "
          f"reason={status.get('reason')} safe_z={safe_z:.3f}")


if __name__ == "__main__":
    with AtlasClient() as atlas:
        run_mission(atlas)
