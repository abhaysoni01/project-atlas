# Level 1 Engineering Answers

1. **Language & Routing Approach**: I chose Python and kept the simulator configuration in command mode. The controller reads the object, destination, and obstacles at runtime, builds a visibility graph from expanded obstacle bounds, chooses IK solutions near the current joint state, and accepts graph edges only after swept collision checks. It plans again with the module held, so the carried box is included in collision checking.

2. **Physical Limits & Swept Collisions**: Swept collision checking mattered most because the full arm and carried module can hit an obstacle even when the TCP endpoints are clear. The controller checks both candidate poses and complete joint-space segments before moving, and keeps the grasp and release at the module center/platform height to stay inside the specified limits.

3. **Fault & Uncertainty Recovery**: The controller inspects the gripper after every close attempt. On a failed grasp it opens the jaws and retries at the same sensed pose without adding an XY correction; the bounded ±10 mm position uncertainty stays within the 32 mm capture envelope. The seeded soak scenario confirmed recovery from its transient first-attempt slip.

4. **Custom Scenario & Verification**: I added `custom_offset_column.json`, which places a tall cylinder off the station-to-station line and requires a generated lateral bypass. A very narrow passage or a multi-obstacle layout with no collision-free IK branch could still defeat the finite waypoint graph. I verified the simulator’s reported placement error, collision count, constraint violations, and grasp/release criteria across all five public scenarios and the custom scenario rather than relying on code inspection alone.
