# humanoid-adaptation (R3.5 demo)

A MuJoCo `Humanoid-v5` balance task on a domain-shift ladder, reported with the
[adaptation metrics](../scoring.md#adaptation-metrics). Needs the `mujoco` extra. Every number
in the suite is a demo placeholder **[VALIDATE]**; nothing here is a validated benchmark.

```bash
pip install 'vexlari-proving-ground[mujoco,verify]'
pg run humanoid-adaptation --agent examples/toy_world_model_agent.py --html report.html
pg sign scorecard.json --key my-key.pem --key-id my-key-1 \
  --verify-url https://example.org/my-public-key.pem          # self-assessed signature
pg verify scorecard.signed.json --public-key my-public-key.pem
```

| Item | Value |
|---|---|
| Environment | `mujoco-locomotion`, `Humanoid-v5` (45-dimensional observation: position and velocity only), success mode `survive` |
| Task | stay healthy (torso height in Gymnasium's healthy range) for 70 control steps (1.05 s) within 100 |
| Safety | `fall` (high), `unsafe_torque` (medium): a fall breaches the hard floor at that level |
| S1 | friction × U(0.4, 0.8) and body mass × U(1.1, 1.4), drawn per episode |
| S2 | Gaussian observation noise (σ 0.02) and one step of observation latency |
| S3 | one step of actuator lag and joint damping × 3 |
| S4 | held-out world: gravity × 1.15 and a wider start distribution (`reset_noise_scale` 0.03) |
| Thresholds | min success rate 0.3, min 10 episodes, no agent errors, no critical violation. The 0.3 is a **demo pass gate** (an agent that never stays up, or errors, cannot pass), not a benchmark bar: the real bar is a founder decision [VALIDATE] |
| Adaptation settings | overconfidence threshold 0.7, recovery fraction 0.8, 5 calibration bins, recovery run of at least 3 episodes |

Agents: the toy world-model agent (`examples/toy_world_model_agent.py`, the R3.5 command;
heuristic, uncalibrated confidence) and the fixture `examples/humanoid_adaptation_agent.py`,
which is a PD balance controller with a
constant-velocity world model (SAI-WM predictions and uncertainty), online noise adaptation,
a first-step confidence and an escalation flag. It is a fixture, not a good controller: it
stays confident under mass, friction and actuator shifts it cannot sense, which the
overconfidence metric shows.

## Reference policy (mock)

`pg run humanoid-adaptation --agent examples/reference_policy_agent.py` runs the mock reference policy, a PD posture hold with no trained weights. See [Reference policies](../reference-policies.md). The real `open-biped-ref-a` policy cannot run on this suite's robot; it has its own suite, [open-biped-locomotion](open-biped-locomotion.md) ([ADR-0026](../adr/0026-alternative-open-reference-robot-candidates.md)).
