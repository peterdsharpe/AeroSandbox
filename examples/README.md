# Examples

Each script answers one design question with AeroSandbox, from the inputs at its top to a printed result and a second calculation that checks it. Copy the closest one and change its inputs; the text at the top of each script says what it assumes and what it leaves out. [The AeroSandbox Book](https://peterdsharpe.github.io/AeroSandbox/examples.html) has a page for each script, which explains how it works.

| Script | Question |
|---|---|
| [`size_electric_uav.py`](../aerosandbox/.agents/skills/aerosandbox/examples/size_electric_uav.py) | How do I size a small electric fixed-wing UAV? |
| [`motor_propeller_battery.py`](../aerosandbox/.agents/skills/aerosandbox/examples/motor_propeller_battery.py) | Which motor, propeller and battery does my electric airplane need? |
| [`swept_wing_lift_distribution.py`](../aerosandbox/.agents/skills/aerosandbox/examples/swept_wing_lift_distribution.py) | What are the lift, induced drag and spanwise loading of a swept, tapered wing? |
| [`stability_and_static_margin.py`](../aerosandbox/.agents/skills/aerosandbox/examples/stability_and_static_margin.py) | What are my airplane's stability derivatives, neutral point and static margin? |
| [`flying_wing_center_of_gravity.py`](../aerosandbox/.agents/skills/aerosandbox/examples/flying_wing_center_of_gravity.py) | Where should I put the center of gravity of a flying wing? |
| [`minimum_time_climb.py`](../aerosandbox/.agents/skills/aerosandbox/examples/minimum_time_climb.py) | What is the fastest way to climb to a given altitude? |
| [`hand_launched_glider.py`](../aerosandbox/.agents/skills/aerosandbox/examples/hand_launched_glider.py) | Which wing area and aspect ratio give a hand-launched glider the lowest sink rate? |
| [`glide_into_headwind.py`](../aerosandbox/.agents/skills/aerosandbox/examples/glide_into_headwind.py) | How far can a sailplane glide from 1000 m into a headwind, and how fast should it fly? |

The scripts are part of [AeroSandbox's skill for AI coding agents](../README.md#installation), so that agents can use them too. To run one yourself, open it on GitHub, click "Download raw file", and then:

```bash
pip install --upgrade aerosandbox
python size_electric_uav.py
```
