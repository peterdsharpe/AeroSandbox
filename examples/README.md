# Examples

Each script answers one design question with AeroSandbox, from the inputs at its top to a printed result and an independent check of that result. Copy the closest one and change its inputs; the text at the top of each script says what it assumes and what it leaves out.

| Script | Question |
|---|---|
| [`size_electric_uav.py`](size_electric_uav.py) | How do I size a small electric fixed-wing UAV? |
| [`motor_propeller_battery.py`](motor_propeller_battery.py) | Which motor, propeller and battery does my electric airplane need? |
| [`swept_wing_lift_distribution.py`](swept_wing_lift_distribution.py) | What are the lift, induced drag and spanwise loading of a swept, tapered wing? |
| [`stability_and_static_margin.py`](stability_and_static_margin.py) | What are my airplane's stability derivatives, neutral point and static margin? |
| [`flying_wing_center_of_gravity.py`](flying_wing_center_of_gravity.py) | Where should I put the center of gravity of a flying wing? |
| [`minimum_time_climb.py`](minimum_time_climb.py) | What is the fastest way to climb to a given altitude? |
| [`hand_launched_glider.py`](hand_launched_glider.py) | Which wing area and aspect ratio give a hand-launched glider the lowest sink rate? |
| [`glide_into_headwind.py`](glide_into_headwind.py) | How far can a sailplane glide from 1000 m into a headwind, and how fast should it fly? |

The `aerosandbox` package does not contain these scripts. Download the one you want from this folder on GitHub (open it, then "Download raw file"), or clone the repository:

```bash
pip install aerosandbox
git clone https://github.com/peterdsharpe/AeroSandbox.git
python AeroSandbox/examples/size_electric_uav.py
```
