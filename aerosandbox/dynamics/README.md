# AeroSandbox Dynamics

This module provides dynamics engines (e.g., tools for computing equations of motions) for a variety of free-flying dynamical systems.

Each dynamics engine is given within the context of a Python class. These dynamics engines can be broadly categorized into three groups, which increasing fidelity:

* Point mass
* 3 DoF (i.e., 2D)
* 6 DoF (i.e., 3D). These models give the attitude by Euler angles (`rigid_3D/body_euler.py`) or by a quaternion, which has no singularity at a pitch of ±90° (`rigid_3D/body_quaternion.py`).

