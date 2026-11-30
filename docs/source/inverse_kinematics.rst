Inverse kinematics
==================

This page explains the theory behind
:func:`ik_step <scripts.control.ik.ik_step>`, the function that moves the arm
toward the pose requested by the hand.


What is inverse kinematics?
---------------------------

The configuration of the arm is described by its joint angles
:math:`q = [q_1, \dots, q_n]^T`. The inverse kinematics asks which joint angles produce a given pose of the end effector :math:`x_d = (p_d, R_d)` that we want.
Therefore:

.. math::

   \text{find } q \quad \text{such that} \quad f(q) = x_d

The answer is not unique. There may be no solution (target out
of reach), one, several (elbow up or elbow down), or infinitely many (an arm
with more joints than the task needs).


How the output is computed
-----------------------------

Repeated ``IK_ITERS`` times per camera frame:

1. compute the errors :math:`e_p` and :math:`e_o`;
2. compute the Jacobian :math:`J` at the current :math:`q`;
3. solve :math:`\Delta q = J^T (J J^T + \lambda I)^{-1} e`;
4. update :math:`q \leftarrow \operatorname{clip}(q + \alpha\,\Delta q)`;
5. recompute the forward kinematics.

This is a damped Gauss-Newton iteration. Each repetition reduces the remaining
error, so after a few of them the end effector is close to the target, even
though one step covers only a fraction of the distance.

1. The error
~~~~~~~~~~~~

The position error is the vector from the current end effector position
:math:`p(q)` to the target:

.. math::

   e_p = p_d - p(q)

The orientation error must be a vector that, when it goes to zero, makes
:math:`R` equal to :math:`R_d`. With :math:`r_i` and :math:`r_{d,i}` the columns
of :math:`R` and :math:`R_d` (the three axes of the end effector frame), it is

.. math::

   e_o = \tfrac{1}{2} \sum_{i=1}^{3} r_i \times r_{d,i}



2. The Jacobian
~~~~~~~~~~~~~~~

The Jacobian :math:`J(q)` links the joint velocities to the velocity of the end
effector, both the linear velocity :math:`v` and the angular velocity
:math:`\omega`:

.. math::

   \begin{bmatrix} v \\ \omega \end{bmatrix}
   = \begin{bmatrix} J_p \\ J_r \end{bmatrix} \dot{q}
   = J \, \dot{q}

For a revolute joint :math:`j` with unit axis :math:`a_j` passing through the
point :math:`o_j` (both in the world frame), its column is

.. math::

   J_j = \begin{bmatrix} a_j \times (p - o_j) \\ a_j \end{bmatrix}

The first part says that a joint moves the end effector tangentially, with a
speed proportional to its distance from the axis. The second part says that the
joint rotates the end effector around its own axis. MuJoCo computes both
matrices with ``mj_jacSite`` (``jacp`` and ``jacr``). The code keeps only the
columns of the arm joints, ``chain.dof_ids``, so the finger joints of the
gripper are never moved by the IK.

Position is measured in metres and orientation in radians, so the two parts are
not directly comparable. The orientation rows are multiplied by a weight
:math:`w`, in both the Jacobian and the error:

.. math::

   J = \begin{bmatrix} J_p \\ w\,J_r \end{bmatrix} \in \mathbb{R}^{6 \times n},
   \qquad
   e = \begin{bmatrix} e_p \\ w\,e_o \end{bmatrix} \in \mathbb{R}^{6}

A small :math:`w` favours reaching the position, a large one favours the
orientation.


3. Damped least squares
~~~~~~~~~~~~~~~~~~~~~~~

For a small change of the joints, the kinematics is approximately linear, so we
look for the joint change :math:`\Delta q` that produces the displacement
:math:`e`:

.. math::

   J \, \Delta q \approx e

:math:`J` is a :math:`6 \times n` matrix, so in general it cannot be inverted.
It is also nearly singular near *singular configurations* (for example a fully
stretched arm, or two wrist axes aligned), where some directions of motion are
lost and the exact solution would require enormous joint velocities.

The **damped least squares** method solves a slightly different problem: the
joint change that makes the error small, but also penalizes large movements.

.. math::

   \min_{\Delta q} \; \lVert J\,\Delta q - e \rVert^2 + \lambda \lVert \Delta q \rVert^2

Setting the gradient to zero gives :math:`(J^T J + \lambda I)\,\Delta q = J^T e`,
and using the identity :math:`(J^T J + \lambda I)^{-1} J^T = J^T (J J^T + \lambda I)^{-1}`
the solution is

.. math::

   \Delta q = J^T \left( J J^T + \lambda I_6 \right)^{-1} e

The matrix to invert is always :math:`6 \times 6`, whatever the number of
joints, which is why the code uses ``np.eye(6)``. The same expression also
covers the three cases of the number of joints:

* :math:`n > 6` (redundant arm): among the infinite solutions, it picks the
  one with the smallest joint movement;
* :math:`n = 6`: the usual one-solution case, with damping near singularities;
* :math:`n < 6`: the six-dimensional task cannot be met exactly, and the result
  is the best compromise in the least squares sense.

The effect of :math:`\lambda` is easiest to see with the singular value
decomposition :math:`J = U \Sigma V^T`. A direction with singular value
:math:`\sigma` is amplified by :math:`\sigma / (\sigma^2 + \lambda)` instead of
:math:`1/\sigma` (the exact inverse). The exact inverse grows without limit when
:math:`\sigma \to 0`, while the damped gain never exceeds
:math:`1 / (2\sqrt{\lambda})`, which is 5 for the current value
``IK_DAMPING = 0.01``. A smaller :math:`\lambda` gives a more accurate result
and a worse behaviour near singularities, and a larger one gives a stable but
slower motion.


4. Applying the step and the joint limits
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The linear model is valid only near the current :math:`q`, so only a fraction
:math:`\alpha < 1` of the step is applied, and the result is clipped to the
joint limits:

.. math::

   q_{k+1} = \operatorname{clip}\left( q_k + \alpha\,\Delta q_k,\; q_{\min},\; q_{\max} \right)

Finally ``mj_forward`` recomputes the forward kinematics, so the next step sees
the new position, orientation and Jacobian.




Properties and limits of this method:
--------------------------------------

* **It is local.** It improves the pose from where the arm is now, so it can
  stop at a pose that is not the best one, for example against a joint limit.
  Starting each frame from the previous solution (the IK state keeps its own
  value between frames) makes the motion continuous.
* **Clipping is simple but approximate.** A joint stopped at its limit does not
  get help from the others in the same step, and the next iterations correct it.
* **No obstacles.** Collisions with the arm itself or with objects are not
  considered.
* **Unreachable targets** are not an error: the arm moves as close as it can,
  with the compromise set by :math:`w`.
