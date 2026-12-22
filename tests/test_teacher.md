# test_teacher

Tests for `AlignTeacher` in `scripts/baseline_centering.py`, the scripted teacher that lines up
the plug's yaw and tilt while descending at a set speed, then searches by feel on the socket
face (a spiral slide, then a yaw sweep). The first six tests feed it hand-made observations or
call its spiral functions and need no body, so they also run in CI. The last one plays a full
episode and needs the Kinova body; it is skipped without it.

The hand-made observations put the tip 35 mm above the GIVEN socket face, on the axis, in phase
APPROACH, with no force, no motion and no force command, unless a test says otherwise.

## 1. `test_yaw_sign`

**Goal.** The yaw correction turns the tool back, not further away.

**Case.** Tool turned +3° about GIVEN z, then −3°, each with a fresh teacher.

**Expected.** +3° gives a negative wz action; −3° gives a positive one.

## 2. `test_tilt_sign`

**Goal.** The tilt correction turns tool z back toward GIVEN +z.

**Case.** Tool tilted +3° about GIVEN x. Its z axis then points toward GIVEN −y.

**Expected.** A negative wx action (turning back about x) and no wy.

## 3. `test_hold_keeps_f_des_at_zero`

**Goal.** When the tip reaches 5 mm above the face before the plug is lined up, the teacher
stops (HOLD) and asks for no force, so the body does not descend while it finishes lining up.

**Case.** Tip 4 mm above the GIVEN face, tool turned 3° about GIVEN z (above the 0.5° limit).

**Expected.** The teacher is in stage HOLD, and its action maps to f_des = 0 N exactly.

## 4. `test_speed_feedback_sign`

**Goal.** The descent-speed feedback pushes the right way. Before contact the body descends at
kp · f_des, so a faster descent needs more force.

**Case.** Fresh teacher 35 mm above the face (fast-speed target, 6 mm/s), once standing still
and once descending at 12 mm/s.

**Expected.** Standing still raises f_des above the 5 N starting force (6.8 N); descending too
fast lowers it below (3.2 N).

## 5. `test_contact_hands_off_to_search_force`

**Goal.** On a low-kp arm the speed feedback can climb to the 20 N maximum. That force must
never be carried into the landing: on the first CONTACT the teacher drops to the 5 N search
force at once.

**Case.** 100 steps of a descent that never speeds up (measured speed 0), then one observation
in phase CONTACT at the face.

**Expected.** f_des is 20 N before contact; after it the stage is SEARCH and f_des is 5 N.

## 6. `test_spiral_geometry`

**Goal.** The search spiral is an Archimedean spiral of the set pitch, run at constant path
speed.

**Case.** The radius at several angles and one full turn later; the distance between two
consecutive spiral targets at the start, at a small radius and at a large radius.

**Expected.** The radius grows by exactly the 0.5 mm pitch per turn; each step moves the
target the path speed times one policy period, within 5 % (the step is a straight chord of a
curved path, so it differs slightly at small radius).

## 7. `test_align_teacher_seats_a_seed_centering_cannot` (needs the body)

**Goal.** On an episode that the centering teacher fails because the plug is turned, the align
teacher gets the plug in.

**Case.** Seed 37 with no GIVEN-frame error (the reset option `frame_error: False`, as in
baseline B). It draws a nema3 plug with a start yaw of −3.07°. The seed was picked by playing
both teachers on ten nema3 seeds of baseline B that ended at the time limit with a start yaw
of at least 2.5°; nine of the ten seat with the align teacher.

**Expected.** The seed still draws nema3 with |start yaw| ≥ 2.5°; the centering teacher ends
'time_limit'; the align teacher ends 'success'.

**Not proved.** One seed shows the teacher can find the yaw window; it says nothing about how
often. The baseline runs measure that.
