#!/bin/sh
# `reach_ppo` (tools/reach_ppo/main.cho) built with cancho-robot's task and simulator, which it calls in-process.
#   CANCHO=<compiler> ROBOT=<a cancho-robot checkout> sh scripts/build_reach_ppo.sh [<out>]
set -e
cd "$(dirname "$0")/.."
: "${CANCHO:?CANCHO is the compiler}" "${ROBOT:?ROBOT is a cancho-robot checkout}"
mkdir -p build
"$CANCHO" build --std tools/reach_ppo/main.cho lib/rl/ppo.cho lib/rl/ppo32.cho lib/rl/par.cho lib/rl/draw.cho lib/rl/text.cho \
    "$ROBOT/src/reach.cho" "$ROBOT/src/sim.cho" "$ROBOT/src/ik.cho" "$ROBOT/src/kinematics.cho" "$ROBOT/src/so101.cho" \
    "$ROBOT/src/calibration.cho" "$ROBOT/src/safety.cho" -o "${1:-build/reach_ppo}"
