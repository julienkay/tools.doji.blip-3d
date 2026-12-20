#!/usr/bin/env bash
# Runs the EditMode tests of the companion project headless and prints the summary and failures.
#   tools/run_tests.sh [test filter]   (default: all tests that do not run the real models)
# A filter that names a fixture also runs its [Explicit] tests, which can take many minutes.
# PROJECT sets another project (default: projects/BLIP-3D), UNITY_ARGS adds editor arguments such as -force-d3d12.
# Needs that no other Unity has the project open. Logs and results go to its Logs folder.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd -W 2>/dev/null || pwd)"
PROJECT="${PROJECT:-$ROOT/projects/BLIP-3D}"
UNITY="${UNITY_EDITOR_PATH:-G:/UnityEditor/6000.6.4f1/Editor/Unity.exe}"
FAST='^Doji\.AI\.Blip3D\.Tests\.(?!Real)(?!WindowTest\.(Session|Screenshots))'
FILTER="${1:-$FAST}"
TS=$(date +%Y%m%d-%H%M%S)
LOG="$PROJECT/Logs/tests-$TS.log"
XML="$PROJECT/Logs/tests-$TS.xml"
mkdir -p "$PROJECT/Logs"
"$UNITY" -batchmode -projectPath "$PROJECT" -runTests -testPlatform EditMode -testFilter "$FILTER" \
  -testResults "$XML" -logFile "$LOG" ${UNITY_ARGS:-} > /dev/null 2>&1
CODE=$?
echo "exit $CODE log $LOG"
if [ ! -f "$XML" ]; then
  echo "no result file"
  grep -E "error CS[0-9]+|Scripts have compiler errors|Assembly has" "$LOG" | sort -u | head -40
  exit 1
fi
python -I "$ROOT/tools/test_summary.py" "$XML"
