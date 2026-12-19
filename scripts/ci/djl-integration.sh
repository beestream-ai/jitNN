#!/bin/bash
# Copyright (c) 2026 Beestream Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# usage: scripts/ci/djl-integration.sh <backend>...
# Runs DJL's integration suite (ai.djl.integration.IntegrationTest) on jitNN, one JVM per test
# class, on each backend given: reference, cpu, or a TornadoVM driver (cuda, opencl, metal).
# Run from the checkout root after ./mvnw install, which installs jitNN at the checkout's version.
# It builds DJL's integration module at DJL_VERSION once (cached under DJL_CACHE), resolves the
# class path from scripts/ci/djl-it/pom.xml, writes each class's log to ci-reports/djl-<backend>,
# and fails if a test fails that scripts/ci/djl-known-failures.txt does not list (for every backend,
# for this backend, or for this backend on this OS), or a test class ends without a summary (crash or
# timeout). Unsupported and skipped tests do not fail it. Runs on Linux and macOS.
# Environment (empty means the default):
#   JAVA_HOME          the JDK the tests run on (default: SDKMAN!'s current java)
#   DJL_VERSION        the DJL version (default 0.41.0)
#   DJL_JAVA_HOME      the JDK that builds DJL with Gradle (default: SDKMAN!'s newest java 21, else JAVA_HOME)
#   DJL_CACHE          where DJL's build is kept between runs (default ~/.cache/jitnn-ci)
#   DEVICE_OVERRIDE    the TornadoVM device as <driver>:<device> (default: TornadoVM's default device)
#   DJL_XMX            the tests' maximum heap (default 12g)
set -euo pipefail
[ $# -gt 0 ] || { echo "usage: djl-integration.sh <reference|cpu|cuda|opencl|metal>..."; exit 1; }
candidates=${SDKMAN_DIR:-$HOME/.sdkman}/candidates
java_home=${JAVA_HOME:-$candidates/java/current}
[ -x "$java_home/bin/java" ] || { echo "::error::no JDK at $java_home"; exit 1; }
root=$PWD
djl_version=${DJL_VERSION:-0.41.0}
cache=${DJL_CACHE:-$HOME/.cache/jitnn-ci}/djl-$djl_version
jitnn_version=$(./mvnw -B -q -N help:evaluate -Dexpression=project.version -DforceStdout)
known=$root/scripts/ci/djl-known-failures.txt
os=$(uname -s | tr '[:upper:]' '[:lower:]')
# a 20-minute limit per test class: GNU timeout, Homebrew's gtimeout, or perl's alarm (macOS)
if command -v timeout >/dev/null; then
    limit=(timeout 1200)
elif command -v gtimeout >/dev/null; then
    limit=(gtimeout 1200)
else
    limit=(perl -e 'alarm shift; exec @ARGV or die "exec: $!"' 1200)
fi

# DJL's integration jar and its dependencies, built once per DJL version
if ! ls "$cache"/djl/integration/build/libs/integration-*.jar >/dev/null 2>&1; then
    djl_java=${DJL_JAVA_HOME:-$(ls -d "$candidates"/java/21* 2>/dev/null | sort -V | tail -1)}
    djl_java=${djl_java:-$java_home}
    echo "building DJL $djl_version's integration module with $djl_java"
    rm -rf "$cache"; mkdir -p "$cache"
    git clone -q --branch "v$djl_version" --depth 1 https://github.com/deepjavalibrary/djl.git "$cache/djl"
    (cd "$cache/djl" && JAVA_HOME=$djl_java ./gradlew --no-daemon -q :integration:jar :integration:copyDependencies)
fi
integration_jar=$(ls "$cache"/djl/integration/build/libs/integration-*.jar | head -1)
# DJL's other engines stay off the class path, so that DJL picks jitNN
djl_deps=$(ls "$cache"/djl/integration/build/dependencies/*.jar \
    | grep -Ev '/(pytorch|tensorflow|mxnet|onnxruntime|xgboost|lightgbm|tokenizers|fasttext|sentencepiece)[-_]' | tr '\n' ':')
classes=$("$java_home/bin/jar" tf "$integration_jar" | grep -E '^ai/djl/integration/tests/.*Test\.class$' | grep -v '\$' \
    | sed 's/\.class$//; s#/#.#g')

status=0
summary="| Backend | pass | fail | skip | unsupported |\n|---|---|---|---|---|\n"
for backend in "$@"; do
    case $backend in
        reference|cpu) driver=cuda; flags=(-Djitnn.backend="$backend") ;;
        cuda|opencl|metal) driver=$backend; flags=(-Djitnn.backend=tornado ${DEVICE_OVERRIDE:+-Djitnn.device=$DEVICE_OVERRIDE}) ;;
        *) echo "::error::unknown backend $backend (reference, cpu, cuda, opencl or metal)"; exit 1 ;;
    esac
    [ "$backend" = cpu ] && flags+=(--add-modules jdk.incubator.vector)
    deps=$root/target/djl-it/deps-$driver
    if [ ! -d "$deps" ]; then
        (cd scripts/ci/djl-it && "$root/mvnw" -B -ntp -q dependency:copy-dependencies -Djitnn.version="$jitnn_version" \
            -Ddjl.version="$djl_version" -Dtornado.driver="$driver" -DoutputDirectory="$deps")
    fi
    cp="$integration_jar:$djl_deps$(ls "$deps"/*.jar | tr '\n' ':')"
    out=$root/ci-reports/djl-$backend; rm -rf "$out"; mkdir -p "$out"
    # the tests write models and datasets into their working directory: keep that out of the reports
    work=$root/target/djl-it/run-$backend; rm -rf "$work"; mkdir -p "$work"
    pass=0; fail=0; skip=0; unsupported=0
    for class in $classes; do
        log=$out/${class##*.}.log
        (cd "$work" && "${limit[@]}" "$java_home/bin/java" --enable-native-access=ALL-UNNAMED "${flags[@]}" -Xmx"${DJL_XMX:-12g}" \
            -Dai.djl.default_engine=jitNN -cp "$cp" ai.djl.integration.IntegrationTest -c "$class") > "$log" 2>&1 || true
        p=$(grep -o "Passed all [0-9]* tests" "$log" | grep -o "[0-9]*" || true)
        f=$(grep -o "Failed [0-9]* out of [0-9]*" "$log" || true)
        s=$(grep -o "Skipped: [0-9]*" "$log" | grep -o "[0-9]*" || true)
        u=$(grep -o "Unsupported: [0-9]*" "$log" | grep -o "[0-9]*" || true)
        skip=$((skip + ${s:-0})); unsupported=$((unsupported + ${u:-0}))
        if [ -n "$f" ]; then
            n=$(echo "$f" | awk '{print $2}'); total=$(echo "$f" | awk '{print $5}')
            pass=$((pass + total - n)); fail=$((fail + n))
        elif [ -n "$p" ]; then
            pass=$((pass + p))
        else
            echo "::error::DJL $backend: ${class##*.} ended without a summary (see $log)"; status=1
        fi
        for t in $(sed -n 's/.* - Test ai\.djl\.integration\.tests\.\(.*\) FAILED.*/\1/p' "$log"); do
            if grep -qE "^(\*|$backend|$backend@$os) $t\$" "$known"; then
                echo "::warning::DJL $backend: $t failed (listed as a known failure)"
            else
                echo "::error::DJL $backend: $t failed (see $log)"; status=1
            fi
        done
    done
    echo "DJL $djl_version on $backend: pass=$pass fail=$fail skip=$skip unsupported=$unsupported"
    summary+="| $backend | $pass | $fail | $skip | $unsupported |\n"
done
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
    printf "### DJL %s integration suite\n\n$summary" "$djl_version" >> "$GITHUB_STEP_SUMMARY"
fi
exit $status
