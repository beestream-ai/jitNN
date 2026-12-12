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
# usage: scripts/ci/accel-tests.sh <backend>
# Runs the accelerator tests (-Paccel-tests, jitnn-llm's included) on one TornadoVM backend (cuda, opencl or metal), as
# the PR workflow does on each self-hosted runner, after ./mvnw install. Run from the checkout root.
# It takes TornadoVM from Maven Central at the pom's tornadovm.version (the runtime, the backend's
# driver and its library modules, under target/tornadovm/<version>-<backend>) and writes the
# tornado-argfile the tests start with, so a TornadoVM bump needs nothing installed on the runners.
# SDK_OVERRIDE runs on an installed SDK instead. It passes the data gates whose data is staged
# (scripts/ci/stage-test-data.sh), runs every module even when an earlier one has failures, copies
# the reports to ci-reports/<backend> and fails if any test failed.
# Environment (empty means the default):
#   JAVA_HOME              the JDK (default: SDKMAN!'s current java)
#   SDK_OVERRIDE           an installed TornadoVM SDK to use instead of Maven Central's jars
#   TORNADOVM_VERSION      the TornadoVM version (default: the pom's tornadovm.version)
#   DEVICE_OVERRIDE        the device as <driver>:<device> (default 0:0)
#   DATA_OVERRIDE          the staged data (default ~/jitnn-data)
#   MEMORY_OVERRIDE        TornadoVM's device-memory budget (default 12GB)
#   SDK_VAR                the repository variable named in error messages
set -euo pipefail
backend=${1:?usage: accel-tests.sh <cuda|opencl|metal|hip>}
candidates=${SDKMAN_DIR:-$HOME/.sdkman}/candidates
java_home=${JAVA_HOME:-$candidates/java/current}
[ -x "$java_home/bin/java" ] || { echo "::error::no JDK at $java_home (set JITNN_JAVA_HOME)"; exit 1; }

# Maven Central's artifacts: the backend's driver, plus every library module an SDK ships, whatever
# its backend. The libraries depend on no driver, and jitNN's code refers to them on every backend
# (an SDK for Metal has tornado-cublas too), so the jars match an installed SDK's. HIP's driver
# reaches Maven Central with TornadoVM's next release; its hipBLAS providers are in tornado-cublas.
libraries="tornado-clblast tornado-cublas tornado-cudf tornado-cudnn tornado-cufft tornado-curand tornado-cusparse tornado-cutlass tornado-cuvs tornado-mlx tornado-nccl"
case $backend in
    cuda|opencl|metal|hip) artifacts="tornado-drivers-$backend $libraries" ;;
    *) echo "::error::unknown backend $backend (cuda, opencl, metal or hip)"; exit 1 ;;
esac

# Writes <home>/tornado-argfile for the TornadoVM jars in <home>/share/java/tornado: the flags of
# `tornado --printJavaFlags`, with every tornado.* module there added, so the library modules a
# release adds are picked up without changing this script.
write_argfile() {  # <home>
    local jars=$1/share/java/tornado modules=jdk.unsupported,java.management,java.logging,jdk.jfr,java.naming,jdk.management m f
    for f in "$jars"/*.jar; do
        m=$("$java_home/bin/jar" --describe-module --file "$f" 2>/dev/null | head -1 | sed -E 's/[@ ].*//')
        case $m in tornado.*) modules=$modules,$m ;; esac
    done
    cat > "$1/tornado-argfile" <<ARGS
# Written by scripts/ci/accel-tests.sh for TornadoVM $version from Maven Central.
-server
--module-path $jars
-Dtornado.load.api.implementation=uk.ac.manchester.tornado.runtime.tasks.TornadoTaskGraph
-Dtornado.load.runtime.implementation=uk.ac.manchester.tornado.runtime.TornadoCoreRuntime
-Dtornado.load.tornado.implementation=uk.ac.manchester.tornado.runtime.common.Tornado
--add-opens java.base/java.lang=tornado.runtime
--enable-native-access=tornado.runtime
--add-opens java.base/java.lang=tornado.drivers.$backend
--add-modules $modules
ARGS
}

sdk=${SDK_OVERRIDE:-}
if [ -n "$sdk" ]; then
    # an installed SDK ships tornado-argfile.template; its launcher writes tornado-argfile on first run
    export TORNADOVM_HOME=$sdk PATH=$java_home/bin:$sdk/bin:$PATH
    if [ -x "$sdk/bin/tornado" ] && [ ! -f "$sdk/tornado-argfile" ] && [ -f "$sdk/tornado-argfile.template" ]; then
        echo "writing $sdk/tornado-argfile from its template"
        tornado --version >/dev/null
    fi
    if [ ! -f "$sdk/tornado-argfile" ]; then
        echo "::error::$sdk is not a TornadoVM SDK on $(hostname) (no tornado-argfile; set ${SDK_VAR:-the SDK variable} to an SDK, or leave it empty to use Maven Central)"
        exit 1
    fi
    version=$(basename "$sdk")
else
    version=${TORNADOVM_VERSION:-$(sed -n 's:.*<tornadovm.version>\(.*\)</tornadovm.version>.*:\1:p' pom.xml | head -1)}
    [ -n "$version" ] || { echo "::error::no tornadovm.version in pom.xml"; exit 1; }
    sdk=$PWD/target/tornadovm/$version-$backend
    if [ ! -f "$sdk/tornado-argfile" ]; then
        echo "fetching TornadoVM $version ($backend) from Maven Central into $sdk"
        rm -rf "$sdk"; mkdir -p "$sdk"
        {
            echo '<project xmlns="http://maven.apache.org/POM/4.0.0"><modelVersion>4.0.0</modelVersion>'
            echo '<groupId>local</groupId><artifactId>tornadovm-jars</artifactId><version>1</version><packaging>pom</packaging><dependencies>'
            for a in tornado-runtime $artifacts; do
                echo "<dependency><groupId>io.github.beehive-lab</groupId><artifactId>$a</artifactId><version>$version</version></dependency>"
            done
            echo '</dependencies></project>'
        } > "$sdk/pom.xml"
        if ! ./mvnw -B -ntp -q -f "$sdk/pom.xml" dependency:copy-dependencies \
                -DincludeScope=runtime -DoutputDirectory="$sdk/share/java/tornado"; then
            echo "::error::TornadoVM $version for $backend is not on Maven Central ($artifacts); set ${SDK_VAR:-the SDK variable} to an installed SDK"
            rm -rf "$sdk"; exit 1
        fi
        write_argfile "$sdk"
    fi
    export TORNADOVM_HOME=$sdk PATH=$java_home/bin:$PATH
fi
device=${DEVICE_OVERRIDE:-0:0}
data=${DATA_OVERRIDE:-$HOME/jitnn-data}
echo "JDK $java_home, TornadoVM $version ($sdk), device $device"
java @"$sdk/tornado-argfile" -m tornado.drivers.common/uk.ac.manchester.tornado.drivers.TornadoDeviceQuery \
    || echo "::warning::$backend: could not list the TornadoVM devices"

gates=()
gate() {  # <property> <dir under the data dir> <file that must exist there>
    if [ -e "$data/$2/$3" ]; then
        gates+=("-Djitnn.$1=$data/$2")
    else
        echo "::warning::$backend: $1 gate skipped, $data/$2/$3 not found (run scripts/ci/stage-test-data.sh on this runner)"
    fi
}
gate mnist   mnist   mnist_mlp_pytorch.f32
gate cifar10 cifar10 resnet18_cifar10_pytorch.f32
gate text    text    corpus.txt
gate hf      hf      reference.json
# jitnn-llm's LlmAccelTest takes the model file itself
if [ -f "$data/llm/model.gguf" ]; then
    gates+=("-Djitnn.llm.model=$data/llm/model.gguf")
else
    echo "::warning::$backend: llm gate skipped, $data/llm/model.gguf not found (run scripts/ci/stage-test-data.sh on this runner)"
fi

rm -rf ./*/target/surefire-reports "ci-reports/$backend"
# every module runs even when an earlier one has failures; the reports decide
./mvnw -B -ntp test -Pllm,accel-tests -Dmaven.test.failure.ignore=true \
    -Djitnn.test.device="$device" \
    -Djitnn.test.deviceMemory="${MEMORY_OVERRIDE:-12GB}" \
    ${gates[@]+"${gates[@]}"}

mkdir -p "ci-reports/$backend"
cp ./*/target/surefire-reports/TEST-*.xml "ci-reports/$backend/" 2>/dev/null || { echo "::error::$backend: no test reports"; exit 1; }
failed=$(grep -lE '(failures|errors)="[1-9]' "ci-reports/$backend"/TEST-*.xml || true)
if [ -n "$failed" ]; then
    for f in $failed; do echo "::error::$backend: failures in $(basename "$f" .xml | sed 's/^TEST-//')"; done
    exit 1
fi
echo "$backend: $(ls "ci-reports/$backend" | wc -l | tr -d ' ') test classes, no failures"
