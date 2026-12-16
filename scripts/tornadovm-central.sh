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
#
# Sourced by scripts/ci/accel-tests.sh and jitnn-examples/run.sh: TornadoVM from Maven Central,
# laid out like an SDK, for machines with no TornadoVM SDK installed.
#
#   tornadovm_central <dir> <version> <backend> <java_home> <root>
#
# copies TornadoVM's runtime, the backend's driver and the library modules into
# <dir>/share/java/tornado, with the Maven wrapper of the checkout at <root>, and writes
# <dir>/tornado-argfile. <dir> then stands in for TORNADOVM_HOME: java @<dir>/tornado-argfile ...
# A <dir> that already holds a tornado-argfile is kept. Returns 1, with <dir> removed, when Maven
# Central has no such TornadoVM.

# The backend's driver, plus every library module an SDK ships, whatever its backend. The libraries
# depend on no driver, and jitNN's code refers to them on every backend (an SDK for Metal has
# tornado-cublas too), so the jars match an installed SDK's. HIP's driver reaches Maven Central with
# TornadoVM's next release; its hipBLAS providers are in tornado-cublas.
TORNADOVM_CENTRAL_LIBRARIES="tornado-clblast tornado-cublas tornado-cudf tornado-cudnn tornado-cufft tornado-curand tornado-cusparse tornado-cutlass tornado-cuvs tornado-mlx tornado-nccl"

tornadovm_central() {  # <dir> <version> <backend> <java_home> <root>
    local dir=$1 version=$2 backend=$3 java_home=$4 root=$5 a
    [ -f "$dir/tornado-argfile" ] && return 0
    echo "fetching TornadoVM $version ($backend) from Maven Central into $dir" >&2
    rm -rf "$dir"; mkdir -p "$dir"
    {
        echo '<project xmlns="http://maven.apache.org/POM/4.0.0"><modelVersion>4.0.0</modelVersion>'
        echo '<groupId>local</groupId><artifactId>tornadovm-jars</artifactId><version>1</version><packaging>pom</packaging><dependencies>'
        for a in tornado-runtime "tornado-drivers-$backend" $TORNADOVM_CENTRAL_LIBRARIES; do
            echo "<dependency><groupId>io.github.beehive-lab</groupId><artifactId>$a</artifactId><version>$version</version></dependency>"
        done
        echo '</dependencies></project>'
    } > "$dir/pom.xml"
    if ! (cd "$root" && ./mvnw -B -ntp -q -f "$dir/pom.xml" dependency:copy-dependencies \
            -DincludeScope=runtime -DoutputDirectory="$dir/share/java/tornado") >&2; then
        rm -rf "$dir"; return 1
    fi
    tornadovm_central_argfile "$dir" "$version" "$backend" "$java_home"
}

# Writes <dir>/tornado-argfile for the TornadoVM jars in <dir>/share/java/tornado: the flags of
# `tornado --printJavaFlags`, with every tornado.* module there added, so the library modules a
# release adds are picked up without changing this script.
tornadovm_central_argfile() {  # <dir> <version> <backend> <java_home>
    local jars=$1/share/java/tornado modules=jdk.unsupported,java.management,java.logging,jdk.jfr,java.naming,jdk.management m f
    for f in "$jars"/*.jar; do
        m=$("$4/bin/jar" --describe-module --file "$f" 2>/dev/null | head -1 | sed -E 's/[@ ].*//')
        case $m in tornado.*) modules=$modules,$m ;; esac
    done
    cat > "$1/tornado-argfile" <<ARGS
# Written by scripts/tornadovm-central.sh for TornadoVM $2 from Maven Central.
-server
--module-path $jars
-Dtornado.load.api.implementation=uk.ac.manchester.tornado.runtime.tasks.TornadoTaskGraph
-Dtornado.load.runtime.implementation=uk.ac.manchester.tornado.runtime.TornadoCoreRuntime
-Dtornado.load.tornado.implementation=uk.ac.manchester.tornado.runtime.common.Tornado
--add-opens java.base/java.lang=tornado.runtime
--enable-native-access=tornado.runtime
--add-opens java.base/java.lang=tornado.drivers.$3
--add-modules $modules
ARGS
}
