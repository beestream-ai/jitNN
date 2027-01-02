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
# usage: jitnn-examples/run.sh <example> [arguments...]
#   e.g. jitnn-examples/run.sh MnistMlp 3, jitnn-examples/run.sh llm.Ch05Pretrain or jitnn-examples/run.sh djl.TrainMnistDjl
# Runs one example on TornadoVM against a released jitNN jar, jitnn-<version>.jar: no build needed.
# The jar is downloaded once into ~/.jitnn/releases and the examples are compiled against it once.
# The jar has TornadoVM inside, with every backend: nothing else to install. For a jar without it (a
# build from source, or a release before TornadoVM went inside), TornadoVM is the SDK in TORNADOVM_HOME
# or, when that is not set, TornadoVM's jars from Maven Central, fetched once into ~/.jitnn/tornadovm.
#   JITNN_VERSION        the release (default: this checkout's version when it is a release, else
#                        the newest release on GitHub)
#   JITNN_JAR            a jitnn-<version>.jar to use instead of downloading one
#   JITNN_FROM_SOURCE=1  use this checkout's own build instead (./mvnw install -DskipTests first)
#   JAVA_OPTS            JVM flags, such as -Djitnn.device=1:0 or -Djitnn.backend=cpu (the default device
#                        is a Metal one, else a CUDA one, else a HIP one, else OpenCL's; -Djitnn.device=opencl picks one)
#   JITNN_DEVICE_MEMORY  TornadoVM's device-memory budget (default 12GB)
#   TORNADOVM_HOME       for a jar without TornadoVM, a TornadoVM SDK (default: none, Maven Central)
#   TORNADOVM_BACKEND    for a jar without TornadoVM and no SDK, the backend: metal, cuda or opencl (default: metal on Apple
#                        silicon, cuda where nvidia-smi runs, else opencl)
#   TORNADOVM_VERSION    for a jar without TornadoVM and no SDK, the TornadoVM version (default: the one the jitNN jar was built
#                        against, from its manifest; for a build from source or an older jar, the pom's)
# djl.TrainMnistDjl also needs DJL: its jars are resolved once with the Maven wrapper.
set -e
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
src=$here/src/main/java
if [ $# -lt 1 ]; then
    sed -n '/^# usage:/,/^set -e/p' "$0" | grep '^#' | sed 's/^# \{0,1\}//'
    echo "examples:"
    ls "$src"/ai/beestream/jitnn/examples/*.java "$src"/ai/beestream/jitnn/examples/djl/*.java \
        "$src"/ai/beestream/jitnn/examples/llm/Ch*.java \
        | sed -e 's#.*/examples/##' -e 's#\.java$##' -e 's#/#.#' | grep -v '^Examples$' | sed 's/^/  /'
    exit 1
fi
example=$1
shift
cache=${JITNN_CACHE:-$HOME/.jitnn}

# Reads a jar with unzip, else with the JDK's jar tool: true when jar $1 holds entry $2
jar_has() {
    if command -v unzip >/dev/null 2>&1; then
        unzip -l "$1" "$2" >/dev/null 2>&1
    elif command -v jar >/dev/null 2>&1; then
        jar tf "$1" | grep -x "$2" >/dev/null
    else
        echo "run.sh reads $(basename "$1") with unzip or the JDK's jar tool: put one on the PATH" >&2; exit 1
    fi
}

# prints entry $2 of jar $1 (nothing when it has none)
jar_entry() {
    if command -v unzip >/dev/null 2>&1; then
        unzip -p "$1" "$2" 2>/dev/null || true
    elif command -v jar >/dev/null 2>&1; then
        local dir file
        dir=$(mktemp -d)
        file=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
        (cd "$dir" && jar xf "$file" "$2") 2>/dev/null || true
        cat "$dir/$2" 2>/dev/null || true
        rm -rf "$dir"
    else
        echo "run.sh reads $(basename "$1") with unzip or the JDK's jar tool: put one on the PATH" >&2; exit 1
    fi
}

# The jitNN jar, unless built from source: JITNN_JAR, or a release downloaded once
jar=""
bundled=""
if [ "${JITNN_FROM_SOURCE:-0}" != 1 ]; then
    if [ -n "${JITNN_JAR:-}" ]; then
        jar=$JITNN_JAR
        version=$(basename "$jar" .jar | sed 's/^jitnn-//')
    else
        version=${JITNN_VERSION:-}
        if [ -z "$version" ]; then
            version=$(awk '/<artifactId>jitnn-parent<\/artifactId>/ {p=1; next} p && /<version>/ {gsub(/.*<version>|<\/version>.*/, ""); print; exit}' "$root/pom.xml")
            case $version in *SNAPSHOT*|*-dev|"")
                version=$(curl -fsSL "https://api.github.com/repos/beestream-ai/jitNN/releases?per_page=1" \
                    | sed -n 's/.*"tag_name": *"v\([^"]*\)".*/\1/p' | head -1) ;;
            esac
            [ -n "$version" ] || { echo "no jitNN release found: set JITNN_VERSION or JITNN_JAR"; exit 1; }
        fi
        jar=$cache/releases/jitnn-$version.jar
        if [ ! -s "$jar" ]; then
            mkdir -p "$cache/releases"
            echo "downloading jitnn-$version.jar" >&2
            curl -fsSL -o "$jar.part" "https://github.com/beestream-ai/jitNN/releases/download/v$version/jitnn-$version.jar"
            mv "$jar.part" "$jar"
        fi
    fi
    # older releases had a jar per backend: jitnn-<version>-metal.jar, -cuda.jar, -opencl.jar
    case $version in *-metal|*-cuda|*-opencl) version=${version%-*} ;; esac
    # TornadoVM inside the jar: every backend in jitnn-<version>.jar, one in an older per-backend jar
    if jar_has "$jar" uk/ac/manchester/tornado/runtime/TornadoCoreRuntime.class; then bundled=1; fi
fi

if [ -n "$bundled" ]; then
    # TornadoVM is inside the jar: nothing to fetch, and an SDK would put a second copy next to it
    [ -z "${TORNADOVM_HOME:-}" ] || echo "$(basename "$jar") has TornadoVM inside: TORNADOVM_HOME is not used" >&2
    tvm_jars=""
    launch=(--enable-native-access=ALL-UNNAMED)
    tvm_cp=""
# No SDK: TornadoVM's jars from Maven Central, laid out like an SDK (as the CI does)
elif [ -z "${TORNADOVM_HOME:-}" ]; then
    backend=${TORNADOVM_BACKEND:-}
    if [ -z "$backend" ]; then
        if [ "$(uname -s)-$(uname -m)" = Darwin-arm64 ]; then backend=metal
        elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then backend=cuda
        else backend=opencl; fi
    fi
    # the TornadoVM the jitNN jar was built against (its manifest), else this checkout's
    tvm_version=${TORNADOVM_VERSION:-}
    if [ -z "$tvm_version" ] && [ -n "$jar" ]; then
        tvm_version=$(jar_entry "$jar" META-INF/MANIFEST.MF | tr -d '\r' | sed -n 's/^TornadoVM-Version: *//p')
    fi
    if [ -z "$tvm_version" ]; then
        tvm_version=$(sed -n 's:.*<tornadovm.version>\(.*\)</tornadovm.version>.*:\1:p' "$root/pom.xml" | head -1)
        [ -z "$jar" ] || echo "$(basename "$jar") does not record the TornadoVM it was built against: using this checkout's, $tvm_version (TORNADOVM_VERSION sets another)" >&2
    fi
    java_home=${JAVA_HOME:-$(java -XshowSettings:properties -version 2>&1 | sed -n 's/^ *java.home = //p')}
    . "$root/scripts/tornadovm-central.sh"
    tvm_dir=$cache/tornadovm/$tvm_version-$backend
    tornadovm_central "$tvm_dir" "$tvm_version" "$backend" "$java_home" "$root" || {
        echo "TornadoVM $tvm_version ($backend) could not be fetched from Maven Central: set TORNADOVM_BACKEND or TORNADOVM_VERSION, or install a TornadoVM SDK (sdk install tornadovm ...) and export TORNADOVM_HOME"
        exit 1
    }
    echo "TornadoVM $tvm_version ($backend) from Maven Central, in $tvm_dir" >&2
    tvm_jars=$tvm_dir/share/java/tornado
    # TornadoVM's jars on the class path, like any library: no argfile, no module path
    launch=(--enable-native-access=ALL-UNNAMED)
    tvm_cp=":$tvm_jars/*"
else
    tvm_jars=$TORNADOVM_HOME/share/java/tornado
    launch=(@"$TORNADOVM_HOME"/tornado-argfile)
    tvm_cp=""
fi

# DJL and its dependencies, for the DJL example only
djl_classpath() {
    local v out
    v=$(sed -n 's#.*<djl.version>\(.*\)</djl.version>.*#\1#p' "$root/pom.xml" | head -1)
    out=$cache/djl-$v.classpath
    if [ ! -s "$out" ]; then
        mkdir -p "$cache/djl-$v"
        cat > "$cache/djl-$v/pom.xml" <<EOF
<project xmlns="http://maven.apache.org/POM/4.0.0"><modelVersion>4.0.0</modelVersion>
  <groupId>local</groupId><artifactId>jitnn-examples-djl</artifactId><version>1</version>
  <dependencies>
    <dependency><groupId>ai.djl</groupId><artifactId>basicdataset</artifactId><version>$v</version></dependency>
    <dependency><groupId>ai.djl</groupId><artifactId>model-zoo</artifactId><version>$v</version></dependency>
    <dependency><groupId>org.slf4j</groupId><artifactId>slf4j-simple</artifactId><version>2.0.16</version></dependency>
  </dependencies>
</project>
EOF
        echo "resolving DJL $v" >&2
        (cd "$root" && ./mvnw -q -f "$cache/djl-$v/pom.xml" dependency:build-classpath -Dmdep.outputFile="$out") >&2
    fi
    cat "$out"
}

if [ "${JITNN_FROM_SOURCE:-0}" = 1 ]; then
    cpfile=$here/target/classpath.txt
    if [ ! -f "$cpfile" ] || [ "$here/pom.xml" -nt "$cpfile" ] || [ "$root/pom.xml" -nt "$cpfile" ]; then
        (cd "$root" && ./mvnw -q -pl jitnn-examples dependency:build-classpath -Dmdep.outputFile="$cpfile" ${MAVEN_ARGS:-})
    fi
    cp="$here/target/classes:$(cat "$cpfile")"
    # TornadoVM from Maven Central: its jars come from $tvm_jars, not from the build's class path
    [ -z "$tvm_cp" ] || cp=$(tr ':' '\n' <<< "$cp" | grep -v '/io/github/beehive-lab/' | paste -sd: -)
else
    # TornadoVM's API to compile against: in the jar itself when TornadoVM is inside
    api=""
    [ -z "$tvm_jars" ] || api=$(ls "$tvm_jars"/tornado-api-*.jar | head -1)
    extra=""
    sources=$(ls "$src"/ai/beestream/jitnn/examples/*.java "$src"/ai/beestream/jitnn/examples/llm/*.java)
    case $example in djl.*)
        extra=$(djl_classpath)
        sources="$sources $(ls "$src"/ai/beestream/jitnn/examples/djl/*.java)" ;;
    esac
    # compiled again only when the jar or an example changes
    classes=$cache/examples-classes/$version${extra:+-djl}
    stamp=$classes/.compiled
    if [ ! -f "$stamp" ] || [ -n "$(find "$src" "$jar" -newer "$stamp" -print -quit)" ]; then
        rm -rf "$classes" && mkdir -p "$classes"
        echo "compiling the examples against jitnn-$version.jar" >&2
        javac -nowarn -d "$classes" -cp "$jar${api:+:$api}${extra:+:$extra}" $sources
        touch "$stamp"
    fi
    cp="$classes:$here/src/main/resources:$jar${extra:+:$extra}"
fi
exec java "${launch[@]}" --add-modules jdk.incubator.vector \
    -Dtornado.device.memory=${JITNN_DEVICE_MEMORY:-12GB} ${JAVA_OPTS:-} \
    -cp "$cp$tvm_cp" ai.beestream.jitnn.examples."$example" "$@"
