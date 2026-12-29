#!/usr/bin/env bash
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
# Works out the versions of a release run (.github/workflows/release.yml) and prints them as
# NAME=value lines:
#   CURRENT_VERSION  main's version, from the root pom, such as 0.2.0-dev
#   VERSION          the version to release: the first argument, or main's version without -dev (0.2.0)
#   NEXT_VERSION     the version develop moves to afterwards: the second argument, or the next minor
#                    version with -dev (0.2.0 -> 0.3.0-dev); empty after a pre-release such as
#                    0.2.0-rc.1. The workflow moves develop only forward: releasing 0.1.1 from
#                    0.2.0-dev leaves develop at 0.2.0-dev.
# Run it from the checkout's root.
#
# Usage: scripts/ci/release-versions.sh [version] [next-version]
set -euo pipefail

fail() { echo "::error::$*" >&2; exit 1; }

current=$(awk '/<artifactId>jitnn-parent<\/artifactId>/ {p=1; next} p && /<version>/ {gsub(/.*<version>|<\/version>.*/, ""); print; exit}' pom.xml)
[ -n "$current" ] || fail "no jitnn-parent version in pom.xml"

version=${1:-${current%-dev}}
if ! [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.]+)?$ ]] || [[ "$version" == *SNAPSHOT* || "$version" == *-dev ]]; then
    fail "'$version' is not a release version such as 0.2.0 or 0.2.0-rc.1"
fi
if git rev-parse -q --verify "refs/tags/v$version" >/dev/null; then
    fail "tag v$version already exists"
fi

next=${2:-}
if [ -n "$next" ]; then
    [[ "$next" =~ ^[0-9]+\.[0-9]+\.[0-9]+-dev$ ]] || fail "'$next' is not a development version such as 0.3.0-dev"
elif [[ "$version" != *-* ]]; then
    IFS=. read -r major minor _ <<< "$version"
    next=$major.$((minor + 1)).0-dev
fi

echo "CURRENT_VERSION=$current"
echo "VERSION=$version"
echo "NEXT_VERSION=$next"
