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
# Points the README and the docs at a release, as the release workflow (.github/workflows/release.yml)
# does on develop after a release. Two kinds of version appear in them:
#   the release      the jitnn-bom version to import, jar names (jitnn-core-0.3.0), "jitNN 0.3.0"
#   develop's        "0.4.0-dev on develop", and in "Making a release" the tag it gets (v0.4.0) and
#                    the version after it (0.5.0-dev)
# It reads the versions the docs carry now from docs/INSTALL.md (the jitnn-bom snippet and the
# "-dev on develop" comment) and replaces them with the release given and the version in pom.xml.
# The release only moves forward and never to a pre-release: releasing 0.3.1 after 0.4.0, or
# 0.4.0-rc.1, leaves the release in the docs alone.
# Run it from the checkout's root, on develop after its version is set; it only edits files, never
# commits. Prints the files it changed. docs/RELEASING.md is left alone: its versions are examples.
#
# Usage: scripts/ci/release-docs.sh <released-version>
set -euo pipefail

fail() { echo "::error::$*" >&2; exit 1; }

released=${1:-}
[[ "$released" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.]+)?$ ]] || fail "usage: $0 <released-version>, such as 0.3.0"

install=docs/INSTALL.md
dev=$(awk '/<artifactId>jitnn-parent<\/artifactId>/ {p=1; next} p && /<version>/ {gsub(/.*<version>|<\/version>.*/, ""); print; exit}' pom.xml)
old_rel=$(awk '/<artifactId>jitnn-bom<\/artifactId>/ {p=1; next} p && /<version>/ {gsub(/.*<version>|<\/version>.*/, ""); print; exit}' "$install")
old_dev=$(sed -nE 's/.*# ([0-9]+\.[0-9]+\.[0-9]+-dev) on develop.*/\1/p' "$install" | head -1)
[ -n "$dev" ] || fail "no jitnn-parent version in pom.xml"
[ -n "$old_rel" ] || fail "no jitnn-bom <version> in $install"
[ -n "$old_dev" ] || fail "no '# X.Y.Z-dev on develop' in $install"

# X.Y.Z-dev -> X.(Y+1).0-dev
next_minor() { local major minor; IFS=. read -r major minor _ <<< "$1"; echo "$major.$((minor + 1)).0-dev"; }

new_rel=$old_rel
if [[ "$released" != *-* ]] && [ "$released" != "$old_rel" ] \
        && [ "$(printf '%s\n%s\n' "$old_rel" "$released" | sort -V | tail -1)" = "$released" ]; then
    new_rel=$released
fi
new_dev=$old_dev
if [[ "$dev" == *-dev ]]; then
    new_dev=$dev
fi
if [ "$new_rel" = "$old_rel" ] && [ "$new_dev" = "$old_dev" ]; then
    echo "the docs already point at $old_rel and $old_dev: nothing to change" >&2
    exit 0
fi

files=(README.md jitnn-examples/README.md jitnn-spring-ai/README.md)
for f in docs/*.md; do
    [ "$f" = docs/RELEASING.md ] || files+=("$f")
done

# Every replacement in one pass, so 0.4.0-dev -> 0.5.0-dev and 0.5.0-dev -> 0.6.0-dev do not chain.
# A version is a whole token: 0.3.0 matches jitnn-core-0.3.0 but neither 10.3.0, 0.3.0-dev nor 0.3.0.1. The release is
# replaced only on lines about jitNN (they name jitnn, or are a Maven <version>), so another library
# at the same version keeps its own.
OLD_REL=$old_rel NEW_REL=$new_rel \
OLD_DEV=$old_dev NEW_DEV=$new_dev OLD_NEXT=$(next_minor "$old_dev") NEW_NEXT=$(next_minor "$new_dev") \
perl -i -pe '
    BEGIN {
        %dev = ($ENV{OLD_DEV} => $ENV{NEW_DEV}, $ENV{OLD_NEXT} => $ENV{NEW_NEXT},
                "v" . ($ENV{OLD_DEV} =~ s/-dev$//r) => "v" . ($ENV{NEW_DEV} =~ s/-dev$//r));
        %rel = (%dev, $ENV{OLD_REL} => $ENV{NEW_REL});
        sub alt { my %m = @_; join "|", map { quotemeta } sort { length($b) <=> length($a) } keys %m }
        $dev_re = alt(%dev);
        $rel_re = alt(%rel);
    }
    if (/jitnn|<version>/i) { s/(?<![\w.])($rel_re)(?![\w-]|\.\d)/$rel{$1}/g }
    else                    { s/(?<![\w.])($dev_re)(?![\w-]|\.\d)/$dev{$1}/g }
' "${files[@]}"

# INSTALL.md must now show both, or its wording changed under this script
grep -q "<version>$new_rel</version>" "$install" || fail "$install does not show jitnn-bom $new_rel: update scripts/ci/release-docs.sh"
grep -q "# $new_dev on develop" "$install" || fail "$install does not show $new_dev on develop: update scripts/ci/release-docs.sh"

echo "docs: release $old_rel -> $new_rel, develop $old_dev -> $new_dev" >&2
git diff --name-only -- "${files[@]}"
