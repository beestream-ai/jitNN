/*
 * Copyright (c) 2026 Beestream Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package ai.beestream.jitnn;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import org.junit.jupiter.api.Test;

/**
 * jitnn-bom has no parent, so it carries its own tornadovm.version, the TornadoVM it manages for
 * applications. It must be the one jitNN is built and tested against, the root pom's.
 */
class BomTornadoVersionTest {

    private static final Pattern VERSION = Pattern.compile("<tornadovm\\.version>([^<]+)</tornadovm\\.version>");

    private static String tornadoVersion(Path pom) throws IOException {
        Matcher m = VERSION.matcher(Files.readString(pom));
        if (!m.find()) {
            throw new AssertionError("no <tornadovm.version> in " + pom);
        }
        return m.group(1);
    }

    @Test
    void bomManagesTheTornadoVmJitnnIsBuiltAgainst() throws IOException {
        assertEquals(tornadoVersion(Path.of("..", "pom.xml")), tornadoVersion(Path.of("..", "jitnn-bom", "pom.xml")),
                "jitnn-bom/pom.xml's tornadovm.version differs from the root pom.xml's: update it with the root's");
    }
}
