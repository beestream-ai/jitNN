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
package ai.beestream.jitnn.springai;

import static com.tngtech.archunit.base.DescribedPredicate.not;
import static com.tngtech.archunit.core.domain.JavaClass.Predicates.resideInAPackage;
import static com.tngtech.archunit.core.domain.JavaClass.Predicates.resideInAnyPackage;
import static com.tngtech.archunit.lang.syntax.ArchRuleDefinition.noClasses;

import com.tngtech.archunit.core.importer.ClassFileImporter;
import com.tngtech.archunit.core.importer.ImportOption;
import org.junit.jupiter.api.Test;

/** The integration uses jitNN only through its public packages, not the engine, the operators or the kernels. */
class ApiBoundaryTests {

    @Test
    void usesOnlyJitnnsPublicApi() {
        noClasses().that().resideInAPackage("ai.beestream.jitnn.springai..")
                .should().dependOnClassesThat(resideInAPackage("ai.beestream.jitnn..")
                        .and(not(resideInAnyPackage("ai.beestream.jitnn.springai..", "ai.beestream.jitnn", "ai.beestream.jitnn.onnx", "ai.beestream.jitnn.nn.text"))))
                .check(new ClassFileImporter().withImportOption(ImportOption.Predefined.DO_NOT_INCLUDE_TESTS).importPackages("ai.beestream.jitnn.springai"));
    }
}
