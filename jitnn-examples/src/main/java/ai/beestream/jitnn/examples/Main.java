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
package ai.beestream.jitnn.examples;

import ai.beestream.jitnn.JitnnRuntime;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.lang.reflect.Modifier;
import java.net.URISyntaxException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.jar.JarEntry;
import java.util.jar.JarFile;
import java.util.stream.Stream;

/**
 * The one jar's entry point.
 *
 * <pre>
 *   java -jar jitnn-VERSION.jar                     # the GPU runtimes and devices jitNN finds
 *   java -jar jitnn-VERSION.jar examples            # lists the examples
 *   java -jar jitnn-VERSION.jar MnistMlp [args]     # runs one; arguments follow the name
 * </pre>
 */
public final class Main {

    private static final String PACKAGE = Main.class.getPackageName();

    private Main() {
    }

    public static void main(String[] args) throws Throwable {
        if (args.length == 0) {
            System.out.print(JitnnRuntime.report());
            System.out.println("Examples: java -jar " + jarName() + " examples lists them, java -jar " + jarName()
                    + " MnistMlp runs one.");
            return;
        }
        String command = args[0];
        String[] rest = Arrays.copyOfRange(args, 1, args.length);
        switch (command) {
            case "-h", "--help" -> usage();
            case "examples" -> examples().forEach(name -> System.out.println("  " + name));
            default -> run(command, rest);
        }
    }

    private static void usage() {
        String jar = jarName();
        System.out.println("""
                usage: java -jar %1$s [command] [arguments...]

                commands:
                  (none)             prints the GPU runtimes and devices jitNN finds
                  examples           lists the examples
                  <Example> [args]   runs one of jitNN's examples, e.g. MnistMlp or Gpt2TextGeneration

                JVM flags go before -jar, e.g. java -Djitnn.device=cuda:1 -jar %1$s MnistMlp.
                Examples download their data into ~/.jitnn/examples on first use.
                djl.TrainMnistDjl also needs DJL's jars: java -cp %1$s:<DJL jars> %2$s.djl.TrainMnistDjl""".formatted(jar, PACKAGE));
    }

    private static void run(String name, String[] args) throws Throwable {
        Method main = mainOf(name);
        if (main == null) {
            System.err.println("no example or command named " + name + "; java -jar " + jarName()
                    + " examples lists them, --help the commands");
            System.exit(2);
        }
        try {
            main.invoke(null, (Object) args);
        } catch (InvocationTargetException e) {
            throw e.getCause();
        }
    }

    /** The public static main(String[]) of the example class {@code name}, or null if there is none. */
    private static Method mainOf(String name) {
        if (name.equals("Main") || name.equals("Examples")) {
            return null;
        }
        try {
            Method m = Class.forName(PACKAGE + "." + name, false, Main.class.getClassLoader())
                    .getMethod("main", String[].class);
            return Modifier.isStatic(m.getModifiers()) && Modifier.isPublic(m.getModifiers()) ? m : null;
        } catch (ClassNotFoundException | NoSuchMethodException | LinkageError e) {
            return null;
        }
    }

    /** The examples on the class path, by class name relative to this package, sorted. */
    static List<String> examples() {
        List<String> classes = new ArrayList<>();
        String dir = PACKAGE.replace('.', '/') + '/';
        Path source = codeSource();
        try {
            if (Files.isDirectory(source)) {
                try (Stream<Path> files = Files.walk(source.resolve(dir))) {
                    files.forEach(f -> classes.add(source.relativize(f).toString().replace('\\', '/')));
                }
            } else {
                try (JarFile jar = new JarFile(source.toFile())) {
                    jar.stream().map(JarEntry::getName).forEach(classes::add);
                }
            }
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
        return classes.stream()
                .filter(c -> c.startsWith(dir) && c.endsWith(".class") && !c.contains("$"))
                .map(c -> c.substring(dir.length(), c.length() - ".class".length()).replace('/', '.'))
                .filter(name -> !name.contains(".") || name.startsWith("djl.") || name.startsWith("llm."))
                .filter(name -> mainOf(name) != null)
                .sorted()
                .toList();
    }

    private static Path codeSource() {
        try {
            return Path.of(Main.class.getProtectionDomain().getCodeSource().getLocation().toURI());
        } catch (URISyntaxException e) {
            throw new IllegalStateException(e);
        }
    }

    private static String jarName() {
        Path source = codeSource();
        return Files.isDirectory(source) ? "jitnn-VERSION.jar" : source.getFileName().toString();
    }
}
