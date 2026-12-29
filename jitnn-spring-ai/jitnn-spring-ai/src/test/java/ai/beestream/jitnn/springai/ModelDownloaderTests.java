/*
 * Copyright 2023-present the original author or authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package ai.beestream.jitnn.springai;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatExceptionOfType;
import static org.assertj.core.api.Assertions.assertThatIllegalArgumentException;
import static org.assertj.core.api.Assertions.assertThatIllegalStateException;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.io.OutputStream;
import java.io.UncheckedIOException;
import java.net.InetSocketAddress;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.nio.file.FileSystems;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.PosixFilePermissions;
import java.time.Duration;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Unit tests for {@link ModelDownloader}, against a local HTTP server.
 */
class ModelDownloaderTests {

    private static final byte[] MODEL = "ONNX-test-model".getBytes(StandardCharsets.UTF_8);

    @TempDir Path cache;

    private HttpServer server;

    private String baseUrl;

    private final List<String> authorizations = new CopyOnWriteArrayList<>();

    private final List<String> cdnAuthorizations = new CopyOnWriteArrayList<>();

    private String cdnUrl;

    @BeforeEach
    void startServer() throws IOException {
        this.server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        // Hugging Face redirects /resolve/ to a CDN.
        this.server.createContext(
                "/owner/repo/resolve/main/model.onnx",
                exchange -> {
                    this.authorizations.add(
                            String.valueOf(exchange.getRequestHeaders().getFirst("Authorization")));
                    // Another host name for the same server: the CDN is another host.
                    exchange.getResponseHeaders().add("Location", this.cdnUrl + "/cdn/model.onnx");
                    exchange.sendResponseHeaders(302, -1);
                    exchange.close();
                });
        this.server.createContext(
                "/cdn/model.onnx",
                exchange -> {
                    this.cdnAuthorizations.add(
                            String.valueOf(exchange.getRequestHeaders().getFirst("Authorization")));
                    exchange.sendResponseHeaders(200, MODEL.length);
                    try (OutputStream body = exchange.getResponseBody()) {
                        body.write(MODEL);
                    }
                });
        this.server.createContext(
                "/owner/gated/resolve/main/model.onnx",
                exchange -> {
                    exchange.sendResponseHeaders(401, -1);
                    exchange.close();
                });
        this.server.createContext(
                "/owner/stall/resolve/main/model.onnx",
                exchange -> {
                    exchange.sendResponseHeaders(200, 1024);
                    OutputStream body = exchange.getResponseBody();
                    body.write(MODEL);
                    body.flush();
                    try {
                        Thread.sleep(10_000);
                    } catch (InterruptedException ex) {
                        Thread.currentThread().interrupt();
                    }
                    exchange.close();
                });
        this.server.setExecutor(java.util.concurrent.Executors.newCachedThreadPool());
        this.server.start();
        this.baseUrl = "http://127.0.0.1:" + this.server.getAddress().getPort();
        this.cdnUrl = "http://localhost:" + this.server.getAddress().getPort();
    }

    @AfterEach
    void stopServer() {
        this.server.stop(0);
    }

    @Test
    void aHuggingFaceReferenceResolvesToTheMainBranchAndIsCachedByRepository() {
        ModelDownloader downloader = new ModelDownloader(this.cache, null);

        assertThat(
                        downloader.sourceUri(
                                "hf://beehive-lab/Llama-3.2-1B-Instruct-GGUF/Llama-3.2-1B-Instruct-FP16.onnx"))
                .isEqualTo(
                        URI.create(
                                "https://huggingface.co/beehive-lab/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-FP16.onnx"));
        assertThat(
                        downloader.cachePath(
                                "hf://beehive-lab/Llama-3.2-1B-Instruct-GGUF/Llama-3.2-1B-Instruct-FP16.onnx"))
                .isEqualTo(
                        this.cache.resolve(
                                "beehive-lab/Llama-3.2-1B-Instruct-GGUF/Llama-3.2-1B-Instruct-FP16.onnx"));
    }

    @Test
    void anOwnerNeedNotBeAHostName() {
        ModelDownloader downloader = new ModelDownloader(this.cache, null);

        for (String owner : List.of("my_org", "01-ai", "a.b", "BAAI", "_x_")) {
            String reference = "hf://" + owner + "/repo/onnx/model.onnx";
            assertThat(downloader.sourceUri(reference))
                    .isEqualTo(
                            URI.create(
                                    "https://huggingface.co/"
                                            + owner
                                            + "/repo/resolve/main/onnx/model.onnx"));
            assertThat(downloader.cachePath(reference))
                    .isEqualTo(this.cache.resolve(owner).resolve("repo/onnx/model.onnx"));
        }
        for (String owner : List.of("..", "user@owner", "owner:80", "")) {
            assertThatIllegalArgumentException()
                    .isThrownBy(() -> downloader.cachePath("hf://" + owner + "/repo/model.onnx"));
        }
    }

    @Test
    void cacheNamesAreValidOnWindows() {
        ModelDownloader downloader = new ModelDownloader(this.cache, null);

        Path colon = downloader.cachePath("https://example.com/v1:2/a%3Fb%5Cc/model.onnx");
        assertThat(colon)
                .isEqualTo(this.cache.resolve("example.com/v1%3A2/a%3Fb%5Cc/model.onnx"));
        assertThat(downloader.cachePath("hf://owner/repo/a:b/model.onnx"))
                .isEqualTo(this.cache.resolve("owner/repo/a%3Ab/model.onnx"));
        // an escaped name is not the name it looks like
        assertThat(downloader.cachePath("https://example.com/v1%253A2/a%3Fb%5Cc/model.onnx"))
                .isNotEqualTo(colon);
    }

    @Test
    void anHttpsUrlIsCachedByHostAndPath() {
        ModelDownloader downloader = new ModelDownloader(this.cache, null);

        assertThat(downloader.cachePath("https://example.com/models/model.onnx"))
                .isEqualTo(this.cache.resolve("example.com/models/model.onnx"));
    }

    @Test
    void thePortAndTheQueryStringAreDistinctCacheEntries() {
        ModelDownloader downloader = new ModelDownloader(this.cache, null);

        Path plain = downloader.cachePath("https://example.com/models/model.onnx");
        Path port = downloader.cachePath("https://example.com:8443/models/model.onnx");
        Path query = downloader.cachePath("https://example.com/models/model.onnx?v=2");
        Path otherQuery = downloader.cachePath("https://example.com/models/model.onnx?v=3");

        assertThat(port).isEqualTo(this.cache.resolve("example.com_8443/models/model.onnx"));
        assertThat(query.getFileName().toString()).isEqualTo("model.onnx");
        assertThat(List.of(plain, port, query, otherQuery)).doesNotHaveDuplicates();
    }

    @Test
    void aPlainHttpUrlIsRejected() {
        ModelDownloader downloader = new ModelDownloader(this.cache, "secret");

        assertThatIllegalArgumentException()
                .isThrownBy(() -> downloader.sourceUri("http://example.com/model.onnx"))
                .withMessageContaining("https");
    }

    @Test
    void malformedOrEscapingReferencesAreRejected() {
        ModelDownloader downloader = new ModelDownloader(this.cache, null);

        assertThatIllegalArgumentException()
                .isThrownBy(() -> downloader.cachePath("hf://owner/model.onnx"));
        assertThatIllegalArgumentException()
                .isThrownBy(() -> downloader.cachePath("hf://owner/repo/../../../x.onnx"));
        assertThatIllegalArgumentException()
                .isThrownBy(() -> downloader.sourceUri("ftp://example.com/model.onnx"));
    }

    @Test
    void downloadsOnceFollowingRedirectsAndSendsTheToken() throws IOException {
        ModelDownloader downloader =
                new ModelDownloader(
                        this.cache,
                        "secret",
                        this.baseUrl,
                        ModelDownloader.DEFAULT_STALL_TIMEOUT);

        Path first = downloader.resolve("hf://owner/repo/model.onnx");
        Path second = downloader.resolve("hf://owner/repo/model.onnx");

        assertThat(first).isEqualTo(second).isEqualTo(this.cache.resolve("owner/repo/model.onnx"));
        assertThat(Files.readAllBytes(first)).isEqualTo(MODEL);
        assertThat(this.authorizations).containsExactly("Bearer secret");
        // The redirect leads to another host, which does not get the token.
        assertThat(this.cdnAuthorizations).containsExactly("null");
        try (var files = Files.list(first.getParent())) {
            assertThat(files).containsExactly(first);
        }
    }

    /**
     * Windows does not replace a file in use. A directory that has become read-only stands in for
     * that where permissions are POSIX: the move fails there too, with the other copy in place.
     */
    @Test
    void theCopyOfAnotherProcessIsUsedWhenItCannotBeReplaced() throws IOException {
        assumeTrue(FileSystems.getDefault().supportedFileAttributeViews().contains("posix"));
        Path target = this.cache.resolve("owner/busy/model.onnx");
        byte[] other = "their copy".getBytes(StandardCharsets.UTF_8);
        this.server.createContext(
                "/owner/busy/resolve/main/model.onnx",
                exchange -> {
                    Files.write(target, other);
                    Files.setPosixFilePermissions(
                            target.getParent(), PosixFilePermissions.fromString("r-xr-xr-x"));
                    exchange.sendResponseHeaders(200, MODEL.length);
                    try (OutputStream body = exchange.getResponseBody()) {
                        body.write(MODEL);
                    }
                });
        ModelDownloader downloader =
                new ModelDownloader(
                        this.cache, null, this.baseUrl, ModelDownloader.DEFAULT_STALL_TIMEOUT);
        try {
            assertThat(downloader.resolve("hf://owner/busy/model.onnx")).isEqualTo(target);
            // root may write anywhere, and has replaced the file
            assertThat(Files.readAllBytes(target)).isIn(other, MODEL);
        } finally {
            Files.setPosixFilePermissions(
                    target.getParent(), PosixFilePermissions.fromString("rwxr-xr-x"));
        }
    }

    @Test
    void aFailedDownloadLeavesNothingBehindAndMentionsTheToken() {
        ModelDownloader downloader =
                new ModelDownloader(
                        this.cache,
                        null,
                        this.baseUrl,
                        ModelDownloader.DEFAULT_STALL_TIMEOUT);

        assertThatIllegalStateException()
                .isThrownBy(() -> downloader.resolve("hf://owner/gated/model.onnx"))
                .withMessageContaining("HTTP 401")
                .withMessageContaining("token");
        assertThat(this.cache.resolve("owner/gated")).isEmptyDirectory();
    }

    @Test
    void aStalledDownloadFailsInsteadOfHanging() {
        ModelDownloader downloader =
                new ModelDownloader(this.cache, null, this.baseUrl, Duration.ofMillis(500));

        long start = System.nanoTime();
        assertThatExceptionOfType(UncheckedIOException.class)
                .isThrownBy(() -> downloader.resolve("hf://owner/stall/model.onnx"))
                .withStackTraceContaining("No data received");
        assertThat(Duration.ofNanos(System.nanoTime() - start)).isLessThan(Duration.ofSeconds(5));
        assertThat(this.cache.resolve("owner/stall")).isEmptyDirectory();
    }
}
