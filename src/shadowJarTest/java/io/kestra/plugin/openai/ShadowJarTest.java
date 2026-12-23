package io.kestra.plugin.openai;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.URI;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.KeyStore;
import java.util.ArrayList;
import java.util.Base64;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.jar.JarFile;
import java.util.stream.Collectors;

import javax.net.ssl.KeyManagerFactory;
import javax.net.ssl.SSLContext;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestInstance;
import org.junit.jupiter.api.io.TempDir;

import com.sun.net.httpserver.HttpsConfigurator;
import com.sun.net.httpserver.HttpsServer;

import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.executions.AbstractMetricEntry;
import io.kestra.core.models.tasks.Output;
import io.kestra.core.models.tasks.RunnableTask;
import io.kestra.core.models.tasks.Task;
import io.kestra.core.plugins.PluginClassLoader;
import io.kestra.core.runners.RunContext;
import io.kestra.core.runners.RunContextFactory;
import io.kestra.core.serializers.JacksonMapper;
import io.kestra.core.utils.IdUtils;
import io.kestra.core.utils.TestsUtils;

import io.swagger.v3.oas.annotations.media.Schema;
import jakarta.inject.Inject;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

/**
 * Runs every task from the shrunk JAR, so that a class or member wrongly removed by R8 fails the build. The tasks reach
 * a local mock of api.openai.com through their `proxy` property.
 */
@KestraTest
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
class ShadowJarTest {
    private static final String STORE_PASSWORD = "changeit";
    private static final String PROXY_AUTHORIZATION = "Basic " + Base64.getEncoder().encodeToString("user:pass".getBytes(StandardCharsets.UTF_8));
    private static final String CHAT_RESPONSE = """
        {"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"gpt-4o",
         "choices":[{"index":0,"finish_reason":"tool_calls","logprobs":null,"message":{"role":"assistant","content":null,"refusal":null,
           "tool_calls":[{"id":"call_1","type":"function","function":{"name":"respond","arguments":"{\\"urgency\\":\\"later\\"}"}}]}}],
         "usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3,"prompt_tokens_details":{"cached_tokens":4}}}
        """;

    private final Path jar = Path.of(System.getProperty("shadow.jar"));
    private final List<Request> requests = new CopyOnWriteArrayList<>();
    private final List<String> proxyAuthorizations = new CopyOnWriteArrayList<>();

    @Inject
    private RunContextFactory runContextFactory;

    private PluginClassLoader loader;
    private HttpsServer api;
    private ServerSocket proxy;
    private volatile Reply reply;
    private volatile boolean proxyRequiresAuthentication;

    private record Request(String method, String path, String contentType, String authorization, String body) {
    }

    private record Reply(int status, String body) {
    }

    private record Result(Map<String, Object> output, RunContext runContext) {
    }

    @BeforeAll
    void start(@TempDir Path directory) throws Exception {
        var url = jar.toUri().toURL();
        loader = PluginClassLoader.of(url, new URL[] { url }, getClass().getClassLoader());

        // self-signed certificate for api.openai.com, only this JVM trusts it
        var store = directory.resolve("mock.p12");
        var keytool = new ProcessBuilder(
            Path.of(System.getProperty("java.home"), "bin", "keytool").toString(),
            "-genkeypair", "-keyalg", "RSA", "-alias", "mock", "-dname", "CN=api.openai.com", "-ext", "SAN=dns:api.openai.com",
            "-validity", "1", "-storetype", "PKCS12", "-keystore", store.toString(), "-storepass", STORE_PASSWORD
        ).inheritIO().start();
        assertThat(keytool.waitFor()).isZero();
        System.setProperty("javax.net.ssl.trustStore", store.toString());
        System.setProperty("javax.net.ssl.trustStorePassword", STORE_PASSWORD);
        System.setProperty("javax.net.ssl.trustStoreType", "PKCS12");

        var keyStore = KeyStore.getInstance(store.toFile(), STORE_PASSWORD.toCharArray());
        var keyManagers = KeyManagerFactory.getInstance(KeyManagerFactory.getDefaultAlgorithm());
        keyManagers.init(keyStore, STORE_PASSWORD.toCharArray());
        var sslContext = SSLContext.getInstance("TLS");
        sslContext.init(keyManagers.getKeyManagers(), null, null);

        api = HttpsServer.create(new InetSocketAddress(InetAddress.getLoopbackAddress(), 0), 0);
        api.setHttpsConfigurator(new HttpsConfigurator(sslContext));
        api.createContext("/", exchange ->
        {
            requests.add(
                new Request(
                    exchange.getRequestMethod(),
                    exchange.getRequestURI().getPath(),
                    exchange.getRequestHeaders().getFirst("Content-Type"),
                    exchange.getRequestHeaders().getFirst("Authorization"),
                    new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8)
                )
            );
            var body = reply.body().getBytes(StandardCharsets.UTF_8);
            exchange.getResponseHeaders().add("Content-Type", "application/json");
            // keeps the SDK retries of 429 responses short
            exchange.getResponseHeaders().add("retry-after-ms", "10");
            exchange.sendResponseHeaders(reply.status(), body.length);
            exchange.getResponseBody().write(body);
            exchange.close();
        });
        api.start();

        proxy = new ServerSocket(0, 50, InetAddress.getLoopbackAddress());
        Thread.ofVirtual().start(() ->
        {
            while (!proxy.isClosed()) {
                try {
                    var client = proxy.accept();
                    Thread.ofVirtual().start(() -> tunnel(client));
                } catch (IOException ignored) {
                    // closed at the end of the tests
                }
            }
        });
    }

    @AfterAll
    void stop() throws IOException {
        api.stop(0);
        proxy.close();
        loader.close();
        System.clearProperty("javax.net.ssl.trustStore");
        System.clearProperty("javax.net.ssl.trustStorePassword");
        System.clearProperty("javax.net.ssl.trustStoreType");
    }

    @BeforeEach
    void reset() {
        requests.clear();
        proxyAuthorizations.clear();
        proxyRequiresAuthentication = false;
    }

    @Test
    void jarStaysBelowFiftyMegabytes() throws IOException {
        assertThat(Files.size(jar)).isLessThan(50_000_000L);
    }

    @Test
    void jarKeepsResourcesAndLoadsItsPlugins() throws Exception {
        try (var file = new JarFile(jar.toFile())) {
            var attributes = file.getManifest().getMainAttributes();
            assertThat(List.of("X-Kestra-Name", "X-Kestra-Title", "X-Kestra-Group", "X-Kestra-Description", "X-Kestra-Version"))
                .allSatisfy(name -> assertThat(attributes.getValue(name)).isNotBlank());
            assertThat(file.stream().map(entry -> entry.getName()).toList()).contains(
                "metadata/index.yaml",
                "doc/io.kestra.plugin.openai.md",
                "icons/plugin-icon.svg",
                "icons/io.kestra.plugin.openai.svg",
                "icons/io.kestra.plugin.openai.ChatCompletion.svg",
                "icons/io.kestra.plugin.openai.CreateImage.svg",
                "icons/io.kestra.plugin.openai.Responses.svg",
                "icons/io.kestra.plugin.openai.UploadFile.svg",
                "META-INF/services/io.kestra.core.models.Plugin",
                "META-INF/services/com.fasterxml.jackson.databind.Module",
                "META-INF/services/io.micronaut.http.client.HttpClientFactory",
                "META-INF/services/io.micronaut.http.client.StreamingHttpClientFactory",
                "META-INF/services/io.micronaut.json.JsonMapperSupplier"
            );

            var services = new String(file.getInputStream(file.getEntry("META-INF/services/io.kestra.core.models.Plugin")).readAllBytes(), StandardCharsets.UTF_8)
                .lines()
                .toList();
            assertThat(services).contains(
                "io.kestra.plugin.openai.ChatCompletion",
                "io.kestra.plugin.openai.CreateImage",
                "io.kestra.plugin.openai.Responses",
                "io.kestra.plugin.openai.UploadFile"
            );
            for (var service : services) {
                assertThat(loader.loadClass(service).getClassLoader()).isSameAs(loader);
            }
        }

        // otherwise the tests would run against the unshrunk SDK
        assertThatThrownBy(() -> getClass().getClassLoader().loadClass("com.openai.client.OpenAIClient"))
            .isInstanceOf(ClassNotFoundException.class);
    }

    /** Kestra builds the plugin schemas and docs from these annotations. */
    @Test
    void jarKeepsSchemaAnnotations() throws Exception {
        for (var task : List.of("ChatCompletion", "CreateImage", "Responses", "UploadFile")) {
            assertThat(loader.loadClass("io.kestra.plugin.openai." + task).getAnnotation(Schema.class)).as(task).isNotNull();
        }
        assertThat(loader.loadClass("io.kestra.plugin.openai.UploadFile").getDeclaredField("from").getAnnotation(Schema.class))
            .as("UploadFile.from")
            .isNotNull();
    }

    @Test
    void chatCompletionWithFunctionsAndJsonSchema() throws Exception {
        reply = new Reply(200, CHAT_RESPONSE);

        var result = run(
            "ChatCompletion", Map.of(
                "model", "gpt-4o",
                "messages", List.of(
                    Map.of("role", "system", "content", "be brief"),
                    Map.of("role", "assistant", "content", "ok")
                ),
                "prompt", "hello",
                "functions", List.of(
                    Map.of(
                        "name", "respond",
                        "description", "answer a review",
                        "parameters", List.of(Map.of("name", "urgency", "type", "string", "description", "how urgent", "enumValues", List.of("now", "later"), "required", true))
                    )
                ),
                "functionCall", "respond",
                "jsonResponseSchema", "{\"type\":\"object\",\"properties\":{\"urgency\":{\"type\":\"string\"}}}",
                "stop", List.of("END"),
                "logitBias", Map.of("42", 1),
                "promptCaching", true
            )
        );

        assertThat(requests).singleElement().satisfies(request ->
        {
            assertThat(request.path()).isEqualTo("/v1/chat/completions");
            assertThat(request.authorization()).isEqualTo("Bearer sk-mock");
            assertThat(json(request.body()))
                .containsEntry("model", "gpt-4o")
                .containsEntry("stop", List.of("END"))
                .containsEntry("prompt_cache_retention", "24h")
                .containsEntry("tool_choice", Map.of("type", "function", "function", Map.of("name", "respond")))
                .containsEntry(
                    "messages", List.of(
                        Map.of("role", "system", "content", "be brief"),
                        Map.of("role", "assistant", "content", "ok"),
                        Map.of("role", "user", "content", "hello")
                    )
                )
                .containsEntry(
                    "response_format", Map.of(
                        "type", "json_schema", "json_schema", Map.of(
                            "name", "kestra_schema",
                            "strict", true,
                            "schema", Map.of("type", "object", "properties", Map.of("urgency", Map.of("type", "string")))
                        )
                    )
                )
                .containsKeys("tools", "logit_bias");
            assertThat(request.body()).contains("\"enum\":[\"now\",\"later\"]", "\"required\":[\"urgency\"]");
        });

        assertThat(result.output())
            .containsEntry("id", "chatcmpl-1")
            .containsEntry("object", "chat.completion")
            .containsEntry("model", "gpt-4o");
        var choice = first(result.output().get("choices"));
        assertThat(choice).containsEntry("finish_reason", "tool_calls").containsEntry("valid", true);
        assertThat(JacksonMapper.ofJson().writeValueAsString(choice)).contains("\"name\":\"respond\"", "{\\\"urgency\\\":\\\"later\\\"}");
        assertThat(map(result.output().get("usage"))).containsEntry("total_tokens", 3L).containsEntry("valid", true);
        assertThat(metrics(result)).containsExactlyInAnyOrderEntriesOf(
            Map.of(
                "usage.prompt.tokens", 1.0, "usage.completion.tokens", 2.0, "usage.total.tokens", 3.0, "usage.prompt.cached_tokens", 4.0
            )
        );
    }

    @Test
    void responsesWithListInputEveryToolTypeAndUnknownOutputItems() throws Exception {
        reply = new Reply(200, """
            {"id":"resp_1","object":"response","created_at":1,"model":"gpt-4.1","status":"completed","error":null,"incomplete_details":null,
             "instructions":null,"metadata":{},"parallel_tool_calls":true,"temperature":1.0,"top_p":1.0,"tool_choice":"required","tools":[],
             "output":[
               {"type":"web_search_call","id":"ws_1","status":"completed","action":{"type":"search","query":"kestra"}},
               {"type":"file_search_call","id":"fs_1","status":"completed","queries":["kestra"]},
               {"type":"reasoning","id":"rs_1","summary":[]},
               {"type":"brand_new_item","id":"new_1","payload":{"a":1}},
               {"type":"function_call","id":"fc_1","call_id":"call_1","name":"respond","arguments":"{}","status":"completed"},
               {"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[
                 {"type":"output_text","text":"hi","annotations":[{"type":"url_citation","url":"https://kestra.io","title":"Kestra","start_index":0,"end_index":2}]}]}
             ],
             "usage":{"input_tokens":1,"input_tokens_details":{"cached_tokens":4},"output_tokens":2,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":3}}
            """);

        var imageFile = Files.writeString(Files.createTempFile("image", ".bin"), "png-bytes").toFile();
        var tools = List.<Map<String, Object>> of(
            Map.of("type", "function", "name", "respond", "strict", true, "parameters", Map.of("type", "object", "properties", Map.of())),
            Map.of("type", "file_search", "vector_store_ids", List.of("vs_1")),
            Map.of("type", "computer"),
            Map.of("type", "computer_use_preview", "display_width", 800, "display_height", 600, "environment", "browser"),
            Map.of("type", "web_search", "search_context_size", "low", "user_location", Map.of("type", "approximate", "city", "Berlin", "country", "DE")),
            Map.of("type", "web_search_preview"),
            Map.of("type", "mcp", "server_label", "github", "server_url", "https://example.com/mcp", "require_approval", "never", "headers", Map.of("X-Readonly", "true")),
            Map.of("type", "code_interpreter", "container", Map.of("type", "auto")),
            Map.of("type", "programmatic_tool_calling"),
            Map.of("type", "image_generation", "quality", "low"),
            Map.of("type", "local_shell"),
            Map.of("type", "shell"),
            Map.of("type", "custom", "name", "grammar"),
            Map.of("type", "namespace", "name", "crm", "description", "CRM tools", "tools", List.of(Map.of("type", "function", "name", "find"))),
            Map.of("type", "tool_search"),
            Map.of("type", "apply_patch")
        );

        var result = run("Responses", context ->
        {
            var image = context.storage().putFile(imageFile);
            return Map.ofEntries(
                Map.entry("model", "gpt-4.1"),
                Map.entry(
                    "input", List.of(
                        Map.of("role", "system", "content", List.of(Map.of("type", "input_text", "text", "be brief"))),
                        Map.of(
                            "role", "user", "content", List.of(
                                Map.of("type", "input_image", "image_url", image.toString(), "mimeType", "image/png"),
                                Map.of("type", "input_image", "image_url", "https://example.com/cat.png", "detail", "low"),
                                Map.of("type", "input_file", "file_id", "file-1")
                            )
                        )
                    )
                ),
                Map.entry("tools", tools),
                Map.entry("toolChoice", "REQUIRED"),
                Map.entry("text", Map.of("format", Map.of("type", "json_schema", "name", "answer", "schema", Map.of("type", "object")))),
                Map.entry("reasoning", Map.of("effort", "low")),
                Map.entry("promptId", "pmpt_1"),
                Map.entry("promptVariables", Map.of("repo", "kestra")),
                Map.entry("previousResponseId", "resp_0"),
                Map.entry("maxOutputTokens", 100),
                Map.entry("topP", 0.5),
                Map.entry("parallelToolCalls", false),
                Map.entry("promptCaching", true),
                Map.entry("store", false)
            );
        });

        assertThat(requests).singleElement().satisfies(request ->
        {
            assertThat(request.path()).isEqualTo("/v1/responses");
            var body = json(request.body());
            assertThat(body)
                .containsEntry("model", "gpt-4.1")
                .containsEntry("tool_choice", "required")
                // exact maps: without the Kotlin metadata of the SDK models, omitted fields would be sent as `null`
                .containsEntry("tools", tools)
                .containsEntry("reasoning", Map.of("effort", "low"))
                .containsEntry("previous_response_id", "resp_0")
                .containsEntry("max_output_tokens", 100)
                .containsEntry("store", false)
                .containsEntry("parallel_tool_calls", false)
                .containsEntry("prompt_cache_retention", "24h")
                .containsEntry("text", Map.of("format", Map.of("type", "json_schema", "name", "answer", "schema", Map.of("type", "object"))))
                .containsEntry("prompt", Map.of("id", "pmpt_1", "variables", Map.of("repo", "kestra")));
            assertThat(request.body()).contains(
                "data:image/png;base64," + Base64.getEncoder().encodeToString("png-bytes".getBytes(StandardCharsets.UTF_8)),
                "https://example.com/cat.png",
                "\"file_id\":\"file-1\""
            );
        });

        assertThat(result.output())
            .containsEntry("responseId", "resp_1")
            .containsEntry("outputText", "\n\n\n\n{}\nhi")
            .containsEntry("sources", List.of("https://kestra.io"));
        assertThat(JacksonMapper.ofJson().writeValueAsString(result.output().get("rawResponse")))
            .contains("brand_new_item", "web_search_call", "file_search_call", "\"valid\":true");
        assertThat(metrics(result)).containsEntry("usage.total.tokens", 3.0).containsEntry("usage.prompt.cached_tokens", 4.0);
    }

    @Test
    void createImageStoresBase64Images() throws Exception {
        reply = new Reply(200, "{\"created\":1,\"data\":[{\"b64_json\":\"" + Base64.getEncoder().encodeToString("png".getBytes(StandardCharsets.UTF_8)) + "\"}]}");

        var result = run("CreateImage", Map.of("prompt", "a cat", "quality", "LOW", "n", 1, "user", "u1"));

        assertThat(requests).singleElement().satisfies(request ->
        {
            assertThat(request.path()).isEqualTo("/v1/images/generations");
            assertThat(json(request.body()))
                .containsEntry("model", "gpt-image-2.6-flare")
                .containsEntry("size", "1024x1024")
                .containsEntry("quality", "low")
                .containsEntry("user", "u1");
        });
        var image = URI.create((String) ((List<?>) result.output().get("images")).getFirst());
        assertThat(image.getScheme()).isEqualTo("kestra");
        try (var content = result.runContext().storage().getFile(image)) {
            assertThat(content.readAllBytes()).asString(StandardCharsets.UTF_8).isEqualTo("png");
        }
    }

    @Test
    void createImageReturnsUrls() throws Exception {
        reply = new Reply(200, "{\"created\":1,\"data\":[{\"url\":\"https://example.com/cat.png\"}]}");

        var result = run("CreateImage", Map.of("prompt", "a cat", "model", "dall-e-2", "size", "SMALL"));

        assertThat(json(requests.getFirst().body())).containsEntry("size", "256x256");
        assertThat(result.output()).containsEntry("images", List.of("https://example.com/cat.png"));
    }

    @Test
    void uploadFileSendsMultipart() throws Exception {
        reply = new Reply(200, "{\"id\":\"file-1\",\"object\":\"file\",\"bytes\":7,\"created_at\":1,\"filename\":\"a.txt\",\"purpose\":\"user_data\",\"status\":\"processed\"}");
        var source = Files.writeString(Files.createTempFile("upload", ".txt"), "content").toFile();

        var result = run("UploadFile", context -> Map.of("from", context.storage().putFile(source).toString(), "purpose", "user_data"));

        assertThat(requests).singleElement().satisfies(request ->
        {
            assertThat(request.path()).isEqualTo("/v1/files");
            assertThat(request.contentType()).startsWith("multipart/form-data");
            assertThat(request.body()).contains("name=\"purpose\"", "user_data", "name=\"file\"", "content");
        });
        assertThat(result.output()).containsEntry("fileId", "file-1");
    }

    @Test
    void errorResponses() {
        reply = new Reply(400, "{\"error\":{\"message\":\"bad model\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":null}}");
        assertThatThrownBy(() -> run("ChatCompletion", Map.of("model", "nope", "prompt", "hello")))
            .satisfies(e -> assertThat(e.getClass().getName()).isEqualTo("com.openai.errors.BadRequestException"))
            .hasMessage("400: bad model");
        assertThat(requests).hasSize(1);

        requests.clear();
        reply = new Reply(429, "{\"error\":{\"message\":\"slow down\",\"type\":\"rate_limit_error\"}}");
        assertThatThrownBy(() -> run("Responses", Map.of("model", "gpt-4.1", "input", "hello")))
            .satisfies(e -> assertThat(e.getClass().getName()).isEqualTo("com.openai.errors.RateLimitException"))
            .hasMessage("429: slow down");
        assertThat(requests).hasSize(3);
    }

    @Test
    void proxyAuthentication() throws Exception {
        proxyRequiresAuthentication = true;
        reply = new Reply(200, CHAT_RESPONSE);

        run("ChatCompletion", Map.of("model", "gpt-4o", "prompt", "hello"), "pass");
        assertThat(proxyAuthorizations).contains(PROXY_AUTHORIZATION);
        assertThat(requests).hasSize(1);

        requests.clear();
        assertThatThrownBy(() -> run("ChatCompletion", Map.of("model", "gpt-4o", "prompt", "hello"), "wrong"))
            .hasStackTraceContaining("Failed to authenticate with proxy");
        assertThat(requests).isEmpty();
    }

    @FunctionalInterface
    private interface Properties {
        Map<String, Object> of(RunContext runContext) throws Exception;
    }

    private Result run(String task, Map<String, Object> properties) throws Exception {
        return run(task, context -> properties);
    }

    private Result run(String task, Map<String, Object> properties, String proxyPassword) throws Exception {
        return run(task, context -> properties, proxyPassword);
    }

    private Result run(String task, Properties properties) throws Exception {
        return run(task, properties, "pass");
    }

    /** Deserializes the task from the class of the shadow JAR, as Kestra does with a flow, then runs it. */
    private Result run(String task, Properties properties, String proxyPassword) throws Exception {
        var type = loader.loadClass("io.kestra.plugin.openai." + task);
        var thread = Thread.currentThread();
        var previous = thread.getContextClassLoader();
        thread.setContextClassLoader(loader);
        try {
            var definition = new HashMap<String, Object>(properties.of(runContextFactory.of()));
            definition.put("id", IdUtils.create());
            definition.put("type", type.getName());
            definition.put("apiKey", "sk-mock");
            definition.put("proxy", Map.of("type", "HTTP", "address", "localhost", "port", proxy.getLocalPort(), "username", "user", "password", proxyPassword));

            var instance = (Task) JacksonMapper.ofJson().convertValue(definition, type);
            var runContext = TestsUtils.mockRunContext(runContextFactory, instance, Map.of());
            var output = (Output) ((RunnableTask<?>) instance).run(runContext);
            return new Result(output.toMap(), runContext);
        } finally {
            thread.setContextClassLoader(previous);
        }
    }

    /** Plays the HTTP proxy: answers CONNECT, then pipes the TLS bytes to the mock API. */
    private void tunnel(Socket client) {
        try (client) {
            var in = client.getInputStream();
            var out = client.getOutputStream();
            var head = new ByteArrayOutputStream();
            while (!head.toString(StandardCharsets.US_ASCII).endsWith("\r\n\r\n")) {
                var next = in.read();
                if (next < 0) {
                    return;
                }
                head.write(next);
            }

            var lines = new ArrayList<>(head.toString(StandardCharsets.US_ASCII).lines().toList());
            if (!lines.getFirst().startsWith("CONNECT api.openai.com:443 ")) {
                return;
            }
            var authorization = lines.stream()
                .filter(line -> line.regionMatches(true, 0, "Proxy-Authorization:", 0, 20))
                .map(line -> line.substring(20).strip())
                .findFirst()
                .orElse(null);
            if (authorization != null) {
                proxyAuthorizations.add(authorization);
            }
            if (proxyRequiresAuthentication && !PROXY_AUTHORIZATION.equals(authorization)) {
                out.write(
                    "HTTP/1.1 407 Proxy Authentication Required\r\nProxy-Authenticate: Basic realm=\"mock\"\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
                        .getBytes(StandardCharsets.US_ASCII)
                );
                return;
            }
            out.write("HTTP/1.1 200 Connection Established\r\n\r\n".getBytes(StandardCharsets.US_ASCII));

            try (var server = new Socket(InetAddress.getLoopbackAddress(), api.getAddress().getPort())) {
                Thread.ofVirtual().start(() -> pipe(in, server));
                server.getInputStream().transferTo(out);
            }
        } catch (IOException ignored) {
            // either side closed the connection
        }
    }

    private static void pipe(InputStream from, Socket to) {
        try {
            var out = to.getOutputStream();
            from.transferTo(out);
            to.shutdownOutput();
        } catch (IOException ignored) {
            // either side closed the connection
        }
    }

    private static Map<String, Double> metrics(Result result) {
        return result.runContext().metrics().stream()
            .collect(Collectors.toMap(AbstractMetricEntry::getName, metric -> ((Number) metric.getValue()).doubleValue()));
    }

    private static Map<String, Object> json(String body) {
        try {
            return map(JacksonMapper.ofJson().readValue(body, Object.class));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private static Map<String, Object> first(Object list) {
        return map(((List<?>) list).getFirst());
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> map(Object value) {
        return (Map<String, Object>) value;
    }
}
