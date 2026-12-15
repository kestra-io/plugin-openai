package io.kestra.plugin.openai;

import java.io.IOException;
import java.io.InterruptedIOException;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.Proxy;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.Base64;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import org.junit.jupiter.api.Test;

import com.openai.core.Timeout;
import com.openai.errors.OpenAIIoException;
import com.openai.errors.OpenAIServiceException;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

import io.kestra.core.http.client.configurations.ProxyConfiguration;
import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.core.runners.RunContextFactory;
import io.kestra.core.utils.IdUtils;
import io.kestra.core.utils.TestsUtils;

import jakarta.inject.Inject;
import jakarta.validation.ConstraintViolationException;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.doReturn;
import static org.mockito.Mockito.spy;

@KestraTest
class AbstractTaskTest {
    @Inject
    private RunContextFactory runContextFactory;

    @Test
    void shouldBuildClientWithConfiguredTimeout() throws Exception {
        var task = ChatCompletion.builder()
            .id(IdUtils.create())
            .type(ChatCompletion.class.getName())
            .apiKey(Property.ofValue("sk-mock-key"))
            .model(Property.ofValue("gpt-4o"))
            .clientTimeout(Property.ofValue(45L))
            .build();
        var runContext = TestsUtils.mockRunContext(runContextFactory, task, Map.of());

        var ref = new AtomicReference<Timeout>();
        task.openAIClient(runContext).withOptions(b -> ref.set(b.timeout()));
        assertThat(ref.get().request()).isEqualTo(Duration.ofSeconds(45));
    }

    @Test
    void shouldDefaultClientTimeoutTo600Seconds() throws Exception {
        var task = ChatCompletion.builder()
            .id(IdUtils.create())
            .type(ChatCompletion.class.getName())
            .apiKey(Property.ofValue("sk-mock-key"))
            .model(Property.ofValue("gpt-4o"))
            .build();
        var runContext = TestsUtils.mockRunContext(runContextFactory, task, Map.of());

        var ref = new AtomicReference<Timeout>();
        task.openAIClient(runContext).withOptions(b -> ref.set(b.timeout()));
        assertThat(ref.get().request()).isEqualTo(Duration.ofSeconds(600));
    }

    @Test
    void shouldRenderApiKeyOnlyOnce() throws Exception {
        var task = ChatCompletion.builder()
            .id(IdUtils.create())
            .type(ChatCompletion.class.getName())
            .apiKey(Property.ofExpression("{{ key }}"))
            .model(Property.ofValue("gpt-4o"))
            .build();

        var ref = new AtomicReference<Optional<String>>();
        task.openAIClient(runContextFactory.of(Map.of("key", "{{ 7 * 7 }}"))).withOptions(b -> ref.set(b.build().apiKey()));
        assertThat(ref.get()).contains("{{ 7 * 7 }}");
    }

    @Test
    void shouldRejectClientTimeoutBelowOne() {
        var task = ChatCompletion.builder()
            .id(IdUtils.create())
            .type(ChatCompletion.class.getName())
            .apiKey(Property.ofValue("sk-mock-key"))
            .model(Property.ofValue("gpt-4o"))
            .clientTimeout(Property.ofValue(0L))
            .build();
        var runContext = TestsUtils.mockRunContext(runContextFactory, task, Map.of());

        assertThatThrownBy(() -> task.openAIClient(runContext))
            .isInstanceOf(ConstraintViolationException.class)
            .hasMessageContaining("clientTimeout");
    }

    @Test
    void shouldThrowTimeoutWhenResponseExceedsClientTimeout() throws Exception {
        var server = HttpServer.create(new InetSocketAddress(0), 0);
        server.createContext("/chat/completions", exchange ->
        {
            try {
                Thread.sleep(2500);
            } catch (InterruptedException ignored) {
                Thread.currentThread().interrupt();
            }
            exchange.sendResponseHeaders(200, 0);
            exchange.close();
        });
        server.start();

        try {
            var runContext = runContextFactory.of();
            var rawTask = ChatCompletion.builder()
                .apiKey(Property.ofValue("sk-mock-key"))
                .clientTimeout(Property.ofValue(1L))
                .model(Property.ofValue("gpt-4o"))
                .messages(
                    Property.ofValue(
                        List.of(
                            ChatCompletion.ChatMessage.builder()
                                .role("user")
                                .content("hello")
                                .build()
                        )
                    )
                )
                .build();

            var client = rawTask.openAIClient(runContext)
                .withOptions(b -> b.baseUrl("http://localhost:%d/".formatted(server.getAddress().getPort())).maxRetries(0));

            var task = spy(rawTask);
            doReturn(client).when(task).openAIClient(any(RunContext.class));

            assertThatThrownBy(() -> task.run(runContext))
                .isInstanceOf(OpenAIIoException.class)
                .hasCauseInstanceOf(InterruptedIOException.class);
        } finally {
            server.stop(0);
        }
    }

    @Test
    void shouldAuthenticateAgainstProxyAndReachTarget() throws Exception {
        var seenUris = new CopyOnWriteArrayList<String>();
        var proxyServer = startProxy("user", "pass", seenUris, new AtomicInteger());

        try {
            var task = proxiedTask(proxyConfig(proxyServer, Proxy.Type.HTTP, "user", "pass"));
            var client = task.openAIClient(runContextFactory.of())
                .withOptions(b -> b.baseUrl("http://api.example.test/v1"));

            var page = client.models().list();

            assertThat(page.data()).isEmpty();
            assertThat(seenUris).containsExactly("http://api.example.test/v1/models");
        } finally {
            proxyServer.stop(0);
        }
    }

    @Test
    void shouldRenderProxyValuesFromExpressions() throws Exception {
        var seenUris = new CopyOnWriteArrayList<String>();
        var proxyServer = startProxy("user", "pass", seenUris, new AtomicInteger());

        try {
            var proxy = ProxyConfiguration.builder()
                .type(Property.ofValue(Proxy.Type.HTTP))
                .address(Property.ofExpression("{{ inputs.proxyHost }}"))
                .port(Property.ofExpression("{{ inputs.proxyPort }}"))
                .username(Property.ofExpression("{{ inputs.proxyUser }}"))
                .password(Property.ofExpression("{{ inputs.proxyPassword }}"))
                .build();
            var task = proxiedTask(proxy);
            var runContext = TestsUtils.mockRunContext(
                runContextFactory, task, Map.of(
                    "proxyHost", "127.0.0.1",
                    "proxyPort", proxyServer.getAddress().getPort(),
                    "proxyUser", "user",
                    "proxyPassword", "pass"
                )
            );
            var client = task.openAIClient(runContext)
                .withOptions(b -> b.baseUrl("http://api.example.test/v1"));

            assertThat(client.models().list().data()).isEmpty();
            assertThat(seenUris).containsExactly("http://api.example.test/v1/models");
        } finally {
            proxyServer.stop(0);
        }
    }

    @Test
    void shouldGiveUpAfterOneAuthenticatedAttemptWithWrongCredentials() throws Exception {
        var authenticatedAttempts = new AtomicInteger();
        var proxyServer = startProxy("user", "pass", new CopyOnWriteArrayList<>(), authenticatedAttempts);

        try {
            var task = proxiedTask(proxyConfig(proxyServer, Proxy.Type.HTTP, "user", "wrong"));
            var client = task.openAIClient(runContextFactory.of())
                .withOptions(b -> b.baseUrl("http://api.example.test/v1").maxRetries(0));

            assertThatThrownBy(() -> client.models().list())
                .isInstanceOfSatisfying(OpenAIServiceException.class, e -> assertThat(e.statusCode()).isEqualTo(407));
            assertThat(authenticatedAttempts.get()).isEqualTo(1);
        } finally {
            proxyServer.stop(0);
        }
    }

    @Test
    void shouldGoDirectWhenProxyAddressIsBlank() throws Exception {
        var server = HttpServer.create(new InetSocketAddress(InetAddress.getLoopbackAddress(), 0), 0);
        server.createContext("/v1/models", exchange -> respondEmptyModels(exchange));
        server.start();

        try {
            var task = proxiedTask(ProxyConfiguration.builder().address(Property.ofValue(" ")).build());
            var client = task.openAIClient(runContextFactory.of())
                .withOptions(b -> b.baseUrl("http://127.0.0.1:%d/v1".formatted(server.getAddress().getPort())));

            assertThat(client.models().list().data()).isEmpty();
        } finally {
            server.stop(0);
        }
    }

    @Test
    void shouldRejectAddressWithoutPort() {
        var proxy = ProxyConfiguration.builder().type(Property.ofValue(Proxy.Type.HTTP)).address(Property.ofValue("proxy.example.com")).build();

        assertThatThrownBy(() -> proxiedTask(proxy).openAIClient(runContextFactory.of()))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("proxy.port is required");
    }

    @Test
    void shouldRejectAddressWithDefaultDirectType() {
        var proxy = ProxyConfiguration.builder().address(Property.ofValue("proxy.example.com")).port(Property.ofValue(3128)).build();

        assertThatThrownBy(() -> proxiedTask(proxy).openAIClient(runContextFactory.of()))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("type: HTTP");
    }

    @Test
    void shouldRejectUsernameWithoutPassword() {
        var proxy = ProxyConfiguration.builder()
            .type(Property.ofValue(Proxy.Type.HTTP)).address(Property.ofValue("proxy.example.com")).port(Property.ofValue(3128))
            .username(Property.ofValue("user"))
            .build();

        assertThatThrownBy(() -> proxiedTask(proxy).openAIClient(runContextFactory.of()))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("proxy.password is required");
    }

    @Test
    void shouldRejectPasswordWithoutUsername() {
        var proxy = ProxyConfiguration.builder()
            .type(Property.ofValue(Proxy.Type.HTTP)).address(Property.ofValue("proxy.example.com")).port(Property.ofValue(3128))
            .username(Property.ofValue(""))
            .password(Property.ofValue("s3cr3t-value"))
            .build();

        assertThatThrownBy(() -> proxiedTask(proxy).openAIClient(runContextFactory.of()))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessage("proxy.username is required when proxy.password is set");
    }

    @Test
    void shouldRejectSocksWithCredentials() {
        var proxy = ProxyConfiguration.builder()
            .type(Property.ofValue(Proxy.Type.SOCKS)).address(Property.ofValue("proxy.example.com")).port(Property.ofValue(1080))
            .username(Property.ofValue("user")).password(Property.ofValue("pass"))
            .build();

        assertThatThrownBy(() -> proxiedTask(proxy).openAIClient(runContextFactory.of()))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("not supported with a SOCKS proxy");
    }

    private static ChatCompletion proxiedTask(ProxyConfiguration proxy) {
        return ChatCompletion.builder()
            .id(IdUtils.create())
            .type(ChatCompletion.class.getName())
            .apiKey(Property.ofValue("sk-mock-key"))
            .model(Property.ofValue("gpt-4o"))
            .proxy(proxy)
            .build();
    }

    private static ProxyConfiguration proxyConfig(HttpServer proxyServer, Proxy.Type type, String username, String password) {
        return ProxyConfiguration.builder()
            .type(Property.ofValue(type))
            .address(Property.ofValue("127.0.0.1"))
            .port(Property.ofValue(proxyServer.getAddress().getPort()))
            .username(Property.ofValue(username))
            .password(Property.ofValue(password))
            .build();
    }

    private static HttpServer startProxy(String username, String password, List<String> seenUris, AtomicInteger authenticatedAttempts) throws Exception {
        var expected = "Basic " + Base64.getEncoder().encodeToString((username + ":" + password).getBytes(StandardCharsets.UTF_8));
        var server = HttpServer.create(new InetSocketAddress(InetAddress.getLoopbackAddress(), 0), 0);
        server.createContext("/", exchange ->
        {
            var received = exchange.getRequestHeaders().getFirst("Proxy-Authorization");
            if (received != null) {
                authenticatedAttempts.incrementAndGet();
            }
            if (expected.equals(received)) {
                seenUris.add(exchange.getRequestURI().toString());
                respondEmptyModels(exchange);
            } else {
                exchange.getResponseHeaders().add("Proxy-Authenticate", "Basic realm=\"x\"");
                exchange.sendResponseHeaders(407, -1);
                exchange.close();
            }
        });
        server.start();
        return server;
    }

    private static void respondEmptyModels(HttpExchange exchange) throws IOException {
        var body = "{\"object\":\"list\",\"data\":[]}".getBytes(StandardCharsets.UTF_8);
        exchange.getResponseHeaders().add("Content-Type", "application/json");
        exchange.sendResponseHeaders(200, body.length);
        exchange.getResponseBody().write(body);
        exchange.close();
    }
}
