package io.kestra.plugin.openai;

import java.net.InetSocketAddress;
import java.net.Proxy;
import java.time.Duration;
import java.util.Optional;

import com.openai.client.OpenAIClient;
import com.openai.client.okhttp.OpenAIOkHttpClient;
import com.openai.core.http.ProxyAuthenticator;

import io.kestra.core.exceptions.IllegalVariableEvaluationException;
import io.kestra.core.http.client.configurations.ProxyConfiguration;
import io.kestra.core.models.annotations.PluginProperty;
import io.kestra.core.models.property.Property;
import io.kestra.core.models.tasks.Task;
import io.kestra.core.runners.RunContext;

import io.swagger.v3.oas.annotations.media.Schema;
import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.NotNull;
import lombok.Builder;
import lombok.EqualsAndHashCode;
import lombok.Getter;
import lombok.NoArgsConstructor;
import lombok.ToString;
import lombok.experimental.SuperBuilder;

@SuperBuilder
@ToString
@EqualsAndHashCode
@Getter
@NoArgsConstructor
public abstract class AbstractTask extends Task implements OpenAiInterface {
    private static final long DEFAULT_CLIENT_TIMEOUT = 600L;

    @Schema(
        title = "OpenAI API key"
    )
    @NotNull
    @PluginProperty(secret = true, group = "main")
    private Property<String> apiKey;

    protected Property<String> user;

    @Builder.Default
    protected Property<@Min(1) Long> clientTimeout = Property.ofValue(DEFAULT_CLIENT_TIMEOUT);

    @ToString.Exclude
    protected ProxyConfiguration proxy;

    protected OpenAIClient openAIClient(RunContext runContext) throws IllegalVariableEvaluationException {
        var rApiKey = runContext.render(this.apiKey).as(String.class).orElseThrow(() -> new IllegalArgumentException("apiKey is required, set it or reference a secret"));
        var rClientTimeout = runContext.render(this.clientTimeout).as(Long.class).orElse(DEFAULT_CLIENT_TIMEOUT);

        var builder = OpenAIOkHttpClient.builder()
            .apiKey(rApiKey)
            .timeout(Duration.ofSeconds(rClientTimeout));

        applyProxy(runContext, builder);

        return builder.build();
    }

    private void applyProxy(RunContext runContext, OpenAIOkHttpClient.Builder builder) throws IllegalVariableEvaluationException {
        if (this.proxy == null) {
            return;
        }

        var rAddress = runContext.render(proxy.getAddress()).as(String.class).filter(a -> !a.isBlank()).orElse(null);
        if (rAddress == null) {
            return;
        }

        var rType = runContext.render(proxy.getType()).as(Proxy.Type.class).orElse(Proxy.Type.DIRECT);
        if (rType == Proxy.Type.DIRECT) {
            throw new IllegalArgumentException("proxy.type must be HTTP or SOCKS when proxy.address is set, set `type: HTTP` to use proxy '" + rAddress + "'");
        }

        var rPort = runContext.render(proxy.getPort()).as(Integer.class)
            .orElseThrow(() -> new IllegalArgumentException("proxy.port is required when proxy.address is set"));
        var rUsername = runContext.render(proxy.getUsername()).as(String.class).filter(u -> !u.isBlank());
        var rPassword = runContext.render(proxy.getPassword()).as(String.class);

        if (rUsername.isPresent() && rPassword.isEmpty()) {
            throw new IllegalArgumentException("proxy.password is required when proxy.username is set");
        }
        if (rUsername.isEmpty() && rPassword.filter(p -> !p.isBlank()).isPresent()) {
            throw new IllegalArgumentException("proxy.username is required when proxy.password is set");
        }
        if (rUsername.isPresent() && rType == Proxy.Type.SOCKS) {
            throw new IllegalArgumentException("proxy.username and proxy.password are not supported with a SOCKS proxy, use `type: HTTP` or remove the credentials");
        }

        builder.proxy(new Proxy(rType, InetSocketAddress.createUnresolved(rAddress, rPort)));

        if (rUsername.isPresent()) {
            var basic = ProxyAuthenticator.basic(rUsername.get(), rPassword.get());
            // basic() always re-sends the credentials, so give up once the challenged request already carried them
            builder.proxyAuthenticator((p, request, response) ->
                request.headers().values("Proxy-Authorization").isEmpty() ? basic.authenticate(p, request, response) : Optional.empty()
            );
        }
    }
}
