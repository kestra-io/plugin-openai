package io.kestra.plugin.openai;

import io.kestra.core.http.client.configurations.ProxyConfiguration;
import io.kestra.core.models.annotations.PluginProperty;
import io.kestra.core.models.property.Property;

import io.swagger.v3.oas.annotations.media.Schema;
import jakarta.validation.constraints.NotNull;

public interface OpenAiInterface {
    @Schema(
        title = "The OpenAI API key"
    )
    @NotNull
    @PluginProperty(secret = true, group = "main")
    Property<String> getApiKey();

    @Schema(
        title = "A unique identifier representing your end-user"
    )
    @PluginProperty(group = "advanced")
    Property<String> getUser();

    @Schema(
        title = "The maximum number of seconds to wait for a response",
        description = """
            The maximum time to wait for API responses, in seconds (minimum 1, default 600 seconds / 10 minutes).
            Applies per HTTP attempt. The underlying SDK retries twice by default, so a task can wait up to approximately 3 times this value before timing out.
            """
    )
    @PluginProperty(group = "execution")
    Property<Long> getClientTimeout();

    @Schema(
        title = "Proxy configuration",
        description = """
            Route calls to the OpenAI API through a proxy. Set `type: HTTP` (`type` defaults to `DIRECT`, so it must be set explicitly), `address` and `port`; `username` and `password` enable Basic proxy authentication (HTTP proxies only, set the password from a secret).
            When `address` is set, this proxy is always used. When `proxy` is unset or `address` is blank, the JVM default proxy selector applies (`http(s).proxyHost`, `http(s).proxyPort`, `http.nonProxyHosts`) without proxy authentication. Kestra's HTTP client proxy settings (`kestra.tasks.http.*`) don't apply to this plugin.
            """
    )
    @PluginProperty(group = "connection")
    ProxyConfiguration getProxy();
}
