# How to use the OpenAI plugin

Call OpenAI models for chat completions, image generation, and file management from Kestra flows.

## Authentication

Set `apiKey` to your OpenAI API key. Store it in a [secret](https://kestra.io/docs/concepts/secret). Optionally set `organizationId` to scope requests to a specific organization, or override `baseUrl` to point at an OpenAI-compatible endpoint such as Azure OpenAI.

To route calls through a proxy, set `proxy` with `type: HTTP`, `address`, and `port`. `type` defaults to `DIRECT`, so it must be set explicitly. Add `username` and `password` for Basic proxy authentication, and store the password in a secret. Authentication works with HTTP proxies only; SOCKS proxies are supported without credentials. When `proxy` is unset or `address` is blank, the JVM default proxy selector applies without authentication, and `kestra.tasks.http.*` settings are not used.

```yaml
proxy:
  type: HTTP
  address: proxy.example.com
  port: 3128
  username: "{{ secret('PROXY_USERNAME') }}"
  password: "{{ secret('PROXY_PASSWORD') }}"
```

## Tasks

`ChatCompletion` sends a list of messages to a model and returns the response — use it for single-turn prompts, summarization, classification, or any conversational interaction. `Responses` calls the newer OpenAI Responses API, which is better suited for agentic use cases with tool calls and multi-step reasoning.

`CreateImage` generates an image with an OpenAI GPT Image model given a text prompt. `UploadFile` uploads a file to OpenAI — use it to prepare training data for fine-tuning.
