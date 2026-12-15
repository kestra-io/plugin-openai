package io.kestra.plugin.openai.utils;

import java.io.ByteArrayInputStream;
import java.nio.charset.StandardCharsets;
import java.util.Map;
import java.util.Optional;

import org.junit.jupiter.api.Test;

import io.kestra.core.junit.annotations.KestraTest;
import io.kestra.core.models.property.Property;
import io.kestra.core.runners.RunContext;
import io.kestra.core.runners.RunContextFactory;

import jakarta.inject.Inject;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@KestraTest
class ParametersUtilsTest {
    private static final Property<Object> IMAGE_INPUT = Property.ofExpression("""
        [{"role": "user", "content": [{"type": "input_image", "image_url": "{{ imageUrl }}", "mimeType": "{{ mimeType }}"}]}]""");

    @Inject
    private RunContextFactory runContextFactory;

    @Test
    void shouldRenderImageUrlOnlyOnce() throws Exception {
        var runContext = runContextFactory.of(Map.of("imageUrl", "https://example.com/{{ 7 * 7 }}.png", "mimeType", "image/png"));

        assertThat(imageUrl(runContext)).contains("https://example.com/{{ 7 * 7 }}.png");
    }

    @Test
    void shouldRenderMimeTypeOnlyOnce() {
        var runContext = runContextFactory.of(Map.of("imageUrl", "kestra:///image.tmp", "mimeType", "{{ 7 * 7 }}"));

        assertThatThrownBy(() -> ParametersUtils.listParameters(runContext, IMAGE_INPUT))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("'{{ 7 * 7 }}' for file 'image.tmp'");
    }

    @Test
    void shouldInlineInternalStorageImageWithTheGivenMimeType() throws Exception {
        var uri = runContextFactory.of().storage().putFile(new ByteArrayInputStream("image".getBytes(StandardCharsets.UTF_8)), "image.tmp");
        var runContext = runContextFactory.of(Map.of("imageUrl", uri.toString(), "mimeType", "image/png"));

        assertThat(imageUrl(runContext)).contains("data:image/png;base64,aW1hZ2U=");
    }

    private static Optional<String> imageUrl(RunContext runContext) throws Exception {
        return ParametersUtils.listParameters(runContext, IMAGE_INPUT).getFirst().content().getFirst().asInputImage().imageUrl();
    }
}
