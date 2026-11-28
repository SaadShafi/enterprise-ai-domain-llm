package com.saadshafi.enterpriseai.domainllm.adapter.out.llm;

import com.saadshafi.enterpriseai.domainllm.domain.assistant.PromptBuilder;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.MediaType;
import org.springframework.http.client.SimpleClientHttpRequestFactory;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestClient;

/** OpenAI-compatible chat client (vLLM, Ollama or hosted) with connect and read timeouts. */
@Component
public class ChatClient {

    private final RestClient client;
    private final String model;
    private final PromptBuilder prompts = new PromptBuilder();

    public ChatClient(RestClient.Builder builder,
            @Value("${llm.base-url:http://localhost:8001}") String baseUrl,
            @Value("${llm.model:local-model}") String model,
            @Value("${llm.api-key:}") String apiKey) {
        SimpleClientHttpRequestFactory factory = new SimpleClientHttpRequestFactory();
        factory.setConnectTimeout(Duration.ofSeconds(5));
        factory.setReadTimeout(Duration.ofSeconds(60));
        RestClient.Builder b = builder.baseUrl(baseUrl).requestFactory(factory);
        if (!apiKey.isBlank()) {
            b = b.defaultHeader("Authorization", "Bearer " + apiKey);
        }
        this.client = b.build();
        this.model = model;
    }

    public String ask(String question) {
        ChatResponse response = client.post().uri("/v1/chat/completions").contentType(MediaType.APPLICATION_JSON)
                .body(Map.of("model", model, "temperature", 0.1, "max_tokens", 300,
                        "messages", prompts.messages(question)))
                .retrieve().body(ChatResponse.class);
        if (response == null || response.choices() == null || response.choices().isEmpty()) {
            throw new IllegalStateException("empty response from LLM");
        }
        return response.choices().get(0).message().content().strip();
    }

    record ChatResponse(List<Choice> choices) {
    }

    record Choice(Message message) {
    }

    record Message(String role, String content) {
    }
}
