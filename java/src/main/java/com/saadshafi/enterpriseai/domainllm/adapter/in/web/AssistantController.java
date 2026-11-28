package com.saadshafi.enterpriseai.domainllm.adapter.in.web;

import com.saadshafi.enterpriseai.domainllm.adapter.out.llm.ChatClient;
import jakarta.validation.Valid;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Size;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/api/v1/assistant")
public class AssistantController {

    private final ChatClient chat;

    public AssistantController(ChatClient chat) {
        this.chat = chat;
    }

    @PostMapping("/ask")
    public Answer ask(@Valid @RequestBody Question body) {
        return new Answer(chat.ask(body.question()));
    }

    public record Question(@NotBlank @Size(max = 1000) String question) {
    }

    public record Answer(String answer) {
    }
}
