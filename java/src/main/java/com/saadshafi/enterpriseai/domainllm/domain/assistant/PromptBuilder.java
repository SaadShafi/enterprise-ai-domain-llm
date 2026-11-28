package com.saadshafi.enterpriseai.domainllm.domain.assistant;

import java.util.List;
import java.util.Map;

/**
 * Builds chat messages with the system prompt isolated from user input. User text is length-limited
 * and stripped of control characters; it is never concatenated into the system prompt.
 */
public final class PromptBuilder {

    public static final String SYSTEM_PROMPT = "You are a helpful, accurate banking support assistant. "
            + "Answer briefly. Never ask for or reveal PINs, OTPs or passwords.";
    public static final int MAX_QUESTION_CHARS = 1_000;

    public List<Map<String, String>> messages(String question) {
        return List.of(
                Map.of("role", "system", "content", SYSTEM_PROMPT),
                Map.of("role", "user", "content", sanitize(question)));
    }

    static String sanitize(String question) {
        if (question == null || question.isBlank()) {
            throw new IllegalArgumentException("question is required");
        }
        String cleaned = question.replaceAll("[\\p{Cntrl}&&[^\\n\\t]]", "").strip();
        if (cleaned.length() > MAX_QUESTION_CHARS) {
            throw new IllegalArgumentException("question too long");
        }
        return cleaned;
    }
}
