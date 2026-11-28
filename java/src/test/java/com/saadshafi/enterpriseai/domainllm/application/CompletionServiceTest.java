package com.saadshafi.enterpriseai.domainllm.application;

import static org.assertj.core.api.Assertions.assertThat;

import com.saadshafi.enterpriseai.domainllm.domain.model.Prediction;
import com.saadshafi.enterpriseai.domainllm.domain.model.RiskLevel;
import com.saadshafi.enterpriseai.domainllm.domain.model.CompletionRequest;
import com.saadshafi.enterpriseai.domainllm.domain.model.CompletionResult;
import com.saadshafi.enterpriseai.domainllm.domain.policy.RiskPolicy;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class CompletionServiceTest {

    private final List<CompletionResult> audited = new ArrayList<>();

    private CompletionService serviceReturning(double score) {
        return new CompletionService(
                request -> new Prediction(score, List.of("feature_a"), "test-1"),
                (request, result) -> audited.add(result),
                new RiskPolicy(0.5, 0.8));
    }

    @Test
    void classifiesHighScoresAsHighRiskAndAuditsTheDecision() {
        CompletionResult result = serviceReturning(0.93).analyze(new CompletionRequest("abc-123", Map.of("amount", 950.0)));

        assertThat(result.riskLevel()).isEqualTo(RiskLevel.HIGH);
        assertThat(result.modelVersion()).isEqualTo("test-1");
        assertThat(audited).containsExactly(result);
    }

    @Test
    void classifiesLowScoresAsLowRisk() {
        CompletionResult result = serviceReturning(0.1).analyze(new CompletionRequest("abc-123", Map.of()));

        assertThat(result.riskLevel()).isEqualTo(RiskLevel.LOW);
    }
}
