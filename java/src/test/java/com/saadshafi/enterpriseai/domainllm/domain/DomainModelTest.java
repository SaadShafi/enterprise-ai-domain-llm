package com.saadshafi.enterpriseai.domainllm.domain;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.saadshafi.enterpriseai.domainllm.domain.model.Prediction;
import com.saadshafi.enterpriseai.domainllm.domain.model.RiskLevel;
import com.saadshafi.enterpriseai.domainllm.domain.model.CompletionRequest;
import com.saadshafi.enterpriseai.domainllm.domain.policy.RiskPolicy;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class DomainModelTest {

    @Test
    void rejectsBlankSubject() {
        assertThatThrownBy(() -> new CompletionRequest(" ", Map.of()))
                .isInstanceOf(IllegalArgumentException.class);
    }

    @Test
    void rejectsNonFiniteFeatures() {
        assertThatThrownBy(() -> new CompletionRequest("id-1", Map.of("x", Double.NaN)))
                .isInstanceOf(IllegalArgumentException.class);
    }

    @Test
    void rejectsScoresOutsideUnitInterval() {
        assertThatThrownBy(() -> new Prediction(1.5, List.of(), "v"))
                .isInstanceOf(IllegalArgumentException.class);
    }

    @Test
    void policyAppliesThresholds() {
        RiskPolicy policy = new RiskPolicy(0.5, 0.8);
        assertThat(policy.classify(0.49)).isEqualTo(RiskLevel.LOW);
        assertThat(policy.classify(0.5)).isEqualTo(RiskLevel.MEDIUM);
        assertThat(policy.classify(0.8)).isEqualTo(RiskLevel.HIGH);
    }

    @Test
    void policyRejectsInvalidThresholds() {
        assertThatThrownBy(() -> new RiskPolicy(0.9, 0.2)).isInstanceOf(IllegalArgumentException.class);
    }
}
